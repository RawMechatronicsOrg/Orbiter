#include "motion_runner.h"
#include "motorcal.h"
#include "stepper.h"
#include "log_bus.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include <stdio.h>
#include <string.h>

static const char *TAG = "motion_runner";

/* ── Internal types ─────────────────────────────────────────────────────── */

typedef struct {
    uint32_t id;
    mr_cmd_t cmd;
} mr_queued_t;

/* ── State ──────────────────────────────────────────────────────────────── */

static QueueHandle_t      s_q;            /* depth 1 */
static SemaphoreHandle_t  s_snap_mtx;     /* protects s_snap */
static mr_snapshot_t      s_snap;         /* current/last */
static volatile bool      s_busy;         /* set on submit, cleared on done */
static volatile mr_kind_t s_busy_kind;    /* what the busy slot holds */
/*
 * Stop request for the task in the slot (motion_runner_cancel). Set and
 * cleared on the caller's side only — cancel sets it, the next submit clears
 * it — so a request that arrives while the task is still queued is not lost
 * when the runner picks the task up.
 */
static volatile bool      s_cancel;

/* How often a jog in flight looks for a stop request. */
#define JOG_CANCEL_POLL_MS 20
static volatile uint32_t  s_next_id = 1;  /* monotonic, starts at 1 (0 reserved) */

/* ── Helpers ────────────────────────────────────────────────────────────── */

const char *motion_runner_status_str(mr_status_t s)
{
    switch (s) {
        case MR_STATUS_IDLE:         return "idle";
        case MR_STATUS_RUNNING:      return "running";
        case MR_STATUS_DONE_OK:      return "done";
        case MR_STATUS_DONE_ERR:     return "error";
        case MR_STATUS_DONE_TIMEOUT: return "timeout";
        case MR_STATUS_CANCELLED:    return "cancelled";
        default:                     return "unknown";
    }
}

const char *motion_runner_kind_str(mr_kind_t k)
{
    switch (k) {
        case MR_KIND_MOVE: return "move";
        case MR_KIND_JOG:  return "jog";
        case MR_KIND_MOTOR_CAL: return "motor_cal";
        default:           return "unknown";
    }
}

static void snap_set(const mr_snapshot_t *src)
{
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    s_snap = *src;
    xSemaphoreGive(s_snap_mtx);
}

static void snap_update_status(mr_status_t new_status, uint64_t finished_ms)
{
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    s_snap.status      = new_status;
    s_snap.finished_ms = finished_ms;
    xSemaphoreGive(s_snap_mtx);
}

static void snap_set_move_result(motion_pos_t final, uint32_t duration_ms)
{
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    s_snap.result.move.final       = final;
    s_snap.result.move.duration_ms = duration_ms;
    xSemaphoreGive(s_snap_mtx);
}

static void snap_set_jog_result(uint32_t duration_ms)
{
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    s_snap.result.jog.duration_ms = duration_ms;
    xSemaphoreGive(s_snap_mtx);
}

/* ── Command execution ─────────────────────────────────────────────────── */

static void run_move(uint32_t id, const mr_cmd_t *cmd)
{
    uint64_t t0 = esp_timer_get_time() / 1000ULL;
    motion_pos_t final = { 0 };

    esp_err_t ret = motion_move(cmd->u.move.az_deg, cmd->u.move.el_deg,
                                cmd->u.move.has_az, cmd->u.move.has_el,
                                cmd->u.move.az_hz_max, cmd->u.move.el_hz_max,
                                cmd->u.move.timeout_ms, &s_cancel, &final);
    uint32_t dur = (uint32_t)(esp_timer_get_time() / 1000ULL - t0);
    uint64_t now_ms = esp_timer_get_time() / 1000ULL;

    snap_set_move_result(final, dur);

    const char *status_str;
    mr_status_t status;
    if (ret == ESP_OK) {
        status     = MR_STATUS_DONE_OK;
        status_str = "done";
    } else if (ret == ESP_ERR_TIMEOUT) {
        status     = MR_STATUS_DONE_TIMEOUT;
        status_str = "timeout";
    } else if (ret == ESP_ERR_NOT_FINISHED) {
        status     = MR_STATUS_CANCELLED;
        status_str = "cancelled";
    } else {
        status     = MR_STATUS_DONE_ERR;
        status_str = "error";
    }
    snap_update_status(status, now_ms);

    char inner[160];
    snprintf(inner, sizeof(inner),
             "\"azimuth_deg\":%.3f,\"elevation_deg\":%.3f,\"duration_ms\":%lu",
             (double)final.az_deg, (double)final.el_deg,
             (unsigned long)dur);
    log_bus_emit_task(id, status_str, inner);
}

static void run_jog(uint32_t id, const mr_cmd_t *cmd)
{
    uint64_t t0 = esp_timer_get_time() / 1000ULL;

    bool cancelled = s_cancel;      /* stopped while still queued: do not even enable */
    esp_err_t ret = ESP_OK;
    if (!cancelled) {
        stepper_enable();
        ret = stepper_move(cmd->u.jog.axis,
                           cmd->u.jog.steps,
                           cmd->u.jog.dir,
                           cmd->u.jog.step_hz);
    }
    if (ret == ESP_OK && !cancelled) {
        /* Wait until the stepper finishes; this runs on the runner task
         * (priority 5) — NOT on httpd's worker — so httpd stays responsive
         * to /state polls and other requests during the jog. The wait is in
         * slices so a stop request can end it: the pulses are stopped here,
         * on the task that waits for them. */
        while (stepper_wait(cmd->u.jog.axis, JOG_CANCEL_POLL_MS) == ESP_ERR_TIMEOUT) {
            if (s_cancel) {
                stepper_stop(cmd->u.jog.axis);
                cancelled = true;
                break;
            }
        }
    }

    uint32_t dur = (uint32_t)(esp_timer_get_time() / 1000ULL - t0);
    uint64_t now_ms = esp_timer_get_time() / 1000ULL;

    snap_set_jog_result(dur);

    const char *status_str;
    mr_status_t status;
    if (cancelled) {
        status     = MR_STATUS_CANCELLED;
        status_str = "cancelled";
    } else if (ret == ESP_OK) {
        status     = MR_STATUS_DONE_OK;
        status_str = "done";
    } else if (ret == ESP_ERR_INVALID_STATE) {
        status     = MR_STATUS_DONE_ERR;
        status_str = "error";
    } else {
        status     = MR_STATUS_DONE_ERR;
        status_str = "error";
    }
    snap_update_status(status, now_ms);

    char inner[160];
    snprintf(inner, sizeof(inner),
             "\"axis\":\"%s\",\"steps\":%lu,\"step_hz\":%lu,\"dir\":\"%s\","
             "\"duration_ms\":%lu",
             cmd->u.jog.axis == STEPPER_AZ ? "az" : "el",
             (unsigned long)cmd->u.jog.steps,
             (unsigned long)cmd->u.jog.step_hz,
             cmd->u.jog.dir == DIR_CW ? "cw" : "ccw",
             (unsigned long)dur);
    log_bus_emit_task(id, status_str, inner);
}

static void run_motor_cal(uint32_t id, const mr_cmd_t *cmd)
{
    uint64_t t0 = esp_timer_get_time() / 1000ULL;
    stepper_axis_t axis = cmd->u.motor_cal.axis;

    /* Stopped while still queued: the calibration never starts and the
     * drivers stay as they are. */
    esp_err_t ret = ESP_FAIL;
    if (!s_cancel) {
        motion_set_motors(true);
        ret = motorcal_run(axis);
    }
    /* A run ended by motion_runner_cancel is "cancelled"; one ended by
     * motorcal_cancel alone (POST /motor/calibrate/cancel) stays an "error"
     * with the message "cancelled", as it always was. */
    mr_status_t status = ret == ESP_OK ? MR_STATUS_DONE_OK
                       : s_cancel      ? MR_STATUS_CANCELLED
                       :                 MR_STATUS_DONE_ERR;

    uint32_t dur = (uint32_t)(esp_timer_get_time() / 1000ULL - t0);
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    s_snap.result.motor_cal.axis        = axis;
    s_snap.result.motor_cal.duration_ms = dur;
    xSemaphoreGive(s_snap_mtx);
    snap_update_status(status, esp_timer_get_time() / 1000ULL);

    motorcal_phase_t phase;
    char msg[96];
    motorcal_progress(NULL, &phase, NULL, NULL, msg, sizeof(msg));
    motorcal_result_t r;
    motorcal_result(axis, &r);

    char inner[256];
    snprintf(inner, sizeof(inner),
             "\"axis\":\"%s\",\"phase\":\"%s\",\"message\":\"%s\",\"duration_ms\":%lu,"
             "\"steps_per_deg\":%.4f,\"max_speed_dps\":%.2f,\"dir_sign\":%d",
             axis == STEPPER_AZ ? "az" : "el", motorcal_phase_name(phase), msg,
             (unsigned long)dur, (double)r.steps_per_deg, (double)r.max_speed_dps,
             r.dir_sign);
    log_bus_emit_task(id, motion_runner_status_str(status), inner);
}

/* ── Runner task ────────────────────────────────────────────────────────── */

/*
 * Priority 5 — same as httpd. We need to be at least httpd's level so that
 * pose-tick (priority 4) can still preempt-via-inheritance both of us when
 * holding the encoder mutex. Stack 8 KB is generous: motion_move recurses
 * through axis_move_with_ramp + encoder_read_locked + LOGX_EMIT_I (snprintf)
 * and we'd rather not chase stack overflows during a long scan.
 */
static void motion_runner_task(void *arg)
{
    (void)arg;
    for (;;) {
        mr_queued_t qd;
        if (xQueueReceive(s_q, &qd, portMAX_DELAY) != pdTRUE) continue;

        uint64_t now_ms = esp_timer_get_time() / 1000ULL;

        mr_snapshot_t fresh = { 0 };
        fresh.id          = qd.id;
        fresh.kind        = qd.cmd.kind;
        fresh.status      = MR_STATUS_RUNNING;
        fresh.started_ms  = now_ms;
        fresh.finished_ms = 0;
        snap_set(&fresh);

        log_bus_emit_task(qd.id, "running", NULL);

        switch (qd.cmd.kind) {
            case MR_KIND_MOVE: run_move(qd.id, &qd.cmd); break;
            case MR_KIND_JOG:  run_jog(qd.id, &qd.cmd);  break;
            case MR_KIND_MOTOR_CAL: run_motor_cal(qd.id, &qd.cmd); break;
            default:
                snap_update_status(MR_STATUS_DONE_ERR,
                                   esp_timer_get_time() / 1000ULL);
                log_bus_emit_task(qd.id, "error", "\"reason\":\"unknown_kind\"");
                break;
        }

        s_busy = false;
    }
}

/* ── Public API ─────────────────────────────────────────────────────────── */

void motion_runner_init(void)
{
    if (s_q) return;   /* idempotent */
    s_q        = xQueueCreate(1, sizeof(mr_queued_t));
    s_snap_mtx = xSemaphoreCreateMutex();
    memset(&s_snap, 0, sizeof(s_snap));
    s_busy     = false;
    xTaskCreate(motion_runner_task, "mot_runner", 8192, NULL, 5, NULL);
    ESP_LOGI(TAG, "init OK");
}

uint32_t motion_runner_submit(const mr_cmd_t *cmd)
{
    if (!cmd || !s_q) return 0;
    if (s_busy)       return 0;

    /* Reserve the slot BEFORE assigning id so two concurrent submits can't
     * both think they got accepted. xQueueSend with timeout 0 + s_busy gate
     * gives us atomicity since the underlying queue is depth-1. */
    s_cancel    = false;    /* a stop request belongs to the task it was sent for */
    s_busy_kind = cmd->kind;
    s_busy      = true;

    mr_queued_t qd;
    qd.id  = s_next_id++;
    if (s_next_id == 0) s_next_id = 1;  /* wrap, never hand out 0 */
    qd.cmd = *cmd;

    if (xQueueSend(s_q, &qd, 0) != pdTRUE) {
        s_busy = false;
        return 0;
    }

    /* Emit accepted frame BEFORE task picks it up — gives UI a fence to
     * start awaiting completion without missing the running→done transition
     * (the runner task may not yet have scheduled). */
    log_bus_emit_task(qd.id, "accepted", NULL);

    return qd.id;
}

bool motion_runner_snapshot(mr_snapshot_t *out)
{
    if (!out) return false;
    if (!s_snap_mtx) {
        memset(out, 0, sizeof(*out));
        return true;
    }
    xSemaphoreTake(s_snap_mtx, portMAX_DELAY);
    *out = s_snap;
    xSemaphoreGive(s_snap_mtx);
    return true;
}

mr_kind_t motion_runner_cancel(uint32_t wait_ms)
{
    if (!s_q || !s_busy) return MR_KIND_NONE;

    mr_kind_t kind = s_busy_kind;
    s_cancel = true;

    /*
     * A move and a jog watch s_cancel themselves. A calibration watches its
     * own flag, which it clears as it starts — so ask it on every round until
     * the slot is free: a request sent once could fall into that gap.
     */
    const TickType_t step  = pdMS_TO_TICKS(5) ? pdMS_TO_TICKS(5) : 1;
    const TickType_t limit = pdMS_TO_TICKS(wait_ms);
    for (TickType_t waited = 0; ; waited += step) {
        if (motorcal_active()) motorcal_cancel();
        if (!s_busy || waited >= limit) break;
        vTaskDelay(step);
    }
    return kind;
}

bool motion_runner_busy(void) { return s_busy; }

mr_kind_t motion_runner_busy_kind(void) { return s_busy ? s_busy_kind : MR_KIND_NONE; }
