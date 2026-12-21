#include "pose_sampler.h"
#include "motion.h"
#include "motion_runner.h"
#include "lights.h"
#include "log_bus.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "esp_attr.h"
#include "driver/gptimer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include <math.h>
#include <string.h>

static const char *TAG = "poses";

#define POSE_HZ   CONFIG_ORBITER_POSE_LOG_HZ
#define POSE_LEN  CONFIG_ORBITER_POSE_LOG_LEN

/*
 * The sampler shares the encoder bus with everything else that reads it —
 * the pose stream (pose_tick_task), closed-loop moves, /state — and the rules
 * for that come from the incident described above pose_tick_task in
 * motion.c, where a pose task holding the bus mutex starved the HTTP
 * handlers:
 *
 *   1. It waits for the bus at most BUS_WAIT_TICKS (one tick, 10 ms at the
 *      default 100 Hz tick; the other readers hold it a few ms). Still busy:
 *      the sample is skipped, never made up. The gap shows in the times.
 *   2. It runs at most once per timer tick and never catches up. A tick that
 *      arrives while a sample is being taken is dropped, so a sampler that
 *      falls behind loses rate instead of reading back to back.
 *   3. After a reading that was no use — a read failed, or the pair took
 *      longer than WINDOW_MAX_US — it rests ten times as long as it held the
 *      bus, and longer for a run of them; kept readings rest only when their
 *      bus time adds up past half the time (pose_backoff_step,
 *      pose_log.h). The AS5600 driver retries a transaction three times with
 *      a 30 ms timeout, so one reading can hold the bus 90 ms and still
 *      succeed, or 90 ms per axis and fail; without the rest, the next tick
 *      would take the bus straight back, and the moves and /state, which wait
 *      for it without a timeout, would stall.
 *
 * What a pair costs. Each axis is ONE read of the AS5600's ANGLE register
 * (motion_read_pose; the median of three is for /state and the moves): on
 * the wire START, address+W, register, repeated START, address+R, two data
 * bytes, STOP — about 47 clocks, 118 us at 400 kHz — plus the IDF driver's
 * setup and interrupt handling. The rig's first run, with the median's six
 * transactions a pair, put a transaction at roughly 0.6 ms all told (pairs
 * of 4 ms and more were common), so a single-read pair should take 0.3 to
 * 1.3 ms, which at 200 Hz is 6 to 26 % of the bus — and the share limit
 * holds it at 50 % whatever the transactions cost. `stats.win_last_us` in
 * GET /poses shows the real figure.
 *
 * It runs ABOVE httpd and the motion runner (priority 6 vs their 5). That is
 * the opposite of pose_tick, and safe for the same reason pose_tick's rules
 * are: it holds the bus a small part of the time and waits for nobody for
 * long. The priority buys the timing. Each I2C transaction blocks the task;
 * at a lower priority it would resume only when httpd let go of the CPU,
 * stretching the gap between the AZ and the EL read — and the stamp is only
 * as good as that gap is short. A pair is accepted up to WINDOW_MAX_US: its
 * stamp, the middle, is then within 6 ms of either read, 0.02 deg at a
 * sweep's 3 deg/s. A slower one is dropped.
 *
 * The rate comes from a GPTimer, a hardware timer of its own. Not vTaskDelay:
 * at the 100 Hz scheduler tick it cannot wait less than 10 ms. Not an
 * esp_timer: a task-dispatched one stopped firing as soon as a stepper ran
 * faster than it ticked, while the steppers used ISR-dispatched esp_timers
 * (rig, 2026-11-19: 204 samples/s standing, 13 at 188 step_hz, 0 at 525 —
 * the ESP-IDF flaw is explained in stepper.c). And never an ISR-dispatched
 * esp_timer: at 200 Hz it would itself starve every task-dispatched timer,
 * the IDF's own included. The GPTimer's interrupt only gives the task a
 * notification. Jitter in when the task wakes does not matter — each sample
 * carries the time of its own reads.
 */
#define BUS_WAIT_TICKS      1
#define WINDOW_MAX_US       12000
#define PERIOD_US           (1000000u / POSE_HZ)
#define SLOW_WARN_RUN       10      /* slow pairs in a row before saying so */
#define SAMPLER_PRIORITY    6
#define SAMPLER_STACK       4096

/*
 * The ring and the events, under one spinlock. Every critical section is a
 * push or a copy of at most a few hundred bytes — microseconds — so the lock
 * never needs to block anyone, and it works from any task (the lease's watch
 * task switches the laser off when the control lease runs out).
 */
static pose_slot_t        s_slots[POSE_LEN];
static pose_ring_t        s_ring;
static pose_events_t      s_events;
static portMUX_TYPE       s_lk = portMUX_INITIALIZER_UNLOCKED;
static TaskHandle_t       s_task;
static gptimer_handle_t   s_timer;
static uint32_t           s_boot;      /* this boot's id, GET /poses `boot` */
static pose_stats_t       s_stats;     /* GET /poses `stats`, under s_lk   */

/* The GPTimer's alarm, in interrupt context: wake the sampler, nothing more. */
static bool IRAM_ATTR tick_isr(gptimer_handle_t timer, const gptimer_alarm_event_data_t *edata,
                               void *ctx)
{
    (void)timer;
    (void)edata;
    (void)ctx;
    BaseType_t woken = pdFALSE;
    vTaskNotifyGiveFromISR(s_task, &woken);
    return woken == pdTRUE;     /* the driver yields on true */
}

static uint8_t current_flags(void)
{
    uint8_t f = 0;
    if (lights_laser())          f |= POSE_F_LASER;
    if (motion_spinning_az())    f |= POSE_F_SPIN_AZ;
    if (motion_spinning_el())    f |= POSE_F_SPIN_EL;
    if (motion_motors_enabled()) f |= POSE_F_MOTORS;
    mr_kind_t k = motion_runner_busy_kind();
    if (k == MR_KIND_MOVE || k == MR_KIND_JOG) f |= POSE_F_RUNNER;
    return f;
}

static void sampler_task(void *arg)
{
    (void)arg;
    pose_backoff_t backoff  = { 0 };
    uint32_t       too_slow = 0;    /* slow pairs in a row */
    bool           failing  = false;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        motion_pose_read_t rd = { 0 };
        esp_err_t e = motion_read_pose(BUS_WAIT_TICKS, &rd);
        pose_read_t outcome = (e == ESP_ERR_TIMEOUT)          ? POSE_READ_BUSY
                            : (e != ESP_OK)                   ? POSE_READ_FAILED
                            : (rd.window_us > WINDOW_MAX_US)  ? POSE_READ_SLOW
                            :                                   POSE_READ_OK;

        if (outcome == POSE_READ_OK) {
            /* The angles to the millidegree the reply prints. Through double:
             * float * 1000 in float can land on the other side of a rounding
             * edge than /state's "%.3f" of the same float. */
            pose_sample_t s = {
                .t_us     = rd.t_us,
                .az_mdeg  = (int32_t)lround((double)rd.az_deg * 1000.0),
                .el_mdeg  = (int32_t)lround((double)rd.el_deg * 1000.0),
                .az_steps = rd.az_steps,
                .el_steps = rd.el_steps,
                .flags    = current_flags(),
            };
            portENTER_CRITICAL(&s_lk);
            pose_ring_push(&s_ring, &s);
            portEXIT_CRITICAL(&s_lk);
        }

        /* Say so once when the log stops filling, and once when it starts again. */
        if (outcome == POSE_READ_FAILED && !failing)
            LOGX_EMIT_W(TAG, "encoder read failed (%s) after %lu us — pose log backing off",
                        esp_err_to_name(e), (unsigned long)rd.window_us);
        if (outcome == POSE_READ_SLOW && ++too_slow == SLOW_WARN_RUN)
            LOGX_EMIT_W(TAG, "encoder pair reads take %lu us, over the %d us a sample may span "
                             "— the pose log is dropping samples and backing off",
                        (unsigned long)rd.window_us, WINDOW_MAX_US);
        if (outcome == POSE_READ_OK && (failing || too_slow >= SLOW_WARN_RUN))
            LOGX_EMIT_I(TAG, "encoders read normally again — sampling at %d Hz", POSE_HZ);
        if (outcome == POSE_READ_OK) too_slow = 0;
        if (outcome != POSE_READ_BUSY) failing = (outcome == POSE_READ_FAILED);

        /* Rule 3: rest after a reading that was no use, or when the bus time
         * adds up; rounded up to whole ticks. */
        uint32_t rest_ms = pose_backoff_step(&backoff, outcome, rd.window_us, PERIOD_US);
        portENTER_CRITICAL(&s_lk);
        pose_stats_note(&s_stats, outcome, rd.window_us, rest_ms, esp_timer_get_time());
        portEXIT_CRITICAL(&s_lk);
        if (rest_ms) vTaskDelay((rest_ms + portTICK_PERIOD_MS - 1) / portTICK_PERIOD_MS);

        /* Rule 2: ticks that came while this one worked (or rested) are dropped. */
        ulTaskNotifyTake(pdTRUE, 0);
    }
}

void pose_sampler_init(void)
{
    pose_ring_init(&s_ring, s_slots, POSE_LEN);
    /* Random, so a caller can tell a new boot from the old one even when the
     * new log has already counted past the sequence number it holds. Wi-Fi is
     * up by now, which makes esp_random() a true random number. */
    s_boot = esp_random();

    if (xTaskCreate(sampler_task, "pose_log", SAMPLER_STACK, NULL, SAMPLER_PRIORITY, &s_task) != pdPASS) {
        LOGX_EMIT_E(TAG, "pose log task not started — GET /poses will stay empty");
        return;
    }
    /* 1 MHz count, alarm every PERIOD_US, reloading itself: one tick per period. */
    const gptimer_config_t tcfg = {
        .clk_src       = GPTIMER_CLK_SRC_DEFAULT,
        .direction     = GPTIMER_COUNT_UP,
        .resolution_hz = 1000000,
    };
    /* Not const: gptimer_set_alarm_action, in IRAM, wants it in internal RAM, not flash. */
    gptimer_alarm_config_t alarm = {
        .alarm_count                = PERIOD_US,
        .reload_count               = 0,
        .flags.auto_reload_on_alarm = true,
    };
    const gptimer_event_callbacks_t cbs = { .on_alarm = tick_isr };
    if (gptimer_new_timer(&tcfg, &s_timer) != ESP_OK ||
        gptimer_register_event_callbacks(s_timer, &cbs, NULL) != ESP_OK ||
        gptimer_set_alarm_action(s_timer, &alarm) != ESP_OK ||
        gptimer_enable(s_timer) != ESP_OK ||
        gptimer_start(s_timer) != ESP_OK) {
        LOGX_EMIT_E(TAG, "pose log timer not started — GET /poses will stay empty");
        return;
    }
    LOGX_EMIT_I(TAG, "pose log: %d Hz into %d samples (%u bytes)",
                POSE_HZ, POSE_LEN, (unsigned)sizeof(s_slots));
}

void pose_sampler_event(pose_event_kind_t kind, uint8_t value, int64_t t_us)
{
    portENTER_CRITICAL(&s_lk);
    pose_events_push(&s_events, t_us, kind, value);
    portEXIT_CRITICAL(&s_lk);
}

void pose_sampler_span(int64_t *first, int64_t *last)
{
    portENTER_CRITICAL(&s_lk);
    pose_ring_span(&s_ring, first, last);
    portEXIT_CRITICAL(&s_lk);
}

uint32_t pose_sampler_begin(const pose_query_t *q, int64_t *first, int64_t *last,
                            uint64_t *from, uint32_t *left, pose_sample_t *out, uint32_t n)
{
    portENTER_CRITICAL(&s_lk);
    uint32_t got = pose_ring_begin(&s_ring, q, first, last, from, left, out, n);
    portEXIT_CRITICAL(&s_lk);
    return got;
}

uint32_t pose_sampler_boot(void) { return s_boot; }

void pose_sampler_stats(pose_stats_t *out)
{
    portENTER_CRITICAL(&s_lk);
    *out = s_stats;
    portEXIT_CRITICAL(&s_lk);
}

uint32_t pose_sampler_copy(uint64_t from, pose_sample_t *out, uint32_t n)
{
    portENTER_CRITICAL(&s_lk);
    uint32_t got = pose_ring_copy(&s_ring, from, out, n);
    portEXIT_CRITICAL(&s_lk);
    return got;
}

uint32_t pose_sampler_events(pose_event_t *out)
{
    /* Copy the list as it stands (~0.5 KB), then sort it outside the lock. */
    pose_events_t snap;
    portENTER_CRITICAL(&s_lk);
    snap = s_events;
    portEXIT_CRITICAL(&s_lk);
    return pose_events_copy(&snap, out);
}
