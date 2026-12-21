#include "stepper.h"
#include "sdkconfig.h"
#include "driver/gpio.h"
#include "driver/gptimer.h"
#include "hal/gpio_ll.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static const char *TAG = "stepper";

/* ── Pin definitions (menuconfig → Orbiter Configuration → Board wiring) ── */
#if CONFIG_ORBITER_BOARD_SIMPLE
#define GPIO_STEP_AZ   26
#define GPIO_DIR_AZ    25
#define GPIO_STEP_EL   18
#define GPIO_DIR_EL    19
#define GPIO_ENABLE    27   /* active LOW, shared between both drivers */
#else   /* wired bench, docs/HARDWARE.md */
#define GPIO_STEP_AZ   25
#define GPIO_DIR_AZ    26
#define GPIO_STEP_EL   27
#define GPIO_DIR_EL    33   /* was GPIO14 (JTAG MTMS) — caused DIR floating at ~0.9V */
#define GPIO_ENABLE    32   /* active LOW, shared between both drivers */
#endif

/* ── Step timing ────────────────────────────────────────────────────────────
 *
 * One GPTimer per axis — a hardware timer of its own — alarming every half
 * step period with auto-reload: one interrupt per STEP edge, rising then
 * falling, the step counted on the falling edge.
 *
 * NOT an esp_timer, and above all never an ISR-dispatched one. That is how
 * this ran until 2026-11-19, and in ESP-IDF v6.0.1 it starves every
 * task-dispatched esp_timer in the system while a stepper runs:
 * timer_alarm_handler (components/esp_timer/src/esp_timer.c) first clears
 * the alarm of whichever list the interrupt was due for, then notifies the
 * esp_timer task only `if (isr_timers_processed == false)`. When the task
 * list's alarm comes due and an ISR timer is due in the same interrupt, the
 * task list's alarm is gone and its task never woken, until the head of that
 * list happens to change. With edges every 1-3 ms that is almost at once.
 * On the rig the pose log fell from 204 to 13 samples/s at 188 step_hz and to
 * 0 at 525, and the IDF's own timers starved the same way: the Wi-Fi
 * driver's (ets_timer), mDNS — /ws/log sent broken frames after spins, an
 * OTA hung, and the rig fell off the network until a power cycle.
 * CONFIG_ESP_TIMER_SUPPORTS_ISR_DISPATCH_METHOD is off (sdkconfig.defaults),
 * so ESP_TIMER_ISR does not even compile. Keep it that way.
 *
 * The GPTimer counts at 1 MHz, so periods are whole microseconds as before,
 * 10 us at the least. Its interrupt runs while the flash cache is off
 * (CONFIG_GPTIMER_ISR_CACHE_SAFE), as the esp_timer interrupt did, so steps
 * do not pause for NVS or OTA writes; everything the ISR touches is in IRAM:
 * the callback, gpio_ll (inline register writes), gptimer_stop
 * (CONFIG_GPTIMER_CTRL_FUNC_IN_IRAM), xSemaphoreGiveFromISR.
 *
 * Each axis has a spinlock that the ISR and every call below take, so a
 * start, a retune or a stop from any task — httpd, the motion runner, the
 * lease's watch task — never lands between an edge and its bookkeeping.
 */
#define STEP_TIMER_HZ  1000000

/* ── Per-axis context ───────────────────────────────────────────────────── */
typedef struct {
    gpio_num_t        step_pin;
    gpio_num_t        dir_pin;
    gptimer_handle_t  timer;
    portMUX_TYPE      lk;            /* the ISR against start/retune/stop  */
    volatile bool     running;       /* the timer counts and alarms        */
    volatile int32_t  steps_remaining;
    volatile bool     step_high;
    volatile int32_t  position;      /* net microsteps, + for DIR_CCW      */
    volatile int8_t   dir_step;      /* +1 / -1 for the current direction  */
    SemaphoreHandle_t done_sem;
} stepper_ctx_t;

static stepper_ctx_t s_ctx[2];

/* Alarm every `period_us`, the count reloading to 0: one edge per period. */
static gptimer_alarm_config_t edge_alarm(uint64_t period_us)
{
    gptimer_alarm_config_t a = {
        .alarm_count                = period_us,
        .reload_count               = 0,
        .flags.auto_reload_on_alarm = true,
    };
    return a;
}

/* ── Timer alarm (ISR context, IRAM) ────────────────────────────────────── */
static bool IRAM_ATTR step_isr(gptimer_handle_t timer, const gptimer_alarm_event_data_t *edata,
                               void *arg)
{
    (void)edata;
    stepper_ctx_t *s = (stepper_ctx_t *)arg;
    bool done = false;

    portENTER_CRITICAL_ISR(&s->lk);
    if (!s->running) {
        /* An alarm already pending when a stop came: no edge. */
    } else if (s->step_high) {
        /* Falling edge — count the step */
        gpio_ll_set_level(&GPIO, s->step_pin, 0);
        s->step_high = false;
        s->steps_remaining--;
        s->position += s->dir_step;

        if (s->steps_remaining <= 0) {
            gptimer_stop(timer);
            s->running = false;
            done = true;
        }
    } else {
        /* Rising edge */
        gpio_ll_set_level(&GPIO, s->step_pin, 1);
        s->step_high = true;
    }
    portEXIT_CRITICAL_ISR(&s->lk);

    BaseType_t woken = pdFALSE;
    if (done) xSemaphoreGiveFromISR(s->done_sem, &woken);
    return woken == pdTRUE;     /* the driver yields on true */
}

/* ── Public API ─────────────────────────────────────────────────────────── */

void stepper_hold_disabled(void)
{
    /*
     * ENABLE is active LOW, so "off" is the pin driven HIGH. The level goes
     * into the output latch first and the pad becomes an output second: the
     * pin passes from floating straight to a driven HIGH and is never driven
     * LOW on the way, on either board.
     */
    gpio_set_level(GPIO_ENABLE, 1);
    gpio_config_t io = {
        .pin_bit_mask = 1ULL << GPIO_ENABLE,
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    gpio_config(&io);
}

void stepper_init(void)
{
    /* Drivers off before anything else here; a no-op after an early
     * stepper_hold_disabled(), which leaves ENABLE exactly like this. */
    stepper_hold_disabled();

    /* STEP and DIR. ENABLE is left out on purpose: it is already an output
     * holding the drivers off, and nothing below may disturb it. Levels go
     * into the latch before the pads become outputs, as above. */
    uint64_t pin_mask =
        (1ULL << GPIO_STEP_AZ) | (1ULL << GPIO_DIR_AZ) |
        (1ULL << GPIO_STEP_EL) | (1ULL << GPIO_DIR_EL);

    gpio_set_level(GPIO_STEP_AZ, 0);
    gpio_set_level(GPIO_STEP_EL, 0);

    gpio_config_t io = {
        .pin_bit_mask = pin_mask,
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    gpio_config(&io);

    const gpio_num_t step_pins[2] = { GPIO_STEP_AZ, GPIO_STEP_EL };
    const gpio_num_t dir_pins[2]  = { GPIO_DIR_AZ,  GPIO_DIR_EL  };
    const char      *names[2]     = { "step_az",    "step_el"    };

    for (int i = 0; i < 2; i++) {
        stepper_ctx_t *s = &s_ctx[i];
        s->step_pin        = step_pins[i];
        s->dir_pin         = dir_pins[i];
        s->steps_remaining = 0;
        s->step_high       = false;
        s->running         = false;
        s->done_sem        = xSemaphoreCreateBinary();
        portMUX_INITIALIZE(&s->lk);

        const gptimer_config_t tcfg = {
            .clk_src       = GPTIMER_CLK_SRC_DEFAULT,
            .direction     = GPTIMER_COUNT_UP,
            .resolution_hz = STEP_TIMER_HZ,
        };
        const gptimer_event_callbacks_t cbs = { .on_alarm = step_isr };
        esp_err_t err = gptimer_new_timer(&tcfg, &s->timer);
        if (err == ESP_OK) err = gptimer_register_event_callbacks(s->timer, &cbs, s);
        if (err == ESP_OK) err = gptimer_enable(s->timer);
        if (err != ESP_OK) {
            /* Every start of this axis then fails: it cannot move, nothing worse. */
            ESP_LOGE(TAG, "%s: step timer not set up: %s", names[i], esp_err_to_name(err));
            s->timer = NULL;
        }
    }

    ESP_LOGI(TAG, "init OK — AZ: STEP=%d DIR=%d | EL: STEP=%d DIR=%d | EN=%d",
             GPIO_STEP_AZ, GPIO_DIR_AZ,
             GPIO_STEP_EL, GPIO_DIR_EL,
             GPIO_ENABLE);
}

void stepper_enable(void)  { gpio_set_level(GPIO_ENABLE, 0); }
void stepper_disable(void) { gpio_set_level(GPIO_ENABLE, 1); }

esp_err_t stepper_move(stepper_axis_t axis, uint32_t steps,
                       stepper_dir_t dir, uint32_t step_hz)
{
    if (axis >= 2 || steps == 0 || step_hz == 0) return ESP_ERR_INVALID_ARG;

    stepper_ctx_t *s = &s_ctx[axis];
    if (s->steps_remaining > 0 || s->timer == NULL) return ESP_ERR_INVALID_STATE;

    /* Drain any stale semaphore token from a previous move */
    xSemaphoreTake(s->done_sem, 0);

    /*
     * Direction goes straight to the GPIO pin — no software inversion.
     * Mapping from DIR_CW/DIR_CCW to physical shaft rotation is determined
     * entirely by motor wiring + magnet orientation. Current wiring is such
     * that DIR_CCW GPIO → encoder reading increases. The sign convention is
     * resolved in motion.c (delta ≥ 0 → DIR_CCW). See COORDINATES.md §6.
     */
    gpio_set_level(s->dir_pin, (int)dir);

    /* Timer fires at 2× step_hz — one callback per edge */
    uint64_t period_us = 1000000ULL / ((uint64_t)step_hz * 2);
    if (period_us < 10) period_us = 10;
    gptimer_alarm_config_t alarm = edge_alarm(period_us);   /* on the stack: internal RAM, as the IRAM build wants */

    /* The first edge one period from now, as a periodic esp_timer started. */
    portENTER_CRITICAL(&s->lk);
    esp_err_t err = ESP_ERR_INVALID_STATE;
    if (s->steps_remaining <= 0) {
        s->dir_step        = (dir == DIR_CCW) ? 1 : -1;
        s->steps_remaining = (int32_t)steps;
        s->step_high       = false;
        err = gptimer_set_raw_count(s->timer, 0);
        if (err == ESP_OK) err = gptimer_set_alarm_action(s->timer, &alarm);
        if (err == ESP_OK) err = gptimer_start(s->timer);
        s->running = (err == ESP_OK);
        if (!s->running) s->steps_remaining = 0;
    }
    portEXIT_CRITICAL(&s->lk);
    return err;
}

esp_err_t stepper_set_speed(stepper_axis_t axis, uint32_t step_hz)
{
    if (axis >= 2) return ESP_ERR_INVALID_ARG;
    if (step_hz == 0) return ESP_ERR_INVALID_ARG;

    stepper_ctx_t *s = &s_ctx[axis];

    /* Same conversion as stepper_move — 2× rate, one ISR per edge. */
    uint64_t period_us = 1000000ULL / ((uint64_t)step_hz * 2);
    if (period_us < 10) period_us = 10;
    gptimer_alarm_config_t alarm = edge_alarm(period_us);

    /*
     * Change the period of the RUNNING timer, as esp_timer_restart() did:
     * the count back to 0 and the alarm at the new period, so the next edge
     * comes one new period from now and the ones after at the new cadence.
     * The timer keeps running and the edge state machine (step_high, the
     * count) is not touched — no spurious edge, no restart, no lost
     * microstep. This is what lets the closed-loop runner ramp a move's speed
     * and a host retune a spin without inter-stage micro-coasts. Count first,
     * alarm second: in between, the old alarm is still ahead of the count.
     * An edge that was already due when the retune came still happens, just
     * after it.
     */
    portENTER_CRITICAL(&s->lk);
    esp_err_t err = ESP_ERR_INVALID_STATE;
    if (s->running && s->steps_remaining > 0) {
        err = gptimer_set_raw_count(s->timer, 0);
        if (err == ESP_OK) err = gptimer_set_alarm_action(s->timer, &alarm);
    }
    portEXIT_CRITICAL(&s->lk);
    return err;
}

esp_err_t stepper_wait(stepper_axis_t axis, uint32_t timeout_ms)
{
    if (axis >= 2) return ESP_ERR_INVALID_ARG;
    TickType_t ticks = (timeout_ms == 0)
                     ? portMAX_DELAY
                     : pdMS_TO_TICKS(timeout_ms);
    return (xSemaphoreTake(s_ctx[axis].done_sem, ticks) == pdTRUE)
           ? ESP_OK
           : ESP_ERR_TIMEOUT;
}

void stepper_stop(stepper_axis_t axis)
{
    if (axis >= 2 || !s_ctx[axis].done_sem) return;     /* before stepper_init: nothing runs */
    stepper_ctx_t *s = &s_ctx[axis];
    /* From any task. Under the axis lock, so the ISR sees either the axis
     * running or stopped, never half of it; a pending alarm then finds it
     * stopped and makes no edge. An idle axis is left alone — gptimer_stop
     * on a stopped timer is a no-op anyway. */
    portENTER_CRITICAL(&s->lk);
    if (s->running) gptimer_stop(s->timer);
    s->running         = false;
    s->steps_remaining = 0;
    gpio_ll_set_level(&GPIO, s->step_pin, 0);
    s->step_high       = false;
    portEXIT_CRITICAL(&s->lk);
    xSemaphoreTake(s->done_sem, 0);   /* drain any stale token */
}

int32_t stepper_position(stepper_axis_t axis)
{
    return (axis < 2) ? s_ctx[axis].position : 0;
}

void stepper_reset_position(stepper_axis_t axis)
{
    if (axis < 2) s_ctx[axis].position = 0;
}

bool stepper_is_busy(stepper_axis_t axis)
{
    if (axis >= 2) return false;
    return s_ctx[axis].steps_remaining > 0;
}

esp_err_t stepper_spin(stepper_axis_t axis, stepper_dir_t dir, uint32_t step_hz)
{
    /* INT32_MAX steps ≈ 67 000 output revolutions — effectively infinite */
    return stepper_move(axis, (uint32_t)0x7FFFFFFF, dir, step_hz);
}
