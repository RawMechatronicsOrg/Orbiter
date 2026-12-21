#include "control.h"
#include "lights.h"
#include "motion.h"
#include "log_bus.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_timer.h"

static const char *TAG = "control";

/*
 * The expiry runs on a task of its own, waiting on the FreeRTOS tick — not on
 * an esp_timer. It was a task-dispatched esp_timer, and those stopped firing
 * while a stepper spun on its ISR-dispatched esp_timer (an ESP-IDF v6.0.1
 * flaw, explained in stepper.c, which no longer uses one). So the one moment
 * the expiry matters most — a phone dead in the middle of a sweep, the table
 * spinning — was the moment it could not come. The safety stop now depends
 * on nothing but the scheduler: the task sleeps until the deadline, or until
 * a claim or release wakes it to look again.
 */
#define WATCH_PRIORITY  6       /* above httpd (5): the expiry is a safety stop */
#define WATCH_STACK     3072    /* on_expired: the spin stop, the outputs, three log lines */

static lease_t            s_lease;
static SemaphoreHandle_t  s_lock;
static TaskHandle_t       s_watch;

static int64_t now_ms(void) { return esp_timer_get_time() / 1000; }

/*
 * The holder stopped renewing: nobody is watching what it left running. The
 * spins go first — a spin has no end of its own, and a phone that died in the
 * middle of a laser sweep would leave the table turning for good — then the
 * lights and the laser. A move in flight is left to finish: it ends by itself.
 * Called outside the lease lock, on httpd or on the watch task; the spin
 * stops reach the pose log as events like any other.
 */
static void on_expired(const lease_info_t *was)
{
    bool spun = motion_spinning_az() || motion_spinning_el();
    motion_spin_stop(true, true);
    lights_set_mode(LIGHT_OFF);
    lights_set_laser(false);
    LOGX_EMIT_W(TAG, "lease of \"%s\" ran out — %slights and laser off", was->owner,
                spun ? "spins stopped, " : "");
}

/*
 * Take the lock and bring the lease up to date. If it ran out, `*was` is the
 * lease that did and the return value is true; the caller reports it after
 * unlocking (on_expired logs and switches outputs, neither belongs under the
 * lock).
 */
static bool lock_and_expire(lease_info_t *was)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    int64_t now = now_ms();
    /* Read it as it was a moment before the deadline: past it, it reads as free. */
    lease_info(&s_lease, s_lease.expires_ms - 1, was);
    return lease_expire(&s_lease, now);
}

/* The lease changed: wake the watch task to look at its deadline again. */
static void arm_timer(void)
{
    if (s_watch) xTaskNotifyGive(s_watch);
}

static void watch_task(void *arg)
{
    (void)arg;
    for (;;) {
        /* Until the deadline, rounded up to whole ticks; forever while free. */
        xSemaphoreTake(s_lock, portMAX_DELAY);
        TickType_t wait = portMAX_DELAY;
        if (s_lease.held) {
            int64_t left_ms = s_lease.expires_ms - now_ms();
            if (left_ms < 1) left_ms = 1;
            wait = (TickType_t)((left_ms + portTICK_PERIOD_MS - 1) / portTICK_PERIOD_MS);
        }
        xSemaphoreGive(s_lock);

        /* A claim or release in between leaves a notification: no wake is lost. */
        ulTaskNotifyTake(pdTRUE, wait);

        /* Woken early, or renewed meanwhile: not expired, and the loop waits
         * out what is left. */
        lease_info_t was;
        bool expired = lock_and_expire(&was);
        xSemaphoreGive(s_lock);
        if (expired) on_expired(&was);
    }
}

void control_init(void)
{
    s_lock = xSemaphoreCreateMutex();
    /* A failure here aborts at boot, before anyone could claim a lease. */
    if (xTaskCreate(watch_task, "lease", WATCH_STACK, NULL, WATCH_PRIORITY, &s_watch) != pdPASS)
        ESP_ERROR_CHECK(ESP_ERR_NO_MEM);
}

lease_result_t control_claim(const char *owner, const char *label, uint32_t ttl_s, bool force,
                             lease_info_t *info)
{
    lease_info_t was;
    bool expired = lock_and_expire(&was);
    lease_result_t r = lease_claim(&s_lease, now_ms(), owner, label, ttl_s, force, info);
    arm_timer();
    xSemaphoreGive(s_lock);
    if (expired) on_expired(&was);
    return r;
}

lease_result_t control_release(const char *owner, bool force, lease_info_t *info)
{
    lease_info_t was;
    bool expired = lock_and_expire(&was);
    lease_result_t r = lease_release(&s_lease, now_ms(), owner, force, info);
    arm_timer();
    xSemaphoreGive(s_lock);
    if (expired) on_expired(&was);
    return r;
}

bool control_allows(const char *owner, lease_info_t *holder)
{
    lease_info_t was;
    bool expired = lock_and_expire(&was);
    int64_t now = now_ms();
    bool ok = lease_allows(&s_lease, now, owner);
    if (holder) lease_info(&s_lease, now, holder);
    xSemaphoreGive(s_lock);
    if (expired) on_expired(&was);
    return ok;
}

void control_info(lease_info_t *info)
{
    lease_info_t was;
    bool expired = lock_and_expire(&was);
    lease_info(&s_lease, now_ms(), info);
    xSemaphoreGive(s_lock);
    if (expired) on_expired(&was);
}
