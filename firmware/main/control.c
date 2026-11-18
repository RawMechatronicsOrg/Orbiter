#include "control.h"
#include "lights.h"
#include "motion.h"
#include "log_bus.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "esp_timer.h"

static const char *TAG = "control";

static lease_t            s_lease;
static SemaphoreHandle_t  s_lock;
static esp_timer_handle_t s_expiry_timer;

static int64_t now_ms(void) { return esp_timer_get_time() / 1000; }

/*
 * The holder stopped renewing: nobody is watching what it left running. The
 * spins go first — a spin has no end of its own, and a phone that died in the
 * middle of a laser sweep would leave the table turning for good — then the
 * lights and the laser. A move in flight is left to finish: it ends by itself.
 * Called outside the lease lock, on httpd or on the esp_timer task; the spin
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

/* (Re)arm the expiry timer for the lease as it stands. Lock held. */
static void arm_timer(void)
{
    esp_timer_stop(s_expiry_timer);
    if (!s_lease.held) return;
    int64_t left_ms = s_lease.expires_ms - now_ms();
    if (left_ms < 1) left_ms = 1;
    esp_timer_start_once(s_expiry_timer, (uint64_t)left_ms * 1000);
}

static void expiry_timer_cb(void *arg)
{
    (void)arg;
    static lease_info_t was;    /* static: this callback is its only user, and the timer task's stack is small */
    bool expired = lock_and_expire(&was);
    /* Fired a touch early, or the lease was renewed while this callback
     * waited for the lock: wait out what is left. */
    if (!expired) arm_timer();
    xSemaphoreGive(s_lock);
    if (expired) on_expired(&was);
}

void control_init(void)
{
    s_lock = xSemaphoreCreateMutex();
    const esp_timer_create_args_t args = { .callback = expiry_timer_cb, .name = "lease" };
    ESP_ERROR_CHECK(esp_timer_create(&args, &s_expiry_timer));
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
