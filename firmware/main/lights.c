#include "lights.h"
#include "pose_sampler.h"
#include "driver/gpio.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "sdkconfig.h"
#include <string.h>

/*
 * Pin map. GPIO5 is a strapping pin that the ROM toggles during boot, so the
 * load on it can blink at reset: it carries an LED, never the laser.
 */
#if CONFIG_ORBITER_BOARD_SIMPLE
/* The carrier's load outputs OUT A–D. */
#define GPIO_LIGHT_CROSS     12
#define GPIO_LIGHT_PARALLEL  2
#define GPIO_LIGHT_NEUTRAL   5
#define GPIO_LASER           17
#else
/* Wired bench: four neighbouring header pins the steppers and encoders leave free. */
#define GPIO_LIGHT_CROSS     18
#define GPIO_LIGHT_PARALLEL  5
#define GPIO_LIGHT_NEUTRAL   17
#define GPIO_LASER           19
#endif

static const struct { light_mode_t mode; int gpio; const char *name; } LIGHTS[] = {
    { LIGHT_CROSS,    GPIO_LIGHT_CROSS,    "cross"    },
    { LIGHT_PARALLEL, GPIO_LIGHT_PARALLEL, "parallel" },
    { LIGHT_NEUTRAL,  GPIO_LIGHT_NEUTRAL,  "neutral"  },
};
#define N_LIGHTS ((int)(sizeof(LIGHTS) / sizeof(LIGHTS[0])))

static light_mode_t s_mode  = LIGHT_OFF;
static bool         s_laser = false;
static portMUX_TYPE s_lk    = portMUX_INITIALIZER_UNLOCKED;

void lights_init(void)
{
    uint64_t mask = 1ULL << GPIO_LASER;
    for (int i = 0; i < N_LIGHTS; i++) mask |= 1ULL << LIGHTS[i].gpio;

    /* Latch the levels low before the pins become outputs. */
    gpio_set_level(GPIO_LASER, 0);
    for (int i = 0; i < N_LIGHTS; i++) gpio_set_level(LIGHTS[i].gpio, 0);

    gpio_config_t io = {
        .pin_bit_mask = mask,
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    gpio_config(&io);
}

/*
 * Both setters stamp the moment the pins switched and hand it to the pose
 * log (pose_sampler.h), which the phone checks its clock against: the first
 * video frame with a laser line must come just after the laser's event. Only
 * a change is an event — switching off what is off says nothing about time.
 *
 * Two tasks call them: httpd (POST /light, /laser) and the lease's watch
 * task (the control lease running out switches both off, control.c). The pin, the stored
 * state and the event are one step under s_lk, so they cannot come apart —
 * without it an "on" and an "off" interleaved could leave the pin off while
 * the state, the samples' flags and /state said on, and two "off"s could
 * both log an event. Nothing in the critical section blocks: register
 * writes, the clock, and the pose log's own spinlock (which nests).
 */
void lights_set_mode(light_mode_t mode)
{
    portENTER_CRITICAL(&s_lk);
    for (int i = 0; i < N_LIGHTS; i++) gpio_set_level(LIGHTS[i].gpio, 0);
    for (int i = 0; i < N_LIGHTS; i++) {
        if (LIGHTS[i].mode == mode) gpio_set_level(LIGHTS[i].gpio, 1);
    }
    int64_t t_us = esp_timer_get_time();
    if (mode != s_mode) pose_sampler_event(POSE_EV_LIGHT, (uint8_t)mode, t_us);
    s_mode = mode;
    portEXIT_CRITICAL(&s_lk);
}

light_mode_t lights_mode(void) { return s_mode; }

const char *lights_mode_str(light_mode_t mode)
{
    for (int i = 0; i < N_LIGHTS; i++) {
        if (LIGHTS[i].mode == mode) return LIGHTS[i].name;
    }
    return "off";
}

bool lights_mode_parse(const char *name, light_mode_t *out)
{
    if (strcmp(name, "off") == 0) { *out = LIGHT_OFF; return true; }
    for (int i = 0; i < N_LIGHTS; i++) {
        if (strcmp(name, LIGHTS[i].name) == 0) { *out = LIGHTS[i].mode; return true; }
    }
    return false;
}

void lights_set_laser(bool on)
{
    portENTER_CRITICAL(&s_lk);
    gpio_set_level(GPIO_LASER, on ? 1 : 0);
    int64_t t_us = esp_timer_get_time();
    if (on != s_laser) pose_sampler_event(POSE_EV_LASER, on ? 1 : 0, t_us);
    s_laser = on;
    portEXIT_CRITICAL(&s_lk);
}

bool lights_laser(void) { return s_laser; }
