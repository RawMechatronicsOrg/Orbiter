#pragma once

#include <stdbool.h>

/**
 * Scene lighting and the line laser — four low-side switched loads.
 *
 * Three flash LEDs: one cross-polarised to the camera's filter, one
 * polarised parallel to it, and a neutral one without a polariser. Only one
 * of them is lit at a time, so the light is a single mode rather than three
 * switches. The laser is independent.
 *
 * All four outputs are active HIGH and off after boot.
 */
typedef enum {
    LIGHT_OFF = 0,
    LIGHT_CROSS,
    LIGHT_PARALLEL,
    LIGHT_NEUTRAL,
    LIGHT_MODE_COUNT,   /* not a mode: how many there are, for listing them */
} light_mode_t;

/** Drive all four outputs low and configure the pins. Safe to call first thing in app_main. */
void lights_init(void);

/** Switch the flash LEDs. The previous LED is turned off before the new one is lit. */
void lights_set_mode(light_mode_t mode);
light_mode_t lights_mode(void);

/** "off" | "cross" | "parallel" | "neutral". */
const char *lights_mode_str(light_mode_t mode);
/** Parse a mode name. Returns false (and leaves *out alone) for an unknown name. */
bool lights_mode_parse(const char *name, light_mode_t *out);

void lights_set_laser(bool on);
bool lights_laser(void);
