#pragma once

#include "esp_err.h"
#include <stdbool.h>
#include <stdint.h>

typedef enum {
    STEPPER_AZ = 0,
    STEPPER_EL = 1,
} stepper_axis_t;

typedef enum {
    DIR_CW  = 0,
    DIR_CCW = 1,
} stepper_dir_t;

/*
 * Highest STEP rate calibration may certify. The timer could go faster, but
 * at two ISRs per pulse on both axes the margin shrinks quickly, and a stored
 * maximum the generator cannot hold would be a speed the axis never reaches.
 */
#define STEPPER_MAX_STEP_HZ  10000u

/**
 * Drive ENABLE to its inactive level (HIGH — both drivers off) and nothing
 * else. Needs no other initialisation, so app_main calls it first thing:
 * until the pin is driven it floats, and an A4988 reads a floating ENABLE as
 * "on". Safe to call again at any time the drivers should be off.
 */
void stepper_hold_disabled(void);

/**
 * Initialise GPIO and timers for both axes. Leaves the drivers off.
 * Must be called before any other stepper function except
 * stepper_hold_disabled().
 */
void stepper_init(void);

/** Pull ENABLE low — both drivers active. */
void stepper_enable(void);

/** Pull ENABLE high — both drivers off (coils de-energised). */
void stepper_disable(void);

/**
 * Start a move on one axis.
 * Non-blocking — returns immediately, pulses are generated in hardware.
 *
 * @param axis     STEPPER_AZ or STEPPER_EL
 * @param steps    Number of full steps to move
 * @param dir      DIR_CW or DIR_CCW
 * @param step_hz  Step pulse frequency in Hz (pulses per second at motor)
 *
 * @return ESP_ERR_INVALID_STATE if the axis is already moving.
 */
esp_err_t stepper_move(stepper_axis_t axis, uint32_t steps,
                       stepper_dir_t dir, uint32_t step_hz);

/**
 * Change the step rate of an in-progress move without stopping the timer.
 *
 * Unlike `stepper_stop`+`stepper_move`, this just updates the running step
 * timer's period in place (the next edge one new period from now). The ISR
 * pulse-edge state machine is undisturbed, no microsteps are missed, no
 * mechanical "stutter" at the boundary. Use this to implement smooth ramp-up
 * / ramp-down inside one continuous `stepper_move`. Safe from any task.
 *
 * @return ESP_OK on success, ESP_ERR_INVALID_STATE if the axis is idle,
 *         ESP_ERR_INVALID_ARG if step_hz == 0.
 */
esp_err_t stepper_set_speed(stepper_axis_t axis, uint32_t step_hz);

/**
 * Block until the axis finishes its move or timeout expires.
 *
 * @param timeout_ms  0 = wait forever
 * @return ESP_OK on completion, ESP_ERR_TIMEOUT if time ran out.
 */
esp_err_t stepper_wait(stepper_axis_t axis, uint32_t timeout_ms);

/** Immediately stop generating pulses on this axis. */
void stepper_stop(stepper_axis_t axis);

/** True if the axis is currently generating pulses. */
bool stepper_is_busy(stepper_axis_t axis);

/**
 * Start continuous rotation (non-blocking).
 * Runs until stepper_stop() is called.
 *
 * @return ESP_ERR_INVALID_STATE if the axis is already moving.
 */
esp_err_t stepper_spin(stepper_axis_t axis, stepper_dir_t dir, uint32_t step_hz);

/**
 * Net microstep position of an axis: +1 per completed pulse with DIR_CCW,
 * -1 with DIR_CW, counted on the falling edge so a reported step is one the
 * driver has fully seen. Not overflow-guarded: consumers (motor calibration)
 * reset it before the run they measure, which stays far below 2^31 steps.
 */
int32_t stepper_position(stepper_axis_t axis);

/** Zero an axis's microstep counter. */
void stepper_reset_position(stepper_axis_t axis);
