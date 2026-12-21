#pragma once

#include "esp_err.h"
#include "sdkconfig.h"
#include "stepper.h"
#include <stdbool.h>
#include <stdint.h>

/*
 * Elevation travel, user degrees (0 = arm horizontal, + = up). Enforced by
 * POST /move. Set in menuconfig → Orbiter Configuration; the defaults (-25,
 * +90) fit the v2 mechanics, whose orbit arm meets the cross rail at -28.8°.
 */
#define MOTION_EL_MIN_DEG   ((float)CONFIG_ORBITER_EL_MIN_DEG)
#define MOTION_EL_MAX_DEG   ((float)CONFIG_ORBITER_EL_MAX_DEG)

typedef enum {
    MOTION_IDLE,
    MOTION_MOVING,
    MOTION_SPINNING,
    MOTION_ERROR,
} motion_state_t;

typedef struct {
    float az_deg;
    float el_deg;
} motion_pos_t;

/**
 * Initialise motion controller.
 * Calls stepper_init() and encoder_init() internally.
 */
void motion_init(void);

/** Current machine state. */
motion_state_t motion_get_state(void);

/**
 * Current position.
 * Uses encoder readings when available, falls back to dead-reckoning.
 */
motion_pos_t motion_get_position(void);

/**
 * Move to target angles — closed-loop position control.
 *
 * Blocks until both axes settle within tolerance or `timeout_ms` expires. The
 * controller reads the output-shaft encoder each control tick and drives the
 * steppers at an error-proportional, slew-limited step rate; the encoder is
 * the sole position reference (no steps-per-revolution constant). Internally
 * the loop yields with vTaskDelay every tick, so this is normally invoked from
 * the motion_runner task while httpd keeps serving requests.
 *
 * @param az_deg      Target azimuth (ignored if has_az == false)
 * @param el_deg      Target elevation (ignored if has_el == false)
 * @param has_az      Move azimuth axis
 * @param has_el      Move elevation axis
 * @param az_hz_max   AZ top step rate for this move (0 = compiled default
 *                    CL_HZ_MAX_AZ); clamped to a safe range. The UI speed
 *                    knobs flow in here via the server.
 * @param el_hz_max   EL top step rate for this move (0 = compiled default
 *                    CL_HZ_MAX_EL); clamped to a safe range.
 * @param timeout_ms  Max wait time (0 = use the internal hard ceiling)
 * @param cancel      Checked every control tick: once it reads true the axes
 *                    are stopped and the move ends. NULL = cannot be cancelled.
 * @param out         Final position written here (may differ from target on
 *                    timeout or cancel)
 *
 * @return ESP_OK         — target reached within tolerance
 *         ESP_ERR_TIMEOUT — time expired before arrival
 *         ESP_ERR_NOT_FINISHED — stopped through `cancel`
 *         ESP_ERR_INVALID_STATE — another move/spin already in progress
 */
esp_err_t motion_move(float az_deg, float el_deg,
                      bool has_az, bool has_el,
                      uint32_t az_hz_max, uint32_t el_hz_max,
                      uint32_t timeout_ms,
                      const volatile bool *cancel,
                      motion_pos_t *out);

/** Enable or disable both stepper drivers (coils). */
void motion_set_motors(bool enabled);

/** True if motors are currently enabled. */
bool motion_motors_enabled(void);

/**
 * Set software zero for one or both axes (backward-compat).
 * Captures current raw encoder reading as new zero; equivalent to
 * motion_set_calibration(do_az, do_el, CAL_MODE_CURRENT, 0, 0).
 */
void motion_zero(bool do_az, bool do_el);

/**
 * Calibration modes for motion_set_calibration().
 */
typedef enum {
    CAL_MODE_CURRENT  = 0,  /* capture current encoder raw_deg as new zero */
    CAL_MODE_EXPLICIT = 1,  /* use manual_*_raw values directly */
    CAL_MODE_RESET    = 2,  /* restore factory defaults (az=0, el=138.296) */
} motion_cal_mode_t;

/**
 * Update calibration offsets and persist to NVS.
 *
 * @param do_az          Apply to azimuth axis
 * @param do_el          Apply to elevation axis
 * @param mode           One of motion_cal_mode_t
 * @param manual_az_raw  Used only when mode == CAL_MODE_EXPLICIT
 * @param manual_el_raw  Used only when mode == CAL_MODE_EXPLICIT
 *
 * @return ESP_OK on success, error code if NVS write fails.
 */
esp_err_t motion_set_calibration(bool do_az, bool do_el,
                                 motion_cal_mode_t mode,
                                 float manual_az_raw, float manual_el_raw);

/** Get current azimuth zero offset (raw encoder degrees). */
float motion_get_az_zero_raw(void);

/** Get current elevation zero offset (raw encoder degrees). */
float motion_get_el_zero_raw(void);

/** +1 when the user elevation grows with the raw EL reading, -1 against it. */
int motion_get_el_sign(void);

/** Set and persist the EL sign (+1 or -1); the zero offset stays as it is. */
esp_err_t motion_set_el_sign(int sign);

/**
 * Start continuous rotation on one axis (non-blocking).
 * A second axis may spin while the first is active; /move remains blocked until all spins stop.
 * Calling it on an axis that is already spinning retunes that spin: the same
 * direction changes the rate in place, the other direction reverses it.
 * @return ESP_ERR_INVALID_STATE if the move mutex is busy or stepper_spin fails.
 */
esp_err_t motion_spin(stepper_axis_t axis, stepper_dir_t dir, uint32_t step_hz);

/**
 * Stop continuous rotation for selected axes. Harmless when nothing spins,
 * also while a move is running: it touches only spins.
 * @param stop_az  Stop azimuth if spinning
 * @param stop_el  Stop elevation if spinning
 */
void motion_spin_stop(bool stop_az, bool stop_el);

/** True while azimuth axis is in continuous spin mode. */
bool motion_spinning_az(void);

/** True while elevation axis is in continuous spin mode. */
bool motion_spinning_el(void);

/** One reading of both axes for the pose log (pose_sampler.h). */
typedef struct {
    int64_t  t_us;        /* ESP time in the middle of the two encoder reads   */
    uint32_t window_us;   /* how long the reads took, first to last; set on a
                             failed read too (not on ESP_ERR_TIMEOUT)          */
    float    az_deg;      /* user angles, as /state reports them               */
    float    el_deg;
    int32_t  az_steps;    /* stepper_position(), read between the two encoders */
    int32_t  el_steps;
} motion_pose_read_t;

/**
 * Read both encoders back to back, one register read each (no median), under
 * the encoder-bus lock, and convert to user angles — the same conversion as
 * /state and the pose stream. Waits at
 * most `wait_ticks` FreeRTOS ticks for the bus; a caller that must not hold
 * up anyone passes a small number and skips the reading when it is busy.
 *
 * @return ESP_OK, ESP_ERR_TIMEOUT when the bus stayed busy (nothing was read),
 *         or the error of the encoder read that failed.
 */
esp_err_t motion_read_pose(uint32_t wait_ticks, motion_pose_read_t *out);
