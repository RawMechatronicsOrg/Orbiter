#pragma once

#include "esp_http_server.h"

/*
 * Reported by GET /health as `api_version`. Raise it when a client written
 * against the current API would break: a route or field removed or renamed,
 * or its meaning changed. Adding routes or fields does not count — those are
 * announced under `capabilities`.
 */
#define ORBITER_API_VERSION 1

/**
 * `cb` runs after every JSON response that was sent successfully — a request
 * made the whole round trip — and when a request asks for a restart, before
 * the restart is scheduled. Called on the httpd task: keep it short.
 */
void http_handlers_on_served(void (*cb)(void));

esp_err_t handler_health(httpd_req_t *req);
esp_err_t handler_state(httpd_req_t *req);
esp_err_t handler_poses(httpd_req_t *req);      /* GET  /poses — pose log, docs/SWEEP.md */
esp_err_t handler_move(httpd_req_t *req);
esp_err_t handler_motors(httpd_req_t *req);     /* POST /motors      */
esp_err_t handler_light(httpd_req_t *req);      /* POST /light       */
esp_err_t handler_laser(httpd_req_t *req);      /* POST /laser       */
esp_err_t handler_zero(httpd_req_t *req);       /* POST /zero        */
esp_err_t handler_calibrate(httpd_req_t *req);  /* POST /calibrate   */
esp_err_t handler_el_sign(httpd_req_t *req);    /* POST /calibrate/el_sign */
esp_err_t handler_spin(httpd_req_t *req);       /* POST /spin        */
esp_err_t handler_spin_stop(httpd_req_t *req);  /* POST /spin/stop   */
esp_err_t handler_reboot(httpd_req_t *req);     /* POST /reboot      */
esp_err_t handler_ota(httpd_req_t *req);        /* POST /ota — firmware image body */

/* ── Control lease (control.h) and the universal stop ── */
esp_err_t handler_control_claim(httpd_req_t *req);   /* POST /control/claim   */
esp_err_t handler_control_release(httpd_req_t *req); /* POST /control/release */
esp_err_t handler_stop(httpd_req_t *req);            /* POST /stop — never refused */

/* ── Wi-Fi (wifi_mgr.h) ── */
esp_err_t handler_wifi_get(httpd_req_t *req);    /* GET  /wifi        */
esp_err_t handler_wifi_set(httpd_req_t *req);    /* POST /wifi        */
esp_err_t handler_wifi_forget(httpd_req_t *req); /* POST /wifi/forget */

/* ── Motor calibration (motorcal.h) ── */
esp_err_t handler_motor_calibrate(httpd_req_t *req);        /* POST /motor/calibrate        */
esp_err_t handler_motor_calibrate_cancel(httpd_req_t *req); /* POST /motor/calibrate/cancel */
esp_err_t handler_motor_calibration(httpd_req_t *req);      /* GET  /motor/calibration      */
esp_err_t handler_motor_calibration_set(httpd_req_t *req);  /* POST /motor/calibration      */
esp_err_t handler_motor_compensation(httpd_req_t *req);     /* POST /motor/compensation     */
esp_err_t handler_options(httpd_req_t *req);    /* OPTIONS * — CORS preflight */

/* ── Test endpoints ── */
esp_err_t handler_test_encoder(httpd_req_t *req);  /* GET  /test/encoder */
esp_err_t handler_test_jog(httpd_req_t *req);      /* POST /test/jog     */
