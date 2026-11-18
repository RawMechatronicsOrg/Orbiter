/*
 * Orbiter — main entry point
 *
 * Boot sequence:
 *   0. Stepper ENABLE driven inactive; carrier load outputs, lights and laser
 *      driven low
 *   1. NVS init
 *   2. Wi-Fi: join the network, or raise the rig's own access point (wifi_mgr.h)
 *   3. mDNS
 *   4. Motion controller init (steppers + encoders); the drivers stay disabled.
 *      The pose log starts sampling the encoders (pose_sampler.h)
 *   5. HTTP server start
 *   6. A new OTA image is confirmed once it is reachable
 */

#include "motion.h"
#include "motion_runner.h"
#include "http_handlers.h"
#include "lights.h"
#include "log_bus.h"
#include "wifi_mgr.h"
#include "control.h"
#include "pose_sampler.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "nvs_flash.h"
#include "mdns.h"
#include "driver/gpio.h"
#include "esp_ota_ops.h"
#include <stdatomic.h>

static const char *TAG = "orbiter";

/* ── mDNS ────────────────────────────────────────────────────────────────
 *
 * Advertise the device so a client can find it without a hardcoded IP.
 * Hostname becomes `orbiter.local` (resolvable via mDNS on macOS / Linux
 * with avahi / Windows with Bonjour, Android's NsdManager, and via Python's
 * `zeroconf` without any host-side service). The same records are served on
 * the rig's own access point while that is up: the mdns component follows
 * the station and access point interfaces as they come and go.
 *
 * Two service records are added on the same HTTP port:
 *   _orbiter._tcp  — our own service type; the server browses for this.
 *   _http._tcp     — standard HTTP advertisement so generic LAN scanners
 *                    (dns-sd, avahi-browse, mobile network tools) show
 *                    the device with a friendly name.
 *
 * TXT records carry minimal identity (chip + firmware tag) so a multi-rig
 * setup can disambiguate by board if it ever needs to.
 */
static void start_mdns(void)
{
    esp_err_t err = mdns_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "mDNS init failed: %s", esp_err_to_name(err));
        return;
    }
    ESP_ERROR_CHECK(mdns_hostname_set("orbiter"));
    ESP_ERROR_CHECK(mdns_instance_name_set("Orbiter Turntable"));

    mdns_txt_item_t txt[] = {
        {"version", "0.3"},
        {"chip",    "esp32"},
    };
    const size_t txt_n = sizeof(txt) / sizeof(txt[0]);
    ESP_ERROR_CHECK(mdns_service_add(NULL, "_orbiter", "_tcp",
                                     CONFIG_ORBITER_HTTP_PORT, txt, txt_n));
    ESP_ERROR_CHECK(mdns_service_add(NULL, "_http", "_tcp",
                                     CONFIG_ORBITER_HTTP_PORT, NULL, 0));

    LOGX_EMIT_I(TAG, "mDNS up — orbiter.local on port %d (+ _orbiter._tcp)",
                CONFIG_ORBITER_HTTP_PORT);
}

/* ── Carrier outputs ────────────────────────────────────────────────────── */

/*
 * Orbiter-Simple load outputs: power switches OUT A–D (TC4427A gate drivers on
 * GPIO12/2/5/17) and the DSLR remote's FOCUS/SHUTTER optocouplers (GPIO32/33).
 * OUT A–D carry the lights and the laser (lights.c); FOCUS/SHUTTER are not
 * used yet. A floating input could switch a 12 V load or trip the camera, so
 * all six are driven low before anything else.
 * Only on that board: on the wired bench 32/33 are the stepper ENABLE and
 * EL DIR, and pulling ENABLE low would power the drivers at boot.
 */
static void carrier_outputs_off(void)
{
#if CONFIG_ORBITER_BOARD_SIMPLE
    const uint64_t mask =
        (1ULL << 12) | (1ULL << 2) | (1ULL << 5) | (1ULL << 17) |  /* OUT A–D */
        (1ULL << 32) | (1ULL << 33);                               /* FOCUS, SHUTTER */
    gpio_config_t io = {
        .pin_bit_mask = mask,
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    for (int pin = 0; pin < 40; pin++) {
        if (mask & (1ULL << pin)) gpio_set_level(pin, 0);
    }
    gpio_config(&io);
#endif
}

/* ── OTA confirmation ───────────────────────────────────────────────────── */

/*
 * An image written by POST /ota boots in PENDING_VERIFY. It is confirmed once
 * it has shown that the next update can reach it:
 *
 *   - the HTTP server is up and the station holds an IP address, or
 *   - a request has been answered (ota_reachable, called by the handlers
 *     after a response went out). On the rig's own access point that is the
 *     only proof there is: the access point being up says nothing about
 *     anyone finding it.
 *
 * So an image that cannot join the network it was sent over is not confirmed
 * just for raising an access point; an update sent over the access point is
 * confirmed when the phone comes back to it and gets an answer. Until then a
 * watchdog timer rolls back to the previous image after OTA_CONFIRM_TIMEOUT_S
 * — the image that was reachable when it took the update, by station or by
 * access point. A reset before confirmation rolls back too (the bootloader
 * does that).
 *
 * Confirmation and rollback both run on the esp_timer task, so they cannot
 * overlap. The restart behind POST /reboot and POST /wifi runs on a task of
 * its own, 500 ms after the request: the handlers ask for the confirmation
 * before they start that task, and the confirmation timer is due at once, so
 * it comes first.
 */
#define OTA_CONFIRM_TIMEOUT_S 120

static esp_timer_handle_t s_ota_watchdog;
static esp_timer_handle_t s_ota_confirm_timer;
static bool               s_ota_pending;    /* set once in ota_confirm_arm, before any other task runs */
static atomic_bool        s_ota_settled;    /* confirmed, or the rollback has begun */

static void ota_watchdog_cb(void *arg)
{
    (void)arg;
    if (atomic_exchange(&s_ota_settled, true)) return;
    ESP_LOGE(TAG, "OTA image not confirmed in %d s — rolling back", OTA_CONFIRM_TIMEOUT_S);
    esp_ota_mark_app_invalid_rollback_and_reboot();
}

static void ota_confirm_cb(void *arg)
{
    (void)arg;
    if (atomic_exchange(&s_ota_settled, true)) return;
    esp_timer_stop(s_ota_watchdog);
    esp_ota_mark_app_valid_cancel_rollback();
    ESP_LOGI(TAG, "OTA image confirmed");
}

static void ota_confirm_arm(void)
{
    esp_ota_img_states_t st;
    if (esp_ota_get_state_partition(esp_ota_get_running_partition(), &st) != ESP_OK ||
        st != ESP_OTA_IMG_PENDING_VERIFY) return;

    /* A failure here aborts, and the reset rolls the image back. */
    const esp_timer_create_args_t wd = { .callback = ota_watchdog_cb, .name = "ota_wd" };
    const esp_timer_create_args_t ok = { .callback = ota_confirm_cb,  .name = "ota_ok" };
    ESP_ERROR_CHECK(esp_timer_create(&wd, &s_ota_watchdog));
    ESP_ERROR_CHECK(esp_timer_create(&ok, &s_ota_confirm_timer));
    ESP_ERROR_CHECK(esp_timer_start_once(s_ota_watchdog, OTA_CONFIRM_TIMEOUT_S * 1000000ULL));
    s_ota_pending = true;
    ESP_LOGW(TAG, "new OTA image — confirming once it is reachable");
}

/*
 * The rig has just proven reachable: confirm a pending image. Safe from any
 * task and cheap when there is nothing to confirm; the work itself is done
 * on the esp_timer task (ota_confirm_cb).
 */
static void ota_reachable(void)
{
    if (!s_ota_pending || atomic_load(&s_ota_settled)) return;
    esp_timer_start_once(s_ota_confirm_timer, 0);   /* refused if already armed: fine */
}

/*
 * Runs at the end of app_main. With the station on a network the image is
 * confirmed at once. On the access point it waits: for a request to be
 * answered, or for the station to join after all — or for the watchdog.
 */
static void ota_confirm_when_reachable(bool http_up)
{
    if (!s_ota_pending) return;
    if (!http_up) {
        ESP_LOGE(TAG, "new OTA image has no HTTP server — leaving it to the rollback");
        return;
    }
    while (!atomic_load(&s_ota_settled)) {
        if (wifi_mgr_station_connected()) ota_reachable();
        vTaskDelay(pdMS_TO_TICKS(500));
    }
}

/* ── HTTP server ────────────────────────────────────────────────────────── */

static const httpd_uri_t ROUTES[] = {
    { .uri = "/health",       .method = HTTP_GET,     .handler = handler_health       },
    { .uri = "/state",        .method = HTTP_GET,     .handler = handler_state        },
    { .uri = "/poses",        .method = HTTP_GET,     .handler = handler_poses        },
    { .uri = "/move",         .method = HTTP_POST,    .handler = handler_move         },
    { .uri = "/move",         .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/motors",       .method = HTTP_POST,    .handler = handler_motors       },
    { .uri = "/motors",       .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/light",        .method = HTTP_POST,    .handler = handler_light        },
    { .uri = "/light",        .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/laser",        .method = HTTP_POST,    .handler = handler_laser        },
    { .uri = "/laser",        .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/zero",         .method = HTTP_POST,    .handler = handler_zero         },
    { .uri = "/zero",         .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/calibrate",    .method = HTTP_POST,    .handler = handler_calibrate    },
    { .uri = "/calibrate",    .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/calibrate/el_sign", .method = HTTP_POST,    .handler = handler_el_sign },
    { .uri = "/calibrate/el_sign", .method = HTTP_OPTIONS, .handler = handler_options },
    { .uri = "/spin",         .method = HTTP_POST,    .handler = handler_spin         },
    { .uri = "/spin",         .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/spin/stop",    .method = HTTP_POST,    .handler = handler_spin_stop    },
    { .uri = "/spin/stop",    .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/stop",         .method = HTTP_POST,    .handler = handler_stop         },
    { .uri = "/stop",         .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/control/claim",   .method = HTTP_POST,    .handler = handler_control_claim   },
    { .uri = "/control/claim",   .method = HTTP_OPTIONS, .handler = handler_options         },
    { .uri = "/control/release", .method = HTTP_POST,    .handler = handler_control_release },
    { .uri = "/control/release", .method = HTTP_OPTIONS, .handler = handler_options         },
    { .uri = "/reboot",       .method = HTTP_POST,    .handler = handler_reboot       },
    { .uri = "/reboot",       .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/ota",          .method = HTTP_POST,    .handler = handler_ota          },
    { .uri = "/wifi",         .method = HTTP_GET,     .handler = handler_wifi_get     },
    { .uri = "/wifi",         .method = HTTP_POST,    .handler = handler_wifi_set     },
    { .uri = "/wifi",         .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/wifi/forget",  .method = HTTP_POST,    .handler = handler_wifi_forget  },
    { .uri = "/wifi/forget",  .method = HTTP_OPTIONS, .handler = handler_options      },
    { .uri = "/motor/calibrate",        .method = HTTP_POST,    .handler = handler_motor_calibrate        },
    { .uri = "/motor/calibrate",        .method = HTTP_OPTIONS, .handler = handler_options                },
    { .uri = "/motor/calibrate/cancel", .method = HTTP_POST,    .handler = handler_motor_calibrate_cancel },
    { .uri = "/motor/calibrate/cancel", .method = HTTP_OPTIONS, .handler = handler_options                },
    { .uri = "/motor/calibration",      .method = HTTP_GET,     .handler = handler_motor_calibration      },
    { .uri = "/motor/calibration",      .method = HTTP_POST,    .handler = handler_motor_calibration_set  },
    { .uri = "/motor/calibration",      .method = HTTP_OPTIONS, .handler = handler_options                },
    { .uri = "/motor/compensation",     .method = HTTP_POST,    .handler = handler_motor_compensation     },
    { .uri = "/motor/compensation",     .method = HTTP_OPTIONS, .handler = handler_options                },
    { .uri = "/test/encoder", .method = HTTP_GET,     .handler = handler_test_encoder },
    { .uri = "/test/jog",     .method = HTTP_POST,    .handler = handler_test_jog     },
    { .uri = "/test/jog",     .method = HTTP_OPTIONS, .handler = handler_options      },
};
#define N_ROUTES ((int)(sizeof(ROUTES) / sizeof(ROUTES[0])))

/* Returns false if the server did not start. */
static bool start_http_server(void)
{
    httpd_config_t config  = HTTPD_DEFAULT_CONFIG();
    config.server_port     = CONFIG_ORBITER_HTTP_PORT;
    config.lru_purge_enable = true;
    config.max_uri_handlers = N_ROUTES + 1;   /* default is 8; ours: the ROUTES table + /ws/log */
    /*
     * 8 KB instead of the 4 KB default: handlers build their JSON on the
     * stack, and /state (pose + runner + per-axis motor calibration, ~2 KB of
     * buffers) overflowed 4 KB — a stack overflow on every UI poll.
     */
    config.stack_size = 8192;
    /* Keep the /ws/log client table in step with the sockets httpd closes. */
    config.close_fn = log_bus_on_close;

    /*
     * UI polls /state every 250 ms and browsers (Firefox/Chrome) tend to
     * open 4–6 parallel keep-alive sockets to the same origin. The IDF
     * default of 7 leaves no headroom — once it's exhausted httpd starts
     * LRU-evicting live sockets and the recv loop logs ECONNRESET (104)
     * spam. 12 fits a typical browser pool with a buffer for /move,
     * /test/jog, manual /test/encoder pokes, etc.
     */
    config.max_open_sockets = 12;

    /*
     * Suppress the "httpd_sock_err: error in recv : 104" WARN flood. ECONNRESET
     * during keep-alive recycling is normal and expected at our poll rate; it
     * doesn't indicate a real problem. Real errors stay visible at ERROR.
     */
    esp_log_level_set("httpd_txrx", ESP_LOG_ERROR);

    httpd_handle_t server = NULL;
    if (httpd_start(&server, &config) != ESP_OK) {
        ESP_LOGE(TAG, "Failed to start HTTP server");
        return false;
    }

    for (int i = 0; i < N_ROUTES; i++) {
        if (httpd_register_uri_handler(server, &ROUTES[i]) != ESP_OK)
            ESP_LOGE(TAG, "Failed to register %s", ROUTES[i].uri);
    }

    if (log_bus_register_ws(server, "/ws/log") != ESP_OK) {
        ESP_LOGE(TAG, "Failed to register /ws/log");
    }

    LOGX_EMIT_I(TAG, "HTTP server ready on port %d (+ /ws/log)", config.server_port);
    return true;
}

/* ── Entry point ────────────────────────────────────────────────────────── */

void app_main(void)
{
    /* Everything that can draw power or point a beam is switched off before
     * anything else runs: stepper drivers, carrier outputs, lights, laser. */
    stepper_hold_disabled();
    carrier_outputs_off();
    lights_init();
    log_bus_init();
    ESP_LOGI(TAG, "=== Orbiter v0.3 starting ===");

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ota_confirm_arm();
    wifi_mgr_start();
    start_mdns();
    motion_init();
    motion_runner_init();
    pose_sampler_init();
    control_init();
    http_handlers_on_served(ota_reachable);
    bool http_up = start_http_server();
    LOGX_EMIT_I(TAG, "Orbiter ready (%s)", wifi_mgr_mode_str(wifi_mgr_mode()));
    ota_confirm_when_reachable(http_up);
}
