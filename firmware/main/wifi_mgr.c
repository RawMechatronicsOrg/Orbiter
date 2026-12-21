#include "wifi_mgr.h"

#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/timers.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs.h"
#include "sdkconfig.h"
#include <stdio.h>
#include <string.h>

/* Not "wifi": that is the IDF driver's own log tag. */
static const char *TAG = "wifi_mgr";

/* Quick retries after a failed join, before the access point is raised. */
#define STA_MAX_RETRY   CONFIG_ORBITER_WIFI_MAX_RETRY
/*
 * While the station has no address a timer ticks at this period (on_tick).
 * The first tick is the bound on being unreachable: whatever the retries are
 * doing by then — still running, or stalled without an event, as when a
 * network lets the station associate but never hands out an address — the
 * access point comes up. From then on each tick tries the station again; a
 * try scans every channel and takes the radio away from the access point for
 * a couple of seconds, hence the slow pace.
 * Well inside the OTA confirmation window (orbiter_main.c), so a fresh image
 * still has time to be reached on the access point.
 */
#define TICK_S          30
#define AP_CHANNEL      1
#define AP_MAX_CLIENTS  4

#define NVS_NAMESPACE   "wifi"
#define NVS_KEY         "sta"

_Static_assert(sizeof(CONFIG_ORBITER_WIFI_SSID) - 1 <= WIFI_MGR_SSID_MAX,
               "ORBITER_WIFI_SSID is longer than 32 bytes");
_Static_assert(sizeof(CONFIG_ORBITER_WIFI_PASSWORD) - 1 == 0 ||
               (sizeof(CONFIG_ORBITER_WIFI_PASSWORD) - 1 >= WIFI_MGR_PASS_MIN &&
                sizeof(CONFIG_ORBITER_WIFI_PASSWORD) - 1 <= WIFI_MGR_PASS_MAX),
               "ORBITER_WIFI_PASSWORD must be 8 to 63 characters, or empty");
_Static_assert(sizeof(CONFIG_ORBITER_AP_PASSWORD) - 1 >= WIFI_MGR_PASS_MIN &&
               sizeof(CONFIG_ORBITER_AP_PASSWORD) - 1 <= WIFI_MGR_PASS_MAX,
               "ORBITER_AP_PASSWORD must be 8 to 63 characters");

/* One NVS blob, so a power cut cannot leave a new SSID with an old password. */
typedef struct {
    char ssid[WIFI_MGR_SSID_MAX + 1];
    char pass[WIFI_MGR_PASS_MAX + 1];
} creds_t;

/*
 * Everything that changes the Wi-Fi state runs on the default event loop
 * task: the driver's own events, and the tick below, posted by the timer.
 * Other tasks only read.
 */
ESP_EVENT_DEFINE_BASE(WIFI_MGR_EVENT);
enum { WIFI_MGR_EVENT_TICK };

#define BIT_STA_UP  BIT0    /* the station holds an IP address */
#define BIT_AP_UP   BIT1    /* the access point is up */

static EventGroupHandle_t s_bits;
/*
 * A FreeRTOS software timer, not an esp_timer: task-dispatched esp_timers
 * stopped firing while the steppers ran on ISR-dispatched ones (stepper.c),
 * and this tick is what raises the access point when the network is gone. Its callback only posts
 * an event, which suits the timer service task.
 */
static TimerHandle_t      s_tick_timer;
static esp_netif_t       *s_sta_netif;
static esp_netif_t       *s_ap_netif;
/* Static: these are too large for the event task's stack. */
static wifi_config_t      s_ap_cfg;         /* the access point as we want it */
static wifi_config_t      s_ap_seen;        /* the access point as the driver has it */
static wifi_sta_list_t    s_ap_sta_list;

static wifi_mgr_cred_t s_cred;
static char            s_sta_ssid[WIFI_MGR_SSID_MAX + 1];
static char            s_ap_ssid[WIFI_MGR_SSID_MAX + 1];
static int             s_retry_num;

/* ── Credentials ────────────────────────────────────────────────────────── */

static bool lengths_ok(const char *ssid, const char *pass)
{
    size_t s = strlen(ssid), p = strlen(pass);
    if (s < 1 || s > WIFI_MGR_SSID_MAX) return false;
    if (p != 0 && (p < WIFI_MGR_PASS_MIN || p > WIFI_MGR_PASS_MAX)) return false;
    /* No control characters in a passphrase: no keyboard types them. */
    for (const unsigned char *c = (const unsigned char *)pass; *c; c++) {
        if (*c < 0x20 || *c == 0x7F) return false;
    }
    return true;
}

/* The network stored by POST /wifi, if there is a valid one. */
static bool creds_stored(creds_t *c)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &h) != ESP_OK) return false;

    size_t len = sizeof(*c);
    memset(c, 0, sizeof(*c));
    esp_err_t err = nvs_get_blob(h, NVS_KEY, c, &len);
    nvs_close(h);
    c->ssid[WIFI_MGR_SSID_MAX] = '\0';
    c->pass[WIFI_MGR_PASS_MAX] = '\0';
    if (err == ESP_OK && len == sizeof(*c) && lengths_ok(c->ssid, c->pass)) return true;
    if (err != ESP_ERR_NVS_NOT_FOUND) ESP_LOGW(TAG, "stored network unreadable — ignoring it");
    return false;
}

/* The build-time network from menuconfig, if the image has one. */
static bool creds_build(creds_t *c)
{
    memset(c, 0, sizeof(*c));
    strlcpy(c->ssid, CONFIG_ORBITER_WIFI_SSID, sizeof(c->ssid));
    strlcpy(c->pass, CONFIG_ORBITER_WIFI_PASSWORD, sizeof(c->pass));
    return c->ssid[0] != '\0';
}

/* Hand the station its network. False if the driver refuses it. */
static bool sta_configure(const creds_t *c)
{
    wifi_config_t sta = { 0 };
    memcpy(sta.sta.ssid, c->ssid, strlen(c->ssid));         /* 32 bytes need no terminator */
    strlcpy((char *)sta.sta.password, c->pass, sizeof(sta.sta.password));
    /* With a password, never settle for less than WPA2 (no downgrade to an
     * open network of the same name). */
    sta.sta.threshold.authmode = c->pass[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    esp_err_t err = esp_wifi_set_config(WIFI_IF_STA, &sta);
    memset(&sta, 0, sizeof(sta));
    if (err != ESP_OK)
        ESP_LOGE(TAG, "network \"%s\" refused by the driver: %s", c->ssid, esp_err_to_name(err));
    return err == ESP_OK;
}

/*
 * Stored network first, build-time one second, none last. A network the
 * driver will not take is skipped rather than fatal: the rig must come up
 * reachable whatever is in NVS.
 */
static void sta_choose(void)
{
    creds_t c;
    s_cred = WIFI_MGR_CRED_NONE;
    if (creds_stored(&c) && sta_configure(&c))      s_cred = WIFI_MGR_CRED_STORED;
    else if (creds_build(&c) && sta_configure(&c))  s_cred = WIFI_MGR_CRED_BUILD;

    s_sta_ssid[0] = '\0';
    if (s_cred != WIFI_MGR_CRED_NONE) strlcpy(s_sta_ssid, c.ssid, sizeof(s_sta_ssid));
    memset(&c, 0, sizeof(c));
}

esp_err_t wifi_mgr_store(const char *ssid, const char *password)
{
    if (!ssid || !password || !lengths_ok(ssid, password)) return ESP_ERR_INVALID_ARG;

    creds_t c = { 0 };
    strlcpy(c.ssid, ssid, sizeof(c.ssid));
    strlcpy(c.pass, password, sizeof(c.pass));

    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h);
    if (err == ESP_OK) {
        err = nvs_set_blob(h, NVS_KEY, &c, sizeof(c));
        if (err == ESP_OK) err = nvs_commit(h);
        nvs_close(h);
    }
    memset(&c, 0, sizeof(c));
    return err;
}

esp_err_t wifi_mgr_forget(void)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_erase_key(h, NVS_KEY);
    if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;     /* nothing stored */
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

/* ── Access point ───────────────────────────────────────────────────────── */

/* True if the driver's access point is the one we configured. */
static bool ap_is_ours(void)
{
    if (esp_wifi_get_config(WIFI_IF_AP, &s_ap_seen) != ESP_OK) return false;
    return s_ap_seen.ap.authmode == WIFI_AUTH_WPA2_PSK &&
           strncmp((const char *)s_ap_seen.ap.ssid, (const char *)s_ap_cfg.ap.ssid,
                   sizeof(s_ap_cfg.ap.ssid)) == 0 &&
           strncmp((const char *)s_ap_seen.ap.password, (const char *)s_ap_cfg.ap.password,
                   sizeof(s_ap_cfg.ap.password)) == 0;
}

/*
 * Bring the access point up. Returns true once it is on air with our
 * settings. Nothing here is fatal: a failure is logged and the next tick
 * tries again — aborting would reboot into the same state, with no way in.
 */
static bool ap_raise(void)
{
    if (xEventGroupGetBits(s_bits) & BIT_AP_UP) return true;

    bool sta = s_cred != WIFI_MGR_CRED_NONE;
    esp_err_t err = esp_wifi_set_mode(sta ? WIFI_MODE_APSTA : WIFI_MODE_AP);
    if (err == ESP_OK) {
        /* The driver has had these settings since before the radio started
         * (wifi_mgr_start). Repeating them may be refused while the station
         * is in the middle of a connect; what counts is what it holds. */
        esp_wifi_set_config(WIFI_IF_AP, &s_ap_cfg);
        if (!ap_is_ours()) {
            /* Never leave the driver's default network — an open one — on air. */
            esp_wifi_set_mode(WIFI_MODE_STA);
            err = ESP_ERR_INVALID_STATE;
        }
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "access point not raised (%s) — next try in %d s", esp_err_to_name(err), TICK_S);
        return false;
    }
    xEventGroupSetBits(s_bits, BIT_AP_UP);

    if (sta)
        ESP_LOGW(TAG, "cannot join \"%s\" — access point \"%s\" up, station retried every %d s",
                 s_sta_ssid, s_ap_ssid, TICK_S);
    else
        ESP_LOGW(TAG, "no Wi-Fi network to join — access point \"%s\" up", s_ap_ssid);
    return true;
}

/* The station is on a network: the access point has done its job. */
static void ap_drop(void)
{
    if (!(xEventGroupGetBits(s_bits) & BIT_AP_UP)) return;

    esp_err_t err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err != ESP_OK) {
        /* Still on air, so still reported as up. */
        ESP_LOGE(TAG, "access point not taken down: %s", esp_err_to_name(err));
        return;
    }
    xEventGroupClearBits(s_bits, BIT_AP_UP);
    ESP_LOGI(TAG, "station joined — access point \"%s\" down", s_ap_ssid);
}

/* Devices connected to the access point, asked of the driver. */
static int ap_client_count(wifi_sta_list_t *list)
{
    if (!(xEventGroupGetBits(s_bits) & BIT_AP_UP)) return 0;
    return esp_wifi_ap_get_sta_list(list) == ESP_OK ? list->num : 0;
}

/* ── Events ─────────────────────────────────────────────────────────────── */

static void tick_timer_cb(TimerHandle_t t)
{
    (void)t;
    esp_event_post(WIFI_MGR_EVENT, WIFI_MGR_EVENT_TICK, NULL, 0, 0);
}

/* Runs for as long as the station has no address. */
static void tick_start(void)
{
    if (!xTimerIsTimerActive(s_tick_timer)) xTimerStart(s_tick_timer, 0);
}

static void on_sta_disconnected(void)
{
    xEventGroupClearBits(s_bits, BIT_STA_UP);
    tick_start();
    if (xEventGroupGetBits(s_bits) & BIT_AP_UP) return;     /* the tick paces the station now */

    if (s_retry_num < STA_MAX_RETRY) {
        s_retry_num++;
        ESP_LOGW(TAG, "join retry %d/%d", s_retry_num, STA_MAX_RETRY);
        /* If the driver refuses, no event follows; the tick picks it up. */
        esp_err_t err = esp_wifi_connect();
        if (err != ESP_OK) ESP_LOGW(TAG, "connect refused: %s", esp_err_to_name(err));
    } else {
        /* Never giving up without a way in was the original bug: a wrong or
         * vanished network locked the rig out until someone reflashed it. */
        ap_raise();
    }
}

static void on_tick(void)
{
    if (xEventGroupGetBits(s_bits) & BIT_STA_UP) return;    /* joined meanwhile */

    ap_raise();
    /* A device on the access point may be driving the rig or setting it up:
     * do not take the radio off its channel under it. */
    if (s_cred != WIFI_MGR_CRED_NONE && ap_client_count(&s_ap_sta_list) == 0)
        esp_wifi_connect();     /* refused while a connect is already running: fine */
}

static void on_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT) {
        switch (id) {
        case WIFI_EVENT_STA_START:
            if (s_cred != WIFI_MGR_CRED_NONE) esp_wifi_connect();
            break;
        case WIFI_EVENT_STA_DISCONNECTED:
            on_sta_disconnected();
            break;
        case WIFI_EVENT_AP_STACONNECTED:
            ESP_LOGI(TAG, "access point: device connected");
            break;
        case WIFI_EVENT_AP_STADISCONNECTED:
            ESP_LOGI(TAG, "access point: device left");
            break;
        default:
            break;
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "joined \"%s\" — IP " IPSTR, s_sta_ssid, IP2STR(&e->ip_info.ip));
        /* The retry budget counts failures to get an address, so it is only
         * refilled here. */
        s_retry_num = 0;
        xTimerStop(s_tick_timer, 0);
        xEventGroupSetBits(s_bits, BIT_STA_UP);
        ap_drop();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_LOST_IP) {
        /* Still associated, but the lease ran out and nobody renews it: no
         * disconnect will follow, and the rig has no address all the same. */
        ESP_LOGW(TAG, "address on \"%s\" lost", s_sta_ssid);
        xEventGroupClearBits(s_bits, BIT_STA_UP);
        tick_start();
    } else if (base == WIFI_MGR_EVENT && id == WIFI_MGR_EVENT_TICK) {
        on_tick();
    }
}

/* ── Start ──────────────────────────────────────────────────────────────── */

void wifi_mgr_start(void)
{
    s_bits = xEventGroupCreate();

    s_tick_timer = xTimerCreate("wifi_tick", pdMS_TO_TICKS(TICK_S * 1000), pdTRUE, NULL, tick_timer_cb);
    if (!s_tick_timer) ESP_ERROR_CHECK(ESP_ERR_NO_MEM);

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    s_sta_netif = esp_netif_create_default_wifi_sta();
    s_ap_netif  = esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    /* The credentials live in our own NVS blob (or in the image); the driver
     * keeps no second copy of them in flash. */
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

    esp_event_handler_instance_t h;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &on_event, NULL, &h));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &on_event, NULL, &h));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_LOST_IP, &on_event, NULL, &h));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_MGR_EVENT, ESP_EVENT_ANY_ID, &on_event, NULL, &h));

    /* Access point: Orbiter-XXXX from the MAC that /health reports, WPA2. */
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    snprintf(s_ap_ssid, sizeof(s_ap_ssid), "Orbiter-%02X%02X", mac[4], mac[5]);
    strlcpy((char *)s_ap_cfg.ap.ssid, s_ap_ssid, sizeof(s_ap_cfg.ap.ssid));
    s_ap_cfg.ap.ssid_len = (uint8_t)strlen(s_ap_ssid);
    strlcpy((char *)s_ap_cfg.ap.password, CONFIG_ORBITER_AP_PASSWORD, sizeof(s_ap_cfg.ap.password));
    s_ap_cfg.ap.authmode       = WIFI_AUTH_WPA2_PSK;
    s_ap_cfg.ap.channel        = AP_CHANNEL;
    s_ap_cfg.ap.max_connection = AP_MAX_CLIENTS;
    /* Hand the driver the access point settings before anything is on air, so
     * ap_raise never shows its default open network, even for a moment. */
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &s_ap_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));

    sta_choose();

    /* Before the radio starts, so no event can race it: the first tick is
     * the end of the boot join window. */
    tick_start();
    ESP_ERROR_CHECK(esp_wifi_start());

    /* Disable WiFi power-save. Default is WIFI_PS_MIN_MODEM which lets the
       radio sleep ~tens of ms between RX windows — fine for IoT polling
       but disastrous for our RT control loop (4 polls/s /state + WS @ 10 Hz
       pose + sweep loop /move). Symptom we saw on the host side
       was rising HTTP latency, `httpx.ReadError("")` mid-sweep, and the
       device eventually going silent without sending a TCP FIN. WIFI_PS_NONE
       keeps the radio hot — costs ~80 mA more but the device is USB-fed,
       so power is not the constraint here, reliability is. */
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    if (s_cred != WIFI_MGR_CRED_NONE) {
        ESP_LOGI(TAG, "joining \"%s\" (%s credentials) ...", s_sta_ssid, wifi_mgr_cred_str(s_cred));
    } else {
        /* Nothing to wait for: the access point now, not at the first tick. */
        esp_event_post(WIFI_MGR_EVENT, WIFI_MGR_EVENT_TICK, NULL, 0, portMAX_DELAY);
    }
    xEventGroupWaitBits(s_bits, BIT_STA_UP | BIT_AP_UP, pdFALSE, pdFALSE, portMAX_DELAY);
}

/* ── Status ─────────────────────────────────────────────────────────────── */

wifi_mgr_mode_t wifi_mgr_mode(void)
{
    return (xEventGroupGetBits(s_bits) & BIT_AP_UP) ? WIFI_MGR_AP : WIFI_MGR_STATION;
}

const char *wifi_mgr_mode_str(wifi_mgr_mode_t mode)
{
    return mode == WIFI_MGR_AP ? "ap" : "station";
}

const char *wifi_mgr_cred_str(wifi_mgr_cred_t cred)
{
    switch (cred) {
        case WIFI_MGR_CRED_STORED: return "stored";
        case WIFI_MGR_CRED_BUILD:  return "build";
        default:                   return "none";
    }
}

bool wifi_mgr_station_connected(void)
{
    return (xEventGroupGetBits(s_bits) & BIT_STA_UP) != 0;
}

void wifi_mgr_status(wifi_mgr_status_t *out)
{
    memset(out, 0, sizeof(*out));
    out->mode        = wifi_mgr_mode();
    out->credentials = s_cred;
    strlcpy(out->station_ssid, s_sta_ssid, sizeof(out->station_ssid));
    strlcpy(out->ap_ssid, s_ap_ssid, sizeof(out->ap_ssid));

    wifi_sta_list_t clients;    /* the caller's stack (httpd, 8 KB), not the event task's */
    out->ap_clients = ap_client_count(&clients);

    esp_netif_ip_info_t ip = { 0 };
    esp_netif_get_ip_info(out->mode == WIFI_MGR_AP ? s_ap_netif : s_sta_netif, &ip);
    snprintf(out->ip, sizeof(out->ip), IPSTR, IP2STR(&ip.ip));

    int rssi;
    if (wifi_mgr_station_connected() && esp_wifi_sta_get_rssi(&rssi) == ESP_OK) {
        out->has_rssi = true;
        out->rssi_dbm = rssi;
    }
}
