#include "http_handlers.h"
#include "motion.h"
#include "motion_runner.h"
#include "encoder.h"
#include "stepper.h"
#include "log_bus.h"
#include "esp_chip_info.h"
#include "esp_mac.h"
#include "esp_timer.h"
#include "esp_idf_version.h"
#include "esp_system.h"
#include "esp_log.h"
#include "esp_ota_ops.h"
#include "motorcal.h"
#include "lights.h"
#include "wifi_mgr.h"
#include "control.h"
#include "pose_sampler.h"
#include "lwip/sockets.h"   /* setsockopt + TCP_NODELAY for GET /poses */
#include "esp_app_format.h"
#include "esp_app_desc.h"
#include "esp_task_wdt.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static const char *TAG = "http";

/* Names the holder of the control lease on a state-changing request (control.h). */
#define OWNER_HEADER "X-Orbiter-Owner"

/* ── Minimal JSON helpers (no external deps) ────────────────────────────── */

/** Read full request body into buf. Returns bytes read, -1 on error. */
static int read_body(httpd_req_t *req, char *buf, size_t buf_len)
{
    int total = 0, remaining = req->content_len;
    if (remaining == 0 || remaining >= (int)buf_len) return -1;
    while (remaining > 0) {
        int n = httpd_req_recv(req, buf + total,
                               remaining < (int)(buf_len - total)
                               ? remaining : (int)(buf_len - total));
        if (n <= 0) return -1;
        total += n; remaining -= n;
    }
    buf[total] = '\0';
    return total;
}

/* ── CORS OPTIONS handler ───────────────────────────────────────────────── */

esp_err_t handler_options(httpd_req_t *req)
{
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin",  "*");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Headers", "Content-Type, " OWNER_HEADER);
    httpd_resp_send(req, NULL, 0);
    return ESP_OK;
}

static void (*s_on_served)(void);

void http_handlers_on_served(void (*cb)(void)) { s_on_served = cb; }

/** Send JSON string with given HTTP status code. */
static esp_err_t send_json(httpd_req_t *req, const char *json, int status)
{
    if (status != 200) {
        httpd_resp_set_status(req,
            status == 202 ? "202 Accepted"        :
            status == 408 ? "408 Request Timeout" :
            status == 409 ? "409 Conflict"        :
            status == 413 ? "413 Content Too Large" :
            status == 400 ? "400 Bad Request"     :
                            "500 Internal Server Error");
    }
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_type(req, "application/json");
    esp_err_t err = httpd_resp_sendstr(req, json);
    if (err == ESP_OK && s_on_served) s_on_served();
    return err;
}

/** Extract float value for "key" from flat JSON string. Returns false if not found. */
static bool json_float(const char *json, const char *key, float *out)
{
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\":", key);
    const char *p = strstr(json, needle);
    if (!p) return false;
    p += strlen(needle);
    while (*p == ' ') p++;
    return sscanf(p, "%f", out) == 1;
}

/** Extract unsigned int value for "key". */
static bool json_uint(const char *json, const char *key, uint32_t *out)
{
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\":", key);
    const char *p = strstr(json, needle);
    if (!p) return false;
    p += strlen(needle);
    while (*p == ' ') p++;
    unsigned int v;
    if (sscanf(p, "%u", &v) != 1) return false;
    *out = (uint32_t)v;
    return true;
}

/** Extract quoted string value for "key" into out (max len bytes). */
static bool json_str(const char *json, const char *key, char *out, size_t len)
{
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\":", key);
    const char *p = strstr(json, needle);
    if (!p) return false;
    p += strlen(needle);
    while (*p == ' ') p++;
    if (*p != '"') return false;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i < len - 1) out[i++] = *p++;
    out[i] = '\0';
    return true;
}

static bool json_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

/** Four hex digits at p into *out. */
static bool json_hex4(const char *p, uint32_t *out)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if      (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return false;      /* also stops at the end of the body */
    }
    *out = v;
    return true;
}

/**
 * Where the value of "key" starts (past the colon and any whitespace), NULL
 * if the body has no such key. It is the first "key" followed by a colon: the
 * same text can also be another key's value.
 */
static const char *json_value(const char *json, const char *key)
{
    char needle[48];
    snprintf(needle, sizeof(needle), "\"%s\"", key);

    const char *p = json;
    for (;;) {
        p = strstr(p, needle);
        if (!p) return NULL;
        p += strlen(needle);
        while (json_ws(*p)) p++;
        if (*p == ':') break;
    }
    p++;
    while (json_ws(*p)) p++;
    return p;
}

/** A whole JSON object, not the first half of one: `{` ... `}`, whitespace aside. */
static bool json_is_object(const char *body)
{
    const char *first = body, *last = body + strlen(body);
    while (json_ws(*first)) first++;
    while (last > first && json_ws(last[-1])) last--;
    return *first == '{' && last > first + 1 && last[-1] == '}';
}

/**
 * String value for "key" with its JSON escapes decoded, for values that must
 * arrive exact (an SSID, a password — json_str would cut them at the first
 * escaped quote, and truncates silently). Returns the decoded length, or -1
 * if the key is missing, its value is not a string, is malformed, decodes to
 * a NUL, or does not fit in len - 1 bytes.
 */
static int json_str_decoded(const char *json, const char *key, char *out, size_t len)
{
    const char *p = json_value(json, key);
    if (!p || *p++ != '"') return -1;

    size_t n = 0;
    while (*p != '"') {
        uint32_t c = (unsigned char)*p++;
        bool code_point = false;                /* c came from a \uXXXX escape */
        if (c < 0x20) return -1;                /* raw control character, or the body ended */
        if (c == '\\') {
            char e = *p++;
            switch (e) {
                case '"': case '\\': case '/': c = (unsigned char)e; break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                case 'u': {
                    if (!json_hex4(p, &c)) return -1;
                    p += 4;
                    if (c >= 0xD800 && c <= 0xDBFF) {       /* surrogate pair */
                        uint32_t lo;
                        if (p[0] != '\\' || p[1] != 'u' || !json_hex4(p + 2, &lo) ||
                            lo < 0xDC00 || lo > 0xDFFF) return -1;
                        p += 6;
                        c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (c >= 0xDC00 && c <= 0xDFFF) {
                        return -1;
                    }
                    if (c == 0) return -1;
                    code_point = true;
                    break;
                }
                default: return -1;
            }
        }
        /* Bytes of the request pass through as they are; a decoded code point
         * goes out as UTF-8. */
        char   utf8[4];
        size_t k;
        if (!code_point || c < 0x80) {
            utf8[0] = (char)c; k = 1;
        } else if (c < 0x800) {
            utf8[0] = (char)(0xC0 | (c >> 6));
            utf8[1] = (char)(0x80 | (c & 0x3F)); k = 2;
        } else if (c < 0x10000) {
            utf8[0] = (char)(0xE0 | (c >> 12));
            utf8[1] = (char)(0x80 | ((c >> 6) & 0x3F));
            utf8[2] = (char)(0x80 | (c & 0x3F)); k = 3;
        } else {
            utf8[0] = (char)(0xF0 | (c >> 18));
            utf8[1] = (char)(0x80 | ((c >> 12) & 0x3F));
            utf8[2] = (char)(0x80 | ((c >> 6) & 0x3F));
            utf8[3] = (char)(0x80 | (c & 0x3F)); k = 4;
        }
        if (n + k > len - 1) return -1;
        memcpy(out + n, utf8, k);
        n += k;
    }
    out[n] = '\0';
    return (int)n;
}

/** Copy `in` into `out` as the inside of a JSON string (quotes, backslashes, control characters). */
static void json_escape(const char *in, char *out, size_t len)
{
    size_t n = 0;
    for (; *in && n + 7 <= len; in++) {
        unsigned char c = (unsigned char)*in;
        if (c == '"' || c == '\\') {
            out[n++] = '\\';
            out[n++] = (char)c;
        } else if (c < 0x20) {
            n += (size_t)snprintf(out + n, len - n, "\\u%04x", c);
        } else {
            out[n++] = (char)c;
        }
    }
    out[n] = '\0';
}

/* ── Control lease (control.h) ──────────────────────────────────────────── */

/*
 * Longest lease_fields() output. Owner and label hold no control characters
 * (lease_owner_ok, lease_label_ok), so escaping at most doubles them; the
 * rest is the key names and a number of seconds.
 */
#define LEASE_FIELDS_MAX ((LEASE_OWNER_MAX + LEASE_LABEL_BYTES) * 2 + 48)

/*
 * `"owner":"...","label":"...","expires_in_s":N` for a held lease, written
 * in place: `out` must have room for LEASE_FIELDS_MAX + 1 bytes. Returns the
 * length written.
 */
static int lease_fields(const lease_info_t *l, char *out, size_t len)
{
    if (len < LEASE_FIELDS_MAX + 1) { out[0] = '\0'; return 0; }

    int n = snprintf(out, len, "\"owner\":\"");
    json_escape(l->owner, out + n, len - (size_t)n);
    n += (int)strlen(out + n);
    n += snprintf(out + n, len - (size_t)n, "\",\"label\":\"");
    json_escape(l->label, out + n, len - (size_t)n);
    n += (int)strlen(out + n);
    n += snprintf(out + n, len - (size_t)n, "\",\"expires_in_s\":%lu",
                  (unsigned long)l->expires_in_s);
    return n;
}

/* `{"status":"<status>", <lease fields>}` — the answer to a claim, and the 409 of a refusal. */
static esp_err_t send_lease(httpd_req_t *req, const char *status, const lease_info_t *l, int code)
{
    char buf[LEASE_FIELDS_MAX + 48];
    int n = snprintf(buf, sizeof(buf), "{\"status\":\"%s\",", status);
    n += lease_fields(l, buf + n, sizeof(buf) - (size_t)n);
    snprintf(buf + n, sizeof(buf) - (size_t)n, "}");
    return send_json(req, buf, code);
}

/*
 * The gate for every request that moves, switches on, stores or reboots.
 * While a lease is held the request must name its holder in X-Orbiter-Owner;
 * if it does not, this sends 409 "held" and returns true — the handler then
 * returns without doing anything. With no lease held it is always false, and
 * no header is needed.
 *
 * Never call it on the way to stopping or switching something off.
 */
static bool lease_denied(httpd_req_t *req)
{
    char owner[LEASE_OWNER_MAX + 1];
    /* A header too long for the buffer cannot be the holder's name. */
    bool named = httpd_req_get_hdr_value_str(req, OWNER_HEADER, owner, sizeof(owner)) == ESP_OK;

    lease_info_t holder;
    if (control_allows(named ? owner : NULL, &holder)) return false;
    send_lease(req, "held", &holder, 409);
    return true;
}

static const char *state_str(motion_state_t s)
{
    switch (s) {
        case MOTION_IDLE:     return "idle";
        case MOTION_MOVING:   return "moving";
        case MOTION_SPINNING: return "spinning";
        case MOTION_ERROR:    return "error";
        default:              return "unknown";
    }
}

/* ── GET /health ────────────────────────────────────────────────────────── */

/* The Board wiring choice in menuconfig — the one stepper.c and lights.c take
 * their pin maps from. */
#if CONFIG_ORBITER_BOARD_SIMPLE
#define BOARD_NAME "simple"
#else
#define BOARD_NAME "wired"
#endif

/* Why the chip last restarted, as GET /health reports it. */
static const char *reset_reason_str(void)
{
    switch (esp_reset_reason()) {
        case ESP_RST_POWERON:  return "power_on";
        case ESP_RST_EXT:      return "external_pin";
        case ESP_RST_SW:       return "software";
        case ESP_RST_PANIC:    return "panic";
        case ESP_RST_INT_WDT:  return "interrupt_watchdog";
        case ESP_RST_TASK_WDT: return "task_watchdog";
        case ESP_RST_WDT:      return "watchdog";
        case ESP_RST_BROWNOUT: return "brownout";
        case ESP_RST_DEEPSLEEP: return "deep_sleep";
        case ESP_RST_SDIO:     return "sdio";
        default:               return "unknown";
    }
}

esp_err_t handler_health(httpd_req_t *req)
{
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    esp_chip_info_t chip;
    esp_chip_info(&chip);

    /* Every light mode lights.c knows, by the names POST /light accepts. */
    char light_modes[96];
    size_t n = 0;
    light_modes[0] = '\0';
    for (int m = 0; m < LIGHT_MODE_COUNT && n < sizeof(light_modes); m++) {
        n += (size_t)snprintf(light_modes + n, sizeof(light_modes) - n, "%s\"%s\"",
                              m ? "," : "", lights_mode_str((light_mode_t)m));
    }

    /*
     * `capabilities` is what a client may use on this rig without guessing.
     * Each entry is taken from the code that implements it: the light modes
     * from lights.c, OTA from the partition table actually flashed (a board
     * still on the single-app table has no slot to update into), the
     * elevation travel from the limits POST /move enforces.
     */
    /* What is running, from the descriptor the build embeds in the image:
     * the version (git describe of the tree it was built from) and when it
     * was compiled — a tree with uncommitted changes gives the same version
     * for different builds, the compile time tells them apart. */
    const esp_app_desc_t *app = esp_app_get_description();

    char buf[960];
    snprintf(buf, sizeof(buf),
        "{"
        "\"status\":\"ok\","
        "\"device\":\"Orbiter\","
        "\"chip\":\"ESP32-D0WD-V3\","
        "\"revision\":%d,"
        "\"cores\":%d,"
        "\"mac\":\"%02x:%02x:%02x:%02x:%02x:%02x\","
        "\"free_heap_bytes\":%lu,"
        "\"uptime_ms\":%llu,"
        "\"reset_reason\":\"%s\","
        "\"idf_version\":\"%s\","
        "\"api_version\":%d,"
        "\"firmware_version\":\"%s\","
        "\"firmware_built\":\"%s %s\","
        "\"board\":\"%s\","
        "\"wifi_mode\":\"%s\","
        "\"capabilities\":{"
            "\"lights\":{\"modes\":[%s]},"
            "\"laser\":true,"
            "\"ota\":%s,"
            "\"wifi_config\":true,"
            "\"control_lease\":true,"
            "\"stop\":true,"
            "\"poses\":{\"hz\":%d,\"len\":%d},"
            "\"elevation\":{\"min_deg\":%d,\"max_deg\":%d}"
        "}"
        "}",
        chip.revision, chip.cores,
        mac[0], mac[1], mac[2], mac[3], mac[4], mac[5],
        (unsigned long)esp_get_free_heap_size(),
        (unsigned long long)(esp_timer_get_time() / 1000ULL),
        reset_reason_str(),
        esp_get_idf_version(),
        ORBITER_API_VERSION,
        app->version, app->date, app->time,
        BOARD_NAME,
        wifi_mgr_mode_str(wifi_mgr_mode()),
        light_modes,
        esp_ota_get_next_update_partition(NULL) ? "true" : "false",
        CONFIG_ORBITER_POSE_LOG_HZ, CONFIG_ORBITER_POSE_LOG_LEN,
        CONFIG_ORBITER_EL_MIN_DEG, CONFIG_ORBITER_EL_MAX_DEG);

    ESP_LOGI(TAG, "GET /health");
    return send_json(req, buf, 200);
}

/* ── GET /state ─────────────────────────────────────────────────────────── */

esp_err_t handler_state(httpd_req_t *req)
{
    motion_state_t state = motion_get_state();
    motion_pos_t   pos   = motion_get_position();

    mr_snapshot_t snap = { 0 };
    motion_runner_snapshot(&snap);

    /*
     * Format runner.result inline so UI's polling loop can settle a task
     * without needing the /ws/log channel. Empty object {} when nothing has
     * ever run (snap.id == 0); per-kind fields otherwise.
     */
    char runner_result[224] = "{}";
    if (snap.id != 0) {
        if (snap.kind == MR_KIND_MOVE) {
            snprintf(runner_result, sizeof(runner_result),
                "{\"azimuth_deg\":%.3f,\"elevation_deg\":%.3f,\"duration_ms\":%lu}",
                (double)snap.result.move.final.az_deg,
                (double)snap.result.move.final.el_deg,
                (unsigned long)snap.result.move.duration_ms);
        } else if (snap.kind == MR_KIND_JOG) {
            snprintf(runner_result, sizeof(runner_result),
                "{\"duration_ms\":%lu}",
                (unsigned long)snap.result.jog.duration_ms);
        } else if (snap.kind == MR_KIND_MOTOR_CAL) {
            snprintf(runner_result, sizeof(runner_result),
                "{\"axis\":\"%s\",\"duration_ms\":%lu}",
                snap.result.motor_cal.axis == STEPPER_AZ ? "az" : "el",
                (unsigned long)snap.result.motor_cal.duration_ms);
        }
    }

    /* Motor calibration per axis — what the server needs to turn °/s into
     * step rates and to show whether the axes are calibrated. */
    char motor_cal[320];
    {
        motorcal_result_t az, el;
        motorcal_result(STEPPER_AZ, &az);
        motorcal_result(STEPPER_EL, &el);
        snprintf(motor_cal, sizeof(motor_cal),
            "{\"active\":%s,"
            "\"az\":{\"valid\":%s,\"steps_per_deg\":%.4f,\"max_speed_dps\":%.2f,\"dir_sign\":%d},"
            "\"el\":{\"valid\":%s,\"steps_per_deg\":%.4f,\"max_speed_dps\":%.2f,\"dir_sign\":%d}}",
            motorcal_active() ? "true" : "false",
            az.valid ? "true" : "false", (double)az.steps_per_deg, (double)az.max_speed_dps, az.dir_sign,
            el.valid ? "true" : "false", (double)el.steps_per_deg, (double)el.max_speed_dps, el.dir_sign);
    }

    /* The control lease goes last and is written straight into the buffer:
     * this handler is polled constantly and already the heaviest on the httpd
     * stack, so the lease gets room in `buf` instead of a buffer of its own. */
    char buf[1280 + LEASE_FIELDS_MAX + 32];
    int n = snprintf(buf, sizeof(buf),
        "{"
        "\"state\":\"%s\","
        "\"motors_enabled\":%s,"
        "\"light\":\"%s\","
        "\"laser\":%s,"
        "\"spinning_az\":%s,"
        "\"spinning_el\":%s,"
        "\"azimuth\":{\"angle_deg\":%.3f},"
        "\"elevation\":{\"angle_deg\":%.3f},"
        "\"calibration\":{"
            "\"az_zero_raw_deg\":%.3f,"
            "\"el_zero_raw_deg\":%.3f,"
            "\"el_sign\":%d"
        "},"
        "\"runner\":{"
            "\"id\":%lu,"
            "\"kind\":\"%s\","
            "\"status\":\"%s\","
            "\"result\":%s"
        "},"
        "\"motor_cal\":%s,"
        "\"control\":",
        state_str(state),
        motion_motors_enabled() ? "true" : "false",
        lights_mode_str(lights_mode()),
        lights_laser() ? "true" : "false",
        motion_spinning_az() ? "true" : "false",
        motion_spinning_el() ? "true" : "false",
        (double)pos.az_deg, (double)pos.el_deg,
        (double)motion_get_az_zero_raw(),
        (double)motion_get_el_zero_raw(),
        motion_get_el_sign(),
        (unsigned long)snap.id,
        motion_runner_kind_str(snap.kind),
        motion_runner_status_str(snap.status),
        runner_result,
        motor_cal);
    if (n < 0 || (size_t)n + LEASE_FIELDS_MAX + 8 > sizeof(buf))
        return send_json(req, "{\"status\":\"error\",\"message\":\"state too long\"}", 500);

    /* {"owner":null} when the lease is free, else its holder. */
    lease_info_t lease;
    control_info(&lease);
    if (lease.held) {
        buf[n++] = '{';
        n += lease_fields(&lease, buf + n, sizeof(buf) - (size_t)n);
        snprintf(buf + n, sizeof(buf) - (size_t)n, "}}");
    } else {
        snprintf(buf + n, sizeof(buf) - (size_t)n, "{\"owner\":null}}");
    }

    ESP_LOGI(TAG, "GET /state → AZ=%.2f EL=%.2f %s",
             pos.az_deg, pos.el_deg, state_str(state));
    return send_json(req, buf, 200);
}

/* ── GET /poses ─────────────────────────────────────────────────────────── */

/*
 * The pose log (pose_sampler.h): the encoder samples after `after`, the rig's
 * events, this boot's id, and the two ESP times of a clock exchange. Contract
 * and the reasons behind it in docs/SWEEP.md. Read-only, so no lease.
 *
 * The clock exchange is the delicate part. The phone notes t1 before it sends
 * and t4 once the WHOLE reply is in; for the exchange to be fair, t2 must be
 * taken as the request arrives and t3 as the last of the reply leaves — the
 * time spent in between, formatting samples included, is then the rig's and
 * not the wire's. So t2 is the handler's first statement, and t3 goes at the
 * END of the body: `"t3_us"` is the last key. Everything before it is sent
 * first; then t3 is taken and the tail — `,"boot":N,"t3_us":N}` — goes out
 * framed as the last chunk together with the chunked encoding's terminating
 * zero chunk, in ONE write: one small segment after t3, as the request was
 * one small segment before t2. (JSON keys have no order; the reply reads the
 * same.)
 *
 * The reply is sent in chunks as it is formatted — 256 samples are ~16 KB,
 * too much for one buffer on this chip — and the samples are copied out of
 * the ring a few at a time, so the sampler's lock is never held across a
 * send. The span the reply reports and its first samples are taken under one
 * lock (pose_sampler_begin), so a caller that is behind always gets samples.
 * If later ones are overwritten while the reply is going out (a caller ~5 s
 * behind on a slow link), the list ends there: the reply's `first` is sent
 * already, and the next poll shows the gap the way SWEEP.md describes.
 *
 * TCP_NODELAY goes on the socket: the response leaves in many small writes,
 * and with Nagle's algorithm each one after the first waits for the phone to
 * acknowledge the one before — up to a delayed ACK, tens of ms that would
 * land between t3 and t4 and skew the clock fit.
 *
 * The query is parsed straight from the URI, so a client's own extra keys (a
 * cache-buster) cost nothing, however long; httpd bounds the URI itself.
 */
#define POSES_BATCH     16      /* samples copied out per lock: 640 bytes on the stack */
#define POSES_CHUNK     1400    /* reply bytes per chunk, about one TCP segment */

/* Make room for `need` more bytes in the chunk buffer, sending it if it lacks them. */
static bool poses_room(httpd_req_t *req, char *buf, size_t *used, size_t need)
{
    if (POSES_CHUNK - *used >= need) return true;
    if (httpd_resp_send_chunk(req, buf, (ssize_t)*used) != ESP_OK) return false;
    *used = 0;
    return true;
}

/* All of `n` bytes, raw, after the headers httpd_resp_send_chunk has sent. */
static bool poses_send_raw(httpd_req_t *req, const char *p, size_t n)
{
    while (n > 0) {
        int k = httpd_send(req, p, n);
        if (k <= 0) return false;
        p += k;
        n -= (size_t)k;
    }
    return true;
}

esp_err_t handler_poses(httpd_req_t *req)
{
    int64_t t2_us = esp_timer_get_time();

    pose_query_t q;
    const char *qs = strchr(req->uri, '?');
    if (!pose_query_parse(qs ? qs + 1 : NULL, &q))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"after and max must be non-negative integers\"}", 400);

    int nodelay = 1;
    setsockopt(httpd_req_to_sockfd(req), IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    int64_t  first, last;
    uint64_t from;
    uint32_t left;
    pose_sample_t batch[POSES_BATCH];
    uint32_t got = pose_sampler_begin(&q, &first, &last, &from, &left, batch, POSES_BATCH);

    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_type(req, "application/json");

    char buf[POSES_CHUNK];
    size_t used = pose_json_head(buf, sizeof(buf), t2_us, CONFIG_ORBITER_POSE_LOG_HZ, first, last);

    bool first_item = true;
    for (;;) {
        for (uint32_t i = 0; i < got; i++) {
            if (!poses_room(req, buf, &used, POSE_JSON_SAMPLE_MAX)) return ESP_FAIL;
            used += pose_json_sample(buf + used, sizeof(buf) - used, &batch[i], first_item);
            first_item = false;
        }
        if (left == 0) break;
        got = pose_sampler_copy(from, batch, left < POSES_BATCH ? left : POSES_BATCH);
        if (got == 0) break;                        /* overwritten meanwhile: end here */
        from += got;
        left -= got;
    }

    if (!poses_room(req, buf, &used, POSE_JSON_MID_MAX)) return ESP_FAIL;
    used += pose_json_mid(buf + used, sizeof(buf) - used);

    pose_event_t ev[POSE_EVENTS_LEN];
    uint32_t n_ev = pose_sampler_events(ev);
    for (uint32_t i = 0; i < n_ev; i++) {
        if (!poses_room(req, buf, &used, POSE_JSON_EVENT_MAX)) return ESP_FAIL;
        used += pose_json_event(buf + used, sizeof(buf) - used, &ev[i], i == 0);
    }
    pose_stats_t st;
    pose_sampler_stats(&st);
    if (!poses_room(req, buf, &used, POSE_JSON_STATS_MAX)) return ESP_FAIL;
    used += pose_json_stats(buf + used, sizeof(buf) - used, &st);
    /* Everything but the tail goes now (and with it the headers: the head is
     * never empty), so only the tail is left to go after t3. */
    if (httpd_resp_send_chunk(req, buf, (ssize_t)used) != ESP_OK) return ESP_FAIL;

    char tail[POSE_JSON_TAIL_MAX];
    char last_write[POSE_JSON_TAIL_MAX + 16];
    size_t tl = pose_json_tail(tail, sizeof(tail), pose_sampler_boot(), esp_timer_get_time());
    int n = snprintf(last_write, sizeof(last_write), "%x\r\n%s\r\n0\r\n\r\n", (unsigned)tl, tail);
    if (n <= 0 || (size_t)n >= sizeof(last_write) || !poses_send_raw(req, last_write, (size_t)n))
        return ESP_FAIL;

    if (s_on_served) s_on_served();
    return ESP_OK;
}

/* ── POST /move ─────────────────────────────────────────────────────────── */

/*
 * Async since Phase 2: handler submits to motion_runner and returns 202
 * immediately with task_id. The actual move runs on the runner task while
 * httpd stays free to serve /state and pump WS frames. UI awaits the
 * `kind:"task"` WS frame matching task_id for completion semantics
 * (status: "done" | "timeout" | "error" + result block).
 */
esp_err_t handler_move(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[256];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    float az_deg = 0, el_deg = 0;
    bool  has_az = json_float(body, "azimuth_deg",   &az_deg);
    bool  has_el = json_float(body, "elevation_deg", &el_deg);
    uint32_t tmo = 15000;
    json_uint(body, "timeout_ms", &tmo);

    /* Optional per-axis top step rate (UI speed knobs, via the server).
     * Absent / 0 → the firmware uses its compiled default cap. motion_move
     * clamps to a safe band, so no range check is needed here. */
    uint32_t az_hz_max = 0, el_hz_max = 0;
    json_uint(body, "az_hz_max", &az_hz_max);
    json_uint(body, "el_hz_max", &el_hz_max);

    if (!has_az && !has_el)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"provide azimuth_deg or elevation_deg\"}",
            400);

    /*
     * Azimuth is continuous — accept any float. motion.c normalises to [0, 360)
     * via angle_delta which always picks the shortest path. See COORDINATES.md §3.1.
     */
    /* Written as "not inside" so a NaN from the parser is rejected too. */
    if (has_el && !(el_deg >= MOTION_EL_MIN_DEG && el_deg <= MOTION_EL_MAX_DEG)) {
        char msg[96];
        snprintf(msg, sizeof(msg),
                 "{\"status\":\"error\",\"message\":\"elevation_deg out of range %d..%+d\"}",
                 CONFIG_ORBITER_EL_MIN_DEG, CONFIG_ORBITER_EL_MAX_DEG);
        return send_json(req, msg, 400);
    }

    mr_cmd_t cmd = {
        .kind = MR_KIND_MOVE,
        .u.move = {
            .az_deg     = az_deg,
            .el_deg     = el_deg,
            .has_az     = has_az,
            .has_el     = has_el,
            .az_hz_max  = az_hz_max,
            .el_hz_max  = el_hz_max,
            .timeout_ms = tmo,
        },
    };
    uint32_t id = motion_runner_submit(&cmd);
    if (id == 0)
        return send_json(req, "{\"status\":\"busy\"}", 409);

    char resp[120];
    snprintf(resp, sizeof(resp),
        "{\"status\":\"accepted\",\"task_id\":%lu,\"kind\":\"move\"}",
        (unsigned long)id);

    LOGX_EMIT_I(TAG, "POST /move → 202 task_id=%lu (az=%s%.2f el=%s%.2f tmo=%lu)",
                (unsigned long)id,
                has_az ? "" : "skip:", (double)az_deg,
                has_el ? "" : "skip:", (double)el_deg,
                (unsigned long)tmo);
    return send_json(req, resp, 202);
}

/* ── POST /motors ───────────────────────────────────────────────────────── */

esp_err_t handler_motors(httpd_req_t *req)
{
    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    /* Accept {"enabled":true} or {"enabled":false} */
    const char *p = strstr(body, "\"enabled\"");
    if (!p) return send_json(req, "{\"status\":\"error\",\"message\":\"enabled required\"}", 400);
    p += strlen("\"enabled\"");
    while (*p == ' ' || *p == ':' || *p == ' ') p++;
    bool en = (strncmp(p, "true", 4) == 0);
    if (en && lease_denied(req)) return ESP_OK;    /* switching off is never refused */
    motion_set_motors(en);

    char resp[64];
    snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"enabled\":%s}", en ? "true" : "false");
    LOGX_EMIT_I(TAG, "POST /motors → %s", en ? "enabled" : "disabled");
    return send_json(req, resp, 200);
}

/* ── POST /light, POST /laser ───────────────────────────────────────────── */

esp_err_t handler_light(httpd_req_t *req)
{
    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char name[16];
    light_mode_t mode;
    if (!json_str(body, "mode", name, sizeof(name)) || !lights_mode_parse(name, &mode))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"mode must be off, cross, parallel or neutral\"}", 400);
    if (mode != LIGHT_OFF && lease_denied(req)) return ESP_OK;  /* off is never refused */
    lights_set_mode(mode);

    char resp[64];
    snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"mode\":\"%s\"}", lights_mode_str(mode));
    LOGX_EMIT_I(TAG, "POST /light → %s", lights_mode_str(mode));
    return send_json(req, resp, 200);
}

esp_err_t handler_laser(httpd_req_t *req)
{
    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    const char *p = strstr(body, "\"enabled\"");
    if (p) {
        p += strlen("\"enabled\"");
        while (*p == ' ' || *p == ':') p++;
    }
    bool on = p && strncmp(p, "true", 4) == 0;
    if (!on && !(p && strncmp(p, "false", 5) == 0))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"enabled must be true or false\"}", 400);
    if (on && lease_denied(req)) return ESP_OK;    /* off is never refused */
    lights_set_laser(on);

    char resp[64];
    snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"enabled\":%s}", on ? "true" : "false");
    LOGX_EMIT_I(TAG, "POST /laser → %s", on ? "on" : "off");
    return send_json(req, resp, 200);
}

/* ── POST /zero ─────────────────────────────────────────────────────────── */

esp_err_t handler_zero(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[8] = {0};
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis required\"}", 400);

    bool do_az = (strcmp(axis_str, "az")   == 0 || strcmp(axis_str, "both") == 0);
    bool do_el = (strcmp(axis_str, "el")   == 0 || strcmp(axis_str, "both") == 0);
    if (!do_az && !do_el)
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az, el or both\"}", 400);

    motion_zero(do_az, do_el);
    motion_pos_t pos = motion_get_position();

    char resp[120];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"azimuth_deg\":%.3f,\"elevation_deg\":%.3f}",
             (double)pos.az_deg, (double)pos.el_deg);
    LOGX_EMIT_I(TAG, "POST /zero axis=%s", axis_str);
    return send_json(req, resp, 200);
}

/* ── POST /calibrate ────────────────────────────────────────────────────── */

esp_err_t handler_calibrate(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[128];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[8] = {0};
    char mode_str[12] = "current";
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis required\"}", 400);
    json_str(body, "mode", mode_str, sizeof(mode_str));

    bool do_az = (strcmp(axis_str, "az") == 0 || strcmp(axis_str, "both") == 0);
    bool do_el = (strcmp(axis_str, "el") == 0 || strcmp(axis_str, "both") == 0);
    if (!do_az && !do_el)
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az, el or both\"}", 400);

    motion_cal_mode_t mode;
    float manual_az = 0.0f, manual_el = 0.0f;
    if      (strcmp(mode_str, "current")  == 0) mode = CAL_MODE_CURRENT;
    else if (strcmp(mode_str, "explicit") == 0) {
        mode = CAL_MODE_EXPLICIT;
        if (do_az && !json_float(body, "az_raw_deg", &manual_az))
            return send_json(req, "{\"status\":\"error\",\"message\":\"az_raw_deg required for explicit mode\"}", 400);
        if (do_el && !json_float(body, "el_raw_deg", &manual_el))
            return send_json(req, "{\"status\":\"error\",\"message\":\"el_raw_deg required for explicit mode\"}", 400);
    }
    else if (strcmp(mode_str, "reset")    == 0) mode = CAL_MODE_RESET;
    else return send_json(req, "{\"status\":\"error\",\"message\":\"mode must be current, explicit or reset\"}", 400);

    esp_err_t ret = motion_set_calibration(do_az, do_el, mode, manual_az, manual_el);
    if (ret != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"calibration failed\"}", 500);

    char resp[180];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"axis\":\"%s\",\"mode\":\"%s\","
             "\"az_zero_raw_deg\":%.3f,\"el_zero_raw_deg\":%.3f}",
             axis_str, mode_str,
             (double)motion_get_az_zero_raw(),
             (double)motion_get_el_zero_raw());
    LOGX_EMIT_I(TAG, "POST /calibrate axis=%s mode=%s → az=%.3f el=%.3f",
                axis_str, mode_str,
                (double)motion_get_az_zero_raw(),
                (double)motion_get_el_zero_raw());
    return send_json(req, resp, 200);
}

/* ── POST /spin ─────────────────────────────────────────────────────────── */

esp_err_t handler_spin(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[128];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[4] = {0};
    char dir_str[8]  = "cw";
    uint32_t step_hz = 525;  /* v2: ~8.4 °/s on AZ, ~5.9 °/s on EL (see motion.c) */

    if (!json_str(body, "axis", axis_str, sizeof(axis_str)))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis required\"}", 400);
    json_str(body,  "dir",     dir_str, sizeof(dir_str));
    json_uint(body, "step_hz", &step_hz);

    stepper_axis_t axis;
    if      (strcmp(axis_str, "az") == 0) axis = STEPPER_AZ;
    else if (strcmp(axis_str, "el") == 0) axis = STEPPER_EL;
    else return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az or el\"}", 400);

    if (step_hz == 0 || step_hz > 10000) step_hz = 525;
    stepper_dir_t dir = (strcmp(dir_str, "ccw") == 0) ? DIR_CCW : DIR_CW;

    if (motorcal_active())
        return send_json(req, "{\"status\":\"busy\",\"message\":\"motor calibration running\"}", 409);

    /* A host steering an axis by velocity retunes it many times a second;
     * only the start of a spin is worth a log line. */
    bool was_spinning = (axis == STEPPER_AZ) ? motion_spinning_az() : motion_spinning_el();
    esp_err_t ret = motion_spin(axis, dir, step_hz);
    if (ret == ESP_ERR_INVALID_STATE)
        return send_json(req, "{\"status\":\"busy\"}", 409);
    if (ret != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"spin failed\"}", 500);

    char resp[80];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"axis\":\"%s\",\"dir\":\"%s\",\"step_hz\":%lu}",
             axis_str, dir_str, (unsigned long)step_hz);
    if (!was_spinning)
        LOGX_EMIT_I(TAG, "POST /spin axis=%s dir=%s hz=%lu", axis_str, dir_str, (unsigned long)step_hz);
    return send_json(req, resp, 200);
}

/* ── POST /spin/stop ────────────────────────────────────────────────────── */

esp_err_t handler_spin_stop(httpd_req_t *req)
{
    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[8] = {0};
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis required\"}", 400);

    bool stop_az = (strcmp(axis_str, "az")   == 0 || strcmp(axis_str, "both") == 0);
    bool stop_el = (strcmp(axis_str, "el")   == 0 || strcmp(axis_str, "both") == 0);
    if (!stop_az && !stop_el)
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az, el or both\"}", 400);

    motion_spin_stop(stop_az, stop_el);
    LOGX_EMIT_I(TAG, "POST /spin/stop axis=%s", axis_str);
    return send_json(req, "{\"status\":\"ok\"}", 200);
}

/* ── POST /reboot ───────────────────────────────────────────────────────── */

/*
 * esp_restart() never returns, so it cannot be called inline: the HTTP
 * response would never flush and the caller would just see a dropped
 * connection. Instead the handler acks 200 and a task of its own restarts
 * the chip ~500 ms later — long enough for the TCP response to leave the
 * device and for the storage-api proxy to read it.
 *
 * Not from an esp_timer callback: on the rig that hung. The restart answered
 * "rebooting" and never came, because esp_restart() first runs the shutdown
 * handlers (the Wi-Fi driver's stop among them) and they did not return on
 * the esp_timer task, which then stayed blocked for good. A plain task does
 * not hold the timer task; and should a shutdown handler hang all the same,
 * the task watchdog — put in panic mode just for this — resets the chip.
 */
#define RESTART_DELAY_MS        500
#define RESTART_WATCHDOG_MS     5000

static void restart_task(void *arg)
{
    (void)arg;
    vTaskDelay(pdMS_TO_TICKS(RESTART_DELAY_MS));

    const esp_task_wdt_config_t wdt = {
        .timeout_ms     = RESTART_WATCHDOG_MS,
        .idle_core_mask = 0,
        .trigger_panic  = true,
    };
    if (esp_task_wdt_reconfigure(&wdt) == ESP_ERR_INVALID_STATE) esp_task_wdt_init(&wdt);
    esp_task_wdt_add(NULL);     /* this task never feeds it */

    esp_restart();
}

/*
 * Restart ~500 ms from now. A second request while one is pending is a no-op.
 *
 * A request that asks for a restart has reached the rig, and that is told to
 * the on-served callback here, before the restart task exists — not only once
 * the response is out. A fresh OTA image is confirmed by that callback; if the
 * response were slow to leave, the restart could otherwise come first and the
 * bootloader would roll a good image back.
 */
static esp_err_t schedule_reboot(void)
{
    if (s_on_served) s_on_served();

    static bool pending = false;    /* only the httpd task comes through here */
    if (pending) return ESP_OK;
    if (xTaskCreate(restart_task, "restart", 4096, NULL, 5, NULL) != pdPASS)
        return ESP_ERR_NO_MEM;
    pending = true;
    return ESP_OK;
}

esp_err_t handler_reboot(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    LOGX_EMIT_W(TAG, "POST /reboot → firmware restart in 500 ms");
    if (schedule_reboot() != ESP_OK)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"reboot timer create failed\"}", 500);
    return send_json(req, "{\"status\":\"ok\",\"message\":\"rebooting\"}", 200);
}

/* ── GET /wifi, POST /wifi, POST /wifi/forget ───────────────────────────── */

/*
 * Which network the rig is on and where its credentials come from. The
 * password is never reported, by any route.
 */
esp_err_t handler_wifi_get(httpd_req_t *req)
{
    wifi_mgr_status_t st;
    wifi_mgr_status(&st);

    /* An SSID is arbitrary bytes: worst case every one of 32 becomes \u00XX. */
    char ssid[WIFI_MGR_SSID_MAX * 6 + 8], station_ssid[WIFI_MGR_SSID_MAX * 6 + 8];
    char ap_ssid[WIFI_MGR_SSID_MAX * 6 + 8];
    json_escape(st.mode == WIFI_MGR_AP ? st.ap_ssid : st.station_ssid, ssid, sizeof(ssid));
    json_escape(st.station_ssid, station_ssid, sizeof(station_ssid));
    json_escape(st.ap_ssid, ap_ssid, sizeof(ap_ssid));

    char rssi[16] = "null";
    if (st.has_rssi) snprintf(rssi, sizeof(rssi), "%d", st.rssi_dbm);

    char buf[896];
    snprintf(buf, sizeof(buf),
        "{"
        "\"mode\":\"%s\","
        "\"ssid\":\"%s\","
        "\"ip\":\"%s\","
        "\"rssi_dbm\":%s,"
        "\"credentials\":\"%s\","
        "\"station_ssid\":\"%s\","
        "\"ap_ssid\":\"%s\","
        "\"ap_clients\":%d"
        "}",
        wifi_mgr_mode_str(st.mode), ssid, st.ip, rssi,
        wifi_mgr_cred_str(st.credentials), station_ssid, ap_ssid, st.ap_clients);
    return send_json(req, buf, 200);
}

/* A reboot would cut a move short, and the NVS write stalls the step timer. */
static bool axes_busy(void)
{
    motion_state_t st = motion_get_state();
    return st == MOTION_MOVING || st == MOTION_SPINNING || motorcal_active();
}

/*
 * POST /wifi {"ssid":"...","password":"..."} — store the network in NVS and
 * reboot onto it. If the rig cannot join it, it comes back on its own access
 * point (wifi_mgr.h), so a wrong password is not a lock-out. The password is
 * neither echoed nor logged.
 */
esp_err_t handler_wifi_set(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[512];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    /* A body cut short must not be stored as a network. */
    if (!json_is_object(body))
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char ssid[WIFI_MGR_SSID_MAX + 1], pass[WIFI_MGR_PASS_MAX + 1];
    if (json_str_decoded(body, "ssid", ssid, sizeof(ssid)) < 0 ||
        json_str_decoded(body, "password", pass, sizeof(pass)) < 0)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"ssid (1-32 bytes) and password "
            "(8-63 bytes, or empty for an open network) required\"}", 400);

    if (axes_busy())
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"axes are moving, stop them first\"}", 409);

    esp_err_t err = wifi_mgr_store(ssid, pass);
    if (err == ESP_ERR_INVALID_ARG)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"ssid must be 1-32 bytes, password "
            "8-63 bytes without control characters, or empty for an open network\"}", 400);
    if (err != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"nvs write failed\"}", 500);

    LOGX_EMIT_W(TAG, "POST /wifi → network \"%s\" stored, restarting in 500 ms", ssid);
    if (schedule_reboot() != ESP_OK)
        return send_json(req,
            "{\"status\":\"ok\",\"message\":\"saved, reboot to join it\"}", 200);
    return send_json(req, "{\"status\":\"ok\",\"message\":\"saved, rebooting\"}", 200);
}

/* POST /wifi/forget — erase the stored network and reboot onto the build-time one. */
esp_err_t handler_wifi_forget(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[16];
    read_body(req, body, sizeof(body));   /* body ignored */

    if (axes_busy())
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"axes are moving, stop them first\"}", 409);
    if (wifi_mgr_forget() != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"nvs write failed\"}", 500);

    LOGX_EMIT_W(TAG, "POST /wifi/forget → stored network erased, restarting in 500 ms");
    if (schedule_reboot() != ESP_OK)
        return send_json(req,
            "{\"status\":\"ok\",\"message\":\"forgotten, reboot to apply\"}", 200);
    return send_json(req, "{\"status\":\"ok\",\"message\":\"forgotten, rebooting\"}", 200);
}

/* ── POST /ota ──────────────────────────────────────────────────────────── */

/*
 * Firmware update over Wi-Fi. The request body is the raw app image
 * (build/orbiter.bin), streamed into the inactive OTA slot:
 *
 *   curl --data-binary @build/orbiter.bin http://<esp-ip>/ota
 *
 * On success that slot becomes the boot partition and the device restarts.
 * The new image starts in PENDING_VERIFY; it is confirmed once it has shown
 * that the next update can reach it, and if that does not happen in time the
 * bootloader goes back to the previous image (see ota_confirm_* in
 * orbiter_main.c). So a build that cannot be reached still leaves the device
 * on the image that could.
 */
#define OTA_CHUNK          4096
#define OTA_MAX_TIMEOUTS   5      /* consecutive recv timeouts before giving up */

static esp_err_t ota_fail(httpd_req_t *req, const char *step, esp_err_t err, int status)
{
    char msg[160];
    LOGX_EMIT_E(TAG, "POST /ota failed at %s: %s", step, esp_err_to_name(err));
    snprintf(msg, sizeof(msg),
             "{\"status\":\"error\",\"message\":\"%s failed: %s\"}",
             step, esp_err_to_name(err));
    return send_json(req, msg, status);
}

/* The image must be this project: refuse e.g. the pendulum firmware by mistake. */
static bool ota_image_is_ours(const char *head, size_t len)
{
    const size_t off = sizeof(esp_image_header_t) + sizeof(esp_image_segment_header_t);
    if (len < off + sizeof(esp_app_desc_t)) return false;
    const esp_app_desc_t *incoming = (const esp_app_desc_t *)(head + off);
    const esp_app_desc_t *running  = esp_app_get_description();
    return incoming->magic_word == ESP_APP_DESC_MAGIC_WORD &&
           strncmp(incoming->project_name, running->project_name,
                   sizeof(incoming->project_name)) == 0;
}

esp_err_t handler_ota(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    motion_state_t st = motion_get_state();
    if (st == MOTION_MOVING || st == MOTION_SPINNING || motorcal_active())
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"axes are moving, stop them first\"}", 409);
    if (req->content_len == 0)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"empty body, send build/orbiter.bin\"}", 400);

    const esp_partition_t *slot = esp_ota_get_next_update_partition(NULL);
    if (!slot)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"no OTA slot, flash the OTA partition table over USB once\"}", 500);
    if (req->content_len > slot->size)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"image is larger than the OTA slot\"}", 413);

    /* Flash writes stall non-IRAM interrupts, the step timer among them:
     * no driver may be holding or stepping while the image is written. */
    motion_set_motors(false);
    LOGX_EMIT_W(TAG, "POST /ota → %u bytes into %s",
                (unsigned)req->content_len, slot->label);

    char *buf = malloc(OTA_CHUNK);
    if (!buf) return ota_fail(req, "malloc", ESP_ERR_NO_MEM, 500);

    esp_ota_handle_t ota = 0;
    bool        begun    = false;
    esp_err_t   err      = ESP_OK;
    const char *step     = "receive";
    size_t      left     = req->content_len;
    int         timeouts = 0;

    while (left > 0) {
        int n = httpd_req_recv(req, buf, left < OTA_CHUNK ? left : OTA_CHUNK);
        if (n == HTTPD_SOCK_ERR_TIMEOUT && ++timeouts < OTA_MAX_TIMEOUTS) continue;
        if (n <= 0) { err = ESP_ERR_TIMEOUT; break; }
        timeouts = 0;

        if (!begun) {
            /* The first chunk carries the app descriptor. */
            if (!ota_image_is_ours(buf, (size_t)n)) {
                free(buf);
                return send_json(req,
                    "{\"status\":\"error\",\"message\":\"not an Orbiter firmware image\"}", 400);
            }
            step = "esp_ota_begin";
            err = esp_ota_begin(slot, OTA_WITH_SEQUENTIAL_WRITES, &ota);
            if (err != ESP_OK) break;
            begun = true;
        }
        step = "esp_ota_write";
        err = esp_ota_write(ota, buf, n);
        if (err != ESP_OK) break;
        left -= (size_t)n;
    }
    free(buf);

    if (err != ESP_OK) {
        if (begun) esp_ota_abort(ota);
        return ota_fail(req, step, err, 500);
    }
    err = esp_ota_end(ota);   /* verifies the image checksum and hash */
    if (err != ESP_OK) return ota_fail(req, "esp_ota_end", err, 400);
    err = esp_ota_set_boot_partition(slot);
    if (err != ESP_OK) return ota_fail(req, "esp_ota_set_boot_partition", err, 500);

    LOGX_EMIT_W(TAG, "POST /ota → image OK in %s, restarting in 500 ms", slot->label);
    if (schedule_reboot() != ESP_OK)
        return send_json(req,
            "{\"status\":\"ok\",\"message\":\"updated, reboot to run it\"}", 200);
    return send_json(req, "{\"status\":\"ok\",\"message\":\"updated, rebooting\"}", 200);
}

/* ── POST /calibrate/el_sign ────────────────────────────────────────────── */

/*
 * {"sign": 1|-1} — which way the user elevation runs against the raw EL
 * reading ("+ = up"). Persisted; the encoder zero is kept, so the horizontal
 * stays 0 whichever sign is set.
 */
esp_err_t handler_el_sign(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[48];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);
    float f;
    if (!json_float(body, "sign", &f) || (f != 1.0f && f != -1.0f))
        return send_json(req, "{\"status\":\"error\",\"message\":\"sign must be 1 or -1\"}", 400);
    motion_state_t st = motion_get_state();
    if (st == MOTION_MOVING || st == MOTION_SPINNING)
        return send_json(req, "{\"status\":\"busy\"}", 409);
    if (motion_set_el_sign((int)f) != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"nvs write failed\"}", 500);
    char resp[64];
    snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"el_sign\":%d}", motion_get_el_sign());
    return send_json(req, resp, 200);
}

/* ── Motor calibration ──────────────────────────────────────────────────── */

static bool json_bool(const char *json, const char *key, bool *out)
{
    char pat[48];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p == ' ' || *p == ':') p++;
    if (strncmp(p, "true", 4) == 0)  { *out = true;  return true; }
    if (strncmp(p, "false", 5) == 0) { *out = false; return true; }
    return false;
}

static bool axis_from(const char *s, stepper_axis_t *out)
{
    if (strcmp(s, "az") == 0) { *out = STEPPER_AZ; return true; }
    if (strcmp(s, "el") == 0) { *out = STEPPER_EL; return true; }
    return false;
}

/*
 * POST /motor/calibrate {"axis":"az"|"el", "arm_removed":true}
 *
 * Runs the four-phase motor calibration (motorcal.h) on the motion runner:
 * 202 + task_id, progress on GET /motor/calibration, the end as a `task`
 * frame on /ws/log like a move. Every phase spins the axis through full
 * turns, so elevation refuses to start unless the caller confirms the arm is
 * off — a full EL turn with the arm on drives it into the frame.
 */
esp_err_t handler_motor_calibrate(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[96];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[4] = {0};
    stepper_axis_t axis;
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)) || !axis_from(axis_str, &axis))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az or el\"}", 400);

    bool arm_removed = false;
    json_bool(body, "arm_removed", &arm_removed);
    if (axis == STEPPER_EL && !arm_removed)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"elevation calibration turns the axis full circle: "
            "remove the arm and send arm_removed:true\"}", 400);

    motion_state_t st = motion_get_state();
    if (st == MOTION_MOVING || st == MOTION_SPINNING || motorcal_active())
        return send_json(req, "{\"status\":\"busy\"}", 409);

    mr_cmd_t cmd = { .kind = MR_KIND_MOTOR_CAL, .u.motor_cal = { .axis = axis } };
    uint32_t task_id = motion_runner_submit(&cmd);
    if (task_id == 0)
        return send_json(req, "{\"status\":\"busy\"}", 409);

    LOGX_EMIT_I(TAG, "POST /motor/calibrate axis=%s → task %lu", axis_str, (unsigned long)task_id);
    char resp[80];
    snprintf(resp, sizeof(resp), "{\"status\":\"accepted\",\"task_id\":%lu}", (unsigned long)task_id);
    return send_json(req, resp, 202);
}

/* POST /motor/calibrate/cancel — stop a run in flight; the old result stays. */
esp_err_t handler_motor_calibrate_cancel(httpd_req_t *req)
{
    char body[16];
    read_body(req, body, sizeof(body));   /* body ignored */
    bool was = motorcal_active();
    motorcal_cancel();
    return send_json(req, was ? "{\"status\":\"ok\",\"message\":\"cancelling\"}"
                              : "{\"status\":\"ok\",\"message\":\"nothing running\"}", 200);
}

/* One axis's stored result as JSON, profile included (72 values). */
static int motor_axis_json(stepper_axis_t axis, char *out, size_t len)
{
    motorcal_result_t r;
    motorcal_result(axis, &r);
    int n = snprintf(out, len,
        "{\"valid\":%s,\"steps_per_deg\":%.4f,\"steps_per_deg_coarse\":%.4f,"
        "\"max_step_hz\":%.0f,\"max_speed_dps\":%.2f,\"dir_sign\":%d,"
        "\"revolutions\":%u,\"refine_steps\":%ld,\"compensation\":%s,"
        "\"has_profile\":%s,\"profile_peak_deg\":%.3f,\"profile_rms_deg\":%.3f,"
        "\"profile_deg\":[",
        r.valid ? "true" : "false", (double)r.steps_per_deg, (double)r.steps_per_deg_coarse,
        (double)r.max_step_hz, (double)r.max_speed_dps, r.dir_sign,
        (unsigned)r.revolutions, (long)r.refine_steps,
        motorcal_compensation_enabled(axis) ? "true" : "false",
        r.has_profile ? "true" : "false", (double)r.profile_peak_deg, (double)r.profile_rms_deg);
    for (int i = 0; i < MOTORCAL_PROFILE_BINS && n > 0 && (size_t)n < len; i++) {
        n += snprintf(out + n, len - (size_t)n, "%s%.3f", i ? "," : "",
                      r.has_profile ? (double)r.profile_deg[i] : 0.0);
    }
    if (n > 0 && (size_t)n < len) n += snprintf(out + n, len - (size_t)n, "]}");
    return n;
}

/*
 * GET /motor/calibration — the run in flight (or the last one) and both
 * axes' stored results: steps/deg, speed ceiling, handedness, the deviation
 * profile and whether it is applied.
 */
esp_err_t handler_motor_calibration(httpd_req_t *req)
{
    const size_t len = 3072;
    char *buf = malloc(len);
    if (!buf) return send_json(req, "{\"status\":\"error\",\"message\":\"no memory\"}", 500);

    stepper_axis_t axis;
    motorcal_phase_t phase;
    float progress, speed;
    char msg[96];
    motorcal_progress(&axis, &phase, &progress, &speed, msg, sizeof(msg));

    int n = snprintf(buf, len,
        "{\"run\":{\"active\":%s,\"axis\":\"%s\",\"phase\":\"%s\","
        "\"progress\":%.3f,\"speed_dps\":%.2f,\"message\":\"%s\"},\"az\":",
        motorcal_active() ? "true" : "false", axis == STEPPER_AZ ? "az" : "el",
        motorcal_phase_name(phase), (double)progress, (double)speed, msg);
    n += motor_axis_json(STEPPER_AZ, buf + n, len - (size_t)n);
    n += snprintf(buf + n, len - (size_t)n, ",\"el\":");
    n += motor_axis_json(STEPPER_EL, buf + n, len - (size_t)n);
    snprintf(buf + n, len - (size_t)n, "}");

    esp_err_t ret = send_json(req, buf, 200);
    free(buf);
    return ret;
}

/*
 * POST /motor/calibration {"axis":"az"|"el","steps_per_deg":89.7,"dir_sign":-1}
 *
 * Writes an axis's step ratio and/or handedness by hand (either key may be
 * left out), for a driver or wiring change with the arm on, where the
 * full-turn run of POST /motor/calibrate cannot be made. The speed ceiling and
 * the deviation profile are kept.
 */
esp_err_t handler_motor_calibration_set(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[128];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[4] = {0};
    stepper_axis_t axis;
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)) || !axis_from(axis_str, &axis))
        return send_json(req, "{\"status\":\"error\",\"message\":\"axis must be az or el\"}", 400);

    float spd = 0.0f, sign_f = 0.0f;
    bool has_spd  = json_float(body, "steps_per_deg", &spd);
    bool has_sign = json_float(body, "dir_sign", &sign_f);
    /* Written as "not inside" so a NaN from the parser is rejected too. */
    if (has_spd && !(spd >= MOTORCAL_MANUAL_SPD_MIN && spd <= MOTORCAL_MANUAL_SPD_MAX))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"steps_per_deg must be 1..2000\"}", 400);
    if (has_sign && sign_f != 1.0f && sign_f != -1.0f)
        return send_json(req, "{\"status\":\"error\",\"message\":\"dir_sign must be 1 or -1\"}", 400);
    if (!has_spd && !has_sign)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"provide steps_per_deg and/or dir_sign\"}", 400);

    motion_state_t st = motion_get_state();
    if (st == MOTION_MOVING || st == MOTION_SPINNING || motorcal_active())
        return send_json(req, "{\"status\":\"busy\"}", 409);

    esp_err_t err = motorcal_set_manual(axis, has_spd ? spd : 0.0f,
                                        has_sign ? (sign_f < 0.0f ? -1 : 1) : 0);
    if (err == ESP_ERR_INVALID_STATE) return send_json(req, "{\"status\":\"busy\"}", 409);
    if (err != ESP_OK)
        return send_json(req, "{\"status\":\"error\",\"message\":\"not stored\"}", 500);

    motorcal_result_t r;
    motorcal_result(axis, &r);
    char resp[128];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"axis\":\"%s\",\"steps_per_deg\":%.4f,\"dir_sign\":%d}",
             axis_str, (double)r.steps_per_deg, r.dir_sign);
    LOGX_EMIT_I(TAG, "POST /motor/calibration %s → %.4f steps/deg, dir_sign=%d",
                axis_str, (double)r.steps_per_deg, r.dir_sign);
    return send_json(req, resp, 200);
}

/* POST /motor/compensation {"axis":"az"|"el","enabled":true|false} */
esp_err_t handler_motor_compensation(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[64];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[4] = {0};
    stepper_axis_t axis;
    bool en;
    if (!json_str(body, "axis", axis_str, sizeof(axis_str)) || !axis_from(axis_str, &axis) ||
        !json_bool(body, "enabled", &en))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"axis (az|el) and enabled (bool) required\"}", 400);

    motorcal_set_compensation(axis, en);
    char resp[80];
    snprintf(resp, sizeof(resp), "{\"status\":\"ok\",\"axis\":\"%s\",\"enabled\":%s}",
             axis_str, en ? "true" : "false");
    return send_json(req, resp, 200);
}

/* ── GET /test/encoder ──────────────────────────────────────────────────── */

/*
 * One axis as JSON: whether the sensor answers, its raw 12-bit angle, the
 * magnet field (detected / too weak / too strong, AGC, magnitude) and the bus
 * line levels found at boot. Everything a wiring or magnet problem needs,
 * without a serial cable.
 */
static void encoder_axis_json(enc_axis_t axis, const char *name, char *out, size_t len)
{
    int sda, scl, pu;
    encoder_line_levels(axis, &sda, &scl, &pu);

    char angle[64];
    uint16_t raw;
    bool ok = encoder_read_raw(axis, &raw) == ESP_OK;
    if (ok) {
        snprintf(angle, sizeof(angle), "\"raw\":%u,\"angle_deg\":%.3f,",
                 raw, (double)raw * (360.0 / 4096.0));
    } else {
        angle[0] = '\0';
    }

    char magnet[160];
    enc_magnet_t m;
    if (encoder_read_magnet(axis, &m) == ESP_OK) {
        snprintf(magnet, sizeof(magnet),
                 "\"magnet_missing\":%d,\"magnet_weak\":%d,\"magnet_strong\":%d,"
                 "\"agc\":%u,\"magnitude\":%u,",
                 !m.detected, m.too_weak, m.too_strong, m.agc, m.magnitude);
    } else {
        magnet[0] = '\0';
    }

    snprintf(out, len,
             "\"%s\":{\"ok\":%s,%s%s\"lines\":{\"sda\":%d,\"scl\":%d,\"external_pullups\":%d}}",
             name, ok ? "true" : "false", angle, magnet, sda, scl, pu);
    if (!ok) ESP_LOGW(TAG, "encoder %s: read failed", name);
}

esp_err_t handler_test_encoder(httpd_req_t *req)
{
    char az[300], el[300], buf[640];
    encoder_axis_json(ENC_AZ, "azimuth", az, sizeof(az));
    encoder_axis_json(ENC_EL, "elevation", el, sizeof(el));
    snprintf(buf, sizeof(buf), "{%s,%s}", az, el);
    return send_json(req, buf, 200);
}

/* ── POST /test/jog ─────────────────────────────────────────────────────── */

esp_err_t handler_test_jog(httpd_req_t *req)
{
    if (lease_denied(req)) return ESP_OK;

    char body[128];
    if (read_body(req, body, sizeof(body)) < 0)
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char axis_str[4] = {0};
    char dir_str[8]  = "cw";
    uint32_t steps = 0, step_hz = 200;

    if (!json_str(body, "axis", axis_str, sizeof(axis_str)) || !json_uint(body, "steps", &steps))
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"axis and steps required\"}", 400);

    json_str(body,  "dir",     dir_str, sizeof(dir_str));
    json_uint(body, "step_hz", &step_hz);

    stepper_axis_t axis;
    if      (strcmp(axis_str, "az") == 0) axis = STEPPER_AZ;
    else if (strcmp(axis_str, "el") == 0) axis = STEPPER_EL;
    else return send_json(req,
            "{\"status\":\"error\",\"message\":\"axis must be az or el\"}", 400);

    if (steps == 0 || steps > 100000)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"steps must be 1-100000\"}", 400);

    if (step_hz == 0 || step_hz > 5000) step_hz = 200;

    stepper_dir_t dir = (strcmp(dir_str, "ccw") == 0) ? DIR_CCW : DIR_CW;

    LOGX_EMIT_I(TAG, "jog: axis=%s steps=%lu dir=%s hz=%lu (submit)",
                axis_str, (unsigned long)steps, dir_str, (unsigned long)step_hz);

    /*
     * Async-submit via motion_runner. The runner task executes the blocking
     * stepper_wait() so httpd stays free for /state polls + other requests.
     * Returning 202 + task_id immediately makes the long-running test/jog
     * behave like /move and /calibrate/spr auto (UI awaits via polling).
     */
    mr_cmd_t cmd = {
        .kind = MR_KIND_JOG,
        .u.jog = {
            .axis    = axis,
            .steps   = steps,
            .step_hz = step_hz,
            .dir     = dir,
        },
    };
    uint32_t task_id = motion_runner_submit(&cmd);
    if (task_id == 0)
        return send_json(req, "{\"status\":\"busy\"}", 409);

    char resp[96];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"accepted\",\"task_id\":%lu}",
             (unsigned long)task_id);
    return send_json(req, resp, 202);
}

/* ── POST /control/claim, POST /control/release ─────────────────────────── */

/* Lease time when a claim names none. */
#define CONTROL_TTL_DEFAULT_S 30

/* The owner whose claim was last logged; cleared by a release. */
static char s_logged_owner[LEASE_OWNER_MAX + 1];

/* An optional true/false: left alone when the key is absent, false (the
 * return value) only when it is there and is neither. */
static bool opt_bool(const char *body, const char *key, bool *out)
{
    const char *v = json_value(body, key);
    if (!v) return true;
    if (strncmp(v, "true", 4) == 0)  { *out = true;  return true; }
    if (strncmp(v, "false", 5) == 0) { *out = false; return true; }
    return false;
}

/*
 * POST /control/claim {"owner":"<id>","label":"<name>","ttl_s":5..120,"force":false}
 *
 * Take the control lease, or renew it — the holder claims again before ttl_s
 * runs out, that is its heartbeat. 200 with the lease when it is the
 * caller's now; 409 "held" with the holder's when someone else has it and
 * `force` is not set.
 */
esp_err_t handler_control_claim(httpd_req_t *req)
{
    char body[512];
    if (read_body(req, body, sizeof(body)) < 0 || !json_is_object(body))
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char owner[LEASE_OWNER_MAX + 1], label[LEASE_LABEL_BYTES + 1] = "";
    uint32_t ttl_s = CONTROL_TTL_DEFAULT_S;
    bool force = false;

    bool ok = json_str_decoded(body, "owner", owner, sizeof(owner)) > 0;
    /* label, ttl_s and force may be left out; present, they must be right. */
    if (json_value(body, "label") && json_str_decoded(body, "label", label, sizeof(label)) < 0)
        ok = false;
    /* ttl_s: a whole number and nothing else — not 5.9, not 1e2. */
    const char *v = json_value(body, "ttl_s");
    if (v) {
        char *end = (char *)v;
        unsigned long t = (*v >= '0' && *v <= '9') ? strtoul(v, &end, 10) : 0;
        if (end == v || !(json_ws(*end) || *end == ',' || *end == '}') || t > LEASE_TTL_MAX_S)
            ok = false;
        else
            ttl_s = (uint32_t)t;
    }
    if (!opt_bool(body, "force", &force)) ok = false;

    lease_info_t lease;
    lease_result_t r = ok ? control_claim(owner, label, ttl_s, force, &lease) : LEASE_BAD_ARG;
    if (r == LEASE_BAD_ARG)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"owner (1-32 ASCII characters, no spaces) required; "
            "label up to 32 characters; ttl_s 5..120; force true or false\"}", 400);
    if (r == LEASE_HELD)
        return send_lease(req, "held", &lease, 409);

    /* Renewals come every few seconds: only a change of hands is worth a line. */
    if (strcmp(s_logged_owner, lease.owner) != 0) {
        strlcpy(s_logged_owner, lease.owner, sizeof(s_logged_owner));
        LOGX_EMIT_I(TAG, "POST /control/claim → \"%s\" has control%s", lease.owner,
                    force ? " (forced)" : "");
    }
    return send_lease(req, "ok", &lease, 200);
}

/*
 * POST /control/release {"owner":"<id>","force":false}
 *
 * Give the lease up. 200 when the caller held it or nobody did; 409 "held"
 * when someone else does, unless `force`. Nothing is switched off: that is
 * for a lease that runs out.
 */
esp_err_t handler_control_release(httpd_req_t *req)
{
    char body[512];
    if (read_body(req, body, sizeof(body)) < 0 || !json_is_object(body))
        return send_json(req, "{\"status\":\"error\",\"message\":\"bad body\"}", 400);

    char owner[LEASE_OWNER_MAX + 1];
    bool force = false;
    bool ok = json_str_decoded(body, "owner", owner, sizeof(owner)) > 0;
    if (!opt_bool(body, "force", &force)) ok = false;

    lease_info_t lease;
    lease_result_t r = ok ? control_release(owner, force, &lease) : LEASE_BAD_ARG;
    if (r == LEASE_BAD_ARG)
        return send_json(req,
            "{\"status\":\"error\",\"message\":\"owner (1-32 ASCII characters, no spaces) required; "
            "force true or false\"}", 400);
    if (r == LEASE_HELD)
        return send_lease(req, "held", &lease, 409);

    s_logged_owner[0] = '\0';
    LOGX_EMIT_I(TAG, "POST /control/release by \"%s\"%s", owner, force ? " (forced)" : "");
    return send_json(req, "{\"status\":\"ok\"}", 200);
}

/* ── POST /stop ─────────────────────────────────────────────────────────── */

/* How long /stop waits for the runner to let go of the task it stopped. */
#define STOP_WAIT_MS 1000

/*
 * POST /stop — stop everything that moves: both spins, the move or jog in
 * flight (or still queued), a running motor calibration. Never refused, lease
 * or not, and it needs no body. The drivers keep their enable state, the
 * lights and the laser are not touched.
 *
 * It answers once the runner has let go of what it stopped, so `idle: true`
 * means the next /move is accepted.
 */
esp_err_t handler_stop(httpd_req_t *req)
{
    char body[16];
    read_body(req, body, sizeof(body));   /* body ignored */

    bool spin_az = motion_spinning_az(), spin_el = motion_spinning_el();
    motion_spin_stop(true, true);

    /* A calibration runs on the runner too, so this covers all three kinds. */
    mr_kind_t kind = motion_runner_cancel(STOP_WAIT_MS);
    bool idle = !motion_runner_busy();

    /* A task that reached its own end in the same instant was not stopped by
     * this request: say so only if it really ended as cancelled. */
    if (kind != MR_KIND_NONE && idle) {
        mr_snapshot_t snap;
        motion_runner_snapshot(&snap);
        if (snap.status != MR_STATUS_CANCELLED) kind = MR_KIND_NONE;
    }

    char resp[176];
    snprintf(resp, sizeof(resp),
             "{\"status\":\"ok\",\"stopped\":{\"move\":%s,\"jog\":%s,\"spin_az\":%s,"
             "\"spin_el\":%s,\"motor_calibration\":%s},\"idle\":%s}",
             kind == MR_KIND_MOVE ? "true" : "false",
             kind == MR_KIND_JOG ? "true" : "false",
             spin_az ? "true" : "false", spin_el ? "true" : "false",
             kind == MR_KIND_MOTOR_CAL ? "true" : "false",
             idle ? "true" : "false");
    LOGX_EMIT_W(TAG, "POST /stop → %s%s%s%s", spin_az ? "spin AZ " : "", spin_el ? "spin EL " : "",
                kind != MR_KIND_NONE ? motion_runner_kind_str(kind) : "",
                (spin_az || spin_el || kind != MR_KIND_NONE) ? "" : "nothing was moving");
    return send_json(req, resp, 200);
}
