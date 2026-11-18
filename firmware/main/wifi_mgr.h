#pragma once

#include "esp_err.h"
#include <stdbool.h>

/**
 * Wi-Fi: join a network as a station, or raise the rig's own access point.
 *
 * Station credentials come from NVS (written by POST /wifi); when none are
 * stored, the build-time ones from menuconfig are used. If the station does
 * not get an address — at boot or after losing the network later — within
 * CONFIG_ORBITER_WIFI_MAX_RETRY retries or 30 s, whichever ends first, the
 * rig raises a WPA2 access point named Orbiter-XXXX (the last two bytes of
 * its MAC) and serves the same HTTP API there, so a phone can connect and set
 * the credentials. The access point goes down again once the station is on a
 * network.
 */

#define WIFI_MGR_SSID_MAX   32   /* bytes */
#define WIFI_MGR_PASS_MIN   8    /* WPA2 passphrase, bytes */
#define WIFI_MGR_PASS_MAX   63

typedef enum {
    WIFI_MGR_STATION,   /* on a network as a station; the access point is down */
    WIFI_MGR_AP,        /* the rig's own access point is up */
} wifi_mgr_mode_t;

typedef enum {
    WIFI_MGR_CRED_NONE,     /* no station credentials at all */
    WIFI_MGR_CRED_BUILD,    /* the build-time ones (menuconfig) */
    WIFI_MGR_CRED_STORED,   /* the ones stored in NVS by POST /wifi */
} wifi_mgr_cred_t;

typedef struct {
    wifi_mgr_mode_t mode;
    wifi_mgr_cred_t credentials;
    char station_ssid[WIFI_MGR_SSID_MAX + 1];   /* the network the station joins; "" if none */
    char ap_ssid[WIFI_MGR_SSID_MAX + 1];        /* the rig's own access point name */
    char ip[16];                                /* the rig's address in the current mode */
    bool has_rssi;                              /* station connected: rssi_dbm is valid */
    int  rssi_dbm;
    int  ap_clients;                            /* devices connected to the access point */
} wifi_mgr_status_t;

/**
 * Bring Wi-Fi up. Blocks until the rig is reachable one way or the other: the
 * station has an address, or the access point is up — normally within the
 * 30 s join window. If neither can be had it keeps trying both every 30 s
 * and does not return.
 */
void wifi_mgr_start(void);

wifi_mgr_mode_t wifi_mgr_mode(void);
/** "station" | "ap". */
const char *wifi_mgr_mode_str(wifi_mgr_mode_t mode);
/** "none" | "build" | "stored". */
const char *wifi_mgr_cred_str(wifi_mgr_cred_t cred);

/** True while the station holds an IP address. */
bool wifi_mgr_station_connected(void);

void wifi_mgr_status(wifi_mgr_status_t *out);

/**
 * Store station credentials in NVS; they take effect at the next boot.
 * The SSID is 1..32 bytes; the password is 8..63 bytes without control
 * characters, or empty for an open network.
 *
 * @return ESP_ERR_INVALID_ARG for a bad length, an NVS error if the write fails.
 */
esp_err_t wifi_mgr_store(const char *ssid, const char *password);

/** Erase the stored credentials: the next boot uses the build-time ones again. */
esp_err_t wifi_mgr_forget(void);
