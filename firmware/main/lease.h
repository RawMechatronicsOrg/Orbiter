#pragma once

#include <stdbool.h>
#include <stdint.h>

/**
 * Control lease — which client may change the rig's state right now.
 *
 * Two clients can talk to the rig at once (a phone app, the server with its
 * browser UI). One of them claims the lease and renews it by claiming again;
 * while it is held, requests that move, switch on, store or reboot must name
 * the holder. Stopping and switching off never need it. The lease lives in
 * RAM: a reboot frees it.
 *
 * This file is the state machine only — plain C, the time passed in, no
 * locking — so it runs in host tests as it is. control.h wraps it for the
 * firmware (clock, mutex, expiry timer).
 */

#define LEASE_OWNER_MAX    32                       /* owner: ASCII characters */
#define LEASE_LABEL_CHARS  32                       /* label: characters of UTF-8 */
#define LEASE_LABEL_BYTES  (LEASE_LABEL_CHARS * 4)  /* ... which is at most this many bytes */
#define LEASE_TTL_MIN_S    5
#define LEASE_TTL_MAX_S    120

typedef struct {
    bool    held;
    char    owner[LEASE_OWNER_MAX + 1];
    char    label[LEASE_LABEL_BYTES + 1];
    int64_t expires_ms;
} lease_t;

/* What a reply says about the lease. */
typedef struct {
    bool     held;
    char     owner[LEASE_OWNER_MAX + 1];
    char     label[LEASE_LABEL_BYTES + 1];
    uint32_t expires_in_s;      /* rounded up: never 0 while held */
} lease_info_t;

typedef enum {
    LEASE_OK,
    LEASE_HELD,         /* someone else holds it; the info is theirs */
    LEASE_BAD_ARG,
} lease_result_t;

/**
 * An owner as the lease accepts it: 1 to LEASE_OWNER_MAX printable ASCII
 * characters without spaces (0x21..0x7E).
 *
 * Narrower than a label on purpose. The owner also travels in the
 * X-Orbiter-Owner header and is compared with it byte for byte, and an HTTP
 * header does not carry everything a JSON string can: servers strip leading
 * spaces, browsers send Latin-1 or refuse, other clients refuse non-ASCII
 * outright. An owner the header cannot reproduce would lock its holder out
 * of its own lease.
 */
bool lease_owner_ok(const char *s);

/**
 * A label as the lease accepts it: valid UTF-8, no control characters, at
 * most LEASE_LABEL_CHARS characters; may be empty.
 */
bool lease_label_ok(const char *s);

/**
 * Free the lease if its time has run out. Returns true exactly when that
 * happened — the holder is presumed dead, and the caller acts on it. Call it
 * before any of the functions below; they treat a lease past its time as free
 * all the same.
 */
bool lease_expire(lease_t *l, int64_t now_ms);

/**
 * Take the lease, or renew it when `owner` already holds it (the heartbeat).
 * A lease held by someone else is taken over only with `force`.
 * `info` (may be NULL) gets the lease as it stands after the call.
 */
lease_result_t lease_claim(lease_t *l, int64_t now_ms, const char *owner, const char *label,
                           uint32_t ttl_s, bool force, lease_info_t *info);

/**
 * Give the lease up. LEASE_OK when `owner` held it or nobody did; LEASE_HELD
 * (and the lease kept) when someone else does, unless `force`.
 */
lease_result_t lease_release(lease_t *l, int64_t now_ms, const char *owner, bool force,
                             lease_info_t *info);

/**
 * May a state-changing request from `owner` go ahead? `owner` is the request's
 * X-Orbiter-Owner header, NULL when it has none. Always true while the lease
 * is free.
 */
bool lease_allows(const lease_t *l, int64_t now_ms, const char *owner);

void lease_info(const lease_t *l, int64_t now_ms, lease_info_t *info);
