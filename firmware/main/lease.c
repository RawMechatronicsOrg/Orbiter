#include "lease.h"

#include <string.h>

/* Length in bytes of the UTF-8 sequence at s, 0 if it is not a valid one. */
static int utf8_len(const unsigned char *s)
{
    if (s[0] < 0x80) return 1;
    if (s[0] >= 0xC2 && s[0] <= 0xDF)
        return (s[1] & 0xC0) == 0x80 ? 2 : 0;
    if (s[0] >= 0xE0 && s[0] <= 0xEF) {
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
        if (s[0] == 0xE0 && s[1] < 0xA0) return 0;      /* overlong */
        if (s[0] == 0xED && s[1] > 0x9F) return 0;      /* surrogates */
        return 3;
    }
    if (s[0] >= 0xF0 && s[0] <= 0xF4) {
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
        if (s[0] == 0xF0 && s[1] < 0x90) return 0;      /* overlong */
        if (s[0] == 0xF4 && s[1] > 0x8F) return 0;      /* beyond U+10FFFF */
        return 4;
    }
    return 0;
}

bool lease_owner_ok(const char *s)
{
    if (!s) return false;
    int n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x21 || *p > 0x7E) return false;
        if (++n > LEASE_OWNER_MAX) return false;
    }
    return n > 0;
}

bool lease_label_ok(const char *s)
{
    if (!s) return false;
    const unsigned char *p = (const unsigned char *)s;
    int chars = 0;
    while (*p) {
        if (*p < 0x20 || *p == 0x7F) return false;
        /* A sequence cut off by the terminator fails here too: the terminator
         * is not a continuation byte, and nothing past it is read. */
        int n = utf8_len(p);
        if (n == 0) return false;
        p += n;
        if (++chars > LEASE_LABEL_CHARS) return false;
    }
    return true;
}

static bool live(const lease_t *l, int64_t now_ms)
{
    return l->held && now_ms < l->expires_ms;
}

bool lease_expire(lease_t *l, int64_t now_ms)
{
    if (!l->held || now_ms < l->expires_ms) return false;
    memset(l, 0, sizeof(*l));
    return true;
}

void lease_info(const lease_t *l, int64_t now_ms, lease_info_t *info)
{
    memset(info, 0, sizeof(*info));
    if (!live(l, now_ms)) return;
    info->held = true;
    memcpy(info->owner, l->owner, sizeof(info->owner));
    memcpy(info->label, l->label, sizeof(info->label));
    info->expires_in_s = (uint32_t)((l->expires_ms - now_ms + 999) / 1000);
}

lease_result_t lease_claim(lease_t *l, int64_t now_ms, const char *owner, const char *label,
                           uint32_t ttl_s, bool force, lease_info_t *info)
{
    if (!label) label = "";
    if (!lease_owner_ok(owner) || !lease_label_ok(label) ||
        ttl_s < LEASE_TTL_MIN_S || ttl_s > LEASE_TTL_MAX_S) {
        if (info) lease_info(l, now_ms, info);
        return LEASE_BAD_ARG;
    }

    if (live(l, now_ms) && strcmp(l->owner, owner) != 0 && !force) {
        if (info) lease_info(l, now_ms, info);
        return LEASE_HELD;
    }

    /* lease_owner_ok and lease_label_ok bound both strings to the buffers. */
    memset(l, 0, sizeof(*l));
    l->held = true;
    strcpy(l->owner, owner);
    strcpy(l->label, label);
    l->expires_ms = now_ms + (int64_t)ttl_s * 1000;
    if (info) lease_info(l, now_ms, info);
    return LEASE_OK;
}

lease_result_t lease_release(lease_t *l, int64_t now_ms, const char *owner, bool force,
                             lease_info_t *info)
{
    if (!lease_owner_ok(owner)) {
        if (info) lease_info(l, now_ms, info);
        return LEASE_BAD_ARG;
    }
    if (live(l, now_ms) && strcmp(l->owner, owner) != 0 && !force) {
        if (info) lease_info(l, now_ms, info);
        return LEASE_HELD;
    }
    memset(l, 0, sizeof(*l));
    if (info) lease_info(l, now_ms, info);
    return LEASE_OK;
}

bool lease_allows(const lease_t *l, int64_t now_ms, const char *owner)
{
    if (!live(l, now_ms)) return true;
    return owner != NULL && strcmp(l->owner, owner) == 0;
}
