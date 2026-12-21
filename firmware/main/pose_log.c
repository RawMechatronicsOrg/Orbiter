#include "pose_log.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* ── Ring ───────────────────────────────────────────────────────────────── */

void pose_ring_init(pose_ring_t *r, pose_slot_t *slots, uint32_t len)
{
    memset(r, 0, sizeof(*r));
    r->slots = slots;
    r->len   = len;
}

uint64_t pose_ring_push(pose_ring_t *r, const pose_sample_t *s)
{
    pose_slot_t *d = &r->slots[r->head];
    uint64_t t = (uint64_t)s->t_us;
    d->t_lo     = (uint32_t)t;
    d->t_hi     = (uint16_t)(t >> 32);
    d->flags    = s->flags;
    d->reserved = 0;
    d->az_mdeg  = s->az_mdeg;
    d->el_mdeg  = s->el_mdeg;
    d->az_steps = s->az_steps;
    d->el_steps = s->el_steps;

    if (++r->head == r->len) r->head = 0;
    if (r->count < r->len) r->count++;
    return r->next_seq++;
}

void pose_ring_span(const pose_ring_t *r, int64_t *first, int64_t *last)
{
    *first = (int64_t)(r->next_seq - r->count);
    *last  = (int64_t)r->next_seq - 1;
}

uint32_t pose_ring_copy(const pose_ring_t *r, uint64_t from, pose_sample_t *out, uint32_t n)
{
    uint64_t first = r->next_seq - r->count;
    if (from < first || from >= r->next_seq) return 0;

    /* `back` samples behind the head, at most `count`: plain 32-bit index
     * arithmetic, no 64-bit modulo per sample. */
    uint32_t back = (uint32_t)(r->next_seq - from);
    if (n > back) n = back;
    uint32_t i = (r->head + r->len - back) % r->len;

    for (uint32_t k = 0; k < n; k++) {
        const pose_slot_t *s = &r->slots[i];
        out[k].seq      = from + k;
        out[k].t_us     = (int64_t)(((uint64_t)s->t_hi << 32) | s->t_lo);
        out[k].az_mdeg  = s->az_mdeg;
        out[k].el_mdeg  = s->el_mdeg;
        out[k].az_steps = s->az_steps;
        out[k].el_steps = s->el_steps;
        out[k].flags    = s->flags;
        if (++i == r->len) i = 0;
    }
    return n;
}

uint32_t pose_ring_begin(const pose_ring_t *r, const pose_query_t *q,
                         int64_t *first, int64_t *last, uint64_t *from, uint32_t *left,
                         pose_sample_t *out, uint32_t n)
{
    pose_ring_span(r, first, last);
    uint32_t want = pose_select(*first, *last, q, from);
    uint32_t got  = pose_ring_copy(r, *from, out, (want < n) ? want : n);
    *from += got;
    *left  = want - got;
    return got;
}

/* ── Backoff ────────────────────────────────────────────────────────────── */

uint32_t pose_backoff_step(pose_backoff_t *b, pose_read_t r, uint32_t held_us, uint32_t period_us)
{
    if (r == POSE_READ_BUSY) return 0;

    if (r == POSE_READ_OK) {
        b->bad_run    = 0;
        b->backoff_ms = 0;
        uint32_t allow = period_us / POSE_SHARE_DIV;
        uint64_t debt  = (uint64_t)b->debt_us + held_us;
        b->debt_us = (debt > allow) ? (uint32_t)(debt - allow) : 0;
        if (b->debt_us <= POSE_DEBT_MAX_US) return 0;
        /* Rest until the allowance has paid the debt off, rounded up to a ms. */
        uint64_t rest = ((uint64_t)b->debt_us * POSE_SHARE_DIV + 999) / 1000;
        b->debt_us = 0;
        return (uint32_t)rest;
    }

    if (++b->bad_run >= 2) {
        b->backoff_ms = b->backoff_ms ? b->backoff_ms * 2 : POSE_BACKOFF_FIRST_MS;
        if (b->backoff_ms > POSE_BACKOFF_MAX_MS) b->backoff_ms = POSE_BACKOFF_MAX_MS;
    }
    /* REST_FACTOR times the hold, rounded up to a whole ms. */
    uint64_t rest = ((uint64_t)held_us * POSE_REST_FACTOR + 999) / 1000;
    if (rest < b->backoff_ms) rest = b->backoff_ms;
    return (rest > UINT32_MAX) ? UINT32_MAX : (uint32_t)rest;
}

/* ── Stats ──────────────────────────────────────────────────────────────── */

void pose_stats_note(pose_stats_t *st, pose_read_t r, uint32_t held_us, uint32_t rest_ms, int64_t now_us)
{
    switch (r) {
        case POSE_READ_OK:     st->ok++;     break;
        case POSE_READ_SLOW:   st->slow++;   break;
        case POSE_READ_FAILED: st->failed++; break;
        default:               st->busy++;   break;
    }
    st->rest_ms_total += rest_ms;
    if (r == POSE_READ_BUSY) return;            /* held nothing */

    int64_t age = now_us - st->bucket_start_us;
    if (age >= POSE_STATS_BUCKET_US) {
        /* The bucket ended: it becomes the previous one — unless a whole
         * bucket went by without a reading, and then the previous is empty. */
        st->win_max_prev_us = (age < 2 * (int64_t)POSE_STATS_BUCKET_US) ? st->win_max_cur_us : 0;
        st->win_max_cur_us  = 0;
        st->bucket_start_us = now_us;
    }
    if (held_us > st->win_max_cur_us) st->win_max_cur_us = held_us;
    st->win_last_us = held_us;
}

uint32_t pose_stats_win_max(const pose_stats_t *st)
{
    return (st->win_max_cur_us > st->win_max_prev_us) ? st->win_max_cur_us : st->win_max_prev_us;
}

/* ── Events ─────────────────────────────────────────────────────────────── */

void pose_events_push(pose_events_t *e, int64_t t_us, pose_event_kind_t kind, uint8_t value)
{
    pose_event_t *d = &e->ev[e->next];
    d->t_us  = t_us;
    d->kind  = (uint8_t)kind;
    d->value = value;
    e->next = (e->next + 1) % POSE_EVENTS_LEN;
    if (e->count < POSE_EVENTS_LEN) e->count++;
}

uint32_t pose_events_copy(const pose_events_t *e, pose_event_t *out)
{
    uint32_t n = e->count;
    uint32_t start = (e->next + POSE_EVENTS_LEN - n) % POSE_EVENTS_LEN;
    for (uint32_t k = 0; k < n; k++) out[k] = e->ev[(start + k) % POSE_EVENTS_LEN];

    /* Pushed in time order nearly always — insertion sort is a single pass
     * then. Stable, so two events of the same microsecond keep their order. */
    for (uint32_t k = 1; k < n; k++) {
        pose_event_t v = out[k];
        uint32_t j = k;
        while (j > 0 && out[j - 1].t_us > v.t_us) { out[j] = out[j - 1]; j--; }
        out[j] = v;
    }
    return n;
}

const char *pose_event_name(pose_event_kind_t kind)
{
    switch (kind) {
        case POSE_EV_LASER:   return "laser";
        case POSE_EV_LIGHT:   return "light";
        case POSE_EV_SPIN_AZ: return "spin_az";
        case POSE_EV_SPIN_EL: return "spin_el";
        default:              return "unknown";
    }
}

/* ── Query ──────────────────────────────────────────────────────────────── */

/* `n` decimal digits at `p`, no sign, no blanks, no overflow. */
static bool parse_u64(const char *p, size_t n, uint64_t *out)
{
    if (n == 0) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] < '0' || p[i] > '9') return false;
        uint64_t d = (uint64_t)(p[i] - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

bool pose_query_parse(const char *query, pose_query_t *q)
{
    q->has_after = false;
    q->after     = 0;
    q->max       = POSE_MAX_DEFAULT;
    if (!query) return true;

    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t n = amp ? (size_t)(amp - p) : strlen(p);
        const char *eq = memchr(p, '=', n);
        size_t klen = eq ? (size_t)(eq - p) : n;
        const char *v = eq ? eq + 1 : p + n;
        size_t vlen = eq ? n - klen - 1 : 0;

        bool is_after = klen == 5 && memcmp(p, "after", 5) == 0;
        bool is_max   = klen == 3 && memcmp(p, "max", 3) == 0;
        if (is_after || is_max) {
            uint64_t x;
            if (!parse_u64(v, vlen, &x)) return false;    /* also a key with no '=' */
            if (is_after) {
                q->has_after = true;
                q->after     = x;
            } else {
                q->max = (x > POSE_MAX_DEFAULT) ? POSE_MAX_DEFAULT : (uint32_t)x;
            }
        }
        p += n;
        if (*p == '&') p++;
    }
    return true;
}

uint32_t pose_select(int64_t first, int64_t last, const pose_query_t *q, uint64_t *from)
{
    *from = 0;
    if (q->max == 0 || last < 0 || last < first) return 0;

    uint64_t start = (uint64_t)first;
    if (q->has_after) {
        if (q->after >= (uint64_t)last) return 0;
        if (q->after + 1 > start) start = q->after + 1;
    }
    uint64_t avail = (uint64_t)last - start + 1;
    *from = start;
    return (avail < q->max) ? (uint32_t)avail : q->max;
}

/* ── JSON ───────────────────────────────────────────────────────────────── */

/* snprintf's count, held to what actually went into `len` bytes. */
static size_t put(int n, size_t len)
{
    if (n < 0 || len == 0) return 0;
    return ((size_t)n < len) ? (size_t)n : len - 1;
}

/* Millidegrees as degrees with three decimals, sign and all: -0.500, 182.371. */
static void mdeg_parts(int32_t mdeg, const char **sign, uint32_t *whole, uint32_t *frac)
{
    uint32_t a = (mdeg < 0) ? (uint32_t)(-(int64_t)mdeg) : (uint32_t)mdeg;
    *sign  = (mdeg < 0) ? "-" : "";
    *whole = a / 1000;
    *frac  = a % 1000;
}

size_t pose_json_head(char *buf, size_t len, int64_t t2_us, uint32_t hz, int64_t first, int64_t last)
{
    return put(snprintf(buf, len,
                        "{\"t2_us\":%" PRId64 ",\"hz\":%" PRIu32 ",\"first\":%" PRId64
                        ",\"last\":%" PRId64 ",\"s\":[",
                        t2_us, hz, first, last), len);
}

size_t pose_json_sample(char *buf, size_t len, const pose_sample_t *s, bool first_item)
{
    const char *az_sign, *el_sign;
    uint32_t az_w, az_f, el_w, el_f;
    mdeg_parts(s->az_mdeg, &az_sign, &az_w, &az_f);
    mdeg_parts(s->el_mdeg, &el_sign, &el_w, &el_f);
    return put(snprintf(buf, len,
                        "%s[%" PRIu64 ",%" PRId64 ",%s%" PRIu32 ".%03" PRIu32 ",%s%" PRIu32 ".%03" PRIu32
                        ",%" PRId32 ",%" PRId32 ",%u]",
                        first_item ? "" : ",", s->seq, s->t_us,
                        az_sign, az_w, az_f, el_sign, el_w, el_f,
                        s->az_steps, s->el_steps, (unsigned)s->flags), len);
}

size_t pose_json_mid(char *buf, size_t len)
{
    return put(snprintf(buf, len, "],\"ev\":["), len);
}

size_t pose_json_event(char *buf, size_t len, const pose_event_t *e, bool first_item)
{
    return put(snprintf(buf, len, "%s[%" PRId64 ",\"%s\",%u]",
                        first_item ? "" : ",", e->t_us,
                        pose_event_name((pose_event_kind_t)e->kind), (unsigned)e->value), len);
}

size_t pose_json_stats(char *buf, size_t len, const pose_stats_t *st)
{
    return put(snprintf(buf, len,
                        "],\"stats\":{\"ok\":%" PRIu32 ",\"slow\":%" PRIu32 ",\"failed\":%" PRIu32
                        ",\"busy\":%" PRIu32 ",\"win_last_us\":%" PRIu32 ",\"win_max_us\":%" PRIu32
                        ",\"rest_ms_total\":%" PRIu64 "}",
                        st->ok, st->slow, st->failed, st->busy,
                        st->win_last_us, pose_stats_win_max(st), st->rest_ms_total), len);
}

size_t pose_json_tail(char *buf, size_t len, uint32_t boot, int64_t t3_us)
{
    return put(snprintf(buf, len, ",\"boot\":%" PRIu32 ",\"t3_us\":%" PRId64 "}", boot, t3_us), len);
}
