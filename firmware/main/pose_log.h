#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/**
 * Pose log — where the machine was, and exactly when, for GET /poses.
 *
 * A laser sweep films the turning table at 30 fps and needs, for every frame,
 * the table and arm angles at the moment the frame was exposed. The phone
 * cannot ask for that moment: by the time a request reaches the rig the frame
 * is long gone. So the rig keeps a record instead. A sampler reads both
 * encoders at a fixed rate and stores each reading with the ESP time it was
 * taken at; the phone collects the record every ~100 ms and, having tied the
 * two clocks together (docs/SWEEP.md, "Clocks"), looks up any instant it
 * likes. A sample's time is that of its own reads, never that of the request
 * that fetched it, so jitter in the sampler or the network costs nothing.
 *
 * Next to the samples the log keeps the rig's events — the laser, the light
 * and the spins switching — each with the microsecond the output switched at.
 * Processing checks its clock fit against them: the first frame with a laser
 * line must fall just after the laser came on.
 *
 * This file is the ring, the event list, the query and the JSON only — plain
 * C, the time passed in, no locking — so it runs in host tests as it is
 * (host_tests/pose_log_test.c). pose_sampler.h wraps it for the firmware:
 * the sampler task, the lock, the hooks on the outputs.
 */

/* `max` of GET /poses when the query has none, and its upper bound. */
#define POSE_MAX_DEFAULT    256

/* Events kept: the reply carries all of them, the caller deduplicates. */
#define POSE_EVENTS_LEN     32

/* A sample's flags (SWEEP.md). */
#define POSE_F_LASER        0x01    /* laser on                     */
#define POSE_F_SPIN_AZ      0x02    /* AZ in continuous spin         */
#define POSE_F_SPIN_EL      0x04    /* EL in continuous spin         */
#define POSE_F_MOTORS       0x08    /* stepper drivers energised     */
#define POSE_F_RUNNER       0x10    /* a move or a jog is running    */

/* What an event is about; its value is 0/1, or the light_mode_t for a light. */
typedef enum {
    POSE_EV_LASER = 0,
    POSE_EV_LIGHT,      /* 0 off, 1 cross, 2 parallel, 3 neutral (light_mode_t) */
    POSE_EV_SPIN_AZ,
    POSE_EV_SPIN_EL,
    POSE_EV_KIND_COUNT,
} pose_event_kind_t;

/** One sample as the log hands it out. */
typedef struct {
    uint64_t seq;           /* given by pose_ring_push; ignored when pushing */
    int64_t  t_us;          /* ESP time, µs, in the middle of the two encoder reads */
    int32_t  az_mdeg;       /* user angles in millidegrees: the reply's 3 decimals */
    int32_t  el_mdeg;
    int32_t  az_steps;      /* stepper_position() of each axis */
    int32_t  el_steps;
    uint8_t  flags;         /* POSE_F_* */
} pose_sample_t;

/*
 * One stored sample, 24 bytes — 24 KB for the default 1024 slots, which is
 * the larger part of what the log costs on a chip without PSRAM. The time
 * keeps 48 of its 64 bits (2^48 µs is 8.9 years of uptime); the angles are
 * kept to the millidegree the reply prints, as integers, so the reply is
 * formatted without floating point. The sequence number is not stored: it
 * follows from the slot's place in the ring.
 */
typedef struct {
    uint32_t t_lo;          /* ESP time, bits 0..31  */
    uint16_t t_hi;          /* ESP time, bits 32..47 */
    uint8_t  flags;
    uint8_t  reserved;
    int32_t  az_mdeg;
    int32_t  el_mdeg;
    int32_t  az_steps;
    int32_t  el_steps;
} pose_slot_t;

/**
 * The ring. Sequence numbers count every sample ever pushed, from 0 at boot,
 * and are never reused; the ring holds the newest `len` of them. Nothing is
 * ever taken out except by being overwritten, so once a sample is in, the
 * ring is never empty again until the next boot.
 */
typedef struct {
    pose_slot_t *slots;
    uint32_t     len;
    uint32_t     count;     /* slots that hold a sample, at most len */
    uint32_t     head;      /* slot the next push writes             */
    uint64_t     next_seq;  /* sequence number the next push gets    */
} pose_ring_t;

typedef struct {
    int64_t t_us;           /* ESP time the output switched at */
    uint8_t kind;           /* pose_event_kind_t */
    uint8_t value;
} pose_event_t;

/** The last POSE_EVENTS_LEN events, in the order they were pushed. */
typedef struct {
    pose_event_t ev[POSE_EVENTS_LEN];
    uint32_t     count;
    uint32_t     next;      /* index the next push writes */
} pose_events_t;

/** A GET /poses query. */
typedef struct {
    bool     has_after;     /* false: start from the oldest sample held */
    uint64_t after;         /* the last sequence number the caller holds */
    uint32_t max;           /* samples in the reply, at most; 0 = clock exchange only */
} pose_query_t;

/** Set up an empty ring over `len` slots (len >= 1). */
void pose_ring_init(pose_ring_t *r, pose_slot_t *slots, uint32_t len);

/** Store a sample (its `seq` is ignored), overwriting the oldest when full. Returns its sequence number. */
uint64_t pose_ring_push(pose_ring_t *r, const pose_sample_t *s);

/**
 * Oldest and newest sequence numbers held. An empty ring — only before the
 * first sample after boot — reads first = 0, last = -1, so a caller still
 * holding samples from before a reboot sees last < after, as for any reboot.
 */
void pose_ring_span(const pose_ring_t *r, int64_t *first, int64_t *last);

/**
 * Copy up to `n` samples, oldest first, starting with sequence number `from`.
 * Returns how many were copied: fewer than `n` when the ring ends first, 0
 * when `from` is not held (overwritten already, or not taken yet).
 */
uint32_t pose_ring_copy(const pose_ring_t *r, uint64_t from, pose_sample_t *out, uint32_t n);

/**
 * The start of a reply in one step: pose_ring_span, pose_select and the first
 * pose_ring_copy of up to `n` samples, for a caller that takes the lock once
 * around it. Done in separate steps, a push between the span and the copy
 * could overwrite the very sample the reply was to start with — the oldest,
 * for a caller that is behind — and the reply would carry none. Together, the
 * span the reply reports and the samples it begins with belong to one moment.
 *
 * Sets the span, `*from` to the sequence number after the samples copied (the
 * next to copy), and `*left` to how many more the reply carries. Returns how
 * many were copied.
 */
uint32_t pose_ring_begin(const pose_ring_t *r, const pose_query_t *q,
                         int64_t *first, int64_t *last, uint64_t *from, uint32_t *left,
                         pose_sample_t *out, uint32_t n);

/*
 * The sampler's manners on the shared encoder bus (pose_sampler.c), so that
 * it can never own the bus for more than a small part of the time, whatever
 * the bus is doing — without paying for the odd slow pair.
 *
 *   - A reading that was no use — a read failed, or the pair took longer than
 *     the sampler accepts — costs a rest of POSE_REST_FACTOR times as long as
 *     it held the bus: a pair that spent 90 ms in the driver's retries,
 *     succeeding in the end or not, is followed by 0.9 s off the bus. From
 *     the second in a row the rest is at least a backoff that
 *     doubles from POSE_BACKOFF_FIRST_MS to POSE_BACKOFF_MAX_MS, so a run of
 *     quick failures is not retried at full rate. Over such readings the
 *     sampler holds the bus at most 1/11 of the time.
 *   - A reading that was kept costs no rest by itself. Each is allowed
 *     1/POSE_SHARE_DIV of the tick period on the bus; what it holds beyond
 *     that is a debt the quicker ones pay back. Only past POSE_DEBT_MAX_US
 *     does the sampler rest — POSE_SHARE_DIV times the debt, the time in
 *     which the allowance pays it off. An odd slow pair, even two at the
 *     limit, costs nothing; a bus that stays slow gets at most a
 *     1/POSE_SHARE_DIV share (half), plus one debt's worth of burst. Half, not
 *     a quarter: at 200 Hz a quarter is 1.25 ms a pair, about what a pair
 *     costs, and under a scan's network load it costs more — a quarter made
 *     the sampler pause ~110 ms every ~0.8 s through a whole scan (rig,
 *     2026-11-19: 172 samples/s while spinning). The other readers wait at
 *     most one pair for the bus either way.
 *
 * A kept reading ends a run of bad ones; a busy bus (nothing read) neither
 * ends nor extends it and costs nothing.
 */
#define POSE_REST_FACTOR        10
#define POSE_BACKOFF_FIRST_MS   10
#define POSE_BACKOFF_MAX_MS     1000
#define POSE_SHARE_DIV          2
#define POSE_DEBT_MAX_US        25000

typedef enum {
    POSE_READ_OK,       /* read, quick enough to keep              */
    POSE_READ_BUSY,     /* the bus was taken: nothing read         */
    POSE_READ_SLOW,     /* read, but the pair took too long: dropped */
    POSE_READ_FAILED,   /* a read failed                           */
} pose_read_t;

typedef struct {
    uint32_t bad_run;       /* slow or failed readings in a row        */
    uint32_t backoff_ms;    /* the doubling part, 0 while none         */
    uint32_t debt_us;       /* kept readings' bus time over allowance  */
} pose_backoff_t;

/**
 * Account for one reading that held the bus `held_us`, the sampler ticking
 * every `period_us`; returns how many ms to rest before the next one (0:
 * none). A zeroed pose_backoff_t is the starting state.
 */
uint32_t pose_backoff_step(pose_backoff_t *b, pose_read_t r, uint32_t held_us, uint32_t period_us);

/*
 * What the sampler has been doing, for the `stats` of every GET /poses reply:
 * the phone sees why the log is thin without a serial console. Counts are
 * since boot. The windows are how long readings held the bus (busy ones hold
 * nothing): the last one, and the longest in the last 5 to 10 s — two 5 s
 * buckets, the current one and the one before.
 */
#define POSE_STATS_BUCKET_US    5000000

typedef struct {
    uint32_t ok, slow, failed, busy;    /* readings by outcome          */
    uint32_t win_last_us;
    uint32_t win_max_cur_us;            /* longest in the current bucket */
    uint32_t win_max_prev_us;           /* ... and in the one before     */
    int64_t  bucket_start_us;
    uint64_t rest_ms_total;             /* time spent resting            */
} pose_stats_t;

/** Count one reading made at `now_us`, which held the bus `held_us` and was followed by `rest_ms`. */
void pose_stats_note(pose_stats_t *st, pose_read_t r, uint32_t held_us, uint32_t rest_ms, int64_t now_us);

/** The longest window of the last 5 to 10 s. */
uint32_t pose_stats_win_max(const pose_stats_t *st);

/** Record an event; the oldest goes when POSE_EVENTS_LEN are held. */
void pose_events_push(pose_events_t *e, int64_t t_us, pose_event_kind_t kind, uint8_t value);

/**
 * Copy the events held into `out` (room for POSE_EVENTS_LEN), oldest first
 * by time — two tasks can push in the other order than their outputs
 * switched. Returns how many.
 */
uint32_t pose_events_copy(const pose_events_t *e, pose_event_t *out);

/** "laser", "light", "spin_az", "spin_el" — the `what` of the reply. */
const char *pose_event_name(pose_event_kind_t kind);

/**
 * Parse the query string of GET /poses (the part after `?`, NULL or "" for
 * none): `after` and `max`, each a non-negative decimal integer. `max` above
 * POSE_MAX_DEFAULT is capped to it. Other keys are ignored. False when
 * `after` or `max` is present without a valid value.
 */
bool pose_query_parse(const char *query, pose_query_t *q);

/**
 * Which samples a reply carries, given the ring's span: returns how many and
 * sets `*from` to the first one. Starts after `after` — or at the oldest
 * held, when `after` is absent or older than that (the gap the caller
 * records) — and returns 0 when the caller holds the newest already, when
 * `after` is beyond the newest (the rig rebooted since), or for max = 0.
 */
uint32_t pose_select(int64_t first, int64_t last, const pose_query_t *q, uint64_t *from);

/*
 * The reply, in pieces small enough to be sent as they are made (a full
 * reply of 256 samples is ~16 KB, too much to build on the chip in one
 * buffer):
 *
 *   head  {"t2_us":N,"hz":N,"first":N,"last":N,"s":[
 *   sample [seq,t_us,az_deg,el_deg,az_steps,el_steps,flags]   (comma-led after the first)
 *   mid   ],"ev":[
 *   event [t_us,"what",value]                                (comma-led after the first)
 *   stats ],"stats":{"ok":N,"slow":N,"failed":N,"busy":N,"win_last_us":N,"win_max_us":N,"rest_ms_total":N}
 *   tail  ,"boot":N,"t3_us":N}
 *
 * Each writes at most its *_MAX bytes including the terminating NUL — give
 * it at least that much room — and returns the length written.
 */
#define POSE_JSON_HEAD_MAX      128
#define POSE_JSON_SAMPLE_MAX    104
#define POSE_JSON_MID_MAX       16
#define POSE_JSON_EVENT_MAX     48
#define POSE_JSON_STATS_MAX     200
#define POSE_JSON_TAIL_MAX      64

size_t pose_json_head(char *buf, size_t len, int64_t t2_us, uint32_t hz, int64_t first, int64_t last);
size_t pose_json_sample(char *buf, size_t len, const pose_sample_t *s, bool first_item);
size_t pose_json_mid(char *buf, size_t len);
size_t pose_json_event(char *buf, size_t len, const pose_event_t *e, bool first_item);
size_t pose_json_stats(char *buf, size_t len, const pose_stats_t *st);
size_t pose_json_tail(char *buf, size_t len, uint32_t boot, int64_t t3_us);
