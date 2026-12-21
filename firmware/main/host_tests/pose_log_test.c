/*
 * Host test for ../pose_log.c — the pose log's ring, events, query and JSON,
 * compiled against the firmware source as it is. Not part of the firmware
 * build.
 *
 *   gcc -fsanitize=address,undefined -I.. pose_log_test.c ../pose_log.c -o pose_log_test && ./pose_log_test
 *   cl /fsanitize=address /I.. pose_log_test.c ..\pose_log.c && pose_log_test.exe
 */
#define _CRT_SECURE_NO_WARNINGS     /* MSVC: plain strcpy/strcat are fine in a test */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pose_log.h"

static int fails = 0, checks = 0;
#define CHECK(cond) do { checks++; if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); fails++; } } while (0)
#define CHECK_STR(got, want) do { checks++; if (strcmp((got), (want)) != 0) { \
    printf("FAIL line %d:\n  got  %s\n  want %s\n", __LINE__, (got), (want)); fails++; } } while (0)

/* A sample whose fields all follow from n, so a copy can be checked field by field. */
static pose_sample_t sample_n(uint64_t n)
{
    pose_sample_t s;
    memset(&s, 0, sizeof(s));
    s.t_us     = 5000000000LL + (int64_t)n * 5000;  /* above 2^32: the high word must survive */
    s.az_mdeg  = (int32_t)(n * 7 % 360000);
    s.el_mdeg  = -25000 + (int32_t)(n % 1000);
    s.az_steps = 1000000 + (int32_t)n;
    s.el_steps = -40000 - (int32_t)n;
    s.flags    = (uint8_t)(n & 0x1F);
    return s;
}

static int same_as_n(const pose_sample_t *s, uint64_t n)
{
    pose_sample_t w = sample_n(n);
    return s->seq == n && s->t_us == w.t_us && s->az_mdeg == w.az_mdeg && s->el_mdeg == w.el_mdeg &&
           s->az_steps == w.az_steps && s->el_steps == w.el_steps && s->flags == w.flags;
}

/* The RAM the ring costs: 24 bytes a slot. */
static void test_slot_size(void)
{
    volatile size_t size = sizeof(pose_slot_t);     /* volatile: no "constant condition" warning */
    CHECK(size == 24);
}

static void test_ring(void)
{
    pose_slot_t slots[8];
    pose_ring_t r;
    pose_sample_t out[16];
    int64_t first, last;
    pose_ring_init(&r, slots, 8);

    /* empty: first 0, last -1, nothing to copy */
    pose_ring_span(&r, &first, &last);
    CHECK(first == 0 && last == -1);
    CHECK(pose_ring_copy(&r, 0, out, 4) == 0);

    /* partly filled */
    for (uint64_t n = 0; n < 5; n++) {
        pose_sample_t s = sample_n(n);
        s.seq = 999;                                /* ignored */
        CHECK(pose_ring_push(&r, &s) == n);
    }
    pose_ring_span(&r, &first, &last);
    CHECK(first == 0 && last == 4);
    CHECK(pose_ring_copy(&r, 0, out, 16) == 5);
    for (int k = 0; k < 5; k++) CHECK(same_as_n(&out[k], (uint64_t)k));
    CHECK(pose_ring_copy(&r, 3, out, 1) == 1 && same_as_n(&out[0], 3));
    CHECK(pose_ring_copy(&r, 5, out, 4) == 0);      /* not taken yet */

    /* wrapped: 20 pushed into 8 slots holds 12..19 */
    for (uint64_t n = 5; n < 20; n++) {
        pose_sample_t s = sample_n(n);
        CHECK(pose_ring_push(&r, &s) == n);
    }
    pose_ring_span(&r, &first, &last);
    CHECK(first == 12 && last == 19);
    CHECK(pose_ring_copy(&r, 11, out, 4) == 0);     /* overwritten */
    CHECK(pose_ring_copy(&r, 20, out, 4) == 0);
    CHECK(pose_ring_copy(&r, 12, out, 16) == 8);
    for (int k = 0; k < 8; k++) CHECK(same_as_n(&out[k], 12 + (uint64_t)k));
    CHECK(pose_ring_copy(&r, 15, out, 10) == 5);    /* the ring ends first */
    for (int k = 0; k < 5; k++) CHECK(same_as_n(&out[k], 15 + (uint64_t)k));
    CHECK(pose_ring_copy(&r, 18, out, 1) == 1 && same_as_n(&out[0], 18));

    /* a time near 2^48 survives the 48-bit slot; seq keeps counting */
    pose_sample_t big = sample_n(20);
    big.t_us = (1LL << 48) - 1;
    CHECK(pose_ring_push(&r, &big) == 20);
    CHECK(pose_ring_copy(&r, 20, out, 1) == 1 && out[0].t_us == (1LL << 48) - 1);

    /* a ring of one */
    pose_slot_t one[1];
    pose_ring_init(&r, one, 1);
    for (uint64_t n = 0; n < 3; n++) { pose_sample_t s = sample_n(n); pose_ring_push(&r, &s); }
    pose_ring_span(&r, &first, &last);
    CHECK(first == 2 && last == 2);
    CHECK(pose_ring_copy(&r, 2, out, 5) == 1 && same_as_n(&out[0], 2));
    CHECK(pose_ring_copy(&r, 1, out, 5) == 0);
}

static void test_events(void)
{
    pose_events_t e;
    pose_event_t out[POSE_EVENTS_LEN];
    memset(&e, 0, sizeof(e));                       /* zero is an empty list: usable before init */
    CHECK(pose_events_copy(&e, out) == 0);

    pose_events_push(&e, 100, POSE_EV_LASER, 1);
    pose_events_push(&e, 200, POSE_EV_SPIN_AZ, 1);
    pose_events_push(&e, 300, POSE_EV_LIGHT, 2);
    CHECK(pose_events_copy(&e, out) == 3);
    CHECK(out[0].t_us == 100 && out[0].kind == POSE_EV_LASER && out[0].value == 1);
    CHECK(out[1].t_us == 200 && out[1].kind == POSE_EV_SPIN_AZ);
    CHECK(out[2].t_us == 300 && out[2].kind == POSE_EV_LIGHT && out[2].value == 2);

    /* pushed out of time order (two tasks): handed out oldest first */
    pose_events_push(&e, 250, POSE_EV_SPIN_EL, 1);
    CHECK(pose_events_copy(&e, out) == 4);
    CHECK(out[2].t_us == 250 && out[2].kind == POSE_EV_SPIN_EL && out[3].t_us == 300);

    /* same microsecond: push order kept */
    pose_events_push(&e, 400, POSE_EV_LASER, 0);
    pose_events_push(&e, 400, POSE_EV_LIGHT, 0);
    CHECK(pose_events_copy(&e, out) == 6);
    CHECK(out[4].kind == POSE_EV_LASER && out[5].kind == POSE_EV_LIGHT);

    /* only the last 32 are kept */
    memset(&e, 0, sizeof(e));
    for (int k = 0; k < 40; k++) pose_events_push(&e, 1000 + k, POSE_EV_LASER, (uint8_t)(k & 1));
    CHECK(pose_events_copy(&e, out) == POSE_EVENTS_LEN);
    CHECK(out[0].t_us == 1008 && out[POSE_EVENTS_LEN - 1].t_us == 1039);
    for (int k = 1; k < POSE_EVENTS_LEN; k++) CHECK(out[k].t_us == out[k - 1].t_us + 1);

    CHECK_STR(pose_event_name(POSE_EV_LASER), "laser");
    CHECK_STR(pose_event_name(POSE_EV_LIGHT), "light");
    CHECK_STR(pose_event_name(POSE_EV_SPIN_AZ), "spin_az");
    CHECK_STR(pose_event_name(POSE_EV_SPIN_EL), "spin_el");
}

static int parses(const char *s, pose_query_t *q)
{
    char *p = NULL;
    if (s) {                                        /* exactly sized on the heap: ASan sees overreads */
        p = malloc(strlen(s) + 1);
        memcpy(p, s, strlen(s) + 1);
    }
    int ok = pose_query_parse(p, q);
    free(p);
    return ok;
}

static void test_query(void)
{
    pose_query_t q;
    CHECK(parses(NULL, &q) && !q.has_after && q.max == POSE_MAX_DEFAULT);
    CHECK(parses("", &q) && !q.has_after && q.max == 256);
    CHECK(parses("after=5", &q) && q.has_after && q.after == 5 && q.max == 256);
    CHECK(parses("after=0", &q) && q.has_after && q.after == 0);
    CHECK(parses("max=0", &q) && !q.has_after && q.max == 0);
    CHECK(parses("max=10&after=19363", &q) && q.has_after && q.after == 19363 && q.max == 10);
    CHECK(parses("after=19363&max=10", &q) && q.after == 19363 && q.max == 10);
    CHECK(parses("max=256", &q) && q.max == 256);
    CHECK(parses("max=257", &q) && q.max == 256);   /* capped, not refused */
    CHECK(parses("max=99999999999", &q) && q.max == 256);
    CHECK(parses("after=18446744073709551615", &q) && q.after == 18446744073709551615ULL);
    CHECK(parses("_=1731950000&max=3", &q) && q.max == 3);  /* cache-busters and the like */
    CHECK(parses("after=5&", &q) && q.after == 5);
    CHECK(parses("&&after=5", &q) && q.after == 5);
    CHECK(parses("maxi=5&xafter=7", &q) && !q.has_after && q.max == 256);
    CHECK(parses("after=1&after=2", &q) && q.after == 2);   /* the last one wins */
    CHECK(parses("flag", &q));                              /* an unknown key without a value */

    CHECK(!parses("after=", &q));
    CHECK(!parses("after", &q));
    CHECK(!parses("max", &q));
    CHECK(!parses("after=-1", &q));
    CHECK(!parses("after=+1", &q));
    CHECK(!parses("after=1x", &q));
    CHECK(!parses("after= 1", &q));
    CHECK(!parses("max=1.5", &q));
    CHECK(!parses("after=18446744073709551616", &q));       /* overflow */
    CHECK(!parses("max=5&after=abc", &q));
}

static void test_select(void)
{
    pose_query_t q;
    uint64_t from;

    /* empty ring */
    pose_query_parse("", &q);
    CHECK(pose_select(0, -1, &q, &from) == 0);
    pose_query_parse("after=19363", &q);
    CHECK(pose_select(0, -1, &q, &from) == 0);      /* empty after a reboot: nothing, last < after */

    /* ring holds 18340..19363 */
    pose_query_parse("", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 256 && from == 18340);   /* oldest first */
    pose_query_parse("max=3", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 3 && from == 18340);
    pose_query_parse("after=19299", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 64 && from == 19300);
    pose_query_parse("after=19299&max=2", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 2 && from == 19300);
    pose_query_parse("after=19362", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 1 && from == 19363);
    pose_query_parse("after=19363", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 0);   /* holds the newest */
    pose_query_parse("after=25000", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 0);   /* from before a reboot */
    pose_query_parse("after=18446744073709551615", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 0);
    pose_query_parse("after=18000", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 256 && from == 18340);   /* the gap: from the oldest */
    pose_query_parse("after=18339", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 256 && from == 18340);   /* no gap */
    pose_query_parse("after=19299&max=0", &q);
    CHECK(pose_select(18340, 19363, &q, &from) == 0);   /* clock exchange only */

    /* one sample held */
    pose_query_parse("", &q);
    CHECK(pose_select(0, 0, &q, &from) == 1 && from == 0);
    pose_query_parse("after=0", &q);
    CHECK(pose_select(0, 0, &q, &from) == 0);
}

/* The start of a reply: span, selection and first copy in one step. */
static void test_begin(void)
{
    pose_slot_t slots[8];
    pose_ring_t r;
    pose_query_t q;
    pose_sample_t out[4];
    int64_t first, last;
    uint64_t from;
    uint32_t left;
    pose_ring_init(&r, slots, 8);

    /* empty */
    pose_query_parse("", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 0);
    CHECK(first == 0 && last == -1 && left == 0);

    for (uint64_t n = 0; n < 20; n++) { pose_sample_t s = sample_n(n); pose_ring_push(&r, &s); }  /* holds 12..19 */

    /* behind (no after): starts at the oldest, which the first batch holds */
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 4);
    CHECK(first == 12 && last == 19 && out[0].seq == 12 && same_as_n(&out[3], 15));
    CHECK(from == 16 && left == 4);

    /* the race it closes: a reply that took its span, then a push, then copied
     * from the oldest it had seen, got nothing at all */
    int64_t old_first, old_last;
    uint64_t old_from;
    pose_ring_span(&r, &old_first, &old_last);
    pose_select(old_first, old_last, &q, &old_from);
    pose_sample_t s20 = sample_n(20);
    pose_ring_push(&r, &s20);                       /* overwrites 12 */
    CHECK(pose_ring_copy(&r, old_from, out, 4) == 0);
    /* in one step the span and the samples agree */
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 4);
    CHECK(first == 13 && last == 20 && out[0].seq == 13 && from == 17 && left == 4);

    /* after older than the oldest (a gap): from the oldest */
    pose_query_parse("after=5", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 4 && out[0].seq == 13);

    /* after inside: the next one; max bounds the total, not just the batch */
    pose_query_parse("after=15&max=2", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 2);
    CHECK(out[0].seq == 16 && out[1].seq == 17 && from == 18 && left == 0);
    pose_query_parse("after=15&max=3", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 1) == 1 && from == 17 && left == 2);

    /* holds the newest; from another boot; clock exchange only */
    pose_query_parse("after=20", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 0 && left == 0);
    pose_query_parse("after=900", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 0 && left == 0);
    pose_query_parse("max=0", &q);
    CHECK(pose_ring_begin(&r, &q, &first, &last, &from, &left, out, 4) == 0 && left == 0);
    CHECK(first == 13 && last == 20);
}

/* The sampler's rest: after readings that were no use, and when kept ones add up. */
static void test_backoff(void)
{
    pose_backoff_t b;
    memset(&b, 0, sizeof(b));
#define STEP(r, h) pose_backoff_step(&b, (r), (h), 5000)   /* 200 Hz: 2500 us allowed a reading */

    /* kept and busy readings: no rest */
    CHECK(STEP(POSE_READ_OK, 600) == 0 && b.debt_us == 0);
    CHECK(STEP(POSE_READ_BUSY, 0) == 0);
    for (int k = 0; k < 1000; k++) CHECK(STEP(POSE_READ_OK, 2500) == 0);   /* a bus at the allowance */
    CHECK(b.debt_us == 0);

    /* an odd slow pair that was kept costs nothing; quicker ones pay it back */
    CHECK(STEP(POSE_READ_OK, 11000) == 0 && b.debt_us == 8500);
    CHECK(STEP(POSE_READ_OK, 600) == 0 && b.debt_us == 6600);
    for (int k = 0; k < 14; k++) STEP(POSE_READ_OK, 600);
    CHECK(b.debt_us == 0);

    /* two at the limit in a row still cost nothing; a third rests 2x the debt */
    CHECK(STEP(POSE_READ_OK, 12000) == 0);
    CHECK(STEP(POSE_READ_OK, 12000) == 0 && b.debt_us == 19000);
    CHECK(STEP(POSE_READ_OK, 12000) == 57 && b.debt_us == 0);      /* 28500 us x 2 */

    /* a bus that stays a little slow: the share settles at half */
    memset(&b, 0, sizeof(b));
    uint64_t held = 0, elapsed = 0;
    for (int k = 0; k < 1000; k++) {
        uint32_t rest = STEP(POSE_READ_OK, 3000);
        held    += 3000;
        elapsed += 5000 + (uint64_t)rest * 1000;
    }
    CHECK(held * 100 / elapsed <= 51);
    CHECK(held * 100 / elapsed >= 49);      /* and it is not throttled further */

    /* a pair over the limit (dropped): ten times its hold */
    memset(&b, 0, sizeof(b));
    CHECK(STEP(POSE_READ_SLOW, 13000) == 130);
    CHECK(STEP(POSE_READ_OK, 600) == 0);
    CHECK(b.bad_run == 0 && b.backoff_ms == 0);     /* a kept reading ends the run */

    /* 90 ms in the driver's retries, succeeding or not: 0.9 s off the bus */
    CHECK(STEP(POSE_READ_SLOW, 90000) == 900);
    CHECK(STEP(POSE_READ_FAILED, 90000) == 900);    /* second in a row: the hold still wins */
    STEP(POSE_READ_OK, 600);

    /* quick failures: from the second on, a doubling backoff takes over */
    CHECK(STEP(POSE_READ_FAILED, 300) == 3);
    CHECK(STEP(POSE_READ_FAILED, 300) == 10);
    CHECK(STEP(POSE_READ_FAILED, 300) == 20);
    CHECK(STEP(POSE_READ_BUSY, 0) == 0);            /* a busy bus does not end the run */
    CHECK(STEP(POSE_READ_SLOW, 13000) == 130);      /* slow counts as no use too; its hold wins */
    CHECK(STEP(POSE_READ_FAILED, 300) == 80);
    for (int k = 0; k < 10; k++) STEP(POSE_READ_FAILED, 300);
    CHECK(STEP(POSE_READ_FAILED, 300) == POSE_BACKOFF_MAX_MS);
    CHECK(STEP(POSE_READ_FAILED, 500000) == 5000);
    CHECK(STEP(POSE_READ_OK, 600) == 0);
    CHECK(STEP(POSE_READ_FAILED, 300) == 3);

    /* whatever happens, a bad reading is followed by at least ten times its
     * hold off the bus: over those the sampler holds it at most 1/11 */
    memset(&b, 0, sizeof(b));
    static const uint32_t holds[] = { 1, 999, 12001, 30000, 90000, 270000, 4000000 };
    for (unsigned k = 0; k < sizeof(holds) / sizeof(holds[0]); k++) {
        uint32_t rest = STEP((k & 1) ? POSE_READ_SLOW : POSE_READ_FAILED, holds[k]);
        CHECK((uint64_t)rest * 1000 >= (uint64_t)holds[k] * 10);
    }
#undef STEP
}

/* The sampler's counters for the reply's `stats`. */
static void test_stats(void)
{
    pose_stats_t st;
    memset(&st, 0, sizeof(st));
    pose_stats_note(&st, POSE_READ_OK, 500, 0, 1000000);
    pose_stats_note(&st, POSE_READ_OK, 700, 0, 1005000);
    pose_stats_note(&st, POSE_READ_BUSY, 0, 0, 1010000);
    pose_stats_note(&st, POSE_READ_SLOW, 13000, 130, 1015000);
    pose_stats_note(&st, POSE_READ_FAILED, 300, 3, 1160000);
    CHECK(st.ok == 2 && st.slow == 1 && st.failed == 1 && st.busy == 1);
    CHECK(st.win_last_us == 300 && pose_stats_win_max(&st) == 13000 && st.rest_ms_total == 133);

    /* a busy reading held nothing: the windows stay */
    pose_stats_note(&st, POSE_READ_BUSY, 99999, 0, 1170000);
    CHECK(st.busy == 2 && st.win_last_us == 300 && pose_stats_win_max(&st) == 13000);

    /* the longest shows for 5 to 10 s, then goes */
    pose_stats_note(&st, POSE_READ_OK, 400, 0, 6000000);
    CHECK(pose_stats_win_max(&st) == 13000);
    pose_stats_note(&st, POSE_READ_OK, 450, 0, 11500000);
    CHECK(pose_stats_win_max(&st) == 450);
    /* a long silence: nothing older carries over */
    pose_stats_note(&st, POSE_READ_OK, 300, 0, 30000000);
    CHECK(pose_stats_win_max(&st) == 300 && st.ok == 5);

    char b[256];
    CHECK(pose_json_stats(b, sizeof(b), &st) == strlen(b));
    CHECK_STR(b, "],\"stats\":{\"ok\":5,\"slow\":1,\"failed\":1,\"busy\":2,"
                 "\"win_last_us\":300,\"win_max_us\":300,\"rest_ms_total\":133}");

    pose_stats_t big;
    big.ok = big.slow = big.failed = big.busy = UINT32_MAX;
    big.win_last_us = big.win_max_cur_us = big.win_max_prev_us = UINT32_MAX;
    big.bucket_start_us = 0;
    big.rest_ms_total = UINT64_MAX;
    CHECK(pose_json_stats(b, sizeof(b), &big) < POSE_JSON_STATS_MAX);
}

static void test_json_pieces(void)
{
    char b[256];
    pose_sample_t s;
    memset(&s, 0, sizeof(s));

    /* SWEEP.md's example sample */
    s.seq = 19300; s.t_us = 123456476210LL; s.az_mdeg = 182371; s.el_mdeg = 35004;
    s.az_steps = 1203345; s.el_steps = -40211; s.flags = 9;
    CHECK(pose_json_sample(b, sizeof(b), &s, true) == strlen(b));
    CHECK_STR(b, "[19300,123456476210,182.371,35.004,1203345,-40211,9]");
    pose_json_sample(b, sizeof(b), &s, false);
    CHECK_STR(b, ",[19300,123456476210,182.371,35.004,1203345,-40211,9]");

    /* signs and the three decimals */
    s.az_mdeg = 0; s.el_mdeg = -500;
    pose_json_sample(b, sizeof(b), &s, true);
    CHECK_STR(b, "[19300,123456476210,0.000,-0.500,1203345,-40211,9]");
    s.az_mdeg = 359999; s.el_mdeg = -1;
    pose_json_sample(b, sizeof(b), &s, true);
    CHECK_STR(b, "[19300,123456476210,359.999,-0.001,1203345,-40211,9]");
    s.az_mdeg = 5; s.el_mdeg = -25000;
    pose_json_sample(b, sizeof(b), &s, true);
    CHECK_STR(b, "[19300,123456476210,0.005,-25.000,1203345,-40211,9]");

    CHECK(pose_json_head(b, sizeof(b), 123456789012LL, 200, 18340, 19363) == strlen(b));
    CHECK_STR(b, "{\"t2_us\":123456789012,\"hz\":200,\"first\":18340,\"last\":19363,\"s\":[");
    pose_json_head(b, sizeof(b), 0, 200, 0, -1);
    CHECK_STR(b, "{\"t2_us\":0,\"hz\":200,\"first\":0,\"last\":-1,\"s\":[");

    pose_json_mid(b, sizeof(b));
    CHECK_STR(b, "],\"ev\":[");

    pose_event_t e = { 123450001234LL, POSE_EV_LASER, 1 };
    pose_json_event(b, sizeof(b), &e, true);
    CHECK_STR(b, "[123450001234,\"laser\",1]");
    e.kind = POSE_EV_LIGHT; e.value = 3;
    pose_json_event(b, sizeof(b), &e, false);
    CHECK_STR(b, ",[123450001234,\"light\",3]");

    pose_json_tail(b, sizeof(b), 3735928559u, 123456789410LL);
    CHECK_STR(b, ",\"boot\":3735928559,\"t3_us\":123456789410}");

    /* the longest each piece can be fits its *_MAX, NUL included */
    pose_sample_t w;
    w.seq = UINT64_MAX; w.t_us = INT64_MIN; w.az_mdeg = INT32_MIN; w.el_mdeg = INT32_MIN;
    w.az_steps = INT32_MIN; w.el_steps = INT32_MIN; w.flags = 255;
    CHECK(pose_json_sample(b, sizeof(b), &w, false) < POSE_JSON_SAMPLE_MAX);
    CHECK(pose_json_head(b, sizeof(b), INT64_MIN, UINT32_MAX, INT64_MIN, INT64_MIN) < POSE_JSON_HEAD_MAX);
    pose_event_t we = { INT64_MIN, POSE_EV_SPIN_AZ, 255 };
    CHECK(pose_json_event(b, sizeof(b), &we, false) < POSE_JSON_EVENT_MAX);
    we.kind = 200;                                   /* not a kind: "unknown", still fits */
    CHECK(pose_json_event(b, sizeof(b), &we, false) < POSE_JSON_EVENT_MAX);
    CHECK(pose_json_mid(b, sizeof(b)) < POSE_JSON_MID_MAX);
    CHECK(pose_json_tail(b, sizeof(b), UINT32_MAX, INT64_MIN) < POSE_JSON_TAIL_MAX);

    /* given exactly *_MAX bytes, nothing is cut */
    char tight[POSE_JSON_SAMPLE_MAX];
    size_t n = pose_json_sample(tight, sizeof(tight), &w, false);
    CHECK(n == strlen(tight) && tight[n - 1] == ']');

    /* given too little, the count says what went in, not what would have */
    char small[8];
    n = pose_json_sample(small, sizeof(small), &w, false);
    CHECK(n == 7 && strlen(small) == 7);
}

/*
 * A whole reply put together the way handler_poses does it: pieces into a
 * small buffer that is "sent" (appended to `sent`) whenever the next piece
 * might not fit, and samples copied out of the ring in batches.
 */
#define CHUNK 256       /* at least POSE_JSON_STATS_MAX, as the firmware's 1400 is */
static char   sent[16384];
static size_t sent_len;
static int    chunks;

static void flush(char *buf, size_t *used)
{
    memcpy(sent + sent_len, buf, *used);
    sent_len += *used;
    sent[sent_len] = 0;
    *used = 0;
    chunks++;
}

static void room(char *buf, size_t *used, size_t need)
{
    if (CHUNK - *used < need) flush(buf, used);
}

static void build_reply(const pose_ring_t *r, const pose_events_t *e, const char *query)
{
    char buf[CHUNK];
    size_t used = 0;
    sent_len = 0; sent[0] = 0; chunks = 0;

    pose_query_t q;
    pose_query_parse(query, &q);
    int64_t first, last;
    uint64_t from;
    uint32_t left;
    pose_sample_t batch[3];
    uint32_t got = pose_ring_begin(r, &q, &first, &last, &from, &left, batch, 3);

    used += pose_json_head(buf + used, CHUNK - used, 1000, 200, first, last);
    bool first_item = true;
    for (;;) {
        for (uint32_t k = 0; k < got; k++) {
            room(buf, &used, POSE_JSON_SAMPLE_MAX);
            used += pose_json_sample(buf + used, CHUNK - used, &batch[k], first_item);
            first_item = false;
        }
        if (left == 0) break;
        got = pose_ring_copy(r, from, batch, left < 3 ? left : 3);
        if (got == 0) break;
        from += got;
        left -= got;
    }
    room(buf, &used, POSE_JSON_MID_MAX);
    used += pose_json_mid(buf + used, CHUNK - used);
    pose_event_t ev[POSE_EVENTS_LEN];
    uint32_t n_ev = pose_events_copy(e, ev);
    for (uint32_t k = 0; k < n_ev; k++) {
        room(buf, &used, POSE_JSON_EVENT_MAX);
        used += pose_json_event(buf + used, CHUNK - used, &ev[k], k == 0);
    }
    pose_stats_t st;
    memset(&st, 0, sizeof(st));
    st.ok = 11;
    room(buf, &used, POSE_JSON_STATS_MAX);
    used += pose_json_stats(buf + used, CHUNK - used, &st);
    room(buf, &used, POSE_JSON_TAIL_MAX);
    used += pose_json_tail(buf + used, CHUNK - used, 7, 2000);
    flush(buf, &used);
}

#define STATS11 "],\"stats\":{\"ok\":11,\"slow\":0,\"failed\":0,\"busy\":0," \
                "\"win_last_us\":0,\"win_max_us\":0,\"rest_ms_total\":0}"

static void test_reply(void)
{
    pose_slot_t slots[8];
    pose_ring_t r;
    pose_events_t e;
    pose_ring_init(&r, slots, 8);
    memset(&e, 0, sizeof(e));

    /* nothing held yet, max=0 */
    build_reply(&r, &e, "max=0");
    CHECK_STR(sent, "{\"t2_us\":1000,\"hz\":200,\"first\":0,\"last\":-1,\"s\":[],\"ev\":[" STATS11 ",\"boot\":7,\"t3_us\":2000}");

    for (uint64_t n = 0; n < 11; n++) {             /* holds 3..10 */
        pose_sample_t s;
        memset(&s, 0, sizeof(s));
        s.t_us = 100 + (int64_t)n; s.az_mdeg = (int32_t)n * 1000; s.el_mdeg = -(int32_t)n;
        s.az_steps = (int32_t)n; s.el_steps = -(int32_t)n; s.flags = 9;
        pose_ring_push(&r, &s);
    }
    pose_events_push(&e, 50, POSE_EV_LASER, 1);
    pose_events_push(&e, 60, POSE_EV_SPIN_AZ, 1);

    build_reply(&r, &e, "after=7&max=2");
    CHECK_STR(sent,
        "{\"t2_us\":1000,\"hz\":200,\"first\":3,\"last\":10,\"s\":["
        "[8,108,8.000,-0.008,8,-8,9],[9,109,9.000,-0.009,9,-9,9]"
        "],\"ev\":[[50,\"laser\",1],[60,\"spin_az\",1]" STATS11 ",\"boot\":7,\"t3_us\":2000}");

    /* all of them, in more batches and chunks than one */
    build_reply(&r, &e, "");
    CHECK(chunks > 1);
    CHECK(strstr(sent, "\"s\":[[3,103,3.000,-0.003,3,-3,9],[4,") != NULL);
    CHECK(strstr(sent, ",[10,110,10.000,-0.010,10,-10,9]],\"ev\":[") != NULL);
    CHECK(strstr(sent, "[2,") == NULL);             /* overwritten, not sent */

    /* the caller already holds the newest */
    build_reply(&r, &e, "after=10");
    CHECK(strstr(sent, "\"s\":[],\"ev\":[[50,") != NULL);

    /* every piece balanced: as many [ as ], as many { as } */
    build_reply(&r, &e, "after=2");
    int sq = 0, cu = 0;
    for (const char *p = sent; *p; p++) {
        sq += (*p == '[') - (*p == ']');
        cu += (*p == '{') - (*p == '}');
        CHECK(sq >= 0 && cu >= 0);
    }
    CHECK(sq == 0 && cu == 0);
}

int main(void)
{
    test_slot_size();
    test_ring();
    test_events();
    test_query();
    test_select();
    test_begin();
    test_backoff();
    test_stats();
    test_json_pieces();
    test_reply();
    printf("%d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
