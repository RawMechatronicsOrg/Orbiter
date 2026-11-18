/*
 * Host test for ../lease.c — the control lease state machine, compiled
 * against the firmware source as it is. Not part of the firmware build.
 *
 *   gcc -fsanitize=address,undefined -I.. lease_test.c ../lease.c -o lease_test && ./lease_test
 *   cl /fsanitize=address /I.. lease_test.c ..\lease.c && lease_test.exe
 */
#define _CRT_SECURE_NO_WARNINGS     /* MSVC: plain strcpy/strcat are fine in a test */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lease.h"

static int fails = 0, checks = 0;
#define CHECK(cond) do { checks++; if (!(cond)) { printf("FAIL line %d: %s\n", __LINE__, #cond); fails++; } } while (0)

/* A string on the heap, exactly sized: AddressSanitizer sees any read past its terminator. */
static char *hs(const char *s)
{
    size_t n = strlen(s);
    char *p = malloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

/* A label, with or without the empty one counted as fine. */
static bool text_ok(const char *s, bool allow_empty)
{
    char *p = hs(s);
    bool r = lease_label_ok(p) && (allow_empty || p[0] != 0);
    free(p);
    return r;
}

static bool owner_ok(const char *s)
{
    char *p = hs(s);
    bool r = lease_owner_ok(p);
    free(p);
    return r;
}

/* n copies of a UTF-8 sequence */
static char *rep(const char *unit, int n)
{
    static char buf[1024];
    buf[0] = 0;
    for (int i = 0; i < n; i++) strcat(buf, unit);
    return buf;
}

#define CYR  "\xD0\x96"            /* U+0416, 2 bytes */
#define EURO "\xE2\x82\xAC"        /* U+20AC, 3 bytes */
#define EMOJI "\xF0\x9F\x98\x80"   /* U+1F600, 4 bytes */

/* The owner travels in an HTTP header: printable ASCII without spaces only. */
static void test_owner(void)
{
    CHECK(owner_ok("phone-3fa9c1"));
    CHECK(owner_ok("a"));
    CHECK(owner_ok("server@desk.local:8000/ui#2"));
    CHECK(owner_ok("!~"));                          /* both ends of the range */
    CHECK(owner_ok("quote\"and\\slash"));           /* legal, escaped in replies */
    CHECK(owner_ok(rep("x", 32)));
    CHECK(!owner_ok(rep("x", 33)));
    CHECK(!owner_ok(""));
    CHECK(!lease_owner_ok(NULL));
    /* what a header would not bring back byte for byte */
    CHECK(!owner_ok(" phone"));                     /* leading space: the server strips it */
    CHECK(!owner_ok("phone "));
    CHECK(!owner_ok("my phone"));
    CHECK(!owner_ok("phone\t"));
    CHECK(!owner_ok("phone\n"));
    CHECK(!owner_ok("\x7f"));
    CHECK(!owner_ok("Jos\xC3\xA9"));                /* UTF-8 */
    CHECK(!owner_ok("Jos\xE9"));                    /* Latin-1 */
    CHECK(!owner_ok(CYR));
    CHECK(!owner_ok("\x80"));
    CHECK(!owner_ok("\xFF"));
}

static void test_text(void)
{
    CHECK(!text_ok("", false));
    CHECK(text_ok("", true));
    CHECK(lease_label_ok(""));
    CHECK(!lease_label_ok(NULL));
    CHECK(text_ok("phone-3fa9c1", false));
    CHECK(text_ok("a", false));
    CHECK(text_ok("with space and . , : ; \" \\ /", false));

    /* 32 characters in, 33 out — whatever they weigh in bytes */
    CHECK(text_ok(rep("x", 32), false));
    CHECK(!text_ok(rep("x", 33), false));
    CHECK(text_ok(rep(CYR, 32), false));            /* 64 bytes */
    CHECK(!text_ok(rep(CYR, 33), false));
    CHECK(text_ok(rep(EURO, 32), false));           /* 96 bytes */
    CHECK(!text_ok(rep(EURO, 33), false));
    CHECK(text_ok(rep(EMOJI, 32), false));          /* 128 bytes = LEASE_LABEL_BYTES */
    CHECK(!text_ok(rep(EMOJI, 33), false));
    CHECK(strlen(rep(EMOJI, 32)) == LEASE_LABEL_BYTES);

    /* control characters */
    CHECK(!text_ok("a\tb", false));
    CHECK(!text_ok("a\nb", false));
    CHECK(!text_ok("\x01", false));
    CHECK(!text_ok("a\x7f", false));
    CHECK(!text_ok("a\x1f", true));

    /* not UTF-8 */
    CHECK(!text_ok("\x80", false));                 /* lone continuation */
    CHECK(!text_ok("a\xBF", false));
    CHECK(!text_ok("\xD0", false));                 /* cut after the lead byte */
    CHECK(!text_ok("ab\xD0", false));
    CHECK(!text_ok("\xE2\x82", false));             /* cut 3-byte */
    CHECK(!text_ok("\xE2", false));
    CHECK(!text_ok("\xF0\x9F\x98", false));         /* cut 4-byte */
    CHECK(!text_ok("\xF0\x9F", false));
    CHECK(!text_ok("\xF0", false));
    CHECK(!text_ok("\xC0\x80", false));             /* overlong */
    CHECK(!text_ok("\xC1\xBF", false));
    CHECK(!text_ok("\xE0\x80\x80", false));
    CHECK(!text_ok("\xE0\x9F\xBF", false));
    CHECK(!text_ok("\xF0\x80\x80\x80", false));
    CHECK(!text_ok("\xF0\x8F\xBF\xBF", false));
    CHECK(!text_ok("\xED\xA0\x80", false));         /* surrogate */
    CHECK(!text_ok("\xED\xBF\xBF", false));
    CHECK(!text_ok("\xF4\x90\x80\x80", false));     /* beyond U+10FFFF */
    CHECK(!text_ok("\xF5\x80\x80\x80", false));
    CHECK(!text_ok("\xFF", false));
    CHECK(!text_ok("\xD0\x41", false));             /* lead byte + ASCII */
    /* edges that are valid */
    CHECK(text_ok("\xC2\x80", false));              /* U+0080 */
    CHECK(text_ok("\xE0\xA0\x80", false));          /* U+0800 */
    CHECK(text_ok("\xED\x9F\xBF", false));          /* U+D7FF */
    CHECK(text_ok("\xEE\x80\x80", false));          /* U+E000 */
    CHECK(text_ok("\xF0\x90\x80\x80", false));      /* U+10000 */
    CHECK(text_ok("\xF4\x8F\xBF\xBF", false));      /* U+10FFFF */
}

static void test_claim_renew_conflict(void)
{
    lease_t l;
    lease_info_t i;
    memset(&l, 0, sizeof(l));

    /* free */
    lease_info(&l, 1000, &i);
    CHECK(!i.held && i.owner[0] == 0 && i.label[0] == 0 && i.expires_in_s == 0);
    CHECK(lease_allows(&l, 1000, NULL));
    CHECK(lease_allows(&l, 1000, "anyone"));
    CHECK(!lease_expire(&l, 1000));

    /* claim */
    CHECK(lease_claim(&l, 1000, "phone", "Pixel", 30, false, &i) == LEASE_OK);
    CHECK(i.held && !strcmp(i.owner, "phone") && !strcmp(i.label, "Pixel") && i.expires_in_s == 30);
    CHECK(l.held && l.expires_ms == 31000);

    /* the header check */
    CHECK(lease_allows(&l, 2000, "phone"));
    CHECK(!lease_allows(&l, 2000, NULL));           /* no header */
    CHECK(!lease_allows(&l, 2000, ""));
    CHECK(!lease_allows(&l, 2000, "server"));
    CHECK(!lease_allows(&l, 2000, "phon"));         /* prefix */
    CHECK(!lease_allows(&l, 2000, "phone2"));       /* longer */
    CHECK(!lease_allows(&l, 2000, "Phone"));        /* case */
    CHECK(!lease_allows(&l, 2000, " phone"));

    /* conflict: the holder's data comes back, nothing changes */
    CHECK(lease_claim(&l, 5000, "server", "Orbiter server", 60, false, &i) == LEASE_HELD);
    CHECK(i.held && !strcmp(i.owner, "phone") && !strcmp(i.label, "Pixel") && i.expires_in_s == 26);
    CHECK(!strcmp(l.owner, "phone") && l.expires_ms == 31000);

    /* renew: the same owner claims again — new time, new label */
    CHECK(lease_claim(&l, 20000, "phone", "Pixel 8", 30, false, &i) == LEASE_OK);
    CHECK(!strcmp(i.owner, "phone") && !strcmp(i.label, "Pixel 8") && i.expires_in_s == 30);
    CHECK(l.expires_ms == 50000);
    /* a renewal can shorten it too */
    CHECK(lease_claim(&l, 21000, "phone", "Pixel 8", 5, false, &i) == LEASE_OK);
    CHECK(l.expires_ms == 26000 && i.expires_in_s == 5);

    /* force takes it over */
    CHECK(lease_claim(&l, 22000, "server", "Orbiter server", 60, true, &i) == LEASE_OK);
    CHECK(!strcmp(i.owner, "server") && !strcmp(i.label, "Orbiter server") && i.expires_in_s == 60);
    CHECK(lease_allows(&l, 22000, "server"));
    CHECK(!lease_allows(&l, 22000, "phone"));
    /* force by the holder itself is just a renewal */
    CHECK(lease_claim(&l, 23000, "server", "S", 10, true, &i) == LEASE_OK);
    CHECK(l.expires_ms == 33000 && !strcmp(l.label, "S"));

    /* no label, NULL info */
    memset(&l, 0, sizeof(l));
    CHECK(lease_claim(&l, 0, "a", NULL, 5, false, NULL) == LEASE_OK);
    CHECK(l.held && l.label[0] == 0);
    CHECK(lease_claim(&l, 0, "b", "", 5, false, NULL) == LEASE_HELD);
}

static void test_bad_args(void)
{
    lease_t l;
    lease_info_t i;
    memset(&l, 0, sizeof(l));

    CHECK(lease_claim(&l, 0, "x", "", 4, false, &i) == LEASE_BAD_ARG && !l.held && !i.held);
    CHECK(lease_claim(&l, 0, "x", "", 121, false, &i) == LEASE_BAD_ARG && !l.held);
    CHECK(lease_claim(&l, 0, "x", "", 0, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "x", "", 0xFFFFFFFFu, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "", "", 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, NULL, "", 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, rep("x", 33), "", 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "x", rep("y", 33), 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "x\n", "", 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "x", "\x80", 30, false, &i) == LEASE_BAD_ARG);
    CHECK(lease_claim(&l, 0, "x", "", 30, true, NULL) == LEASE_OK);
    CHECK(lease_claim(&l, 0, "x", "", 5, false, &i) == LEASE_OK);
    CHECK(lease_claim(&l, 0, "x", "", 120, false, &i) == LEASE_OK && i.expires_in_s == 120);

    /* a bad claim, even forced, leaves a held lease alone and reports it */
    CHECK(lease_claim(&l, 1000, "y", "", 500, true, &i) == LEASE_BAD_ARG);
    CHECK(i.held && !strcmp(i.owner, "x") && !strcmp(l.owner, "x"));
    CHECK(lease_release(&l, 1000, "", true, &i) == LEASE_BAD_ARG && l.held);
    CHECK(lease_release(&l, 1000, NULL, true, &i) == LEASE_BAD_ARG && l.held);

    /* the widest owner and label fit their buffers (ASan watches the copy) */
    lease_t *h = malloc(sizeof(*h));
    lease_info_t *hi = malloc(sizeof(*hi));
    memset(h, 0, sizeof(*h));
    char owner[LEASE_OWNER_MAX + 1], label[LEASE_LABEL_BYTES + 1];
    strcpy(owner, rep("o", 32));
    strcpy(label, rep(EMOJI, 32));
    /* an owner that is fine as a label is still refused as an owner */
    CHECK(lease_claim(h, 0, "my phone", label, 30, false, hi) == LEASE_BAD_ARG && !h->held);
    CHECK(lease_claim(h, 0, CYR, label, 30, false, hi) == LEASE_BAD_ARG && !h->held);
    CHECK(lease_release(h, 0, "my phone", false, hi) == LEASE_BAD_ARG);
    CHECK(lease_claim(h, 0, owner, label, 30, false, hi) == LEASE_OK);
    CHECK(!strcmp(h->owner, owner) && !strcmp(h->label, label));
    CHECK(!strcmp(hi->owner, owner) && !strcmp(hi->label, label));
    CHECK(lease_allows(h, 1, owner));
    free(h);
    free(hi);
}

static void test_release(void)
{
    lease_t l;
    lease_info_t i;
    memset(&l, 0, sizeof(l));

    /* nobody holds it: fine for anyone */
    CHECK(lease_release(&l, 0, "phone", false, &i) == LEASE_OK && !i.held);

    CHECK(lease_claim(&l, 0, "phone", "P", 30, false, NULL) == LEASE_OK);
    /* someone else: refused, kept, the holder reported */
    CHECK(lease_release(&l, 1000, "server", false, &i) == LEASE_HELD);
    CHECK(i.held && !strcmp(i.owner, "phone") && l.held);
    /* the holder */
    CHECK(lease_release(&l, 1000, "phone", false, &i) == LEASE_OK);
    CHECK(!i.held && !l.held && l.owner[0] == 0);
    CHECK(lease_allows(&l, 1000, NULL));
    /* releasing is not expiring */
    CHECK(!lease_expire(&l, 999999));

    /* forced by someone else */
    CHECK(lease_claim(&l, 0, "phone", "P", 30, false, NULL) == LEASE_OK);
    CHECK(lease_release(&l, 1000, "server", true, &i) == LEASE_OK && !l.held && !i.held);
    /* then anyone can claim */
    CHECK(lease_claim(&l, 1000, "server", "", 30, false, &i) == LEASE_OK);
}

static void test_expiry(void)
{
    lease_t l;
    lease_info_t i;
    memset(&l, 0, sizeof(l));

    CHECK(lease_claim(&l, 10000, "phone", "P", 5, false, &i) == LEASE_OK);
    /* seconds left are rounded up, never 0 while held */
    lease_info(&l, 10000, &i);  CHECK(i.held && i.expires_in_s == 5);
    lease_info(&l, 10001, &i);  CHECK(i.expires_in_s == 5);
    lease_info(&l, 11000, &i);  CHECK(i.expires_in_s == 4);
    lease_info(&l, 14001, &i);  CHECK(i.expires_in_s == 1);
    lease_info(&l, 14999, &i);  CHECK(i.held && i.expires_in_s == 1);
    lease_info(&l, 15000, &i);  CHECK(!i.held && i.expires_in_s == 0 && i.owner[0] == 0);

    /* up to the last millisecond it holds */
    CHECK(!lease_expire(&l, 14999));
    CHECK(!lease_allows(&l, 14999, "server"));
    CHECK(lease_claim(&l, 14999, "server", "", 30, false, &i) == LEASE_HELD);

    /* past its time it is free for every function, even before lease_expire is called */
    CHECK(lease_allows(&l, 15000, NULL));
    CHECK(lease_allows(&l, 15000, "server"));
    CHECK(l.held);                                  /* ... though not yet cleared */

    /* lease_expire reports the timeout exactly once */
    CHECK(lease_expire(&l, 15000));
    CHECK(!l.held && l.owner[0] == 0);
    CHECK(!lease_expire(&l, 15000));
    CHECK(!lease_expire(&l, 99999));

    /* a renewal in time prevents it */
    CHECK(lease_claim(&l, 20000, "phone", "P", 5, false, NULL) == LEASE_OK);
    CHECK(lease_claim(&l, 24000, "phone", "P", 5, false, NULL) == LEASE_OK);
    CHECK(!lease_expire(&l, 25000));                /* the first deadline has moved */
    CHECK(lease_expire(&l, 29000));

    /* timed out but not yet expired: another owner's claim goes through */
    CHECK(lease_claim(&l, 30000, "phone", "P", 5, false, NULL) == LEASE_OK);
    CHECK(lease_claim(&l, 35000, "server", "S", 10, false, &i) == LEASE_OK);
    CHECK(!strcmp(i.owner, "server") && i.expires_in_s == 10);
    CHECK(!lease_expire(&l, 35000));                /* it is the new holder's lease now */

    /* the late holder is treated like anyone else: it may claim a free lease again */
    CHECK(lease_expire(&l, 45000));
    CHECK(lease_claim(&l, 45000, "phone", "P", 5, false, &i) == LEASE_OK);

    /* release of a timed-out lease by a stranger is fine: nobody holds it */
    CHECK(lease_release(&l, 50000, "stranger", false, &i) == LEASE_OK && !l.held);
}

int main(void)
{
    test_owner();
    test_text();
    test_claim_renew_conflict();
    test_bad_args();
    test_release();
    test_expiry();
    printf(fails ? "%d of %d FAILED\n" : "all %d checks passed\n", fails ? fails : checks, checks);
    return fails != 0;
}
