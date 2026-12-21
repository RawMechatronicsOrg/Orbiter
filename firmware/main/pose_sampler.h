#pragma once

#include "pose_log.h"
#include <stdint.h>

/**
 * The pose log (pose_log.h) on the rig: a task that samples both encoders at
 * CONFIG_ORBITER_POSE_LOG_HZ into a ring of CONFIG_ORBITER_POSE_LOG_LEN
 * samples, the rig's events, and the lock around both. GET /poses reads them
 * through the functions below; docs/SWEEP.md is the contract.
 *
 * Everything here is safe from any task. The event hook may be called before
 * pose_sampler_init (the event list needs no setup), but not from an ISR.
 */

/** Start the sampler. After motion_init and motion_runner_init: it reads through both. */
void pose_sampler_init(void);

/**
 * Record a rig event. `t_us` is esp_timer_get_time() taken where the output
 * was switched — by the caller, so the time is the switch's, not this call's.
 */
void pose_sampler_event(pose_event_kind_t kind, uint8_t value, int64_t t_us);

/** pose_ring_span on the rig's ring. */
void pose_sampler_span(int64_t *first, int64_t *last);

/** pose_ring_begin on the rig's ring, under one lock. Keep `n` small, as for pose_sampler_copy. */
uint32_t pose_sampler_begin(const pose_query_t *q, int64_t *first, int64_t *last,
                            uint64_t *from, uint32_t *left, pose_sample_t *out, uint32_t n);

/** This boot's id: a random number drawn at pose_sampler_init, the same until the next reboot. */
uint32_t pose_sampler_boot(void);

/** A copy of the sampler's counters (pose_stats_t). */
void pose_sampler_stats(pose_stats_t *out);

/** pose_ring_copy on the rig's ring. Keep `n` small: the copy is made under a spinlock. */
uint32_t pose_sampler_copy(uint64_t from, pose_sample_t *out, uint32_t n);

/** pose_events_copy on the rig's events; `out` has room for POSE_EVENTS_LEN. */
uint32_t pose_sampler_events(pose_event_t *out);
