#pragma once

#include "lease.h"

/**
 * The rig's one control lease (lease.h), with the clock, a lock and the
 * expiry timer around it. Safe from any task.
 *
 * When the lease runs out by timeout — not by release, not by a takeover —
 * its holder is presumed dead: both spins are stopped and the lights and the
 * laser switched off. A move in flight is left to finish.
 */

/** Call once, before the HTTP server starts. */
void control_init(void);

/** lease_claim on the rig's lease. `info` gets the lease as it stands afterwards. */
lease_result_t control_claim(const char *owner, const char *label, uint32_t ttl_s, bool force,
                             lease_info_t *info);

/** lease_release on the rig's lease. */
lease_result_t control_release(const char *owner, bool force, lease_info_t *info);

/**
 * May a state-changing request go ahead? `owner` is its X-Orbiter-Owner
 * header, NULL when it has none. When the answer is no, `holder` (may be
 * NULL) gets the lease that stands in the way.
 */
bool control_allows(const char *owner, lease_info_t *holder);

void control_info(lease_info_t *info);
