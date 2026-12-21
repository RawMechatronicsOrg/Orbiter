# Firmware API (REST + WebSocket)

The ESP32 exposes a small HTTP API. Bodies are `application/json`.

This API treats the device as a **generic 2-axis IP actuator** with
absolute angle feedback. It doesn't know it's a turntable. You can drop
this firmware on any 2-axis mechanism (gimbal, antenna rotator, ...) and
the server will still talk to it.

---

## `GET /health`

Liveness probe and capability report. Always responds immediately. A client
that drives the rig directly (a phone app) reads it once after discovery to
learn what this rig has.

**200**
```json
{
  "status": "ok",
  "device": "Orbiter",
  "chip": "ESP32-D0WD-V3",
  "revision": 3,
  "cores": 2,
  "mac": "d4:e9:f4:88:f3:e8",
  "free_heap_bytes": 214320,
  "uptime_ms": 83400,
  "reset_reason": "power_on",
  "idf_version": "v6.0.1",
  "api_version": 1,
  "firmware_version": "5059205-dirty",
  "firmware_built": "Nov 15 2026 07:31:02",
  "board": "wired",
  "wifi_mode": "station",
  "capabilities": {
    "lights": { "modes": ["off", "cross", "parallel", "neutral"] },
    "laser": true,
    "ota": true,
    "wifi_config": true,
    "control_lease": true,
    "stop": true,
    "poses": { "hz": 200, "len": 1024 },
    "elevation": { "min_deg": -25, "max_deg": 90 }
  }
}
```

| Field | Meaning |
|-------|---------|
| `reset_reason` | Why the chip last restarted: `power_on`, `software` (a restart the firmware asked for: `POST /reboot`, an update, new Wi-Fi settings), `brownout` (the supply dipped), `panic` (the firmware crashed), `task_watchdog` / `interrupt_watchdog` / `watchdog` (it hung), `external_pin`, `deep_sleep`, `sdio`, `unknown`. Read it after the rig drops off the network and comes back: `brownout` points at the power supply, `panic` and the watchdogs at the firmware. |
| `api_version` | Integer. Raised only when a client written against the current API would break (a route or field removed, renamed or changed in meaning). New routes and fields do not raise it — they show up under `capabilities`. Firmware older than this field has none of the capabilities below. |
| `firmware_version` | Version of the running image, from the descriptor the build embeds in it: `git describe` of the tree it was built from (a tag, or a commit hash; `-dirty` when the tree had uncommitted changes). |
| `firmware_built` | When the image was compiled (`Mmm dd yyyy hh:mm:ss`, the build machine's clock). Two builds of a `-dirty` tree share a version; this tells them apart. To decide whether an update is needed, compare both with the same fields of the image on offer — they sit in its header (`esp_app_desc_t`). |
| `board` | The **Board wiring** the image was built for: `wired` (jumper-wire bench) or `simple` (Orbiter-Simple carrier). |
| `wifi_mode` | `station` — on a Wi-Fi network; `ap` — on its own access point. See [`GET /wifi`](#get-wifi). |
| `capabilities.lights.modes` | The names [`POST /light`](#post-light) accepts, straight from the firmware's light table. |
| `capabilities.laser` | [`POST /laser`](#post-laser) exists. |
| `capabilities.ota` | [`POST /ota`](#post-ota) can work: the flash has a second app slot. `false` on a board still on the old single-app partition table. |
| `capabilities.wifi_config` | [`POST /wifi`](#post-wifi) and the access-point fallback exist. |
| `capabilities.control_lease` | The [control lease](#control-lease) exists: `POST /control/claim`, `/control/release`, the `X-Orbiter-Owner` header, `control` in `/state`. |
| `capabilities.stop` | [`POST /stop`](#post-stop) exists. |
| `capabilities.poses` | [`GET /poses`](#get-poses) exists: the pose log samples the encoders `hz` times a second and holds the last `len` samples, so a client that polls less often than every `len / hz` seconds loses some. |
| `capabilities.elevation` | The elevation travel `POST /move` enforces, in degrees. |

The firmware reports what it drives, not what is plugged in: `laser: true`
means the output exists, not that a laser is wired to it.

---

## `GET /state`

Current angles (live encoder reads), motor enable, coarse motion state,
per-axis spin flags, and persisted calibration.

Angles are in **user space** (raw encoder reading minus the calibration
zero). Azimuth wraps to `[0°, 360°)`. Elevation is signed.

**200**
```json
{
  "state": "idle",
  "motors_enabled": true,
  "light": "off",
  "laser": false,
  "spinning_az": false,
  "spinning_el": false,
  "azimuth":   { "angle_deg": 123.45 },
  "elevation": { "angle_deg":  -3.10 },
  "calibration": {
    "az_zero_raw_deg":   0.000,
    "el_zero_raw_deg": 138.296,
    "el_sign": 1
  },
  "runner": {
    "id": 17,
    "kind": "move",
    "status": "done",
    "result": { "azimuth_deg": 90.0, "elevation_deg": 45.0, "duration_ms": 1840 }
  },
  "motor_cal": {
    "active": false,
    "az": { "valid": true, "steps_per_deg": 62.2222, "max_speed_dps": 33.75, "dir_sign": 1 },
    "el": { "valid": false, "steps_per_deg": 0.0000, "max_speed_dps": 0.00, "dir_sign": 1 }
  },
  "control": { "owner": "phone-3fa9c1", "label": "Pixel 8", "expires_in_s": 24 }
}
```

`runner` is the task in flight or the last one that ran: `id`, `kind`
(`move`, `jog`, `motor_cal`), `status` (`running`, `done`, `timeout`,
`cancelled`, `error`) and a `result` that depends on the kind. Before the
first task it reads `"id": 0, "kind": "unknown", "status": "idle",
"result": {}`. `motor_cal` is each axis's stored motor
calibration and whether a calibration is running.

| `state` | Meaning |
|---------|---------|
| `idle` | Nothing in progress |
| `moving` | A `/move` request is in flight |
| `spinning` | At least one axis is in continuous spin |
| `error` | Motion error |

`control` is who holds the [control lease](#control-lease):
`{ "owner": null }` when it is free, otherwise the holder's `owner`, its
`label` and the seconds left before the lease runs out.

---

## `GET /poses`

The pose log: both encoder angles, sampled at a fixed rate and each stamped
with the ESP time it was read at, the rig's recent events, and the two ESP
times of a clock exchange. It exists for a client that films the rig while
it turns — the phone's laser sweep — and needs the machine's pose at each
frame's exposure time: it polls about every 100 ms, ties its clock to the
rig's with the exchange, and looks the poses up afterwards. Why it is shaped
this way, and how the phone uses it, is in
[SWEEP.md](SWEEP.md#firmware-get-poses). Read-only: never refused by the
[control lease](#control-lease).

**Query** — `GET /poses?after=19299&max=64`

| Parameter | Default | Notes |
|-----------|---------|-------|
| `after` | none | The last sequence number the caller holds; the reply starts with the one after it. Absent: from the oldest sample held. |
| `max` | 256 | Samples in the reply, at most. Above 256 counts as 256. `0`: no samples, only the times and the events — a pure clock exchange. |

**200** (compact on the wire; spread out here)
```json
{
  "t2_us": 123456789012,
  "hz": 200,
  "first": 18340,
  "last": 19363,
  "s": [
    [19300, 123456476210, 182.371, 35.004, 1203345, -40211, 9],
    [19301, 123456481208, 182.386, 35.004, 1203350, -40211, 9]
  ],
  "ev": [
    [123450001234, "laser", 1],
    [123450512345, "spin_az", 1]
  ],
  "stats": { "ok": 81234, "slow": 2, "failed": 0, "busy": 31,
             "win_last_us": 610, "win_max_us": 2480, "rest_ms_total": 26 },
  "boot": 3735928559,
  "t3_us": 123456789410
}
```

| Field | Meaning |
|-------|---------|
| `t2_us` | ESP time (`esp_timer_get_time()`, µs since boot) as the request arrived. |
| `t3_us` | ESP time just before the last of the reply went out. It is the **last** key on purpose: the phone takes `t4` once the whole reply is in, so everything before it — formatting and sending the samples — is sent first and counts between `t2` and `t3`, and only the tail (`boot`, `t3_us` and the end of the chunked encoding) leaves after it, in one write. |
| `stats` | What the sampler has been doing, so a thin log explains itself without a serial console. Readings since boot by outcome: `ok` (kept), `slow` (the pair took over 12 ms: dropped), `failed` (a read failed), `busy` (the bus was taken: nothing read). `win_last_us`: how long the last reading held the bus; `win_max_us`: the longest in the last 5 to 10 s. `rest_ms_total`: time spent resting since boot (see Gaps). Busy readings hold nothing and leave the windows alone. |
| `boot` | This boot's id: a random 32-bit number drawn when the rig started, the same in every reply until it restarts. A different `boot` than last time means a new clock and a new sequence. |
| `hz` | The sampling rate the rig is built with (`ORBITER_POSE_LOG_HZ`). |
| `first`, `last` | Oldest and newest sequence numbers held as the reply began. `first > after + 1`: the samples between were overwritten before anyone asked — a gap to record. Before the first sample after boot, `first` is 0 and `last` is -1. |
| `s` | Samples after `after`, oldest first, at most `max`: `[seq, t_us, az_deg, el_deg, az_steps, el_steps, flags]` (below). |
| `ev` | The last 32 events, oldest first: `[t_us, what, value]` (below). Every reply carries all of them; deduplicate by `t_us`. |

| Sample field | Meaning |
|--------------|---------|
| `seq` | +1 per stored sample, from 0 at boot, never reused while the rig is up. |
| `t_us` | ESP time in the middle of the two encoder reads (AZ, then EL; one register read each, 0.3 to 1.3 ms for the pair). |
| `az_deg`, `el_deg` | User angles, converted as `/state` converts them, to 3 decimals — from one read per axis, where `/state` takes the median of three. |
| `az_steps`, `el_steps` | The stepper microstep counters, read between the two encoders: +1 per microstep one way, -1 the other, since boot (a motor calibration zeroes its axis's counter). |
| `flags` | Bits: `1` laser on, `2` AZ spinning, `4` EL spinning, `8` motors energised, `16` a move or jog is running. |

| Event `what` | `value` | When |
|--------------|---------|------|
| `laser` | 0 / 1 | The laser output switched ([`POST /laser`](#post-laser), or the [lease running out](#when-the-lease-runs-out)). |
| `light` | 0 off, 1 cross, 2 parallel, 3 neutral | The light mode changed ([`POST /light`](#post-light), or the lease running out). |
| `spin_az`, `spin_el` | 0 / 1 | A [`/spin`](#post-spin) started the axis, or `/spin/stop`, `/stop` or the lease running out stopped it. Retuning a spinning axis is no event. |

An event is a change: switching off what is already off records nothing. Its
time is taken right after the pin or the step generator switched.

**Gaps.** A sample is skipped — never made up — when the encoder bus stays
busy for a scheduler tick (10 ms), when the two reads take longer than 12 ms
(their stamp, the middle, could be 6 ms from either read), and when a read
fails. Each sample is one register read per axis — not the median of three
`/state` uses — 0.3 to 1.3 ms for the pair. A pair that was kept costs no
rest, however slow; the sampler only holds the bus half of the time
overall, resting when kept pairs add up past that. After a failed reading or
a pair over 12 ms it stays off the bus ten times as long as that reading held
it, and from the second in a row at least a backoff doubling from 10 ms to
1 s. `stats` shows which of these is happening. The gap shows in `t_us`;
`seq` stays contiguous, it counts stored samples. A caller that falls more
than `len / hz` seconds behind (`capabilities.poses` in
[`/health`](#get-health); 5 s at the defaults) sees `first > after + 1`.

**Reboot.** A rig that restarts begins again at sequence 0 and ESP time 0,
with a new `boot`. Compare `boot`, not just `last < after`: by the time the
caller asks again, the new log may already have counted past its `after`.

**400** — `after` or `max` is not a non-negative integer. Other keys in the
query are ignored, however long the query (up to httpd's 512-byte URI).

The reply is sent in chunks (`Transfer-Encoding: chunked`) as it is formatted
— 256 samples are about 16 KB — and with `TCP_NODELAY` on the socket, so no
part of it waits for an acknowledgement.

---

## Control lease

Two clients can drive the rig at the same time — a phone app, and the
Orbiter server with its browser UI. So that they do not pull the axes in two
directions, one of them holds the **control lease**; while it is held, every
request that moves something, switches something on, stores something or
reboots must name the holder. Stopping and switching off never need it.

The lease is optional. **While nobody holds it, the API behaves as it always
did and no header is needed.** It lives in RAM: a reboot frees it.

### `POST /control/claim`

Take the lease, or renew it.

```json
{ "owner": "phone-3fa9c1", "label": "Pixel 8", "ttl_s": 30, "force": false }
```

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `owner` | string | yes | — | The client's id: 1 to 32 printable ASCII characters, no spaces (`phone-3fa9c1`, a short UUID). It also travels in the `X-Orbiter-Owner` header and is compared with it byte for byte, and a header cannot carry everything a JSON string can — hence the narrow alphabet. |
| `label` | string | no | `""` | A name for people, up to 32 characters of UTF-8 (`Pixel 8`, `Телефон`). No control characters. |
| `ttl_s` | int | no | 30 | How long the lease lasts, 5 to 120 seconds. A whole number. |
| `force` | bool | no | `false` | Take the lease even if someone else holds it. |

**200** — the lease is the caller's: it was free, had run out, or the caller
already held it
```json
{ "status": "ok", "owner": "phone-3fa9c1", "label": "Pixel 8", "expires_in_s": 30 }
```

Claiming again as the same `owner` renews the lease for a new `ttl_s` — that
is the **heartbeat**: a holder claims again well before the time is up (every
`ttl_s / 3`, say). Nothing else renews it; ordinary requests by the holder do
not.

**409** — someone else holds it and `force` is not set; the body is the
holder's lease
```json
{ "status": "held", "owner": "server-desk", "label": "Orbiter server", "expires_in_s": 12 }
```

**400** — the body is missing, too long or not a JSON object (`"bad body"`),
or a field is not as the table says (an `owner` with a space or a non-ASCII
character, a `ttl_s` of 3 or 5.5, ...).

`expires_in_s` is rounded up and is never 0 while the lease is held.

### `POST /control/release`

Give the lease up.

```json
{ "owner": "phone-3fa9c1" }
```

**200** `{ "status": "ok" }` — the caller held it, or nobody did.

**409** — someone else holds it (the same `held` body as above), unless the
request says `"force": true`.

**400** — bad body or bad `owner`.

### The `X-Orbiter-Owner` header

While a lease is held, these requests must carry the header
`X-Orbiter-Owner: <owner>`, equal to the holder's `owner`:

| Request | |
|---------|---|
| `POST /move`, `POST /spin`, `POST /test/jog` | |
| `POST /motors` | only `{"enabled": true}` |
| `POST /light` | every mode but `off` |
| `POST /laser` | only `{"enabled": true}` |
| `POST /zero`, `POST /calibrate`, `POST /calibrate/el_sign` | |
| `POST /motor/calibrate`, `POST /motor/calibration`, `POST /motor/compensation` | |
| `POST /wifi`, `POST /wifi/forget`, `POST /ota`, `POST /reboot` | |

Without the header, or with another owner in it, the request is not carried
out and answers **409** with the `held` body:

```json
{ "status": "held", "owner": "server-desk", "label": "Orbiter server", "expires_in_s": 12 }
```

(Other 409 answers are unchanged and look different: `{"status":"busy"}`
when a task is already running, an `error` with a message when the axes are
moving.)

**Never refused, lease or not, from anyone:** every `GET`, the `/ws/log`
stream, [`POST /stop`](#post-stop), `POST /spin/stop`,
`POST /motor/calibrate/cancel`, `POST /light {"mode":"off"}`,
`POST /laser {"enabled":false}`, `POST /motors {"enabled":false}`. Stopping
and switching off cannot be locked out.

Browsers may send the header from another origin: it is in the CORS allowed
headers.

### When the lease runs out

A lease that is not renewed in time is gone, and its holder is presumed dead:
**the firmware stops both spins and switches the lights and the laser off.**
A spin has no end of its own: without this, a phone that died in the middle
of a laser sweep would leave the table turning for good. A move in flight is
left to finish — it ends by itself. The spin stops show in
[`GET /poses`](#get-poses) as `spin_az` / `spin_el` events like any other.

Releasing the lease, or losing it to a forced claim, switches nothing off.

---

## `POST /move`

Drive one or both axes to target angles. **Asynchronous** — the firmware
queues the move and answers `202` at once with a `task_id`; the move runs on
the motion runner while the HTTP server stays free for `/state` and the
`/ws/log` stream.

**Request**
```json
{
  "azimuth_deg":   90.0,
  "elevation_deg": 45.0,
  "timeout_ms":  10000
}
```

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `azimuth_deg` | float | no | unchanged | Any value. Firmware picks the shortest path on the circle. |
| `elevation_deg` | float | no | unchanged | Must be in `[−25, +90]`. Out of range → 400. |
| `timeout_ms` | int | no | 15000 | The task ends with status `timeout` if the target is not reached in time. |
| `az_hz_max` | int | no | 0 | Per-move AZ top step rate (Hz). `0`/absent = compiled default; clamped to a safe band in firmware. The UI speed knobs flow in here. |
| `el_hz_max` | int | no | 0 | Per-move EL top step rate (Hz). Same semantics as `az_hz_max`. |

Omitting an axis leaves it at its current position.

**202** — accepted
```json
{ "status": "accepted", "task_id": 17, "kind": "move" }
```

The outcome arrives as a `task` frame on [`/ws/log`](#get-wslog-websocket)
and in `GET /state` → `runner`, keyed by `task_id`:

```json
{ "kind": "task", "task_id": 17, "status": "done",
  "result": { "azimuth_deg": 90.0, "elevation_deg": 45.0, "duration_ms": 1840 } }
```

`status` is `done`, `timeout` (not reached within `timeout_ms`), `cancelled`
(stopped by [`POST /stop`](#post-stop); `result` holds where the axes came to
rest) or `error`. A client that waits for a task to end must treat all four
as final.

**409** — another task is still running
```json
{ "status": "busy" }
```

**400** — bad request: neither axis given, or `elevation_deg` outside the
travel (`{"status":"error","message":"elevation_deg out of range -25..+90"}`).

### Arrival tolerance

| Axis | Tolerance | Source |
|------|-----------|--------|
| AZ | ± 1.0° | One AS5600 step ≈ 0.088°; debounced over 2 readings. |
| EL | ± 1.0° | One AS5600 step ≈ 0.088°; debounced over 2 readings. |

---

## `POST /spin`

Continuous rotation of one axis, open loop, at a driver step rate. Useful
for video sweeps or warm-up.

> **No range check on EL.** Unlike `/move`, a spin is not stopped at the
> elevation limits: on the v2 mechanics the arm meets the cross rail at
> −28.8°. Spin elevation only while watching it. (The Orbiter server stops
> an EL spin it started a few degrees before the limits, from the encoder
> reading.)

**Request**
```json
{ "axis": "az", "dir": "cw",  "step_hz": 2100 }
{ "axis": "el", "dir": "ccw", "step_hz": 350 }
```

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `axis` | `"az"` \| `"el"` | yes | — | |
| `dir` | `"cw"` \| `"ccw"` | no | `cw` | |
| `step_hz` | int | no | 525 | Driver step rate (1/16 microsteps). `0` or above 10000 falls back to 525. At the v2 gearing 1 °/s is about 62 Hz on AZ and 89 Hz on EL. |

**200**
```json
{ "status": "ok", "axis": "az", "dir": "cw", "step_hz": 2100 }
```

**409** — a move is running, or a motor calibration
(`{"status":"busy","message":"motor calibration running"}`). An axis that
is already spinning is retuned, not refused.

The pose frames on `/ws/log` carry `sp_az` / `sp_el` while an axis spins.

## `POST /spin/stop`

```json
{ "axis": "az" }      // or "el", "both"
```

**200** `{ "status": "ok" }`

Stops spins only; a move in flight is not affected. Never refused by the
[control lease](#control-lease).

## `POST /stop`

Stop everything that moves, whatever started it. No body is needed, and the
request is never refused — not by the [control lease](#control-lease), not by
a busy runner.

| In progress | What `/stop` does |
|-------------|-------------------|
| `/move` | The control loop ends at its next tick (12 ms): both axes stop where they are. The task ends with status `cancelled`. |
| `/spin` on either axis | Both spins stop, as `/spin/stop {"axis":"both"}`. |
| `/test/jog` | The pulses stop; the task ends `cancelled`. |
| `/motor/calibrate` | The run is abandoned; the task ends `cancelled` and the stored calibration is kept. |
| A task accepted but not started yet | It never starts and ends `cancelled`. |

The motors keep their enable state: an axis that was holding still holds
(send `POST /motors {"enabled":false}` to let go). The lights and the laser
are not touched.

**200**
```json
{
  "status": "ok",
  "stopped": { "move": true, "jog": false, "spin_az": false, "spin_el": false, "motor_calibration": false },
  "idle": true
}
```

`stopped` says what was running (or queued) and has been stopped; all
`false` when nothing was moving — still `200`. A task that reached its own
end in the same instant is not counted: its status says `done`, not
`cancelled`. The answer comes once the
runner has let go of the task, so with `idle: true` the next `POST /move` is
accepted right away. `idle: false` means the task had not ended within one
second: watch `runner` in `GET /state`.

A stopped task reports like any other: a `task` frame on `/ws/log` and
`runner` in `GET /state`, with `"status": "cancelled"`. (A calibration
stopped through the older `POST /motor/calibrate/cancel` still ends as
`error` with the message `cancelled`.)

---

## `POST /light`

Switch the flash LEDs. Only one is lit at a time: the previous one is turned
off before the new one comes on.

```json
{ "mode": "cross" }
```

| `mode` | Lit |
|--------|-----|
| `off` | Nothing |
| `cross` | The LED cross-polarised to the camera's filter |
| `parallel` | The LED polarised parallel to the camera's filter |
| `neutral` | The LED without a polariser |

**200** `{ "status": "ok", "mode": "cross" }`

**400** — `mode` is missing or not one of the four names.

The light is off after boot. `GET /state` reports it as `light`. Pins are in
[HARDWARE.md](HARDWARE.md#lights-and-laser).

## `POST /laser`

Switch the line laser. It is independent of the light.

```json
{ "enabled": true }
```

**200** `{ "status": "ok", "enabled": true }`

**400** — `enabled` is missing or not `true` / `false`.

The laser is off after boot. `GET /state` reports it as `laser`.

---

## `POST /calibrate`

Update encoder zero offsets. Persisted to NVS, survives reboot.

**Request**
```json
{ "axis": "el", "mode": "current" }
{ "axis": "az", "mode": "explicit", "az_raw_deg": 0.0 }
{ "axis": "both", "mode": "reset" }
```

| Mode | Effect |
|------|--------|
| `current` | Capture the current raw encoder reading as the new zero. |
| `explicit` | Set zero to the value in `az_raw_deg` / `el_raw_deg`. |
| `reset` | Restore factory defaults (`az = 0.0`, `el = 138.296`). |

**200**
```json
{
  "status": "ok",
  "axis": "el",
  "mode": "current",
  "az_zero_raw_deg":   0.000,
  "el_zero_raw_deg": 142.117
}
```

> `POST /zero` is kept as a backward-compatibility alias for
> `POST /calibrate {"mode": "current"}`.

---

## `POST /motor/calibration`

Write an axis's step ratio and/or handedness by hand. `POST /motor/calibrate`
measures them itself, but it turns the axis through full revolutions, so with
the elevation arm on it cannot run. After a driver or wiring change, measure
with short open-loop jogs (`POST /test/jog` and the raw angle from
`GET /test/encoder`) and write the result here.

```json
{ "axis": "el", "steps_per_deg": 88.8894, "dir_sign": -1 }
```

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `axis` | `"az"` \| `"el"` | yes | |
| `steps_per_deg` | float | no | Microsteps per degree, 1..2000. Left out: the stored ratio stays. |
| `dir_sign` | `1` \| `-1` | no | `1` when a `ccw` jog makes the raw encoder angle grow. Left out: the stored one stays. |

At least one of `steps_per_deg` and `dir_sign` is required. The speed ceiling
and the deviation profile of the stored calibration are kept. The values are
persisted and survive a reboot.

**200** `{ "status": "ok", "axis": "el", "steps_per_deg": 88.8894, "dir_sign": -1 }`

**400** — a field is missing or out of range. **409** — an axis is moving, or
a motor calibration is running.

A wrong `dir_sign` makes the closed loop drive away from its target, so check
it with one short `POST /move` before anything longer.

---

## `POST /reboot`

Restart the firmware. Acks **200** first; the actual reboot fires ~500 ms
later so the response reaches you.

**200**
```json
{ "status": "ok", "message": "rebooting" }
```

---

## `GET /wifi`

Which network the rig is on, and where its credentials come from. The
password is never reported.

**200** — on a Wi-Fi network
```json
{
  "mode": "station",
  "ssid": "HomeNet",
  "ip": "192.168.1.42",
  "rssi_dbm": -52,
  "credentials": "stored",
  "station_ssid": "HomeNet",
  "ap_ssid": "Orbiter-F3E8",
  "ap_clients": 0
}
```

**200** — on its own access point
```json
{
  "mode": "ap",
  "ssid": "Orbiter-F3E8",
  "ip": "192.168.4.1",
  "rssi_dbm": null,
  "credentials": "stored",
  "station_ssid": "HomeNet",
  "ap_ssid": "Orbiter-F3E8",
  "ap_clients": 1
}
```

| Field | Meaning |
|-------|---------|
| `mode` | `station` or `ap` (the same value as `wifi_mode` in `/health`). |
| `ssid` | The network the rig is on now: the joined network in `station` mode, its own access point in `ap` mode. |
| `ip` | The rig's address on that network. Always `192.168.4.1` in `ap` mode. |
| `rssi_dbm` | Signal strength of the joined network, in dBm. `null` in `ap` mode. |
| `credentials` | Where the station credentials come from: `stored` (NVS, written by `POST /wifi`), `build` (menuconfig, baked into the image) or `none`. |
| `station_ssid` | The network the station joins — in `ap` mode, the one it could not join. Empty with `credentials: "none"`. |
| `ap_ssid` | The name of the rig's own access point: `Orbiter-` and the last two bytes of `mac`. Known in both modes, so an app can tell the user what to look for. |
| `ap_clients` | Devices connected to the access point. `0` in `station` mode. |

The rig is in `ap` mode when it cannot get an address on a network: no
credentials, a wrong password, the network out of range. It gets there
after 10 quick retries or 30 s, whichever comes first, at boot and after
losing the network later. From there it tries the station
again every 30 s — but not while a device is connected to the access point —
and takes the access point down once it has joined. How to set a rig up
from a phone is in [FIRMWARE.md](FIRMWARE.md#wi-fi).

## `POST /wifi`

Store a Wi-Fi network on the rig (NVS) and reboot onto it. Acks **200**
first; the reboot fires ~500 ms later.

```json
{ "ssid": "HomeNet", "password": "correct horse" }
```

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `ssid` | string | yes | 1 to 32 bytes (UTF-8). |
| `password` | string | yes | 8 to 63 bytes (WPA2 passphrase, no control characters), or `""` for an open network. |

JSON escapes in both strings are decoded (`\"`, `\\`, `\uXXXX`), so any
SSID or password can be sent.

**200**
```json
{ "status": "ok", "message": "saved, rebooting" }
```

The password is not echoed and not logged. If the reboot timer cannot be
created, the message is `"saved, reboot to join it"` — send `POST /reboot`.

After the reboot the rig is on the new network, under a new address: find it
again by mDNS (`orbiter.local`, `_orbiter._tcp`). If it could not join —
after 10 retries or 30 s, whichever comes first — it is back on its access
point, with the network still stored: check `station_ssid` in `GET /wifi`
and send it again.

| Code | When |
|------|------|
| 400 | The body is missing, too long or not a whole JSON object (`"bad body"`); `ssid` or `password` is missing, not a JSON string, or outside the limits above. |
| 409 | An axis is moving or spinning — stop it first. |
| 500 | The NVS write failed; nothing was changed and the rig does not reboot. |

## `POST /wifi/forget`

Erase the stored network and reboot. The rig goes back to the build-time
credentials; an image built without any comes up on its access point. No
body.

**200**
```json
{ "status": "ok", "message": "forgotten, rebooting" }
```

**409** — an axis is moving. **500** — the NVS write failed.

---

## `POST /ota`

Update the firmware over Wi-Fi. The request body is the **raw app image**
(`build/orbiter.bin`), not JSON; the firmware streams it into the inactive
OTA slot.

```bash
curl --data-binary @build/orbiter.bin http://<esp-ip>/ota
```

Before the image is accepted the firmware checks that the axes are idle,
that the body is not empty, and that it fits the slot. While the image is
written the motors are disabled. On success the slot becomes the boot
partition and the device reboots about 500 ms after the response.

A new image confirms itself once it is reachable: its HTTP server is up and
it has joined the Wi-Fi network — or, on its own access point, it has
answered a request. If that does not happen within 120 s of boot, the
bootloader rolls back to the previous image. So after an update sent over
the access point, connect to the access point again and make a request
(`GET /health` will do) within that time; the access point itself can take
up to 30 s of it to reappear. An image that is not confirmed yet refuses the
next update (`500`, `esp_ota_begin failed`) — that answer confirms it, so
send the update again. The stored calibration and the stored Wi-Fi network
(NVS) are not touched by an update.

**200** — image written and verified; rebooting
```json
{ "status": "ok", "message": "updated, rebooting" }
```

If the reboot timer cannot be created, the message is
`"updated, reboot to run it"` — send `POST /reboot`.

Errors have the form `{ "status": "error", "message": "..." }`:

| Code | When |
|------|------|
| 400 | The image is not an Orbiter firmware image (it belongs to another project), the body is empty, or the written image failed verification (checksum / hash). |
| 409 | An axis is moving or spinning — stop it first. |
| 413 | The image is larger than the OTA slot. |
| 500 | Any other failure: no OTA slot (flash the OTA partition table over USB once), out of memory, receive timeout, or a flash write / boot-partition error. |

> **First flash over USB.** A board with the old single-app partition table
> has no OTA slot. Flash it once with `idf.py -p COM3 flash`; some ESP32
> dev-board clones need **BOOT** held while `esptool` prints `Connecting...`
> (see [FIRMWARE.md](FIRMWARE.md#updating-over-wi-fi)). After that, use
> `/ota`.

---

## `GET /ws/log` (WebSocket)

Streaming feed of curated firmware events. Each text frame is one JSON
object:

```json
{ "seq": 142, "ts_ms": 83400, "lvl": "I", "tag": "motion", "msg": "move done in 1840 ms — AZ=90.00° EL=45.00° OK" }
```

| Field | Description |
|-------|-------------|
| `seq` | Monotonic counter since boot. Use for client-side ordering. |
| `ts_ms` | Milliseconds since boot. |
| `lvl` | `"I"` / `"W"` / `"E"`. |
| `tag` | Module tag — `motion`, `http`, `encoder`. |
| `msg` | Pre-formatted message. |

Up to 4 concurrent clients. Only operational events are emitted — this is
**not** a mirror of `ESP_LOGx` (that would risk recursion through Wi-Fi /
HTTP logs).
