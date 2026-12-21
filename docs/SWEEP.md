# Laser sweep: continuous rotation, laser on, video in chunks

A sweep is a scan in which the table turns without stopping while the line
laser is on and the phone films. Every video frame holds one laser profile, so
a turn at 3 deg/s filmed at 30 fps gives 3600 profiles per ring, against 62 in
a stop-and-shoot scan. The geometry of each frame comes from the machine: the
table and arm angles at the moment the frame was exposed, read from the
encoders. That makes two things exact that a stop-and-shoot scan never needed:
when each frame was exposed, and where the machine was at that moment.

This document is the contract between the three parts that take part, and the
reference for the one that uses the result:

| part | what it does | where |
|---|---|---|
| firmware | samples both encoders at a fixed rate, time-stamps every sample in microseconds, serves them | `firmware/main/` (`GET /poses`) |
| server | the master: drives the rig and the capture node, stores the film and the logs in the scan | `server/orbiter_server/scan_task.py`, [Scan with sweeps](#scan-with-sweeps) |
| capture node (a phone) | films the stretches the server asks for, cuts the film into chunks, logs the clock exchanges with the rig | [Capture node: recording](#capture-node-recording) |
| processing | turns frames + samples into a point cloud | offline, on the host's GPU |

**Superseded: the phone as the master.** This document first described a
sweep the phone app ran on its own — it drove the rig, filmed and uploaded the
result to the host API ([Phone: what a sweep records](#phone-what-a-sweep-records)
to [Host: storing a sweep](#host-storing-a-sweep)). The phone app no longer
drives sweeps: the server runs every sweep as part of a scan
([Scan with sweeps](#scan-with-sweeps)), and the capture node films. Those
sections stay for the file formats they define (the server stores the same
files) and for sessions recorded that way.

## Clocks

Three clocks are involved, and only two of them matter.

- **Phone camera clock.** The `SENSOR_TIMESTAMP` of every frame, in
  nanoseconds. When the camera reports
  `SENSOR_INFO_TIMESTAMP_SOURCE == REALTIME` this is
  `SystemClock.elapsedRealtimeNanos()`; when it reports `UNKNOWN` the phone
  uses `System.nanoTime()` and says so (see `timestamp_source` below). Every
  phone time in a sweep is on this clock.
- **ESP clock.** `esp_timer_get_time()`, microseconds since the rig booted.
  Every machine sample and rig event is on this clock.
- Wall clock (UTC): only for naming and display. Never used to align anything.

The two are tied together by the four-timestamp exchange NTP uses, done on
every poll of `GET /poses` (below): the phone notes `t1` just before it sends
the request and `t4` just after the whole response has arrived, the rig puts
`t2` (request received) and `t3` (response about to be sent) into the reply.
Then

    offset = ((t2 - t1) + (t3 - t4)) / 2      ESP time minus phone time
    delay  = (t4 - t1) - (t3 - t2)            round trip on the wire

Processing fits `esp = a + b * phone` to the exchanges with the smallest
`delay` (the lower envelope), which also takes out the drift between the two
crystals (tens of ppm, a few ms over a ring). On a quiet LAN the minimum delay
is a few ms, so the clocks agree to about 1-3 ms. At 3 deg/s that is 0.01 deg
of table, 0.02 mm at a radius of 100 mm.

The laser gives an independent check: the rig logs the microsecond at which
it switched the laser on or off, and the first frame with (or without) a line
must fall there.

## Firmware: `GET /poses`

A sampler task reads both AS5600 encoders at a fixed rate (default 200 Hz,
Kconfig `ORBITER_POSE_LOG_HZ`) and writes each sample into a ring buffer
(default 1024 samples, Kconfig `ORBITER_POSE_LOG_LEN`, about 5 s at 200 Hz).
Each sample is time-stamped with `esp_timer_get_time()` taken in the middle of
the two reads, so the time belongs to the angles, not to whenever the sample
was sent. A sample whose encoder bus was busy is skipped, not invented; the
gap shows in the times. The angles are the firmware's own user-space angles,
the same ones `/state` and the pose stream report (linearised through the
motor calibration).

Request: `GET /poses?after=<seq>&max=<n>`. `after` is the last sequence number
the caller holds (default: none, start from the oldest held); `max` caps the
samples in one reply (default and upper bound 256). `max=0` returns no
samples and serves as a pure clock exchange. No lease is needed.

Reply (`200`, JSON):

```json
{
  "t2_us": 123456789012,
  "t3_us": 123456789410,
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
  ]
}
```

- `t2_us`, `t3_us`: ESP time when the request arrived, and just before the
  last piece of the reply is sent (both microseconds, integers). The reply
  goes out in chunks and `t3_us` is its last key, so the time spent
  formatting falls between `t2` and `t3`, where the offset formula expects
  it.
- `first`, `last`: the oldest and newest sequence numbers in the ring now
  (`0` and `-1` while the ring is empty). If `first > after + 1` the samples
  between were overwritten before anyone asked for them; the caller records
  the gap.
- `s`: samples after `after`, oldest first, at most `max`. Each one is
  `[seq, t_us, az_deg, el_deg, az_steps, el_steps, flags]`: sequence number
  (increments by one per stored sample, never reused while the rig is up), ESP
  time, the two encoder angles in degrees (3 decimals), the two stepper
  microstep counters (`stepper_position`), and a bit field: `1` laser on,
  `2` AZ spinning, `4` EL spinning, `8` motors energised, `16` a move or jog
  is running.
- `ev`: rig events with their exact ESP time, oldest first, the last 32 the
  rig holds: `[t_us, what, value]` with `what` one of `laser` (value 0/1),
  `light` (0 off, 1 cross, 2 parallel, 3 neutral), `spin_az`, `spin_el`
  (0/1). The time is taken where the GPIO or the step generator is switched.
  The caller deduplicates by the whole triple `(t_us, what, value)`: when the
  lease runs out the light and the laser are switched off a microsecond or
  two apart and can share a `t_us`.

- `stats`: what the sampler has been doing, so a thin log explains itself:
  `{"ok": N, "slow": N, "failed": N, "busy": N, "win_last_us": N,
  "win_max_us": N, "rest_ms_total": N}`. Readings since boot by outcome
  (`ok` kept, `slow` over 12 ms and dropped, `failed`, `busy` — the bus was
  taken, nothing read), how long the last reading held the bus and the
  longest in the last 5 to 10 s, and the time spent resting since boot. The
  caller parses it by key; it is for diagnosis, not for geometry.
- `boot`: a random number the rig draws at start-up, the same in every reply
  until it restarts.

A rig that reboots starts again at sequence 0 and ESP time 0 with a new
`boot`. The caller treats a changed `boot` (or `last < after`, or `t2_us`
going backwards) as a new clock: it ends the current log segment and logs a
`reboot` record before anything from the new clock. Processing also splits
where `t2_us` or a sample's `seq` goes backwards, so a `reboot` line written a
record late does not join two clocks.

A malformed `after` or `max` is a `400`. `GET /health` announces the log as
`capabilities.poses: {"hz": …, "len": …}`; a rig without it has no `/poses`.

Each sample reads each encoder once — one register read, linearised as
`/state` does it but without `/state`'s median of three — and is stamped in
the middle of the pair. A pair takes 0.3 to 1.3 ms; one slower than 12 ms is
dropped (its stamp could be 6 ms from either read, 0.02 deg at 3 deg/s). The
sampler holds itself to half of the encoder bus: a kept pair costs no
rest, but kept pairs that add up past the half make it pause, and a failed
read or a pair over 12 ms costs a rest ten times its length, more for a run
of them. A ring slot is 24 bytes (24 KB at the
default length). The AS5600's own filter adds a fixed lag of a few
milliseconds that the stamp does not include: at 3 deg/s, 0.01 deg.

## Phone: what a sweep records

*Superseded as a way to run a sweep (the phone app no longer drives one, see
the note at the top); the files below are still the ones a scan with sweeps
stores.*

A sweep is a phone session (`orbiter.native.photo_session.v1`, the format the
host API already takes) with a `sweep/` directory beside the usual files. A
session may hold photographs too (stills taken during the run); a pure sweep
has none.

```
<session_id>/
    session.json          written once, before the first frame; the "sweep" block below
    sweep/video_0001.mp4  5 s of film, a self-contained MP4 that starts on a key frame
    sweep/video_0001.json the frames of that chunk, one record each (below)
    sweep/rig_0001.jsonl  machine samples, clock exchanges and events for about 5 s
    sweep/video_0002.mp4
    ...
    sweep/run.json        written once at the end: what actually happened
```

Every file in `sweep/` is written under a temporary name (`.<name>.part`) and
renamed into place when it is complete; it never changes afterwards. A file
that has its final name is finished and can be uploaded. Numbers start at 1
and are written `%04d`: four digits, or five or six without a leading zero
(`video_0001`, `video_12345`; never `video_00001`), so one file has one name.
Video chunks and rig segments are numbered independently.

### `session.json`

The usual fields of a phone session (`schema`, `session_id`, `started_utc`,
device) plus:

```json
"sweep": {
  "version": 1,
  "camera": {
    "camera_id": "0",
    "timestamp_source": "realtime",
    "active_array": [4080, 3060],
    "video_size": [4000, 3000],
    "fps": 30,
    "codec": "video/hevc",
    "bitrate": 80000000,
    "bitrate_mode": "vbr",
    "key_frame_interval_s": 1,
    "chunk_s": 5,
    "sensor_orientation": 90,
    "exposure_ns": 4000000,
    "iso": 200,
    "focus_diopters": 2.22,
    "ois": false,
    "zoom": 1.0
  },
  "rig": {"address": "192.168.0.148", "pose_hz": 200},
  "plan": {
    "rings_el_deg": [25, 35, 45, 55, 65],
    "az_speed_deg_s": 3.0,
    "step_hz": 187,
    "turn_deg": 380,
    "laser": true,
    "light": "off"
  }
}
```

- `video_size` has the aspect of `active_array` and the camera crops nothing
  else (zoom 1.0, stabilisation off), so the still calibration's intrinsics
  scale to the video by `video_size / calibration_size` exactly.
- `focus_diopters` is held fixed for the whole sweep; it should be the focus
  the rig was calibrated at, because the intrinsics change with focus.
- `timestamp_source` is `realtime` or `unknown` (see [Clocks](#clocks)).
- `bitrate` is high on purpose: inter-frame prediction can smear a thin laser
  line, and most of a laser frame is dark, so the bits go to the line.
  `bitrate_mode` is `vbr` or `cq`.
- `plan.light` is `off`, `cross`, `parallel` or `neutral`. With a light on,
  the platform tiles stay visible in the same frames as the laser line, which
  gives a pose per frame from the tiles as a check on the machine model.
- `plan` is what the phone set out to do; `run.json` is what it did.

### `video_NNNN.mp4` and `video_NNNN.json`

HEVC (H.264 where the phone has no HEVC encoder) in MP4, no B-frames, a key
frame every `key_frame_interval_s`. A chunk is closed at the first key frame
at or after `chunk_s` seconds and the next one starts with that key frame, so
every chunk decodes on its own and no frame is lost or repeated between
chunks. The MP4 container rebases time stamps, so the absolute time of a frame
is in the sidecar, not in the MP4: frame `k` of the MP4 in presentation order
is record `k` of `frames`. The differences between consecutive MP4 time stamps
equal those of `ts_ns`, which processing checks.

```json
{
  "chunk": 1,
  "file": "video_0001.mp4",
  "codec": "video/hevc",
  "size": [4000, 3000],
  "frames": [
    {"ts_ns": 218388468934294, "frame_number": 4711, "exposure_ns": 4000000,
     "iso": 200, "skew_ns": 18400000, "duration_ns": 33333333,
     "focus_diopters": 2.22, "physical_id": "5"}
  ]
}
```

- `ts_ns`: `SENSOR_TIMESTAMP`, the start of exposure of the first sensor row.
  The encoder's input is put on the sensor's time base
  (`TIMESTAMP_BASE_SENSOR`, Android 13+) so its time stamps can be joined to
  the capture results. A frame whose capture result never arrived still gets
  a record: `ts_ns` from its encoder time (microsecond precision), every
  other field null.
- `physical_id`: the physical camera a logical multi-camera used for the
  frame (`LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID`), null otherwise. The
  intrinsics belong to one lens; processing keeps the frames of the lens most
  frames used and counts the others.
- `skew_ns`: `SENSOR_ROLLING_SHUTTER_SKEW`, start of the first row to start of
  the last row. Row `r` of `R` (sensor rows, before any rotation) is exposed
  from `ts_ns + skew_ns * r / (R - 1)` for `exposure_ns`.
- `frame_number`: the capture result's frame number, to spot frames the
  encoder dropped.
- Only frames that are in the MP4 are listed, in the MP4's order.

### `rig_NNNN.jsonl`

One JSON object per line, in the order the phone received them. The phone
polls `GET /poses` about every 100 ms while the sweep runs and closes a
segment every `chunk_s` seconds.

```json
{"k":"x","t1_ns":218388400000000,"t2_us":123456789012,"t3_us":123456789410,"t4_ns":218388408120000,"boot":2864434397}
{"k":"s","seq":19300,"t_us":123456476210,"az":182.371,"el":35.004,"az_steps":1203345,"el_steps":-40211,"f":9}
{"k":"ev","t_us":123450001234,"what":"laser","v":1}
{"k":"gap","after":18000,"first":18340}
{"k":"cmd","t_ns":218388300000000,"what":"spin","body":{"axis":"az","dir":"cw","step_hz":187}}
{"k":"reboot","t_ns":218399000000000}
```

- `x`: one clock exchange per poll (see [Clocks](#clocks)).
- `s`: one machine sample, copied from the reply.
- `ev`: one rig event, written once (deduplicated by `(t_us, what, value)`).
- `gap`: samples the ring lost before the phone asked.
- `cmd`: a command the phone sent to the rig, with the phone time just before
  sending; for reading the run, not for geometry.
- `reboot`: the rig's sequence went backwards; ESP times before and after are
  different clocks.

### `run.json`

Written once when the sweep ends, however it ends:

```json
{
  "ended_utc": "2026-11-18T17:31:02Z",
  "outcome": "done",
  "reason": "",
  "video_chunks": 132,
  "rig_segments": 133,
  "physical_ids": ["5"],
  "rings": [
    {"el_deg": 25.0, "az_start_deg": 0.12, "az_turned_deg": 380.4,
     "t_start_ns": 218388400000000, "t_end_ns": 218515200000000}
  ]
}
```

`outcome` is `done`, `stopped` (by the user) or `failed` (with `reason`).

## Phone: running a sweep

*Superseded: the phone app no longer drives the rig. The server runs the
sweeps of a scan ([Scan with sweeps](#scan-with-sweeps)).*

1. Lights off, laser off. Claim the control lease and keep renewing it.
2. Open the camera with the sweep's fixed profile (manual exposure, ISO and
   focus, white balance locked, OIS and video stabilisation off, zoom 1.0) and
   start the encoder and the `GET /poses` poller. A burst of `max=0` polls
   before the first ring gives the clock fit a good start.
3. For each ring: move EL to the ring (closed-loop move, wait until idle),
   switch the laser on, start `POST /spin {"axis":"az","dir":"cw","step_hz":…}`,
   wait until the logged AZ has advanced `turn_deg` from where the spin
   started, `POST /spin/stop`, switch the laser off.
4. Release the lease, close the last chunk and segment, write `run.json`.
   Laser off, lights off and the spin stopped on every way out, including
   errors and leaving the screen. If the phone dies instead, the lease runs
   out and the rig does the same by itself.

Filming runs from step 2 to step 4 without a break; the moves between rings
are filmed too and cost a few chunks. Each closed chunk and segment is handed
to the upload at once (the session is open, so the upload sends what is there
and comes back for more); the host has most of the sweep before it ends.

## Host: storing a sweep

*Superseded with the phone-driven sweep: no phone app uploads sweeps now. The
routes stay, dormant.*

See [HOST_API.md](HOST_API.md), "Sweep files". In short:
`PUT /host/sessions/{id}/sweep/{name}` stores one file of `sweep/`, by the
same rules as a photograph: idempotent, never overwritten, refused after the
session is finished. The session status lists the sweep files the host holds,
and finish takes the phone's count of them.

## Processing

`native/orbiter_native/sweep.py` (`orbiter-sweep`), tests in
`native/tests/test_sweep.py`:

    orbiter-sweep <session_dir> --calibration <run_dir> --out <dir>
                  [--plane FILE[:TAG]] [--frame-step N] [--cpu]

`run_dir` is a calibration run made in the same rig state as the sweep (its
`report.json` holds the camera and the machine model); the cloud comes out in
that run's map frame, the frame of the stop-and-shoot scans' clouds.

1. Read the rig segments in order, split at reboots. Fit
   `esp = a + b * phone` to the exchanges on the lower envelope of `delay`
   (the fastest exchange of every 2 s, then a line, refitted without
   outliers).
2. Smooth the encoder track with a local straight line, +-0.15 s: the
   staircase of 0.088 deg counts averages out.
3. Decode each chunk (OpenCV, no rotation from the container) and find the
   stripe per column (centroid above half the peak in +-30 px; a blob wider
   than that is dropped), on the GPU when torch has CUDA. For each stripe
   pixel, its row time `ts_ns + skew_ns * r / (R - 1) + exposure_ns / 2`,
   mapped to ESP time, gives AZ and EL; the machine model gives the pose.
4. Back-project the pixel (intrinsics scaled to the video size), meet the
   laser plane, transform to the map frame.
5. The laser plane is given (`--plane`) or solved from the bare platform
   tiles, each at its own pose from the run's `map.json` (the map's z = 0 is
   the reference tile, not the table: the other tiles sit up to 10 mm off it
   and 4.4 deg tilted). Within one ring the table does not move in the
   camera, so one ring gives only a line of tile points: solving needs two
   rings or more. Each ring's table stripe is the one straight image line
   every frame of the ring shares; its pixels' rays meet the tiles at points
   of the laser plane, fitted by RANSAC.

Outputs: `sweep_map_mm.ply` (coloured by ring), `sweep_points.npz` (point,
ring, frame, chunk, pixel, peak, az, el), `sweep_report.json` (clock fit per
epoch, video checks: frame counts and time stamps against the sidecars,
points per ring, the plane, and `laser_sync`: for every laser switch the rig
logged, the lag of the first frame that agrees with it, which must be within
one frame period if the clocks are right).

Verified on synthetic data only (no sweep has been recorded yet): a known
machine, plane and scene, a table turning at 15 deg/s with an 18 ms readout,
noisy clock exchanges with drift, encoder counts quantised to 0.088 deg. The
points come back on their surfaces to 0.1 mm (95th percentile); without the
rolling-shutter correction they do not.

## Scan with sweeps

The stop-and-shoot scan and the laser sweep in one scan. The server runs it
(`scan_task`), as it runs every scan: at each stop of the ring grid the
capture node takes the plan's photographs (neutral, cross, parallel, laser),
and every move from one stop to the next along a ring is a sweep — the table
turns at the sweep speed with the laser on while the capture node films. The
result is one scan: its photographs as always, plus `sweep/`.

Why both. The photographs give COLMAP texture and dense points, and each
stop's photograph gives a pose from the tiles (~1 mm) at a known encoder
angle. The sweep gives 100x the laser profiles. Its poses come from the
machine model (1-2 mm off between rings), and the stops on either side of a
sweep say how far off the model is there: processing corrects the sweep's
poses by the error measured at the stops. The laser photograph at each stop
is a full-resolution, uncompressed copy of a profile the film also holds, the
check that the video does not smear the line.

### The run

The plan is the discrete plan (rings x azimuth step, actions per stop) plus
`sweep`: `{"speed_deg_s": 3.0, "light": "off", "chunk_s": 5, "fps": 30,
"bitrate": 80000000, "bitrate_mode": "vbr", "exposure_ns": null, "iso": null,
"lead_deg": null}` (`exposure_ns`, `iso` null: the node's locked photo
profile; `lead_deg` null: the speed times 0.15 s, below). The speed is at most
30 deg/s; the video settings have the node's limits (`chunk_s` 1-60, `fps`
1-120, `bitrate` 1e6-1e9, an exposure that fits a frame). A plan without
`sweep` is a stop-and-shoot scan, as before.

Before anything moves the scan is refused when the camera is not a capture
node that lists `record` in its `/capabilities`, when the rig reports no
laser, or no light of `sweep.light`.

1. Open a recording on the capture node (`POST /record/open`, below) with the
   rig's address (a hosted node: a clock URL on the rig), before the scan is
   created and before anything moves: a node that will not film refuses the
   scan here, with its reason, at no cost. The node starts polling the rig's
   `GET /poses` and keeps doing so until the recording is closed, so the
   clock fit sees the whole scan. From the scan's start to the close the
   server logs the rig's samples too ([Two wires](#two-wires-one-scan)).
2. Lights off, laser off, as for any plan that lights its own photographs. Then,
   on a calibrated rig, one photograph of the platform's tiles between the
   rings, as every scan starts (`server/README.md`, "Geometry calibration").
3. For each stop of the path, in path order:
   - Arrive. From the stop the rig stands on (the previous one on the same
     ring, or the previous ring's last stop): a sweep (below). The first stop
     of the scan, and a stop after one the rig did not reach: a move.
   - The closed-loop move onto the stop (exact position), settle, take the
     plan's photographs, as a scan always does. No still is asked for while
     the node films.
4. After the last stop: one more sweep from it to the ring's first stop plus
   360 deg, so the last ring is closed too.
5. Close the recording (`POST /record/close`), fetch the rest of its files
   into the scan's `sweep/`, write the manifest.

A sweep from stop A (az_a, el_a) to stop B (az_b, el_b):
- lights as `sweep.light` (off by default), laser on, `POST /record/start`
  (it returns once the first frame is in the film);
- spin AZ in the direction that increases the azimuth at the step rate for
  `speed_deg_s` (the AZ steps per degree the server keeps: measured by the
  motor calibration, the gear ratio's 62.2 until then, so 3 deg/s is
  187 Hz), until the logged azimuth has advanced to `az_b` (unwrapped, so
  338 -> 372 crosses 360) less `lead_deg`, the pose stream's latency at the
  sweep speed. The direction is found on the first sweep: it spins `cw` and
  watches the azimuth move 0.5 deg; the wrong way, it stops and spins `ccw`.
  It is kept for the scan and recorded (`sweep.direction`);
- a sweep that leaves a ring goes on at least to that ring's first stop plus
  360 deg, so every ring is closed, not only the last: off a staggered ring
  the next ring's first stop comes before that, and the move onto it comes
  back;
- `POST /spin/stop`, `POST /record/stop`, laser off, the sweep's light off
  (so it is not in the next photograph);
- the closed-loop move onto B then puts the rig exactly on the stop; on a
  ring change it is also the EL move, at az_b, with the laser off and
  nothing filmed.

A sweep that has not arrived after twice the time it should take plus 5 s is
stopped (spin, film, laser and light) and recorded as `timeout`; one that
fails otherwise as `failed`. Either only loses that sweep's laser data: the
scan goes on to B with the closed-loop move, and a failed first sweep leaves
the direction to the next one. Stop, a take-over of the rig or a server
shutdown during a sweep ends it as `stopped` the same way. However the scan
ends, the spin is stopped, the laser and the light are off, the recording is
closed, the photographs taken are stored, then the rest of the recording's
files are fetched, and the control lease is given back. A `/record/stop` or
`/record/close` that gets no answer is tried three times, 2 s apart (a stop
again once the laser is off); a recording that still could not be closed is
in the manifest (`sweep.closed.error`) and told to the operator, and the node
closes it itself after 60 s without the server. A server shutting down has
15 s for all this: it closes the recording and stores the photographs, and
leaves the files not fetched yet on the node (`sweep.fetch_error` says so).
Each sweep is logged in the manifest (`sweep.segments`).

### Capture node: recording

On the capture node's HTTP port, next to `/shots`. A recording belongs to one
scan; while it is open the node also answers `/shots` as before. Stills are
taken between the sweeps, not while filming: a still, a lock, a profile
change or an unlock asked for while it films is a `409`. The node says it can
record in `/capabilities`: `"record": {"version", "routes", "idle_close_s",
"files"}`; `/status` carries the open recording as `recording`. A phone that
cannot film on the sensor clock (below Android 13, its camera's timestamp
source `REALTIME`) lists no `record`, and its `/record` routes answer `503`
with that reason; the server puts it in its refusal of the scan.

- `POST /record/open` `{"rec_id", "rig": "192.168.0.148", "chunk_s", "fps",
  "bitrate", "bitrate_mode"?, "exposure_ns"?, "iso"?}` — prepares the video
  path (encoder on the locked camera, same lens, focus and white balance as
  the stills; exposure and ISO from the body when given, else the locked
  profile's), starts the pose logger against the rig. Opening the recording
  that is open again is answered as it is. The camera session is rebuilt, so
  a white balance only frozen where the metering left it (`auto_locked`)
  would be lost: refused. Without `exposure_ns`, a locked still exposure
  longer than one frame (1e9 / `fps` ns) does not fit the film: `409` "send
  exposure_ns (and iso) for the film".
- `POST /record/start` `{"rec_id"}` — starts filming: a new chunk begins with
  a key frame. Returns once the first frame is in the film (`503` after 3 s).
- `POST /record/stop` `{"rec_id"}` — stops filming at the next frame; the open
  chunk is closed and renamed into place. Chunks are numbered through the
  whole recording, so a stop/start pair simply ends one chunk and begins the
  next.
- `POST /record/close` `{"rec_id"}` — stops filming if needed, closes the last
  rig segment, writes `run.json`, stops the pose logger. Idempotent; without
  `rec_id` it closes the open recording.
- `GET /record/{rec_id}` — the recording: `{"rec_id", "state":
  "open|filming|closed", "files": [{"name", "size", "sha256"}], "camera":
  {...}, "rig": {"address", "pose_hz", "polls", "samples", "reboots",
  "last_error", "last_delay_ns"}, "frames", "chunks", "physical_ids",
  "error"}`, plus `outcome` and `reason` once closed. Every `/record` call
  answers this; the answer to `close`, and every one after it, carries the
  final figures (the server keeps them in the manifest).
- `GET /record/{rec_id}/files/{name}` — one file, byte for byte, its SHA-256
  in `X-File-Sha256`.
- `DELETE /record/{rec_id}/files/{name}` — the server has stored it; the node
  may free it. A file is only ever deleted this way.

`start`, `stop` and `close` take the `rec_id`; another one than the recording
open is a `409`. The server always sends it. Errors are `{"error": "..."}`:
`400` a bad body; `409` another recording is open, the id exists, no locked
profile, a white balance not set by hand, a locked exposure longer than a
frame with no `exposure_ns`, a rig without `capabilities.poses`, something
asked for while filming; `502` the rig does not answer; `503` the camera
cannot do it (also "cannot film next to full-size stills" on a phone that
cannot, and a phone that cannot film on the sensor clock); `507` no storage;
`404` a node that cannot record at all. The server passes the node's message
on to the operator; a refusal of `open` refuses the scan before anything
moves.

Files and their formats are exactly those of a phone sweep above
(`video_NNNN.mp4` + `.json`, `rig_NNNN.jsonl`, `run.json`); `run.json` also
lists each stretch filmed, `film: [{"t_start_ns", "t_end_ns"}]`. Stills keep
their shot records, whose `sensor_timestamp_ns` is on the same clock as the
frames. Recordings survive a restart of the node and are then served as
closed.

#### Two wires, one scan

The capture node is a phone app on `camera_url`, and two wires are spoken
there. The server asks `GET /status` and picks the adapter for the wire it
names (`server/orbiter_server/camera_io.py`); the scan runs the same way on
either.

| `GET /status` says | Adapter | What it is |
|---|---|---|
| `"app": "camerastreamer"` | `CameraStreamerNode` | Today's wire: the CameraStreamer app, and EasyScanner up to its hosted mode (it adds `"vendor": "easyscanner"`). Everything above in this section is this wire |
| `"protocol": "easyscanner.hosted"`, `"protocol_version": 1` | `EasyScannerNode` | EasyScanner's hosted mode. The protocol is the app's own: its `docs/HOSTED.md` (protocol and its "Changes from the wire before version 1" table) |
| `"app": "easyscanner"` in another protocol or version | `RefusedNode` | A capture node, never taken for IP Webcam: every operation, and the scan, is refused with that reason |
| anything else that answers | — | IP Webcam |

The answer is kept per URL; the camera monitor asks again every 2 s, and an
operation asks once when nothing is known yet.

The hosted wire differs where HOSTED.md says: `X-Sha256` on stills and
files, the app's calibration as `intrinsics` in a shot record and in
`/capabilities` (the geometry calibration starts from it), `/preview` for the
preview, `/tilt` for the phone's orientation, `capabilities.record_refusal`,
`app_version` in `/status`. Its recording is opened with a clock URL in place
of the rig's address: the server passes `http://<rig>/poses?max=0`, the rig's
pose log with no samples, which answers `t2_us`, `t3_us` and `boot`. The node
logs only those exchanges, `clock_NNNN.jsonl` (`x` lines), and the rig's
samples are the server's to log. Its `camera` block is stored in the layout
above: the phone's geometry (`geometry` there) as `intrinsics`, the app's
calibration as `app_intrinsics`; its `clock` block as `sweep.clock`.

**The server's log of the rig** (`server/orbiter_server/rig_log.py`), on
either wire. From the scan's start until after the close, a thread of its
own (not the event loop: a busy loop would let the rig's 5 s ring run over)
reads `GET /poses?after=…&max=256` every 0.25 s, at once again after a full
page, and writes `sweep/rig_server_0001.jsonl`: an `epoch` line
(`{"k":"epoch","boot","hz","t2_us"}`) for every rig boot, then that boot's
`s`, `ev` and `gap` lines as in `rig_NNNN.jsonl`, and no `x` line (its own
exchanges are on the server's clock, which no frame is stamped on). No
sample, no file; a rig whose `/health` lists no `capabilities.poses` is not
polled.

After the last files are fetched:

- **today's wire**: the node's `rig_NNNN.jsonl` is processing's log, kept as
  it came; `rig_server_0001.jsonl` stays beside it, for comparison;
- **hosted**: the node's exchanges and the server's samples are joined into
  `rig_NNNN.jsonl`, one file per rig boot (an exchange belongs to the boot
  it names), its exchanges and samples in ESP-time order (an exchange by
  its `t2_us`), every file after the first opened by a `reboot` line. `sweep.py` reads it as it reads a node's own log. The
  node's `clock_NNNN.jsonl` and the server's log stay beside it. Exchanges of
  a boot the server has no sample of get a file of their own at the end
  (processing drops an epoch without samples).

  The join is skipped, and the raw files kept, when the server's log thread
  had not stopped by then (its file is not named yet: a join now would write
  the exchanges alone, and a later one is refused once `rig_*.jsonl` exist)
  and when two epochs of the server's log have the same `boot` (no boot from
  an old firmware, or a rig that flaps), since an exchange names only its
  boot. The server says so in the scan's `rig_merge.error`. A scan folder
  left that way is joined by hand, from the server's folder:
  `python -m orbiter_server.rig_log merge <scan folder>` (it needs the
  scan's `sweep/clock_*.jsonl`, uses `sweep/rig_server_0001.jsonl` when
  there is one, and writes nothing when `rig_*.jsonl` exist already).
  `rig_server_0001.jsonl` is never uploaded to ScanLab: it stays on the
  server, and the joined `rig_NNNN.jsonl` carries its samples.

A recording's IMU files (`imu_NNNN.bin`, only when asked for with
`imu_hz`, which the server does not send yet) are fetched and freed like the
rest, never left on the node.

If the node gets no `/record` or `/shots` request for 60 s (`idle_close_s`;
`/status` does not count) it stops filming and closes, as `failed` with the
reason in `run.json`; the rig's lease expiry already stops the spin and the
laser. While its recording is open the server asks `GET /record/{rec_id}`
every 3 s, through long sweeps and long moves alike, which keeps it alive;
after a close that did not go through it still fetches the files, and once it
stops asking the node's own idle close is the last resort.

### Fetching the files

While the scan runs the server asks `GET /record/{rec_id}` every 3 s and
fetches each file it lists that is not in the scan yet, one transfer at a
time (in turn with the photographs' transfers): streamed to `.<name>.part`
in `sweep/`, checked against `X-File-Sha256` and against the size and SHA-256
the node lists, written to the disk (`fsync`), renamed into place (and the
directory synced, on POSIX), and only then `DELETE`d on the node — a power
cut never leaves a file of zeros where the node's copy is gone. A damaged
transfer is fetched again (three tries a pass) and never stored; a file
already in `sweep/` with the listed size and SHA-256 is only deleted on the
node (the answer to an earlier delete was lost). After the close and once
the photographs are stored, the rest is fetched the same way (up to three
passes, 2 s apart). A file that never arrived intact stays on the node and is
named in the manifest (`sweep.left_on_node`); a file is never lost because
the scan ended.

### The scan on disk

```
scans/<scan_id>/manifest.json     as always, plus "sweep": {plan, camera, segments, files, ...}
scans/<scan_id>/sweep/...         the node's files, as fetched; rig_server_0001.jsonl,
                                  the server's log of the rig; for a hosted node
                                  rig_NNNN.jsonl, its clock joined with that log
captures/<capture_id>/...         the photographs, as always
```

`sweep`: `{"rec_id", "plan", "step_hz", "lead_deg", "camera", "rig",
"clock", "direction", "segments", "files": [{"name", "size", "sha256"}],
"closed": {"state", "outcome", "reason", "frames", "chunks", "physical_ids",
"error"}, "left_on_node", "fetch_error", "rig_log", "rig_merge"}` (`camera`,
`rig` and `clock` as the node answered the close, its final statistics —
`rig` from today's wire, `clock` from a hosted node; `closed` from the same
answer, or `{"error"}` when the close did not go through). `rig_log`: the
server's log of the rig, `{"file", "address", "polls", "failed", "samples",
"events", "gaps", "epochs", "last_error"}`, null when the rig was not
polled; `rig_merge`: what the join wrote for a hosted node, `{"files",
"exchanges", "samples", "epochs", "error"}`, else null.

`sweep.segments`: `[{"from": i, "to": j, "el_deg", "az_from_deg",
"az_to_deg", "turned_deg", "started", "ended", "outcome", "direction",
"error"?}]`: `az_from_deg` the azimuth the sweep started at, `az_to_deg` its
target unwrapped from there (above 360 when it crosses 360), `turned_deg` how
far the azimuth turned, `outcome` `done`, `timeout`, `failed` or `stopped`;
the closing sweep's `to` is its ring's first stop (server wall-clock times,
for reading the run only).

### Processing

`orbiter-sweep` takes a scan directory (`{storage}/scans/<id>`, its
photographs found in `{storage}/captures/`) as it takes a phone session:

    orbiter-sweep <scan_dir> --calibration <run_dir> --out <dir>
                  [--colmap <fused.ply>] [--no-stop-correction] [--voxel 0.25]

1. **Stops** (`native/orbiter_native/sweepstops.py`): each stop's pose from
   the tiles in its neutral photograph (the run's `map.json`), and its
   machine-model pose from the encoder angles in its capture record. Their
   difference `C = T_tiles . T_model^-1` is interpolated per ring over
   azimuth (linearly, the ring closed; a ring needs three stops with a tile
   pose) and applied to every sweep frame: `T = C(az) . T_model(az, el)`. The
   report's `stops` block is a leave-one-out check: each stop predicted from
   the others of its ring, against its own tile pose.
2. **Laser cloud** as for a sweep, with the corrected poses (also in the
   laser-plane solve). Every point keeps the camera centre that saw it.
3. **COLMAP dense** from the cross photographs with their stop poses
   (`colmap/`), as for the stop-and-shoot scans.
4. **Merge** (`sweepmerge.py`, `--colmap`): only the laser points over the
   object go in — above the tiles by 1.5 mm and inside the outline of
   COLMAP's object cloud seen along the turntable axis, grown by 3 mm (the
   object cloud was cut by its masks; the laser also sees tiles, rim and
   strays, and Poisson would build them). They are averaged into `--voxel`
   voxels, with PCA normals turned towards their cameras; every COLMAP point
   more than 1 mm from a laser point is added, the rest dropped — where both
   measured, the laser wins. `merged_map_mm.ply` has the layout
   of COLMAP's fused cloud (x y z nx ny nz red green blue), so the Poisson
   and texture stages take it as they take that cloud.
5. **Poisson and texture** from the cross photographs: the 2026-11-16 mesh
   stage, not yet in the repository (`.omc/artifacts/pipeline/mesh/`).

Measured on the 2026-11-16 shell_inside scan (62 stops, 5 rings, its laser
photographs standing in for sweep frames), against run 20261116-025420:

| | machine model | corrected by the other stops |
|---|---|---|
| camera vs the stop's tile pose, median / max | 1.79 / 5.52 mm, 0.34 deg | 0.80 / 1.65 mm, 0.15 deg |
| laser points on bare tiles vs the tile planes, median | 0.63 mm | 0.51 mm |

Poisson (the 2026-11-16 mesh stage, depth 10, trim 5 mm) on COLMAP alone vs
COLMAP merged with those 62 laser profiles (48 600 laser voxels over the
object):

| | COLMAP | COLMAP + laser |
|---|---|---|
| boundary edges (holes) | 1922 | 1209 |
| measured side within 1 mm / 2 mm of the cloud | 73.0 / 85.1 % | 73.9 / 88.3 % |
| measured side bridged over 2 mm | 14.9 % | 11.7 % |
| area | 78 400 mm2 | 90 700 mm2 (the wall panels that were holes) |

Two things mattered: the crop to the object (without it the laser's tiles
and rim went in and the area grew to 118 000 mm2), and a crop measured from
each point's own tile with normals from a wide enough neighbourhood — the
first cropped merge (one table height, normals from 16 voxel neighbours)
still lost ground: 70 % within 1 mm, 1664 boundary edges. A sweep brings ~60x the profiles to average; a laser mounted farther
from the camera than 62 mm would cut the noise itself.

The leave-one-out doubles the gap round the stop it leaves out; a sweep frame
is never more than half a step from a stop. 0.51 mm is the laser's own noise
on bare tiles with the tiles' own poses (0.55 mm, 2026-11-16): between the
stops the sweep's poses come out as good as the stops'.
