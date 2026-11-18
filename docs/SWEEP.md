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
| phone (EasyScanner) | the master: drives the rig, films, cuts the film into chunks, logs the machine samples, uploads both while filming | EasyScanner app, sweep mode |
| host | stores the chunks and logs as they arrive, as part of a phone session | `server/orbiter_server/routes/host.py`, [HOST_API.md](HOST_API.md) |
| processing | turns frames + samples into a point cloud | offline, on the host's GPU |

The phone is the master, as everywhere in the host API: the host never calls
the phone, and the phone keeps everything on its own storage until the host
has confirmed it.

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

Each sample reads both encoders the way `/state` does (median of three per
axis, about 1 ms for the pair) and is stamped in the middle of the pair; a
pair that took longer than 4 ms is dropped. At 200 Hz the sampler holds the
encoder bus about a fifth of the time. A ring slot is 24 bytes (24 KB at the
default length). The AS5600's own filter adds a fixed lag of a few
milliseconds that the stamp does not include: at 3 deg/s, 0.01 deg.

## Phone: what a sweep records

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
