# orbiter-server

FastAPI service for the two-axis Orbiter turntable.

Compared to the parent research rig it intentionally omits the laser
triangulator and the photogrammetry job orchestration — what remains is
the minimum required to drive the rig, capture (manual or motion-planned)
photo sessions, and calibrate the rig's geometry on the map of ChArUco
tiles glued to the platform.

## What it does

- Proxies the ESP32 firmware (`/move`, `/calibrate`, `/motors`, `/spin`,
  `/reboot`, `/ota`, `/health`, `/test/encoder`) over REST + a `/ws/log`
  WebSocket for live pose / task / log frames.
- Owns the authoritative model state (`ModelState`) and broadcasts
  scene-graph + model diffs over `/ws/scene`.
- Stores scan sessions on disk as a single JSON manifest per scan plus a
  global capture pool (`captures/<id>/{original,thumb*}.jpg`).
- Re-multiplexes the phone's MJPEG stream as
  `GET /camera/stream.mjpeg` for the browser preview.
- Exports per-photo COLMAP priors via `POST /scans/{sid}/sfm_priors`.

## Running locally

```bash
cd OrbiterV0.1/server
pip install -e .
uvicorn orbiter_server.app:app --reload --port 8000
```

`python -c "import orbiter_server.app"` (or the console entry
`orbiter-server`) is enough to smoke-test the import graph.

## Running in Docker

```bash
docker build -t orbiter-server .
docker run --rm -p 8000:8000 \
    -e ORBITER_ESP_IP=192.168.1.50 \
    -e ORBITER_CAMERA_URL=http://192.168.1.51:8080 \
    -v $(pwd)/data:/data \
    orbiter-server
```

## Routes

| Method | Path | Notes |
|--------|------|-------|
| `GET`  | `/health` | Service heartbeat. |
| `GET`  | `/debug/model` | Read-only snapshot of the full model. |
| `GET`  | `/config` | The persisted, config-like model fields. |
| `GET`  | `/scans` | List stored scan summaries. |
| `POST` | `/scans` | Create a scan manifest. |
| `GET`  | `/scans/{sid}` | Read a manifest. |
| `GET`  | `/scans/{sid}/download` | Zip-archive of the scan + photos. |
| `POST` | `/scans/{sid}/archive` | Mark a scan archived (kept on disk). |
| `DELETE` | `/scans/{sid}` | Remove a scan manifest. |
| `POST` | `/scans/{sid}/sfm_priors[?light=cross]` | Write `sfm_priors.json` (see `docs/COLMAP.md`) and stage `photos/` for COLMAP. Each image carries the `light`, `laser` and `action` it was taken with; `light=` exports and stages only the photos taken under that rig light (laser-on photos excluded). |
| `POST` | `/scans/{sid}/photos` | Upload a photo for a scan. |
| `GET`  | `/scans/{sid}/photos/{idx}/...` | Thumbnails / full / meta. |
| `GET`  | `/captures/{cid}/...` | Capture pool (immutable). |
| `GET`  | `/camera/stream.mjpeg` | Live MJPEG preview. |
| `GET`  | `/camera/stream/status` | Camera connection status: URL, frame size, last error. |
| `POST` | `/camera/node/{lock\|profile\|unlock}` | Capture node only: lock / re-lock / unlock its manual profile. |
| `GET`  | `/firmware/health` | The firmware's `GET /health`, proxied. |
| `GET`  | `/firmware/encoder` | The firmware's `GET /test/encoder`, proxied. |
| `GET`  | `/firmware/motor` | The firmware's `GET /motor/calibration` (motor self-calibration run + per-axis results), proxied and mirrored into `model.motor_cal`. |
| `POST` | `/firmware/ota` | Body = `firmware/build/orbiter.bin`, streamed to the firmware's `POST /ota`; its status is relayed. |
| `GET`  | `/host/sessions` | Host API: phone sessions uploaded to this server (see `docs/HOST_API.md`). |
| `POST` | `/host/sessions` | Open a session from the phone's `session.json`. |
| `GET`  | `/host/sessions/{id}` | What has arrived, for resuming an upload. |
| `POST` | `/host/sessions/{id}/photos` | Add one photograph and its `photos.jsonl` row. |
| `PUT`  | `/host/sessions/{id}/clouds/{laser.ply\|scan.ply}` | Replace a point cloud snapshot. |
| `POST` | `/host/sessions/{id}/finish` | Seal the session. |
| `GET`  | `/host/sessions/{id}/rows?after=N` | The session's `photos.jsonl` rows from number N on — the UI's capture monitor. |
| `GET`  | `/host/sessions/{id}/photos/{name}[/thumb]` | A stored photograph, or a 320 px thumbnail of it. |
| `GET`  | `/command` | The command names the server accepts. |
| `POST` | `/command/{name}` | Run a command over HTTP (same handlers as the WS channel). `409` when the rig's control lease is held by another client. |
| `WS`   | `/ws/scene` | Scene + model diffs, command channel. |

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `ORBITER_STORAGE_DIR` | `./data` | Root for `scans/` + `captures/` + `sessions/` (host API). |
| `ORBITER_ESP_IP` | `orbiter.local` | ESP32 firmware host (mDNS auto-discovery or the UI override it). |
| `ORBITER_CAMERA_URL` | empty | The phone, `http://phone-ip:8080`: a capture node — today's CameraStreamer wire, or EasyScanner's hosted protocol (`easyscanner.hosted` v1) — recognised automatically (docs/SWEEP.md, "Two wires, one scan"), or IP Webcam. |
| `ORBITER_PORT` | `8000` | Bound port. |
| `ORBITER_HOST_TOKEN` | empty | Bearer token demanded on every `/host` route; empty = none. |
| `ORBITER_HOST_MAX_PHOTO_BYTES` | `33554432` | Largest JPEG the host API takes. |
| `ORBITER_HOST_MAX_CLOUD_BYTES` | `536870912` | Largest point cloud the host API takes. |
| `ORBITER_HOST_MAX_JSON_BYTES` | `1048576` | Largest `session.json` / row the host API takes. |
| `ORBITER_SCAN_MOVE_SETTLE_S` | `0.8` | Scan loop: pause between a move finishing and the first photo at that point (the geometry calibration's settle time). |
| `ORBITER_SCAN_LIGHT_SETTLE_S` | `0.4` | Scan loop: pause between switching a rig light or the laser and the photo taken under it. Raise it for a camera on auto exposure. |
| `ORBITER_SCANLAB_URL` | empty | ScanLab's base URL; with it set, machine scans are sent there while they are recorded ([ScanLab](#scanlab)). Empty = scans stay on this server. |
| `ORBITER_SCANLAB_TOKEN` | empty | The upload token that ScanLab was given (`SCANLAB_UPLOAD_TOKEN` there). |
| `ORBITER_SCANLAB_SCAN_MBIT` | `20` | Cap on the sending rate in Mbit/s while the rig scans or calibrates; 0 = none. |
| `ORBITER_CORS_ORIGINS` | localhost:5173/5174 | Comma-separated allowed origins. |
| `ORBITER_DEFAULT_CAMERA_PRESET` | `native` | Pixel-rotation preset for new captures. |

## Data layout

```
<ORBITER_STORAGE_DIR>/
  orbiter_state.json          # persisted ModelState subset
  scans/
    <scan_id>/
      manifest.json           # the scan document
      camera_seat.jpg         # the photograph of the tiles the scan starts with
      .scanlab.json           # only with ORBITER_SCANLAB_URL: whether the scan is in ScanLab yet
      sfm_priors.json         # written by POST /sfm_priors
      sweep/                  # a scan with sweeps (motion_plan.discrete.sweep): the
                              # capture node's video chunks, sidecars, rig or clock
                              # log and run.json, fetched and checked, and the
                              # server's own log of the rig (docs/SWEEP.md)
  captures/
    <capture_id>/
      original.jpg
      thumb.jpg               # medium tier
      thumb_small.jpg         # sidebar tier
      thumb_tiny.jpg          # in-scene texture tier
      meta.json
```

## ScanLab

ScanLab is a store of scans on the local network. With `ORBITER_SCANLAB_URL`
and `ORBITER_SCANLAB_TOKEN` set (in `server/.env`), every machine scan goes
there while it is being recorded (`orbiter_server/scanlab_upload.py`): each
photo, with its `meta.json`, and each sweep file within a few seconds of being
complete on this server's disk, and `manifest.json` when the scan has ended,
also when it was stopped. The scan shows up in ScanLab then, with no further
step. Manual shots are not sent.

- The scan does not wait for it. The files are on this server first and stay
  here; nothing is deleted after sending.
- Without ScanLab (switched off, another network, gone mid-scan) the log panel
  says so once, and the scan is sent when it answers again, also after a
  restart of this server: `.scanlab.json` in the scan's folder says `sending`
  until it is there completely, then `done` and the source's id.
- While the rig scans or calibrates the rate is capped at
  `ORBITER_SCANLAB_SCAN_MBIT`, because the rig, the phone and this server may
  share one Wi-Fi. What is left goes at full speed after the scan.
- A wrong address or token is an error in the log panel, and nothing is sent
  until the server is restarted with the right one.
- ScanLab keeps a scan as it was at its end. A photo deleted or a manual shot
  added to the scan later stays a change on this server only.
- Sweep files that could not be fetched from the phone, and photos whose files
  are gone from this server, are missing there too; the scan is sent without
  them, and the log panel says so.
- A file over 1 GiB is more than ScanLab takes: a scan with one stays here, and
  the log panel names the file. A 5 s video chunk of a sweep is about 50 MB.

What ScanLab has to answer, with `Authorization: Bearer <token>`:

| Call | |
|------|---|
| `PUT /api/uploads/orbiter_scan/<scan_id>/files/<key>` | One file, with `Content-Length` and its hash in `X-File-Sha256`. Keys: `manifest.json`, `sweep/<name>`, `captures/<capture_id>/original.jpg` and `meta.json`. `422` = arrived damaged, sent again. |
| `POST /api/uploads/orbiter_scan/<scan_id>/finish` | `{"files": {<key>: <sha256>}, "origin": "<host>:<folder>"}`, the whole scan. Answers `{"missing": [<key>]}`, these are sent and it is asked again, or `{"source": "<id>", "differs": false}`; `differs` is true when the scan was finished before with other files, and stays as it was. |

## Out of scope

The parent research rig carries a live laser-stripe triangulator and a
photogrammetry job orchestrator. Neither is shipped here. The SfM-priors
exporter writes COLMAP-ready poses from the calibrated geometry; refining
them further is a downstream COLMAP-side step.

## Geometry calibration

One algorithm everywhere: the marker map of ChArUco tiles
(`orbiter_server/markermap/`, described in `native/docs/MARKERMAP.md`). The
single-board hand-eye calibration is gone.

`calibrate_geometry` (`calibration.py`; Machine config → Step 4 in the UI)
drives the rig over the **empty platform** — `full`: six elevation rings from
25° to 65° × 6 azimuths and a stop of each again (42 photos); `quick`: 30° /
55° × 8 and 2 again (18) — arriving at every stop from the same side, photographs
the tiles with the configured camera, records the encoder angles, and calls
`markermap.core.calibrate_rig`, which solves the machine and the camera
together. During the sweep the server holds the control lease and, on a rig
with lights, the neutral light; both are given back before the solve, and
on a stop or a cancellation. Progress is `model.calib_progress`; the
solver's account — held-out prediction error overall and per ring, the
per-frame warp check, what was left out or refused and why, which camera
the solve started from — is `model.calib_last_run` and, once applied,
`model.calib_report`. Photographs, `poses.csv`, `map.json`, `report.json`
and `run.json` stay in `<ORBITER_STORAGE_DIR>/calibrations/<UTC stamp>/`.

The solver's gate decides whether a solved run is a machine
(`RigCalibration.accepted`; thresholds in `native/docs/MARKERMAP.md`, section
6). A result it does not accept is **not applied**: the command fails with the
gate's reasons, `model.calib_last_run` carries `ok: false`, `refused` and the
whole report, and the run's files are written all the same.

**Solving a saved run again.** `calibrate_geometry {"run": "<folder name>"}`
solves the photographs and `poses.csv` already in
`<ORBITER_STORAGE_DIR>/calibrations/<folder name>` — no sweep, no camera, no
control lease, nothing moves, the rig may be switched off, and the EL zero is
not asked for. Everything after the sweep is the same code: the solve, the
gate, the report, `apply`, the files. `"apply": false` is a dry run. It is how
a result gets into the model when the solver has changed since the
photographs were taken, or when the sweep's own solve was refused.

```
POST /command/calibrate_geometry
{"run": "20261115-104713", "apply": true}
```

(the body is the argument object; over the WebSocket it is the same command
with the same arguments. `200 {"ok": true, "result": <report>}`; a refusal is
`400` with the reason.)

- `run` is the folder's bare name. A path, `..`, a name that is not a direct
  child of `calibrations/`, a folder without `poses.csv` or without
  photographs: refused. So is a run while a scan, a calibration or a motor
  calibration is in progress.
- The report and the map of the solve before are kept in the folder as
  `report.<UTC time written>.json` and `map.<UTC time written>.json`; the new
  ones take their names. The report carries `resolved: {run, stamps}`.
- **Stamps.** A calibration is stale when an encoder zero or the motor
  calibration differs from the one its angles were read under
  (`calib_encoder_zero`, `calib_motor_cal`). A sweep records both in
  `run.json` (with the mechanics, the tiles, the stops as visited and the
  camera the capture node reported), and a later solve of that folder reads
  them from there — a run of other tiles or other mechanics is refused. A
  folder from before `run.json` has no such record: the rig's present zeros
  and motor calibration then stand in (`stamps: "the rig's present ones"`),
  which assumes they have not changed since the photographs, and the report's
  first warning says so. With the rig not connected there is nothing to take
  (`stamps: "none"`): the calibration is applied unstamped. It is then not
  reported stale when the rig comes back — and it cannot be when a zero or the
  motor calibration is changed afterwards. Only a new sweep gives that check
  back.
- The stops of the report (`photos`) come from the sweep's record; without it,
  from `poses.csv` alone — encoder angles, no commanded ones — and a
  photograph listed there but missing from the folder is reported as lost.

The result lands in the model fields the scan loop already reads
(`calib_extrinsic`, `turntable_axis`, `rocker_correction`,
`el_encoder_scale`, `az_encoder_correction`, `arm_correction`, `camera_*`), plus
the tile map (`calib_map`, and `calib_map_world`, its placement in the
server's world). `arm_correction` is how the arm really stands at each
calibrated elevation, against the machine's one hinge: `{el_deg, rot_deg,
shift_mm}`, a small turn and shift at every elevation ring, straight lines
between them and the end entries held beyond. It is carried only when the
held-out photographs are predicted better with it; `null` is an arm that moves
as one hinge. The solver's gate judges the machine without it. A table in the
saved state that cannot be used drops the whole calibration as the server
starts, with an error in the log: without it every pose would be wrong.
AZ harmonics are solved only with `ORBITER_AZ_HARMONIC_ENABLED` on (the
default) — otherwise the scan loop would not apply what was fitted — and
kept only when the held-out photographs say they help.

**Each scan measures how the camera sits.** Between two scans the phone and the
head settle by a millimetre or a few, and the rest of the machine comes back.
So a scan on a calibrated rig starts with one photograph of the tiles, at
azimuth 15° and the middle of the plan's elevations (25° to 55°), approached
from the side the calibration approaches from and, unless a light was left on by
hand, under the same neutral light (`scan_task._seat_camera`,
`camera_seat.py`). From there the arm goes under the first ring, as far as its
travel allows, so that it comes to that one from below too. The camera located from the photograph gives
the mount the scan's poses, live cloud and SfM export are computed with, in
place of `calib_extrinsic`. The stored calibration does not change, and the next
scan measures its own. On 39 scans recorded before this step existed it would
have taken the error of the poses from 2.6 mm to 0.6 mm (medians;
`native/docs/MARKERMAP.md`, section 9).

The manifest's `camera_seat` says what was found: `mount` (`{rvec, t}`, or
`null` with the `reason` why the calibration's stayed), `calibration` (the
`when` of the one it completes; under any other it is not used), `moved_mm`,
`moved_deg`, `az_deg`, `el_deg`, `tiles`, `rms_px`, `sigma_mm`, `sigma_deg`, and
where they apply a `warning` and `moved_tile`. What the photograph can lead to:

| The photograph | The scan |
|---|---|
| none taken, no tiles in it, or too few to trust | goes on with the calibration's mount and a warning in the log panel |
| one of four or more tiles does not fit the calibration's map (0.1° and more) and the others do | goes on with the mount the others give; the warning names the tile |
| more of them do not fit, and the camera is near where it should be | goes on with the calibration's mount and a warning |
| the camera farther off than the solver's gate allows a prediction (1.5° or 2.5 % of its distance) | goes on with the mount found, and says to calibrate soon |
| more than twice that, by four or more tiles, whether they fit the map or not | is refused before its first stop: the calibration is not this rig's any more (another arm, or tiles laid anew) |
| more than twice that, by two or three tiles | goes on with the calibration's mount and a warning: one moved tile would look the same |

A shot taken by hand after a scan joins that scan and is posed with its mount;
in a session of manual shots the calibration's mount is used.

The tiles are a setting, `model.landmark_groups` (`set_landmark_groups`;
Machine config → Step 3): dictionary, id range, tile layout, sizes as
designed and the print scale. The default is this rig's platform — seven
3×3 tiles P1..P7, `DICT_5X5_100`, ids 70–97, 24 mm squares printed at 94 %
(22.56 mm on the paper):

```json
{"name": "platform", "kind": "tile", "dictionary": "DICT_5X5_100",
 "id_first": 70, "id_last": 97, "squares": [3, 3],
 "square_mm": 24.0, "marker_mm": 17.76, "print_scale": 0.94, "prefix": "P"}
```

A calibration is current while the mechanics (`rig_id`), encoder zeros,
motor calibration and tiles are the ones it was solved with; otherwise it
is `stale` with the reason and scans are refused. A state file written by
the single-board calibration still loads; that rig is reported as stale —
"solved by the single-board calibration" — until it is calibrated on the
tiles or reset.

The server's OpenCV is whatever its interpreter has (system Python 3.13
here: 4.13). The marker map does not use `CharucoDetector`, whose corners
are shifted by half a pixel under 4.x; `charuco.py` — the board helpers the
native stereo workbench still imports — subtracts the shift measured by
`markermap.core.charuco_corner_offset()`.
