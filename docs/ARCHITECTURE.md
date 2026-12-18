# Architecture

A 3-tier setup. The frontend never talks to the ESP32 directly.

```
┌──────────────┐    WebSocket    ┌──────────────┐    HTTP/WS    ┌──────────────┐
│   Browser    │ ◄──────────────►│   Server     │ ◄────────────►│    ESP32     │
│  (Vite + R3F)│    /ws/scene    │  (FastAPI)   │    /move      │  (firmware)  │
└──────────────┘                 └──────────────┘    /state     └──────┬───────┘
                                       │                                │
                                       │              ┌────────────────►│
                                       │              │  encoders       │
                                       │   HTTP       │  steppers       │
                                       ▼              │                 │
                                ┌──────────────┐      │
                                │ IP Webcam    │      │
                                │ (Android)    │      │
                                └──────────────┘      │
                                                      │
                                ┌─────────────────────┘
                                │
                                ▼
                         JPEGs over HTTP
```

## Why the server is in the middle

The server is the source of truth for **scene state and geometry**:

- It holds the model state (current AZ/EL, motor enable, scan session,
  saved captures).
- It computes camera pose from `(az, el, arm_radius, base_height,
  camera_offset)`. The browser doesn't do trig.
- It proxies every ESP32 call (and the firmware log stream).
- It writes images and `manifest.json` to disk.

The frontend is a **thin viewer** over a scene-graph diff protocol on
`/ws/scene`. The server sends node-add / node-update / node-delete messages,
the frontend renders. Commands flow the other way as named operations
(`move`, `take_shot`, `save_scan`, ...).

This pattern is sometimes called "server-side scene graph" (the
[Viser](https://github.com/nerfstudio-project/viser) project popularised it).
We don't depend on Viser itself — we ship our own minimal implementation, but
the idea is the same: one piece of code owns the truth, the browser is a
display.

**The reason:** off-by-unit bugs in 3D math compound very fast when two ends
of a websocket disagree on whether they're in millimetres or metres. Keeping
the math on the server side, and never letting it leak to the browser, killed
a category of bugs.

## Coordinate system

```
        +Z (up)
         │
         │   camera at (az=0, el=0):
         │      (arm_radius, 0, base_height + camera_offset)
         │
         O ───────── +X
        / 
       /
     +Y
```

- **World frame:** right-handed. Origin at the centre of the turntable, on
  its top surface. `+Z` up, `+X` forward (towards the camera at `az=0`), `+Y`
  by right-hand rule.
- **Azimuth (AZ):** rotation of the platform around `+Z`. Float input, no
  end stops, wraps to `[0°, 360°)` for display.
- **Elevation (EL):** rotation of the camera arm. Signed, physical range
  `[−25°, +90°]`. `0°` = arm horizontal pointing along `+X`; `+90°` = arm
  vertical, camera looking straight down at the platform centre.
- **Camera pose:** at angles `(az, el)`, the camera sits at
  `R_z(az) · R_y(-el) · (arm_radius, 0, base_height + camera_offset)`
  with optical axis pointing back at the platform centre (you can override
  the look-at with a calibration if you do one).

`arm_radius`, `base_height`, `camera_offset` are **build parameters** you
measure on your physical machine and enter in the UI. They live in the
session and get persisted into each scan's `manifest.json` so the data is
self-contained.

The 3D viewer draws the machine from the v4 CAD,
[`cad/v4/assembly/Orbiter.glb`](../cad/v4/assembly), which the server loads
(`geom/rig_model.py`) and hands to the viewer at `/config/rig.glb`. Its frame has the azimuth axis on the origin and
the machine standing on `z = 0`; the elevation axis runs along its `X` at
`z = 127.18 mm` and crosses the azimuth axis there. The pose math above is
anchored at that crossing, turned 90° about `Z` so its `+X` (the arm at
`az = el = 0`) lands on the CAD arm, which points along `+Y`. The two GLB
nodes `ORB_ROTOR_base` and `ORB_ROTOR_elevation` carry the pivots; the
server spins their subtrees with the live angles. The GLB has the arm raised
to 26.82° (the elevation it was exported at), so the rotor turns by
`el − 26.82°`.

The camera model is the v4 arm's chain (`geom/arm.py`): the cross clamp slides
along the 25 × 25 orbit arm, the D25 tube is rigid in it, the laser clamp slides
along the tube and the phone clamp slides along it and tilts about it. Axes,
points and ranges come from the joints in `cad/v4/freecad/build_report.json`,
the camera from the phone dummy's middle (main) lens in the GLB, the laser from
its rod lens. The four settings (`arm_cross_slide_mm`, `arm_laser_slide_mm`,
`arm_phone_slide_mm`, `arm_phone_tilt_deg`, Fusion joint values; unset = as in
the CAD) give a camera mount `X` and a laser mount in the EL frame, so a pose is
`Az(az)·El(el)·X` as for a calibrated mount. Before a calibration this `X`
places the camera; a calibration solves `X` from photos and fits the cross
clamp, phone clamp and tilt to it, reporting how far the CAD chain is from the
solved camera. The v2 tape-measure fields below (`arm_radius`,
`camera_offset`) no longer place the camera.

## Data model — a scan session

A **scan session** is one JSON document on disk (`scans/<id>/manifest.json`):

```jsonc
{
  "id": "2026-05-29T14-22-08",
  "created": "2026-05-29T14:22:08Z",
  "updated": "2026-05-29T14:38:11Z",
  "machine_captured": false,        // true = automated sweep; false = manual session
  "build": {
    "arm_radius_mm": 220,
    "base_height_mm": 45,
    "camera_offset_mm": 80
  },
  "photos": [
    {
      "capture_id": "c_001",
      "az_deg": 0.0,
      "el_deg": 30.0,
      "pose_world": { /* 4x4 row-major */ },
      "timestamp": "2026-05-29T14:23:11Z",
      "file": "captures/c_001/photo.jpg"
    }
    /* ... */
  ],
  "notes": "...",
  "tags": []
}
```

Photo bytes go to a global `captures/` pool (immutable once written). The
manifest references them. This means deleting a session doesn't lose the
bytes; an explicit GC sweeps unreferenced captures.

## Subsystem boundaries

| Subsystem | Owns                                | Doesn't know about           |
|-----------|-------------------------------------|------------------------------|
| Firmware  | Steppers, encoders, closed-loop control | Photos, sessions, world frame |
| Server    | Scene graph, scan session, poses, photo files | Stepper microsteps, encoder bits |
| UI        | Rendering and user interaction      | Anything geometric           |

Each subsystem can be replaced independently. Swap the firmware for a
different MCU as long as the [API contract](API.md) holds. Swap the UI for a
CLI script — the server's `/ws/scene` is just one of several entry points.
