# Using a session with COLMAP

A scan session is just a folder of photos with poses. That makes it a
near-perfect input for [COLMAP](https://colmap.github.io/) — you can hand
COLMAP your photos *and* the camera positions, and it will skip pose
estimation and go straight to dense reconstruction.

This guide assumes you have a session saved by Orbiter (see
[`ARCHITECTURE.md`](ARCHITECTURE.md) for the data model).

## Option A — Containerised COLMAP

The easiest path. Use the [`colmap/`](../colmap/) container we ship.

From the UI, in the **Library** tab → pick a session → **Export → SfM
priors**. That writes `sfm_priors.json` *and* materializes the capture
originals into `scans/<session_id>/photos/` — the layout the runner reads.
Then:

```bash
cd docker
docker compose --profile colmap run --rm colmap \
    run_colmap_session.sh <session_id>          # add --gpu for CUDA
```

The runner pins the COLMAP camera model to the priors intrinsics, picks up
object masks automatically when `scans/<session_id>/masks/` exists (see
[`colmap/masks/README.md`](../colmap/masks/README.md)), syncs the priors
into the COLMAP database (`pose_priors`, `rigs.txt`/`frames.txt`), and runs
triangulation + dense reconstruction. Output ends up in
`<storage>/scans/<session_id>/colmap/`.

## Option B — Hand-off to your own COLMAP

If you'd rather drive COLMAP yourself, ask Orbiter to write the priors
file and walk in by hand.

From the UI: **Library → session → Export → SfM priors** writes
`<storage>/scans/<session_id>/sfm_priors.json`:

```jsonc
{
  "schema": "orbiter.sfm_priors.v1",
  "camera_intrinsics": {
    "model": "PINHOLE",              // "OPENCV" once calibrated with distortion
    "width":  4080,                  // stored-photo pixels
    "height": 3060,
    "fx": 3122.9,
    "fy": 3122.1,
    "cx": 2039.5,
    "cy": 1529.5
  },
  "images": [
    {
      "file": "photos/001_az000_el+15.jpg",
      "qw":  0.707, "qx": 0, "qy": 0.707, "qz": 0,   // cam_from_world as captured
      "tx":   220, "ty": 0,  "tz":  45,
      "az_deg": 0.12, "el_deg": 14.90,               // encoder angles at the shot
      "ring": 2,                                     // index into rig.sensors
      "rig_from_world": { "qw": 1, "qx": 0, "qy": 0, "qz": 0,   // base_from_world:
                          "tx": 0, "ty": 0, "tz": 0 }            // the azimuth spin
    }
    /* ... */
  ],
  "rig": {                           // the turntable as a COLMAP rig
    "frame": "turntable base: the stationary az frame of geom/rig.py",
    "sensors": [                     // one per elevation ring, cam_from_base
      { "ring": 0, "el_deg": 0.0, "el_measured_deg": 0.09, "images": 45,
        "qw": 0.43, "qx": -0.54, "qy": 0.57, "qz": 0.45,
        "tx": 10.8, "ty": 29.9, "tz": 210.6 }
      /* ... */
    ],
    "split_check": { "max_position_mm": 0.28, "max_rotation_deg": 0.07 }
  },
  "turntable": {                     // present once the rig is calibrated
    "axis_xy_mm": [1.8, 0.0],
    "board": { "rvec": [/*…*/], "t": [/*…*/],
               "width_mm": 288, "height_mm": 288 }
  }
}
```

Quaternions are **Hamilton** convention (w, x, y, z). Translations are in
**millimetres** in the world frame defined in
[`ARCHITECTURE.md`](ARCHITECTURE.md). The transform takes world points
into camera space (COLMAP's convention).

The `rig` block splits every pose at the turntable's stationary base:
`cam_from_world = sensor(ring) · rig_from_world(photo)`. The base factor is
the azimuth spin alone (about the turntable axis), the sensor factor the arm
at that ring's elevation — the arm holds one pose through a ring. Rings come
from the scan plan (`planned_el_deg`), or the measured elevation to the
nearest degree for manual shots; a ring's arm pose is taken at its median
measured elevation, which is why `split_check` (factored poses against the
captured ones) is a fraction of a millimetre rather than zero. A large
`split_check` means the calibration changed since the scan: the factored
poses then describe today's chain.

## The turntable as a COLMAP rig

COLMAP models a rig as sensors with fixed poses relative to each other, and
frames that pose the whole rig at once ([concepts](https://colmap.github.io/concepts.html)).
The turntable fits that shape: every photo of a ring is taken with the arm in
one pose, only the table turns. So `run_colmap_session.sh` with
`ORBITER_COLMAP_POSE_REFINE=rig` builds the reconstruction as one rig —
each ring a sensor with its own copy of the camera, each photo a frame — and
refines in two stages:

1. **Arm** — the frames are held at their priors and only the ring poses
   move: 10 poses, each supported by every photo on its ring, instead of 361
   independent ones. The elevation error is systematic per ring (2–3 mm at
   0–22°, 13 mm / 1.9° at 75° on the 2026-10-17 bench), so this is where it is
   solved. `rig_report.py` writes `colmap/rig_calibration.json`: per ring, the
   arm's camera centre and orientation against what the rig model predicted —
   the EL compliance curve, measured from the photos.
2. **Frames** — the arm is held and the frames and intrinsics are freed, for
   what is left per photo (azimuth stop error, encoder noise).

One ring is the rig's reference sensor — by default the middle one
(`sfm_priors_to_colmap.py --ref-ring` overrides it). COLMAP's bundle adjuster
freezes every sensor of a rig whose reference sensor has no images in the
problem, so the reference cannot be the lens-less base itself; the rig frame
is the reference ring's camera instead, which turns with the table. That ring
keeps its prior pose in the arm stage, the other rings are measured relative
to it, and the frames stage corrects its photos. The first test used ring 0,
the noisiest ring (low elevation, mostly room in view), and ring 1 came out
level with it — hence the middle ring.

Each sensor is its own COLMAP camera, and COLMAP refines each camera on its
own, so the intrinsics are refined first on the single-camera model (two
rounds) and held through the rig stages: refined per ring, focal length
trades against the arm's distance (fy spread over 2726–3043 for one phone).

The default (`rounds`) refines every photo's pose on its own; `none` keeps
the prior poses. `--sparse-only` stops after the refinement so the model can be
checked before the hours of dense reconstruction.

**Status (2026-10-18, joystick scan, sparse model only):**

| Refinement | Mean track | Reprojection | Table plane RMS |
|---|---|---|---|
| `rounds` | 7.8 | 1.27 px | 2.26 mm |
| `rig`, intrinsics refined per ring (overfits) | 11.3 | 1.03 px | 1.55 mm |
| `rig`, ChArUco intrinsics held | 6.4 | 1.31 px | 2.44 mm |
| `rig`, shared refined intrinsics | 8.3 | 1.27 px | 2.24 mm |
| `rounds` + motion masks | 7.9 | 1.20 px | 1.17 mm |
| `rig` + motion masks, middle reference ring | 8.1 | 1.23 px | 1.21 mm |

With `colmap/masks --method motion --no-edge-refine` (the per-ring
background median; it keeps 27–62 % of each frame — disc, board, object) the
stray points above the table dropped from 4844 to 248, the table plane
halved, `rounds` converged in five rounds (8 min instead of ~35) and the rig's
arm stage became stable (track length 5.910 → 5.912 between rounds instead of
jumping). `--method geometric` keeps 69–97 % of the frame, most of the room.

The masked rig's arm curve is smooth and monotonic. Relative to the middle
ring, the arm turns 12 % more per degree than the model's EL scale of 0.85
says — the photos give ~0.97 — and the camera's distance from the AZ/EL
origin grows from 206 to 229 mm between 0° and 75°, which the model keeps at
213 mm: the elevation axis does not pass where the model puts it.

The rig matches `rounds` on quality. Its arm curve (`rig_calibration.json`)
shows the expected trend — the camera sits higher and farther out than the
model at high elevation, ~20 mm at 75° — but is not trustworthy yet: the
rings moved 5–7 mm between rounds, and ring 1 came out level with ring 0.
Two causes stand out. The static room, seen behind the table, gives false
tracks (they land on the rotation axis as a vertical "column"); the masks
(`colmap/masks --method geometric`) remove it. And ring 0, the reference, is
the noisiest ring (low elevation, mostly room in view) while being held at
its prior; the reference is now the middle ring by default.

Once the rig has been ChArUco-calibrated, the exporter embeds the solved
intrinsics (rotated to match the stored-pixel orientation) instead of the
IP-Webcam guess — if you've calibrated your phone separately, override via
the **Camera config** panel before exporting.

To use the priors in your COLMAP run
([`colmap/sfm_priors_to_colmap.py`](../colmap/sfm_priors_to_colmap.py) does
the JSON → text-model conversion):

```bash
# Pin the database camera to the priors intrinsics — without this COLMAP
# defaults to SIMPLE_RADIAL and point_triangulator aborts on the mismatch.
CAM_FLAGS=$(python3 sfm_priors_to_colmap.py --emit-extractor-flags sfm_priors.json)

colmap feature_extractor \
    --database_path session.db \
    --image_path photos/ \
    --ImageReader.single_camera=1 \
    $CAM_FLAGS
    # add --ImageReader.mask_path masks/ if you generated object masks

colmap exhaustive_matcher --database_path session.db

# priors -> text model, image/frame ids synced to the database (also fills
# COLMAP's pose_priors table and emits rigs.txt/frames.txt for COLMAP >= 3.13)
python3 sfm_priors_to_colmap.py sfm_priors.json priors_sparse/ --database session.db

colmap point_triangulator \
    --database_path session.db \
    --image_path photos/ \
    --input_path priors_sparse/ \
    --output_path sparse/0

colmap image_undistorter \
    --image_path photos/ \
    --input_path sparse/0 \
    --output_path dense/

colmap patch_match_stereo  --workspace_path dense/
colmap stereo_fusion        --workspace_path dense/ \
                            --output_path dense/fused.ply
```

## How accurate are the priors?

It depends on how carefully you measured `arm_radius`, `base_height`,
`camera_offset` and how accurate your encoders are. A reasonable build
with a calliper-measured arm and AS5600 encoders should give:

| Quantity | Typical |
|----------|---------|
| Per-shot rotation error | 0.5° – 1.5° |
| Per-shot position error | 2 – 10 mm |

That's not enough for "feature-free" reconstruction, but it's plenty as a
warm start. COLMAP's bundle adjustment will polish them.

If you want **better** priors, run the ChArUco hand-eye calibration that
ships with the kit (**Machine config → Calibrate from board**) — it refines
the machine geometry, solves the camera intrinsics from the same photos and
gets the per-shot error down to ~10 mm / ~0.5°.

## What this is *not* good for

- **Single-image NeRF** — the priors are good enough for COLMAP to seed,
  not good enough as ground truth for NeRF/Gaussian-splat training.
- **Metric reconstruction without a calibrated intrinsic** — bring your
  own intrinsics if you care about absolute scale.
