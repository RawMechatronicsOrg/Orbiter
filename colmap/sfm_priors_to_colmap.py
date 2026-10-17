#!/usr/bin/env python3
"""
sfm_priors_to_colmap.py
=======================

Convert an Orbiter ``sfm_priors.json`` (schema ``orbiter.sfm_priors.v1``)
into COLMAP's text-format sparse model.

The source schema is documented in ``docs/COLMAP.md``::

    {
      "schema": "orbiter.sfm_priors.v1",
      "camera_intrinsics": {
        "model": "PINHOLE",
        "width":  1920, "height": 1080,
        "fx": 1500, "fy": 1500, "cx": 960, "cy": 540
      },
      "images": [
        {
          "file": "c_001/photo.jpg",
          "qw": 0.707, "qx": 0, "qy": 0.707, "qz": 0,
          "tx": 220,   "ty": 0, "tz":  45
        }
      ]
    }

Quaternions are Hamilton convention (w, x, y, z). Translations in
millimetres. The transform takes world points into camera space (COLMAP's
convention) — so we can write them straight into ``images.txt`` without
inversion.

Usage::

    sfm_priors_to_colmap.py <input_json> <output_dir> [--database database.db]

Without ``--database``, image IDs are assigned sequentially (1..N) in JSON
order — fine for quick inspection only.

With ``--database`` (after ``feature_extractor``), image/frame IDs and names
are taken from the COLMAP SQLite database. Images missing from the database
are dropped. ``rigs.txt`` and ``frames.txt`` are emitted for COLMAP 4.

With ``--rig`` (needs ``--database`` and the priors' ``rig`` block), the
turntable becomes a COLMAP rig instead of one free pose per photo:

  * each elevation ring is one sensor with its own camera (same intrinsics):
    the arm holds one pose through a ring;
  * the reference sensor is one ring (``--ref-ring``, default the middle one).
    COLMAP's bundle adjuster freezes every sensor of a rig whose reference
    sensor has no images in the problem, so the rig frame cannot be the
    lens-less turntable base itself. It is the reference ring's camera
    instead, which spins with the base: ``rig_from_world`` is
    ``ref_from_base · base_from_world`` (still the azimuth spin alone) and each
    other ring's ``sensor_from_rig`` is ``ring_from_base · ref_from_base⁻¹``.
    The reference is held at its prior while the frames are, so it should be
    a well-seen ring: the lowest one looks mostly at the room;
  * each photo is one frame.

The priors carry the poses in the base frame (``rig.sensors[]`` =
``ring_from_base``, ``images[].rig_from_world`` = ``base_from_world``); the
conversion to the reference ring's frame happens here.

The database gets the same layout (one camera per ring, the rig sensors,
frame data bound to the ring cameras), so ``point_triangulator`` and
``bundle_adjuster`` see one consistent rig. Running it again re-applies it;
running without ``--rig`` puts the database back on one camera.

Every ring camera carries the same intrinsics, but COLMAP refines each
sensor's camera on its own, where focal length trades against the arm's
distance. So the intrinsics are refined first on the single-camera model and
handed in with ``--intrinsics-from`` (a text model whose camera 1 replaces the
priors' intrinsics), and the rig stages hold them.

Stdlib-only (json, sys, pathlib, math, sqlite3, argparse).
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
import sys
from dataclasses import dataclass
from pathlib import Path


SUPPORTED_SCHEMA = "orbiter.sfm_priors.v1"

# Map our schema's camera model name to (colmap_name, expected param keys
# in order). COLMAP's text format wants the parameters as a space-
# separated list whose meaning depends on MODEL. References:
#   https://colmap.github.io/cameras.html
_CAMERA_MODELS = {
    "PINHOLE": ("PINHOLE", ("fx", "fy", "cx", "cy")),
    "SIMPLE_PINHOLE": ("SIMPLE_PINHOLE", ("f", "cx", "cy")),
    "SIMPLE_RADIAL": ("SIMPLE_RADIAL", ("f", "cx", "cy", "k")),
    "RADIAL": ("RADIAL", ("f", "cx", "cy", "k1", "k2")),
    "OPENCV": ("OPENCV", ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")),
}


# COLMAP's SensorType::CAMERA as the database stores it.
_SENSOR_CAMERA = 0


@dataclass(frozen=True)
class _FrameBinding:
    frame_id: int
    rig_id: int
    sensor_id: int
    data_id: int


@dataclass(frozen=True)
class _RigLayout:
    """The turntable rig: ring ``r`` uses camera ``1 + r``; ring ``ref`` is the
    reference sensor."""

    ring_from_base: tuple[tuple[float, ...], ...]   # arm pose per ring, base frame
    ref: int

    @property
    def rings(self) -> int:
        return len(self.ring_from_base)

    def ring_camera(self, ring: int) -> int:
        return 1 + ring

    @property
    def ref_camera(self) -> int:
        return self.ring_camera(self.ref)

    @property
    def other_rings(self) -> list[int]:
        return [r for r in range(self.rings) if r != self.ref]

    def sensor_from_rig(self, ring: int) -> tuple[float, ...]:
        """Ring pose relative to the reference ring's camera."""
        return _compose(self.ring_from_base[ring], _inverse(self.ring_from_base[self.ref]))

    def rig_from_world(self, base_from_world: tuple[float, ...]) -> tuple[float, ...]:
        """The frame pose: the reference ring's camera at this azimuth."""
        return _compose(self.ring_from_base[self.ref], base_from_world)


def _die(msg: str, code: int = 1) -> None:
    print(f"sfm_priors_to_colmap: error: {msg}", file=sys.stderr)
    sys.exit(code)


def _colmap_image_name(file_field: str) -> str:
    """COLMAP image names are relative to ``--image_path`` (our ``photos/`` dir)."""
    path = file_field.replace("\\", "/").lstrip("./")
    if path.startswith("photos/"):
        return path[len("photos/") :]
    return path


def _normalize_db_name(name: str) -> str:
    return _colmap_image_name(name)


def _normalize_quat(qw: float, qx: float, qy: float, qz: float) -> tuple[float, float, float, float]:
    """Renormalize the quaternion. Priors come from finite-precision
    encoders, so small drift is expected."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n == 0.0:
        _die("zero-norm quaternion encountered")
    return qw / n, qx / n, qy / n, qz / n


def _camera_line(cam_id: int, intrinsics: dict) -> str:
    model = intrinsics.get("model", "PINHOLE")
    if model not in _CAMERA_MODELS:
        _die(f"unsupported camera model {model!r} (known: {sorted(_CAMERA_MODELS)})")

    colmap_name, param_keys = _CAMERA_MODELS[model]
    try:
        width = int(intrinsics["width"])
        height = int(intrinsics["height"])
        params = [float(intrinsics[k]) for k in param_keys]
    except KeyError as e:
        _die(f"camera_intrinsics missing required key: {e}")
    except (TypeError, ValueError) as e:
        _die(f"camera_intrinsics has non-numeric value: {e}")

    params_str = " ".join(f"{p:.10g}" for p in params)
    return f"{cam_id} {colmap_name} {width} {height} {params_str}"


def _read_pose(img: dict) -> tuple[float, float, float, float, float, float, float]:
    try:
        qw = float(img["qw"])
        qx = float(img["qx"])
        qy = float(img["qy"])
        qz = float(img["qz"])
        tx = float(img["tx"])
        ty = float(img["ty"])
        tz = float(img["tz"])
    except KeyError as e:
        _die(f"image entry missing required key: {e}")
    except (TypeError, ValueError) as e:
        _die(f"image entry has non-numeric value: {e}")
    return _normalize_quat(qw, qx, qy, qz) + (tx, ty, tz)


def _rotate(q: tuple[float, ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rotate ``v`` by the unit Hamilton quaternion ``q = (w, x, y, z)``."""
    w, x, y, z = q[:4]
    # t = 2 q_vec × v;  v' = v + w t + q_vec × t
    tx = 2 * (y * v[2] - z * v[1])
    ty = 2 * (z * v[0] - x * v[2])
    tz = 2 * (x * v[1] - y * v[0])
    return (
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    )


def _compose(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    """``a ∘ b`` for poses ``(qw, qx, qy, qz, tx, ty, tz)``: apply ``b``, then
    ``a`` — e.g. ``cam_from_world = sensor_from_rig ∘ rig_from_world``."""
    aw, ax, ay, az = a[:4]
    bw, bx, by, bz = b[:4]
    q = (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )
    rt = _rotate(a, b[4:7])
    return _normalize_quat(*q) + (rt[0] + a[4], rt[1] + a[5], rt[2] + a[6])


def _inverse(p: tuple[float, ...]) -> tuple[float, ...]:
    """``p⁻¹`` for a pose ``(qw, qx, qy, qz, tx, ty, tz)``."""
    qc = (p[0], -p[1], -p[2], -p[3])
    t = _rotate(qc, p[4:7])
    return qc + (-t[0], -t[1], -t[2])


def _pose_text(pose: tuple[float, ...]) -> str:
    return " ".join(f"{v:.10g}" for v in pose)


def _image_lines(image_id: int, name: str, pose: tuple[float, ...], camera_id: int) -> list[str]:
    qw, qx, qy, qz, tx, ty, tz = pose
    line1 = (
        f"{image_id} "
        f"{qw:.10g} {qx:.10g} {qy:.10g} {qz:.10g} "
        f"{tx:.10g} {ty:.10g} {tz:.10g} "
        f"{camera_id} {name}"
    )
    return [line1, ""]


def _load_database_bindings(db_path: Path) -> tuple[dict[str, int], dict[int, _FrameBinding], int, int]:
    if not db_path.is_file():
        _die(f"database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        name_to_image_id = {
            _normalize_db_name(name): int(image_id)
            for image_id, name in conn.execute("SELECT image_id, name FROM images")
        }
        camera_row = conn.execute("SELECT camera_id FROM cameras LIMIT 1").fetchone()
        if camera_row is None:
            _die("database has no cameras row — run feature_extractor first")
        camera_id = int(camera_row[0])

        rig_row = conn.execute("SELECT rig_id FROM rigs LIMIT 1").fetchone()
        if rig_row is None:
            _die("database has no rigs row — run feature_extractor first")
        default_rig_id = int(rig_row[0])

        image_to_frame: dict[int, _FrameBinding] = {}
        for frame_id, rig_id in conn.execute("SELECT frame_id, rig_id FROM frames"):
            row = conn.execute(
                "SELECT data_id, sensor_id FROM frame_data WHERE frame_id = ?",
                (int(frame_id),),
            ).fetchone()
            if row is None:
                _die(f"frame {frame_id} has no frame_data row in database")
            data_id, sensor_id = int(row[0]), int(row[1])
            image_to_frame[data_id] = _FrameBinding(
                frame_id=int(frame_id),
                rig_id=int(rig_id),
                sensor_id=sensor_id,
                data_id=data_id,
            )
    finally:
        conn.close()

    return name_to_image_id, image_to_frame, default_rig_id, camera_id


def _write_rigs_txt(path: Path, rig_id: int, sensor_id: int) -> None:
    header = [
        "# Rig list with one line of data per rig:",
        "#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, "
        "SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])",
        "# Number of rigs: 1",
    ]
    with path.open("w", encoding="utf-8") as fh:
        for line in header:
            fh.write(line + "\n")
        fh.write(f"{rig_id} 1 CAMERA {sensor_id}\n")


def _write_frames_txt(
    path: Path,
    frames: list[tuple[_FrameBinding, tuple[float, ...]]],
) -> None:
    header = [
        "# Frame list with one line of data per frame:",
        "#   FRAME_ID, RIG_ID, RIG_FROM_WORLD[QW, QX, QY, QZ, TX, TY, TZ], "
        "NUM_DATA_IDS, DATA_IDS[] as (SENSOR_TYPE, SENSOR_ID, DATA_ID)",
        f"# Number of frames: {len(frames)}",
    ]
    with path.open("w", encoding="utf-8") as fh:
        for line in header:
            fh.write(line + "\n")
        for binding, pose in frames:
            qw, qx, qy, qz, tx, ty, tz = pose
            fh.write(
                f"{binding.frame_id} {binding.rig_id} "
                f"{qw:.10g} {qx:.10g} {qy:.10g} {qz:.10g} "
                f"{tx:.10g} {ty:.10g} {tz:.10g} "
                f"1 CAMERA {binding.sensor_id} {binding.data_id}\n"
            )


def _camera_center(pose: tuple[float, ...]) -> tuple[float, float, float]:
    """Camera centre ``C = -Rᵀ t`` for a world→camera Hamilton quaternion +
    translation (the pose tuple ``(qw,qx,qy,qz,tx,ty,tz)``)."""
    qw, qx, qy, qz, tx, ty, tz = pose
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    r = (
        (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)),
        (2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)),
        (2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)),
    )
    t = (tx, ty, tz)
    return tuple(-sum(r[i][k] * t[i] for i in range(3)) for k in range(3))


def _write_db_pose_priors(db_path: Path, kept: list) -> int:
    """Fill the database ``pose_priors`` table with prior camera centres
    (CARTESIAN) so ``colmap pose_prior_mapper`` can softly anchor the poses.

    COLMAP's feature_extractor seeds empty placeholder rows (position 0,0,0,
    WGS84); we overwrite them by ``corr_data_id`` (= image_id for our
    single-sensor rig). The actual prior covariance is supplied at run time via
    ``--overwrite_priors_covariance`` + ``--prior_position_std_*``. Returns the
    number of rows updated; 0 if the table is absent (older COLMAP)."""
    conn = sqlite3.connect(db_path)
    try:
        have = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='pose_priors'"
        ).fetchone()
        if have is None:
            return 0
        n = 0
        for image_id, _name, pose, _binding in kept:
            cx, cy, cz = _camera_center(pose)
            cur = conn.execute(
                "UPDATE pose_priors SET position=?, coordinate_system=1 "
                "WHERE corr_data_id=?",
                (struct.pack("<3d", cx, cy, cz), image_id),
            )
            n += cur.rowcount
        conn.commit()
        return n
    finally:
        conn.close()


def _rig_layout(priors: dict, images: list[dict], ref_ring: int | None = None) -> _RigLayout:
    """The priors' ``rig`` block as camera ids + per-ring arm poses; every image
    must name its ring and carry its ``rig_from_world``. ``ref_ring`` None =
    the middle ring."""
    rig = priors.get("rig")
    if not isinstance(rig, dict) or not rig.get("sensors"):
        _die("--rig needs a 'rig' block in the priors — re-export them from the server")
    sensors = sorted(rig["sensors"], key=lambda s: int(s["ring"]))
    if [int(s["ring"]) for s in sensors] != list(range(len(sensors))):
        _die("rig sensors must be rings 0..N-1")
    for img in images:
        if "ring" not in img or not isinstance(img.get("rig_from_world"), dict):
            _die(f"image {img.get('file')!r} has no ring / rig_from_world — re-export the priors")
    ref = len(sensors) // 2 if ref_ring is None else ref_ring
    if not 0 <= ref < len(sensors):
        _die(f"--ref-ring {ref} out of range 0..{len(sensors) - 1}")
    return _RigLayout(ring_from_base=tuple(_read_pose(s) for s in sensors), ref=ref)


def _database_has_rig_sensors(db_path: Path) -> bool:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM rig_sensors").fetchone()[0] > 0
    finally:
        conn.close()


def _camera_template(conn: sqlite3.Connection, params: list[float] | None) -> tuple:
    """The first camera row, with its params replaced when given."""
    row = conn.execute(
        "SELECT model, width, height, params, prior_focal_length "
        "FROM cameras ORDER BY camera_id LIMIT 1"
    ).fetchone()
    if row is None:
        _die("database has no cameras row — run feature_extractor first")
    if params is not None:
        row = (row[0], row[1], row[2], struct.pack(f"<{len(params)}d", *params), row[4])
    return row


def _write_db_single_camera(db_path: Path, params: list[float] | None) -> None:
    """Undo ``--rig``: every image on camera 1 again, one single-sensor rig.
    No-op on a database that already has that layout (bar ``params``)."""
    conn = sqlite3.connect(db_path)
    try:
        template = _camera_template(conn, params)
        conn.execute("INSERT OR REPLACE INTO cameras "
                     "(camera_id, model, width, height, params, prior_focal_length) "
                     "VALUES (1, ?, ?, ?, ?, ?)", template)
        conn.execute("UPDATE images SET camera_id = 1")
        conn.execute("UPDATE frame_data SET sensor_id = 1 WHERE sensor_type = ?", (_SENSOR_CAMERA,))
        conn.execute("UPDATE pose_priors SET corr_sensor_id = 1 WHERE corr_sensor_type = ?",
                     (_SENSOR_CAMERA,))
        conn.execute("DELETE FROM cameras WHERE camera_id > 1")
        rig_id = int(conn.execute("SELECT MIN(rig_id) FROM rigs").fetchone()[0])
        conn.execute("UPDATE frames SET rig_id = ?", (rig_id,))
        conn.execute("DELETE FROM rigs WHERE rig_id != ?", (rig_id,))
        conn.execute("DELETE FROM rig_sensors")
        conn.execute("UPDATE rigs SET ref_sensor_id = 1, ref_sensor_type = ? WHERE rig_id = ?",
                     (_SENSOR_CAMERA, rig_id))
        conn.commit()
    finally:
        conn.close()


def _model_intrinsics(model_dir: Path, intrinsics: dict) -> list[float]:
    """Camera 1's params from a COLMAP text model (``cameras.txt``), which
    must use the priors' camera model; returned in the priors' key order."""
    path = model_dir / "cameras.txt"
    if not path.is_file():
        _die(f"no cameras.txt in {model_dir} — export the model with model_converter --output_type TXT")
    colmap_name, keys = _CAMERA_MODELS[intrinsics.get("model", "PINHOLE")]
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if not f or line.startswith("#") or f[0] != "1":
            continue
        if f[1] != colmap_name:
            _die(f"{path}: camera 1 is {f[1]}, the priors say {colmap_name}")
        params = [float(v) for v in f[4:]]
        if len(params) != len(keys):
            _die(f"{path}: {len(params)} params for {colmap_name}, expected {len(keys)}")
        return params
    _die(f"{path} has no camera 1")


def _write_db_rig(db_path: Path, layout: _RigLayout, image_ring: dict[int, int],
                  params: list[float] | None = None) -> int:
    """Re-shape the database into the turntable rig: one camera per ring (all
    with the same intrinsics), one rig whose reference sensor is the reference
    ring, every
    frame bound to its image's ring camera. Idempotent. Returns the rig id."""
    conn = sqlite3.connect(db_path)
    try:
        template = _camera_template(conn, params)
        for camera_id in range(1, layout.rings + 1):
            conn.execute(
                "INSERT OR REPLACE INTO cameras "
                "(camera_id, model, width, height, params, prior_focal_length) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (camera_id, *template),
            )
        for image_id, ring in image_ring.items():
            conn.execute("UPDATE images SET camera_id = ? WHERE image_id = ?",
                         (layout.ring_camera(ring), image_id))
            conn.execute(
                "UPDATE frame_data SET sensor_id = ? "
                "WHERE data_id = ? AND sensor_type = ?",
                (layout.ring_camera(ring), image_id, _SENSOR_CAMERA),
            )
            conn.execute(
                "UPDATE pose_priors SET corr_sensor_id = ? "
                "WHERE corr_data_id = ? AND corr_sensor_type = ?",
                (layout.ring_camera(ring), image_id, _SENSOR_CAMERA),
            )
        conn.execute("DELETE FROM cameras WHERE camera_id > ?", (layout.rings,))

        rig_id = int(conn.execute("SELECT MIN(rig_id) FROM rigs").fetchone()[0])
        conn.execute("UPDATE frames SET rig_id = ?", (rig_id,))
        conn.execute("DELETE FROM rigs WHERE rig_id != ?", (rig_id,))
        conn.execute("DELETE FROM rig_sensors")
        conn.execute("UPDATE rigs SET ref_sensor_id = ?, ref_sensor_type = ? WHERE rig_id = ?",
                     (layout.ref_camera, _SENSOR_CAMERA, rig_id))
        for ring in layout.other_rings:
            # sensor_from_rig blob: qw qx qy qz tx ty tz, little-endian doubles
            # (what rig_configurator writes for its [qw, qx, qy, qz] input).
            conn.execute(
                "INSERT INTO rig_sensors (rig_id, sensor_id, sensor_type, sensor_from_rig) "
                "VALUES (?, ?, ?, ?)",
                (rig_id, layout.ring_camera(ring), _SENSOR_CAMERA,
                 struct.pack("<7d", *layout.sensor_from_rig(ring))),
            )
        conn.commit()
        return rig_id
    finally:
        conn.close()


def _write_rig_rigs_txt(path: Path, rig_id: int, layout: _RigLayout) -> None:
    sensors = " ".join(
        f"CAMERA {layout.ring_camera(ring)} 1 {_pose_text(layout.sensor_from_rig(ring))}"
        for ring in layout.other_rings
    )
    with path.open("w", encoding="utf-8") as fh:
        fh.write(
            "# Rig list with one line of data per rig:\n"
            "#   RIG_ID, NUM_SENSORS, REF_SENSOR_TYPE, REF_SENSOR_ID, "
            "SENSORS[] as (SENSOR_TYPE, SENSOR_ID, HAS_POSE, [QW, QX, QY, QZ, TX, TY, TZ])\n"
            "# Number of rigs: 1 (turntable; one sensor per elevation ring, one of them the reference)\n"
        )
        fh.write(f"{rig_id} {layout.rings} CAMERA {layout.ref_camera} {sensors}\n".rstrip() + "\n")


def convert(priors_path: Path, out_dir: Path, database_path: Path | None = None,
            rig: bool = False, intrinsics_from: Path | None = None,
            ref_ring: int | None = None) -> None:
    if not priors_path.is_file():
        _die(f"priors file not found: {priors_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with priors_path.open("r", encoding="utf-8") as fh:
        priors = json.load(fh)

    schema = priors.get("schema")
    if schema != SUPPORTED_SCHEMA:
        _die(f"unsupported schema {schema!r}; expected {SUPPORTED_SCHEMA!r}")

    intrinsics = priors.get("camera_intrinsics")
    if not isinstance(intrinsics, dict):
        _die("'camera_intrinsics' missing or not an object")

    images = priors.get("images")
    if not isinstance(images, list) or not images:
        _die("'images' missing or empty")

    # Intrinsics refined elsewhere (a single-camera adjustment) replace the
    # priors' in the text model and the database cameras.
    model_params: list[float] | None = None
    if intrinsics_from is not None:
        model_params = _model_intrinsics(intrinsics_from, intrinsics)
        _colmap_name, keys = _CAMERA_MODELS[intrinsics.get("model", "PINHOLE")]
        intrinsics = {**intrinsics, **dict(zip(keys, model_params))}

    camera_id = 1
    name_to_image_id: dict[str, int] | None = None
    image_to_frame: dict[int, _FrameBinding] | None = None
    rig_id = 1
    ref_sensor_id = 1
    dropped = 0

    layout: _RigLayout | None = None
    if rig:
        if database_path is None:
            _die("--rig needs --database")
        layout = _rig_layout(priors, images, ref_ring)

    if database_path is not None:
        if layout is None and (model_params is not None
                               or _database_has_rig_sensors(database_path)):
            # Back to one camera (undoing an earlier --rig), with the new params.
            _write_db_single_camera(database_path, model_params)
        name_to_image_id, image_to_frame, rig_id, camera_id = _load_database_bindings(database_path)

    cameras_txt = out_dir / "cameras.txt"
    images_txt = out_dir / "images.txt"
    points3d_txt = out_dir / "points3D.txt"
    rigs_txt = out_dir / "rigs.txt"
    frames_txt = out_dir / "frames.txt"

    camera_ids = [camera_id] if layout is None else list(range(1, layout.rings + 1))
    with cameras_txt.open("w", encoding="utf-8") as fh:
        fh.write("# Camera list with one line of data per camera:\n"
                 "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                 f"# Number of cameras: {len(camera_ids)}\n")
        for cam in camera_ids:
            fh.write(_camera_line(cam, intrinsics) + "\n")

    # (image_id, name, cam_from_world, frame binding, camera id, rig_from_world)
    kept: list[tuple[int, str, tuple[float, ...], _FrameBinding | None, int,
                     tuple[float, ...] | None]] = []
    if database_path is not None:
        assert name_to_image_id is not None and image_to_frame is not None
        for img in images:
            name = _colmap_image_name(str(img["file"]))
            image_id = name_to_image_id.get(name)
            if image_id is None:
                dropped += 1
                continue
            binding = image_to_frame.get(image_id)
            if binding is None:
                _die(f"database has image {name!r} (id={image_id}) but no frame_data binding")
            if layout is None:
                kept.append((image_id, name, _read_pose(img), binding, camera_id, None))
                continue
            ring = int(img["ring"])
            rig_from_world = layout.rig_from_world(_read_pose(img["rig_from_world"]))
            cam = layout.ring_camera(ring)
            kept.append((
                image_id, name, _compose(layout.sensor_from_rig(ring), rig_from_world),
                _FrameBinding(binding.frame_id, binding.rig_id, cam, image_id),
                cam, rig_from_world,
            ))
        kept.sort(key=lambda row: row[0])
        if not kept:
            _die("no priors images matched the database — check photos/ materialization")
        ref_sensor_id = kept[0][3].sensor_id  # type: ignore[index]
    else:
        for idx, img in enumerate(images, start=1):
            name = _colmap_image_name(str(img["file"]))
            kept.append((idx, name, _read_pose(img), None, camera_id, None))

    header_images = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(kept)}, mean observations per image: 0",
    ]
    with images_txt.open("w", encoding="utf-8") as fh:
        for line in header_images:
            fh.write(line + "\n")
        for image_id, name, pose, _binding, cam, _rfw in kept:
            for line in _image_lines(image_id, name, pose, cam):
                fh.write(line + "\n")

    if database_path is not None:
        if layout is None:
            frame_rows = [(binding, pose) for _i, _n, pose, binding, _c, _r in kept
                          if binding is not None]
            _write_rigs_txt(rigs_txt, rig_id, ref_sensor_id)
        else:
            rig_id = _write_db_rig(
                database_path, layout,
                {image_id: cam - 1 for image_id, _n, _p, _b, cam, _r in kept},
                model_params,
            )
            frame_rows = [
                (_FrameBinding(binding.frame_id, rig_id, binding.sensor_id, binding.data_id), rfw)
                for _i, _n, _p, binding, _c, rfw in kept
                if binding is not None and rfw is not None
            ]
            _write_rig_rigs_txt(rigs_txt, rig_id, layout)
        _write_frames_txt(frames_txt, frame_rows)
        n_pp = _write_db_pose_priors(database_path, [(i, n, p, b) for i, n, p, b, _c, _r in kept])

    with points3d_txt.open("w", encoding="utf-8") as fh:
        fh.write(
            "# 3D point list with one line of data per point:\n"
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
            "# Number of points: 0, mean track length: 0\n"
        )

    print(f"wrote {cameras_txt}")
    print(f"wrote {images_txt}")
    print(f"wrote {points3d_txt}")
    if database_path is not None:
        print(f"wrote {rigs_txt}")
        print(f"wrote {frames_txt}")
        print(f"synced {len(kept)} priors to database, dropped {dropped} (not in database)")
        print(f"populated {n_pp} pose_priors rows (CARTESIAN centres)")
        if layout is not None:
            print(f"turntable rig: {layout.rings} ring cameras (1..{layout.rings}), "
                  f"reference ring {layout.ref} = camera {layout.ref_camera}")


def extractor_flags(priors_path: Path) -> str:
    """``feature_extractor`` flags matching the priors' intrinsics.

    Without these COLMAP defaults the database camera to SIMPLE_RADIAL while
    the priors text model says PINHOLE/OPENCV — ``point_triangulator`` then
    aborts on the model mismatch. Deriving the extractor flags, the database
    and the text model from the same ``camera_intrinsics`` block keeps all
    three in agreement (``run_colmap_session.sh`` consumes this via
    ``--emit-extractor-flags``)."""
    if not priors_path.is_file():
        _die(f"priors file not found: {priors_path}")
    try:
        priors = json.loads(priors_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        _die(f"invalid JSON in {priors_path}: {e}")
    intrinsics = priors.get("camera_intrinsics")
    if not isinstance(intrinsics, dict):
        _die("'camera_intrinsics' missing or not an object")
    model = intrinsics.get("model", "PINHOLE")
    if model not in _CAMERA_MODELS:
        _die(f"unsupported camera model {model!r}")
    colmap_name, param_keys = _CAMERA_MODELS[model]
    try:
        params = ",".join(f"{float(intrinsics[k]):.10g}" for k in param_keys)
    except (KeyError, TypeError, ValueError) as e:
        _die(f"camera_intrinsics missing/bad key: {e}")
    return (f"--ImageReader.camera_model {colmap_name} "
            f"--ImageReader.camera_params {params}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Orbiter sfm_priors.json to COLMAP text model.")
    parser.add_argument("input_json", type=Path, help="path to sfm_priors.json")
    parser.add_argument("output_dir", type=Path, nargs="?", default=None,
                        help="output directory for COLMAP text files")
    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help="COLMAP database.db — align image/frame IDs after feature_extractor",
    )
    parser.add_argument(
        "--rig",
        action="store_true",
        help="model the turntable as a rig: one sensor per elevation ring, ring 0 "
             "the reference, one frame per photo (needs --database and the "
             "priors' 'rig' block)",
    )
    parser.add_argument(
        "--ref-ring",
        type=int,
        default=None,
        help="with --rig: the ring whose camera is the rig reference (default: the "
             "middle ring; the lowest one mostly sees the room)",
    )
    parser.add_argument(
        "--intrinsics-from",
        type=Path,
        default=None,
        help="COLMAP text model whose camera 1 replaces the priors' intrinsics "
             "(e.g. one refined on a single-camera model before --rig)",
    )
    parser.add_argument(
        "--emit-extractor-flags",
        action="store_true",
        help="print feature_extractor camera-model flags for the priors and "
             "exit (no files written)",
    )
    args = parser.parse_args(argv)
    if args.emit_extractor_flags:
        print(extractor_flags(args.input_json))
        return 0
    if args.output_dir is None:
        parser.error("output_dir is required unless --emit-extractor-flags")
    convert(args.input_json, args.output_dir, args.database, rig=args.rig,
            intrinsics_from=args.intrinsics_from, ref_ring=args.ref_ring)
    return 0


if __name__ == "__main__":
    sys.exit(main())
