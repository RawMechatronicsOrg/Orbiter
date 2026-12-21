"""EasyScanner's scan session, `easyscanner.scan.v1`, read into the
reconstruction's structures.

EasyScanner writes one folder per guided scan (its docs/SCAN_SESSION.md):
`session.json`, `photos.jsonl`, `photos/left_NNNN.jpg`, the laser clouds, the
scan gates' log and the inertial samples. Its layout is Orbiter's photo
session (`orbiter.native.photo_session.v1`, under which name the app wrote it
before version 1), with one camera, and its frames are this package's:

* the board frame: origin at the board's centre, +z out of the printed face,
  +y up the board, millimetres — an OpenCV board point (x, y, z) is
  (x − W/2, H/2 − y, −z), which is `cvcore.estimate_pose`'s centred,
  face-out frame;
* the camera frame: OpenCV's, in the photograph's pixels as stored
  (sensor-native);
* a pose: board → camera, ``X_cam = R·X_board + t``, `q_wxyz` scalar first and
  `t_mm` — `photos.POSE_CONVENTION`, which each row names.

So every value this reader takes maps one to one, and it refuses by name
what does not: a pose in another convention, a second camera, a distortion
that is not OpenCV's five, a photograph outside `photos/`. The keys the
format keeps only for Orbiter's old reader (*compat* there: `side`,
`pose_frame`, `capture_mono`, …) are read when present and checked against
the one value version 1 gives them; absent, they take that value.
"""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..photos import POSE_CONVENTION, BoardSnapshot, EyeSnapshot, RigSnapshot
from ..scan import ScanVolume
from ..views import PhotoMeta, SessionInfo

#: What `session.json` says it is.
SCHEMA = "easyscanner.scan.v1"
#: The one camera: version 1 keeps Orbiter's two-eye nesting and fills `left`.
SIDE = "left"
#: SCAN_SESSION.md, "A pose": the same words as this package's own sessions.
assert POSE_CONVENTION == "board->camera, world=board"


def load(path: str | Path, raw: dict[str, Any] | None = None
         ) -> tuple[SessionInfo, list[PhotoMeta]]:
    """`session.json` and every `photos.jsonl` row of the folder ``path``,
    in the order they were written (``raw``: `session.json` already read).
    Raises ValueError, naming the file and the key, for anything that cannot
    be taken as it is."""
    path = Path(path)
    where = path / "session.json"
    if raw is None:
        raw = json.loads(where.read_text(encoding="utf-8"))
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"{where}: schema is {raw.get('schema')!r}, not {SCHEMA!r}")
    info = SessionInfo(
        session_id=str(raw.get("session_id", "")),
        path=path,
        started_utc=str(raw.get("started_utc", "")),
        rig=RigSnapshot(board=_board(raw.get("board")), volume=_volume(raw, where),
                        left=_eye(raw, where), right=None, extrinsics=None),
        params=dict(raw.get("params") or {}),
    )
    manifest = path / "photos.jsonl"
    photos: list[PhotoMeta] = []
    if manifest.exists():
        for number, line in enumerate(manifest.read_bytes().decode("utf-8").splitlines(), 1):
            if line.strip():
                photos.append(_photo(json.loads(line), f"{manifest} line {number}"))
    return info, photos


# ── session.json ─────────────────────────────────────────────────────────


def _board(raw: Any) -> BoardSnapshot | None:
    if not isinstance(raw, dict):
        return None
    return BoardSnapshot(squares_x=int(raw.get("squares_x", 0)),
                         squares_y=int(raw.get("squares_y", 0)),
                         square_mm=float(raw.get("square_mm", 0.0)),
                         marker_mm=float(raw.get("marker_mm", 0.0)),
                         dictionary=str(raw.get("dictionary", "")))


def _volume(raw: dict[str, Any], where: Path) -> ScanVolume:
    vol = raw.get("volume")
    try:
        return ScanVolume(height_mm=float(vol["height_mm"]), radius_mm=float(vol["radius_mm"]),
                          floor_mm=float(vol["floor_mm"]))
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{where}: volume is {vol!r}, not "
                         "{height_mm, radius_mm, floor_mm}") from None


def _eye(raw: dict[str, Any], where: Path) -> EyeSnapshot:
    eyes = raw.get("eyes")
    if not isinstance(eyes, dict) or set(eyes) != {SIDE} or not isinstance(eyes[SIDE], dict):
        raise ValueError(f"{where}: eyes must hold one camera, `{SIDE}` — it holds "
                         f"{sorted(eyes) if isinstance(eyes, dict) else eyes!r}")
    if raw.get("extrinsics") is not None:
        raise ValueError(f"{where}: extrinsics is set — a second camera's geometry, "
                         "which a one-camera session cannot have")
    eye = eyes[SIDE]
    k = eye.get("intrinsics")
    try:
        wh = (int(eye["wh"][0]), int(eye["wh"][1]))
        fx, fy, cx, cy = (float(k[n]) for n in ("fx", "fy", "cx", "cy"))
        dist = tuple(float(d) for d in k["dist"])
    except (KeyError, TypeError, ValueError, IndexError):
        raise ValueError(f"{where}: eyes.{SIDE} needs wh and intrinsics "
                         "{fx, fy, cx, cy, dist}") from None
    if len(dist) != 5:
        raise ValueError(f"{where}: eyes.{SIDE}.intrinsics.dist has {len(dist)} terms, not "
                         "OpenCV's five [k1, k2, p1, p2, k3]")
    if min(wh) < 1 or not all(math.isfinite(v) for v in (fx, fy, cx, cy, *dist)):
        raise ValueError(f"{where}: eyes.{SIDE} has no usable image size or intrinsics")
    rms = k.get("rms_px")      # absent without a calibration
    return EyeSnapshot(camera_id=str(eye.get("camera_id", "")), wh=wh, fx=fx, fy=fy,
                       cx=cx, cy=cy, dist=dist,
                       rms_px=float(rms) if rms is not None else float("nan"))


# ── photos.jsonl ─────────────────────────────────────────────────────────


def _number(value: Any) -> float:
    """A row's measurement: `null` (not finite when measured) is NaN."""
    return float("nan") if value is None else float(value)


def _only(row: dict[str, Any], key: str, value: Any, where: str) -> None:
    """A compat key, when present, must hold the one value version 1 gives it."""
    if key in row and row[key] != value:
        raise ValueError(f"{where}: {key} is {row[key]!r}; a one-camera session has "
                         f"{value!r} there")


def _photo(row: dict[str, Any], where: str) -> PhotoMeta:
    pose = row.get("pose") or {}
    if pose.get("convention") != POSE_CONVENTION:
        raise ValueError(f"{where}: the pose is {pose.get('convention')!r}, not "
                         f"{POSE_CONVENTION!r}")
    _only(row, "side", SIDE, where)
    _only(row, "pose_frame", SIDE, where)
    _only(row, "pose_composed", False, where)
    file = str(row.get("file", ""))
    parts = PurePosixPath(file).parts
    if len(parts) != 2 or parts[0] != "photos" or not parts[1].endswith(".jpg") \
            or parts[1].startswith("."):
        raise ValueError(f"{where}: file is {file!r}, not photos/<name>.jpg")
    try:
        q = np.asarray(pose["q_wxyz"], float).reshape(4)
        t = np.asarray(pose["t_mm"], float).reshape(3)
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{where}: the pose needs q_wxyz (4) and t_mm (3)") from None
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(t))) or np.linalg.norm(q) < 0.5:
        raise ValueError(f"{where}: the pose is not a rotation and a translation")
    wh = row.get("wh") or (0, 0)
    stamp = row.get("sensor_timestamp_ns")
    mono = stamp / 1e9 if isinstance(stamp, int) else float(row.get("capture_mono", 0.0))
    return PhotoMeta(
        n=int(row.get("n", 0)),
        side=SIDE,
        camera_id=str(row.get("camera_id", "")),
        file=file,
        name=parts[1],
        stripe=str(row.get("stripe", "")),
        wh=(int(wh[0]), int(wh[1])),
        capture_mono=mono,
        pair_capture_mono=mono,
        R=Rotation.from_quat(q, scalar_first=True).as_matrix(),
        t_mm=t,
        pose_source=str(row.get("pose_source", "")),
        pose_composed=False,
        pose_rms_px=_number(row.get("pose_rms_px")),
        pose_gap_deg=float("nan"),
        pose_gap_mm=float("nan"),
        pose_corners=int(row.get("pose_corners", 0)),
        pose_smooth_mm=_number(row.get("pose_smooth_mm", 0.0)),
        sharpness=_number(row.get("sharpness")),
        pass_id=int(row.get("pass_id", 0)),
        laser_on=bool(row.get("laser_on", True)),
        stripe_pixels=int(row.get("stripe_pixels", 0)),
        stripe_shifted=False,
        kept_points=int(row.get("kept_points", 0)),
    )
