#!/usr/bin/env python3
"""
rig_report.py
=============

Where the elevation arm really was, ring by ring, after a rig bundle
adjustment (``run_colmap_session.sh`` with ``ORBITER_COLMAP_POSE_REFINE=rig``).

Compares each ring's arm pose after refinement with the pose the rig model
predicted (the priors' ``rig`` block, camera-from-base in the turntable's
stationary base frame, mm). The difference is the arm's error at that
elevation: the EL compliance curve, measured from the photos.

The refined model's sensors are relative to the rig's reference ring
(``sfm_priors_to_colmap.py --rig``, read back from ``rigs.txt``), and the arm
stage holds the frames — that ring's camera at each azimuth — at their priors.
So a refined ring pose in the base frame is
``sensor_from_rig · ref_from_base(prior)``, and every shift is measured against
the reference ring as the priors place it.

Usage::

    rig_report.py <sfm_priors.json> <refined_model_txt_dir> <out.json>

Writes ``out.json`` and prints a table. Stdlib-only.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def _rot(q: list[float]) -> list[list[float]]:
    """Rotation matrix of a Hamilton quaternion (w, x, y, z)."""
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def _matrix(pose: list[float]) -> tuple[list[list[float]], list[float]]:
    """``(R, t)`` of a pose ``(qw, qx, qy, qz, tx, ty, tz)``."""
    return _rot(pose[:4]), list(pose[4:7])


def _compose(a: tuple, b: tuple) -> tuple[list[list[float]], list[float]]:
    """``a ∘ b`` on ``(R, t)`` pairs: apply b, then a."""
    ra, ta = a
    rb, tb = b
    r = [[sum(ra[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    t = [sum(ra[i][k] * tb[k] for k in range(3)) + ta[i] for i in range(3)]
    return r, t


def _centre(rt: tuple) -> list[float]:
    """Camera centre in the base frame, ``C = -Rᵀ t``."""
    r, t = rt
    return [-sum(r[i][k] * t[i] for i in range(3)) for k in range(3)]


def _angle_between(a: tuple, b: tuple) -> float:
    """Rotation angle (deg) taking pose a's orientation to pose b's."""
    ra, rb = a[0], b[0]
    # trace(Rb · Raᵀ)
    tr = sum(rb[i][k] * ra[i][k] for i in range(3) for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1) / 2))))


def _elevation(c: list[float]) -> float:
    """Elevation of the camera centre seen from the base origin (deg)."""
    return math.degrees(math.atan2(c[2], math.hypot(c[0], c[1])))


def _read_rig_sensors(model_dir: Path) -> tuple[int, dict[int, list[float]]]:
    """The reference sensor's camera id and ``{camera_id: [qw, qx, qy, qz,
    tx, ty, tz]}`` for every posed sensor in ``rigs.txt`` (the reference has
    no pose)."""
    sensors: dict[int, list[float]] = {}
    ref = 0
    for line in (model_dir / "rigs.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        ref = int(f[3])
        i = 4  # past RIG_ID NUM_SENSORS REF_SENSOR_TYPE REF_SENSOR_ID
        while i < len(f):
            sensor_id, has_pose = int(f[i + 1]), int(f[i + 2])
            i += 3
            if has_pose:
                sensors[sensor_id] = [float(v) for v in f[i:i + 7]]
                i += 7
    return ref, sensors


def _pose(s: dict) -> list[float]:
    return [float(s[k]) for k in ("qw", "qx", "qy", "qz", "tx", "ty", "tz")]


def report(priors_path: Path, model_dir: Path) -> dict:
    priors = json.loads(priors_path.read_text(encoding="utf-8"))
    ref_camera, refined = _read_rig_sensors(model_dir)
    ref_ring = ref_camera - 1  # sfm_priors_to_colmap --rig numbering
    sensors = sorted(priors["rig"]["sensors"], key=lambda s: int(s["ring"]))
    ref_from_base = _matrix(_pose(sensors[ref_ring]))
    rings = []
    for s in sensors:
        ring = int(s["ring"])
        camera_id = 1 + ring     # sfm_priors_to_colmap --rig numbering
        prior = _matrix(_pose(s))
        if ring == ref_ring:
            found = prior        # the reference: held at its prior
        elif camera_id in refined:
            found = _compose(_matrix(refined[camera_id]), ref_from_base)
        else:
            continue
        cp, cf = _centre(prior), _centre(found)
        d = [cf[k] - cp[k] for k in range(3)]
        rings.append({
            "ring": ring,
            "el_deg": s["el_deg"],
            "images": s["images"],
            "reference": ring == ref_ring,
            "centre_prior_mm": cp,
            "centre_refined_mm": cf,
            "centre_shift_mm": d,
            "centre_shift_norm_mm": math.sqrt(sum(v * v for v in d)),
            "rotation_change_deg": _angle_between(prior, found),
            "centre_elevation_prior_deg": _elevation(cp),
            "centre_elevation_refined_deg": _elevation(cf),
            "radius_prior_mm": math.sqrt(sum(v * v for v in cp)),
            "radius_refined_mm": math.sqrt(sum(v * v for v in cf)),
            "ring_from_base_refined": {"R": found[0], "t": found[1]},
        })
    return {
        "frame": priors["rig"].get("frame"),
        "note": "camera-from-base poses; centres and shifts in the base frame "
                "(mm, +Z up the AZ axis, +X along the arm at az=0), relative to "
                f"ring {ref_ring} at its prior (the rig's reference)",
        "rings": rings,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__.split("Usage::")[1].split("Writes")[0].strip(), file=sys.stderr)
        return 2
    out = report(Path(argv[1]), Path(argv[2]))
    Path(argv[3]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("ring   EL   imgs  shift mm (x, y, z)      |shift|  rot deg  centre EL prior -> refined  radius prior -> refined")
    for r in out["rings"]:
        dx, dy, dz = r["centre_shift_mm"]
        print(f"{r['ring']:>4}{'*' if r['reference'] else ' '}{r['el_deg']:>5.1f} {r['images']:>5}  "
              f"({dx:+6.2f}, {dy:+6.2f}, {dz:+6.2f})  {r['centre_shift_norm_mm']:6.2f}  "
              f"{r['rotation_change_deg']:6.2f}   "
              f"{r['centre_elevation_prior_deg']:6.2f} -> {r['centre_elevation_refined_deg']:6.2f}        "
              f"{r['radius_prior_mm']:6.1f} -> {r['radius_refined_mm']:6.1f}")
    print("(* = the rig's reference ring, held at its prior)")
    print(f"wrote {argv[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
