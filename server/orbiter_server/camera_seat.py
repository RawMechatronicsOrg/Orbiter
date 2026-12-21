"""Where the camera sits for one scan, from one photograph of the tiles.

The calibration says where the phone is on the arm. Between two scans that
changes by a millimetre or a few: the head settles, the phone sits a little
differently in its holder. The rest of the machine comes back. So a scan
starts with one photograph of the platform's tiles; the camera located from
them, against where the calibrated machine puts it, is how the phone sits now
(`markermap.core.RigModel.seat`), and the scan's poses are computed with that
mount in place of the calibration's (`geom.rig.scan_extrinsic`). Measured on
the stops of 39 scans: native/docs/MARKERMAP.md, section 9.

The photograph has to be good for it. One that shows too little of the tiles
leaves the calibration's mount in place, and the scan goes on with a warning.
One tile that is not where the calibration had it is left out, when the others
agree without it. A camera far from where the calibration has it says that the
calibration is not this rig's any more - another arm, or tiles laid anew - and
the scan is refused (`RigChanged`) like one on a stale calibration.

What it found is the manifest's `camera_seat`; the photograph itself is kept
beside the manifest (`PHOTO_NAME`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

import calibration
from markermap import core as mm
from orbiter_model import model

#: The photograph's file name in the scan's folder.
PHOTO_NAME = "camera_seat.jpg"

#: The photograph is taken at the middle of the scan's elevations, where the
#: way to its farthest ring is shortest, and inside these: lower the tiles are
#: seen edge on, higher the object hides more of them.
EL_LOW, EL_HIGH = 25.0, 55.0
#: Its azimuth: any will do but the encoder's 0/360 seam, which the approach
#: to it must not cross (`calibration.way_to`).
AZ_DEG = 15.0
#: Tiles that fit the calibration's map worse than this (rms, as an angle at
#: the camera) are not where the map has them. The stops of the 39 scans came
#: to 0.07 at most; the map of a platform whose tiles had since been laid anew
#: gave 0.3 as a rule.
MAX_TILES_DEG = 0.1
#: Tiles a photograph has to show before one of them can be told from the
#: others as moved, and before the scan is refused: with three, one moved tile
#: explains anything. (With four, a second one moved goes unnoticed.)
MIN_TILES = 4
#: The camera this many times farther off than a calibration may predict a
#: photograph (`RigGate.max_holdout_rot_deg`, `max_holdout_pos`): another rig.
#: In between the mount still takes it up, but a calibration is due. The 39
#: scans came to 1 time the limit at most, after a head had crept all night;
#: scans of the platform with its tiles laid anew, to 2.4 times at least and 4
#: as a rule.
OTHER_RIG = 2.0


class RigChanged(RuntimeError):
    """The tiles show the camera where the calibrated machine cannot have it."""

    def __init__(self, reason: str, record: dict[str, Any]) -> None:
        super().__init__(reason)
        self.record = record


def elevation(rings: list[float]) -> float:
    """Where the photograph of a scan over these elevation rings is taken."""
    return min(max((min(rings) + max(rings)) / 2.0, EL_LOW), EL_HIGH)


def no_seat(reason: str) -> dict[str, Any]:
    """The record of a scan that keeps the calibration's mount."""
    report = model.calib_report if isinstance(model.calib_report, dict) else {}
    return {"mount": None, "reason": reason, "calibration": report.get("when")}


def _locate(rig: mm.RigModel, look: calibration.Look) -> tuple[mm.Localization, Any]:
    """The camera in the photograph, and the tile left out to find it (None:
    none). Where the tiles do not fit their map together but do once one of
    them is left out, that one was moved. (Moved far enough it is what makes
    the pose of all of them weak, so a weak one is looked at too.)"""
    def fits(loc: mm.Localization | None) -> bool:
        return (loc is not None and not loc.weak
                and math.degrees(loc.rms_px / rig.camera_fx) <= MAX_TILES_DEG)

    if fits(look.loc) or look.loc.n_tags < MIN_TILES:
        return look.loc, None
    without = [(mm.localize(look.frame, look.tile_map, rig.intrinsics, exclude=[tile]), tile)
               for tile in look.loc.tag_rms_px]
    return min((found for found in without if fits(found[0])),
               key=lambda found: found[0].rms_px, default=(look.loc, None))


def judge(rig: mm.RigModel, look: calibration.Look) -> dict[str, Any]:
    """The record of one photograph: `mount` is the camera's mount for the
    scan, or None with the `reason` why the calibration's stays. `warning` is
    there when the mount is used but a calibration is due. Raises `RigChanged`
    when the camera is too far from where the calibration has it."""
    if look.loc is None:
        return {**no_seat(look.why), "az_deg": look.az, "el_deg": look.el}
    loc, moved_tile = _locate(rig, look)
    mount, moved_mm, moved_deg = rig.seat(look.az, look.el, loc.R, loc.t)
    tiles = np.array([np.asarray(t, float) for _R, t in look.tile_map.poses.values()])
    distance = float(np.median(np.linalg.norm(tiles - loc.camera_centre, axis=1)))
    off_deg = math.degrees(loc.rms_px / rig.camera_fx)
    record = {
        **no_seat(""), "az_deg": look.az, "el_deg": look.el,
        "moved_mm": round(moved_mm, 3), "moved_deg": round(moved_deg, 4),
        "tiles": loc.n_tags, "rms_px": round(loc.rms_px, 3),
        "sigma_mm": round(loc.sigma_pos_mm, 3), "sigma_deg": round(loc.sigma_rot_deg, 4),
        **({} if moved_tile is None else {"moved_tile": str(moved_tile)}),
    }
    gate = mm.RigGate()
    times = max(moved_deg / gate.max_holdout_rot_deg, moved_mm / (gate.max_holdout_pos * distance))
    found = f"the tiles show the camera {moved_mm:.1f} mm and {moved_deg:.2f}° from where the " \
            "calibration has it"
    if times > OTHER_RIG and not loc.weak and look.loc.n_tags >= MIN_TILES:
        record["reason"] = f"{found}: the calibration is not this rig's any more"
        raise RigChanged(record["reason"], record)
    if off_deg > MAX_TILES_DEG:
        return {**record, "reason": f"the {loc.n_tags} tiles seen fit the calibration's map to "
                                    f"{loc.rms_px:.1f} px only: some are not where they were"}
    if loc.weak:
        return {**record, "reason": "the photograph shows too little of the tiles: "
                                    + "; ".join(loc.reasons)}
    if times > OTHER_RIG:
        return {**record, "reason": f"{found}, but they are only {loc.n_tags}, and one that was "
                                    "moved would do that"}
    if moved_tile is not None:
        record["warning"] = f"tile {moved_tile} is not where the calibration has it: left out " \
                            "for this scan, but calibrate again soon"
    elif times > 1.0:
        record["warning"] = f"{found}: taken up for this scan, but calibrate again soon"
    return {**record, "mount": mount, "reason": None}
