"""Geometry calibration of the rig on the marker map — the run the server drives.

The rig photographs its own EMPTY platform. The platform carries a ring of
small ChArUco tiles (the `platform` landmark group); the camera is the phone on
the arm. The run moves through elevation rings and azimuths, stops, lets the
arm settle, records the two encoder angles as the firmware reports them and
takes one photograph at each stop. Then one solve — `markermap.core.calibrate_rig`
— finds, together and from those photographs alone:

  * where every tile is (the tile map),
  * the camera's intrinsics, from a starting point,
  * the machine: the camera's mount on the arm, the table axis, the tilt of
    the elevation axis, the EL encoder's scale and, when enabled, the AZ
    encoder's harmonics,
  * the arm's correction: how the arm really stands at each elevation, against
    that machine's one hinge.

The machine comes out in the parametrisation this server already scans with
(`T_world<-camera = Az_C(az') . D(el) . T_rocker . El(el') . X`, geom/rig.py), under the
model's own field names, so applying a result is writing those fields: the
scan loop, the scene and the SfM export read them as before. The one new
field is `calib_map_world` — the tile map's placement in the world — which
stands where the single board's `calib_board_world` stood, with the map
itself in `calib_map`.

This replaces the single-board ChArUco hand-eye calibration, which is gone:
there is one algorithm, the same one the native tools and the phone use.
What is left of the board code is `charuco.py`, kept for the native stereo
workbench.

# What a run does

1. Refuses up front what cannot work: a busy rig, no EL zero, no camera, an
   unlocked capture node, landmark groups that do not make a valid map.
2. Holds the rig's control lease for the sweep (refused with `EspHeld` when a
   phone is driving) and switches the neutral light on when the rig has
   lights. Both are given back however the sweep ends — the light in a
   shielded `finally`, so a failed or cancelled run never leaves it on.
3. Sweeps. Every stop is approached from the same side in both axes (play in
   the drive is not in the model), and a few stops are repeated at the end:
   how far a repeat lands from its first visit is the floor under any
   prediction.
4. Solves, off the event loop (about a minute for 40 photographs). The lease
   is already released: nothing moves any more.
5. Asks the solver's gate (`RigCalibration.accepted`) whether the result is
   a machine or only numbers: a held-out prediction or a model fit far worse
   than free poses, a camera on the limit of what a camera can be, an axis
   or encoder term no rig has. A result that does not pass is REFUSED with
   the gate's reasons and nothing is applied — the report and the map are
   still written to the run's folder.
6. Applies an accepted result to the model and keeps the solver's own
   account of how far to trust it (`calib_report`): prediction on
   photographs held out of the fit, per elevation ring, what each correction
   term buys, how the repeated stops landed, the per-frame warp check, and
   everything that was turned away with the reason.

The photographs, the angles (`poses.csv`) and the report are kept under
`{storage}/calibrations/<time>/` — the exact input of the `rig` command of the
marker-map CLI, so a run can be solved again offline.

# Solving a saved run again

`resolve(run)` does steps 4 to 6 on a folder a sweep left behind: no sweep, no
camera, no lease, nothing moves — the rig may be switched off. It is how a
result gets into the model when the solver has changed since the photographs
were taken, or when the sweep's own solve was refused. Both paths share
everything after the sweep (`_finish`): the same solve, gate, report, apply
and files.

A sweep records beside its photographs what a later solve cannot know
(`run.json`): the encoder zeros and the motor calibration the angles were
read under — the stamps the staleness check compares —, the mechanics, the
tiles, the stops as visited and the camera the capture node reported. A
folder from before that record has none of it: the solve then takes the rig's
present zeros and motor calibration as the stamps and says so, and when the
rig is not connected the calibration carries no stamp at all — it is then not
called stale when the rig comes back, and neither is it when a zero is later
changed. Only a sweep gives that check back.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import camera_io
from config import settings
from esp_proxy import esp
from geom.angles import EL_MAX, EL_MIN
from markermap import core as mm
from orbiter_model import landmark_key, model, motor_signature

log = logging.getLogger("orbiter.calibration")

#: Settle time after a move before the photograph and the encoder reading —
#: the arm comes to rest and the ~10 Hz pose stream reports where it rested.
#: The scan loop waits the same after its moves (ORBITER_SCAN_MOVE_SETTLE_S),
#: so scan photographs are taken under the condition the model was solved in.
_SETTLE_S = 0.8
#: A lost photograph costs one stop; a camera that keeps failing ends the run.
_CAMERA_FAILURES_IN_A_ROW = 2
#: A stop that would otherwise be reached from above, or by turning back, is
#: first approached to this far short of it in both axes.
_APPROACH_DEG = 8.0
#: No stop sits on the azimuth's 0/360 seam, so the short approach move to a
#: stop never crosses it — whichever way round the firmware takes a wrap.
_AZ_OFFSET_DEG = 15.0
#: Focal length over the image's long side for a camera nothing is known of:
#: a phone's main camera sees about 70 degrees along its long side.
_TYPICAL_F_OVER_LONG_SIDE = 0.70
#: A starting focal length further than this fraction from what the tilted
#: tiles show is replaced by the tiles' before detection is trusted.
_FOCAL_FAR = 0.10

#: The sweeps on offer. `full` is the recommended set. What the arm does beside
#: turning about its hinge depends on the elevation, not on the azimuth, so the
#: photographs go into elevations: six rings over the working range, each an
#: entry of the arm's correction, with six azimuths on each. Every other ring
#: stands between the azimuths of its neighbours, which is twelve round the
#: turn for the table's axis and encoder. One stop of every ring is repeated:
#: a ring whose repeats land elsewhere is one the arm did not come back to.
#: `quick` is the least that is still worth solving.
PRESETS: dict[str, dict[str, Any]] = {
    "full": {"rings": (25.0, 33.0, 41.0, 49.0, 57.0, 65.0), "azimuths": 6, "repeats": 6},
    "quick": {"rings": (30.0, 55.0), "azimuths": 8, "repeats": 2},
}


class CalibrationRefused(RuntimeError):
    """The run cannot give a calibration, and says why."""


# ── landmark groups: what is printed and stuck on ────────────────────────


def group_spec(group: dict[str, Any]) -> mm.GroupSpec:
    """The solver's spec of one configured group, at the size on the paper:
    the designed sizes times the print scale."""
    scale = float(group.get("print_scale", 1.0))
    spec = mm.GroupSpec(
        name=str(group["name"]), kind=str(group.get("kind", "tile")),
        dictionary=str(group["dictionary"]),
        id_first=int(group["id_first"]), id_last=int(group["id_last"]),
        marker_mm=float(group["marker_mm"]) * scale,
        square_mm=float(group.get("square_mm", 0.0)) * scale,
        squares=tuple(int(v) for v in group.get("squares", (3, 3))),
        prefix=str(group.get("prefix", "")))
    mm._dictionary(spec.dictionary)      # an unknown dictionary is refused here
    return spec


def normalise_groups(raw: Any) -> list[dict[str, Any]]:
    """Landmark groups as the model stores them, or ValueError saying what is
    wrong: a list of `{name, kind, dictionary, id_first, id_last, squares,
    square_mm, marker_mm, print_scale, prefix}` with the sizes AS DESIGNED and
    `print_scale` what the printer made of them (the sheet's 100 mm bar
    measured 94 mm: 0.94)."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("give a list with at least one landmark group")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("a landmark group is an object")
        try:
            group = {
                "name": str(item["name"]).strip(),
                "kind": str(item.get("kind", "tile")),
                "dictionary": str(item["dictionary"]).strip(),
                "id_first": int(item["id_first"]), "id_last": int(item["id_last"]),
                "squares": [int(v) for v in item.get("squares", (3, 3))],
                "square_mm": float(item.get("square_mm", 0.0)),
                "marker_mm": float(item["marker_mm"]),
                "print_scale": float(item.get("print_scale", 1.0)),
                "prefix": str(item.get("prefix", "")),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"landmark group {item.get('name', '?')!r}: bad or missing "
                             f"field ({exc})") from None
        if not group["name"]:
            raise ValueError("a landmark group needs a name")
        if len(group["squares"]) != 2:
            raise ValueError(f"group {group['name']!r}: squares is [columns, rows]")
        if not 0.2 <= group["print_scale"] <= 5.0 or not math.isfinite(group["print_scale"]):
            raise ValueError(f"group {group['name']!r}: print scale {group['print_scale']:g} "
                             "is not a scale (1 = printed at the designed size)")
        try:
            group_spec(group)
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"group {group['name']!r}: {exc}") from None
        out.append(group)
    mm.MapConfig(groups=tuple(group_spec(g) for g in out))   # names unique, ids disjoint
    return out


def map_config() -> mm.MapConfig:
    """The landmark groups the model is configured with."""
    return mm.MapConfig(groups=tuple(group_spec(g) for g in model.landmark_groups))


def calibration_group() -> dict[str, Any]:
    """The configured group the rig is calibrated on (`model.calib_group`)."""
    for group in model.landmark_groups:
        if group.get("name") == model.calib_group:
            return group
    names = [g.get("name") for g in model.landmark_groups]
    raise CalibrationRefused(
        f"no landmark group named {model.calib_group!r} is configured (there are: "
        f"{', '.join(map(str, names)) or 'none'}) — set the tile map in Machine config")


# ── the sweep ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Stop:
    """One place the rig stops for a photograph."""

    az: float
    el: float
    #: Reach it by way of a point short of it in both axes (see `way_to`).
    approach: bool
    #: A second visit to a stop already photographed.
    repeat: bool = False


def plan_stops(preset: str) -> list[Stop]:
    """The stops of a sweep, in order: ring by ring from the lowest, each ring
    once round in rising azimuth, every other ring half a step on; then the
    repeats."""
    if preset not in PRESETS:
        raise CalibrationRefused(
            f"unknown sweep {preset!r}; there are: {', '.join(PRESETS)}")
    spec = PRESETS[preset]
    rings, n = spec["rings"], int(spec["azimuths"])
    step = 360.0 / n

    def azimuth(ring: int, i: int) -> float:
        return _AZ_OFFSET_DEG + (i + 0.5 * (ring % 2)) * step

    stops = [Stop(azimuth(ring, i), el, approach=(i == 0))
             for ring, el in enumerate(rings) for i in range(n)]
    # Repeats: spread over the rings and round the turn, each approached the
    # way a ring's first stop is.
    for k in range(int(spec["repeats"])):
        ring = k % len(rings)
        stops.append(Stop(azimuth(ring, (k * n) // spec["repeats"]), rings[ring],
                          approach=True, repeat=True))
    for s in stops:
        if not EL_MIN <= s.el <= EL_MAX:
            raise CalibrationRefused(f"a stop at elevation {s.el:g} is outside the EL travel")
    return stops


def way_to(stop: Stop) -> list[tuple[float, float]]:
    """The moves to a stop, (az, el) each: from below in both axes when it
    asks for that."""
    short = [((stop.az - _APPROACH_DEG) % 360.0, max(stop.el - _APPROACH_DEG, EL_MIN))]
    return (short if stop.approach else []) + [(stop.az, stop.el)]


async def _go(stop: Stop) -> None:
    for az, el in way_to(stop):
        await esp.move_and_await(azimuth_deg=az, elevation_deg=el, timeout_ms=30000)


def _ui_log(level: str, msg: str) -> None:
    """Mirror a calibration line to the server log AND the UI log panel."""
    {"W": log.warning, "E": log.error}.get(level, log.info)(msg)
    try:
        from ws_hub import hub
        hub.emit_log({"level": level, "source": "api", "tag": "calibration", "msg": msg})
    except Exception:  # noqa: BLE001 — no hub in unit tests
        pass


def _progress(phase: str, done: int, total: int, message: str) -> None:
    model.update(calib_progress={"phase": phase, "done": done, "total": total,
                                 "message": message})


async def _lights_off(light: bool) -> None:
    """The neutral light off after the sweep. Never raises (it runs in
    `finally`); says so when it could not, because the light may still be on."""
    if not light:
        return
    for attempt in (1, 2):
        try:
            await esp.light("off")
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                _ui_log("E", f"calibration: could not switch the light off — it may "
                             f"still be ON: {exc}")


async def _sweep(stops: list[Stop], run_dir: Path) -> tuple[dict[str, tuple[float, float]],
                                                           list[dict[str, Any]],
                                                           dict[str, Any] | None]:
    """Drive the stops; returns the encoder angles per photograph (by file
    name), what happened at each stop, and the first shot record a capture
    node gave (for its intrinsics, when it reports them)."""
    angles: dict[str, tuple[float, float]] = {}
    visits: list[dict[str, Any]] = []
    first_record: dict[str, Any] | None = None
    failures = 0
    lines = ["image,az,el"]
    for i, stop in enumerate(stops):
        what = f"[{i + 1}/{len(stops)}] az {stop.az:.0f}° el {stop.el:.0f}°" \
               + (" (repeat)" if stop.repeat else "")
        _progress("sweep", i, len(stops), what)
        await _go(stop)
        await asyncio.sleep(_SETTLE_S)
        # The angles the encoders report, as the firmware gives them and
        # before any correction of this server's: what the solver models.
        az, el = float(model.az), float(model.el)
        visit = {"az_commanded": stop.az, "el_commanded": stop.el, "az": az, "el": el,
                 "repeat": stop.repeat}
        try:
            jpeg, record = await camera_io.fetch_photo_with_record()
        except camera_io.CameraError as exc:
            failures += 1
            visit["error"] = str(exc)
            visits.append(visit)
            _ui_log("E", f"calibration: {what} → no photograph: {exc}")
            if failures >= _CAMERA_FAILURES_IN_A_ROW:
                raise CalibrationRefused(
                    f"the camera failed at {failures} stops in a row — {exc}") from exc
            continue
        failures = 0
        if first_record is None and record is not None:
            first_record = record
        name = f"{i:03d}.jpg"
        await asyncio.to_thread((run_dir / name).write_bytes, jpeg)
        angles[name] = (az, el)
        lines.append(f"{name},{az:.4f},{el:.4f}")
        await asyncio.to_thread((run_dir / "poses.csv").write_text,
                                "\n".join(lines) + "\n", "utf-8")
        visit["image"] = name
        visits.append(visit)
        _ui_log("I", f"calibration: {what} → {name} (encoders {az:.2f}° / {el:.2f}°)")
    _progress("sweep", len(stops), len(stops), "sweep finished")
    return angles, visits, first_record


# ── the camera to start from ─────────────────────────────────────────────


#: How far from its calibration's focus a still may be focused for the
#: app's intrinsics to hold (HOSTED.md, "intrinsics").
_INTRINSICS_FOCUS_TOL_DPT = 0.1


def _calibration_holds_at(raw: dict[str, Any], record: dict[str, Any] | None) -> bool:
    """Whether the capabilities' intrinsics ``raw`` hold for the still in
    ``record``. A hosted phone leaves `intrinsics` out of a shot record
    exactly when the still's focus is more than 0.1 dpt from the
    calibration's, so the capabilities' block is then not the still's. With
    no focus known for the still (no record) it is taken as it always was,
    and so is any block that is not the hosted wire's (CameraStreamer's
    `{"K", "image_size"}` has no `calibrated`, `camera_id` or
    `focus_diopters`): the check is the hosted wire's rule only."""
    if not any(key in raw for key in ("calibrated", "camera_id", "focus_diopters")):
        return True
    frame = (record or {}).get("frame")
    shot = frame.get("focus_diopters") if isinstance(frame, dict) else None
    if not isinstance(shot, (int, float)) or isinstance(shot, bool):
        return True
    calib = raw.get("focus_diopters")
    if not isinstance(calib, (int, float)) or isinstance(calib, bool):
        return False
    return abs(float(shot) - float(calib)) <= _INTRINSICS_FOCUS_TOL_DPT


def _reported_intrinsics(record: dict[str, Any] | None, caps: dict[str, Any] | None,
                         size: tuple[int, int]) -> mm.Intrinsics | None:
    """Intrinsics a capture node reports for the camera it shoots with, in
    its shot record (EasyScanner: `easyscanner.intrinsics`) or capabilities —
    scaled to this image when they were solved at another size of the same
    shape. None when there are none, when they do not say which image size
    they are for, when that is another shape, or when they cannot be this
    camera's (a principal point outside the image, a focal length no lens
    has).

    Of the distortion only k1 and k2 are taken. The solve refines those two
    and would carry the rest through untouched into the calibration — and a
    node's list may be in another order than OpenCV's (Android's is
    k1, k2, k3, p1, p2), which nothing here could tell."""
    for source in ((record or {}).get("easyscanner"), record, caps):
        raw = source.get("intrinsics") if isinstance(source, dict) else None
        if not isinstance(raw, dict):
            continue
        if source is caps and not _calibration_holds_at(raw, record):
            continue
        try:
            if "K" in raw:
                k = np.asarray(raw["K"], float).reshape(3, 3)
                fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
            else:
                fx, fy, cx, cy = (float(raw[n]) for n in ("fx", "fy", "cx", "cy"))
            dist = raw.get("dist", raw.get("distortion", raw.get("D")))
            radial = (list(np.asarray(dist, float).ravel()) + [0.0, 0.0])[:2] \
                if dist is not None else [0.0, 0.0]
            width = float(raw.get("width", (raw.get("image_size") or [None, None])[0]))
            height = float(raw.get("height", (raw.get("image_size") or [None, None])[1]))
        except (KeyError, TypeError, ValueError, IndexError):
            continue                     # (no image size lands here too)
        if not all(math.isfinite(v) for v in (fx, fy, cx, cy, width, height, *radial)) \
                or width < 1 or height < 1:
            continue
        sx, sy = size[0] / width, size[1] / height
        if abs(sx / sy - 1.0) > 0.01:
            continue                     # another crop of the sensor: not this camera
        fx, fy, cx, cy = fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
        long_side = float(max(size))
        if not (0.0 < cx < size[0] and 0.0 < cy < size[1]
                and 0.3 * long_side <= fx <= 3.0 * long_side
                and 0.3 * long_side <= fy <= 3.0 * long_side):
            continue                     # not a camera that took this photograph
        return mm.Intrinsics(float(fx), float(fy), float(cx), float(cy),
                             (float(radial[0]), float(radial[1]), 0.0, 0.0, 0.0))
    return None


#: Diagonal of the 35 mm frame, mm: what a "35 mm-equivalent" focal length
#: is equivalent on.
_FULL_FRAME_DIAGONAL_MM = 43.27


def exif_focal_px(run_dir: Path, size: tuple[int, int]) -> float | None:
    """The focal length in pixels the first readable photograph's EXIF states
    (its 35 mm-equivalent, scaled by the image's diagonal), or None. Phones
    write the lens's nominal value: a few percent off the real one, but a far
    better start than a typical field of view."""
    try:
        from PIL import Image
    except ImportError:
        return None
    for path in mm.list_images(run_dir):
        try:
            with Image.open(path) as img:
                f35 = img.getexif().get_ifd(0x8769).get(0xA405)     # FocalLengthIn35mmFilm
        except Exception:  # noqa: BLE001 — a file PIL cannot read has no EXIF to give
            continue
        try:
            f35 = float(f35)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f35) or f35 <= 0.0:
            return None
        return f35 * math.hypot(*size) / _FULL_FRAME_DIAGONAL_MM
    return None


def starting_camera(size: tuple[int, int], record: dict[str, Any] | None,
                    caps: dict[str, Any] | None,
                    exif_focal: float | None = None) -> tuple[mm.Intrinsics, dict[str, Any]]:
    """The camera model the solve starts from, and where it came from: what
    the capture node reports when it reports intrinsics; otherwise the focal
    length the photographs' EXIF states (`exif_focal`, pixels) with the
    principal point at the image centre; otherwise the image size and a
    typical field of view. Whichever it is, it is only a start —
    `calibrate_rig` solves the focal length, principal point and distortion."""
    reported = _reported_intrinsics(record, caps, size)
    if reported is not None:
        return reported, {
            "source": "capture_node",
            "detail": "the intrinsics the capture node reports for this camera (focal "
                      "length, principal point, k1, k2)"}
    long_side = float(max(size))
    if exif_focal is not None and 0.3 * long_side <= exif_focal <= 3.0 * long_side:
        return (mm.Intrinsics(exif_focal, exif_focal, (size[0] - 1) / 2.0,
                              (size[1] - 1) / 2.0), {
            "source": "exif",
            "detail": "the focal length the photographs' EXIF states (35 mm-equivalent, "
                      f"{exif_focal:.0f} px) and the image centre — the capture node "
                      "reports no intrinsics"})
    f = _TYPICAL_F_OVER_LONG_SIDE * max(size)
    return (mm.Intrinsics(f, f, (size[0] - 1) / 2.0, (size[1] - 1) / 2.0), {
        "source": "field_of_view",
        "detail": f"the image size ({size[0]}x{size[1]}) and a typical field of view "
                  "— the capture node reports no intrinsics"})


# ── the solve ────────────────────────────────────────────────────────────


def _image_size(run_dir: Path) -> tuple[int, int]:
    import cv2

    for path in mm.list_images(run_dir):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return int(img.shape[1]), int(img.shape[0])
    raise CalibrationRefused("no photograph of the sweep could be read")


def solve(run_dir: Path, angles: dict[str, tuple[float, float]], start: mm.Intrinsics,
          start_info: dict[str, Any], cfg: mm.MapConfig, group: str,
          az_harmonics: bool | str) -> tuple[mm.RigCalibration, dict[str, Any]]:
    """Detect the tiles in a run's photographs and solve the rig. Blocking —
    run it in a thread. Raises `CalibrationRefused` with the solver's reason
    when the photographs cannot determine the machine."""
    size = _image_size(run_dir)
    frames = mm.detect_folder(run_dir, start, cfg, expect_size=size)
    # The tilted tiles themselves show the focal length to a few percent. A
    # typical lens is replaced by it; so is any start that is far from it —
    # what counts as a usable sighting is judged with the camera, so a start
    # a fifth off loses sightings before the solve has seen them. Detection
    # is then redone.
    shown = mm.guess_focal(frames)
    if shown is not None and 0.3 * max(size) < shown < 3.0 * max(size):
        if start_info["source"] == "field_of_view":
            start = mm.Intrinsics(shown, shown, start.cx, start.cy)
            start_info["detail"] += "; focal length then read off the tilted tiles"
            frames = mm.detect_folder(run_dir, start, cfg, expect_size=size)
        elif abs(start.fx / shown - 1.0) > _FOCAL_FAR:
            start_info["detail"] += (
                f"; but its focal length ({start.fx:.0f} px) is far from what the tilted "
                f"tiles show ({shown:.0f} px), which was used instead")
            start = mm.Intrinsics(shown, shown * start.fy / start.fx, start.cx, start.cy,
                                  start.dist)
            frames = mm.detect_folder(run_dir, start, cfg, expect_size=size)
    start_info.update(fx=start.fx, fy=start.fy, cx=start.cx, cy=start.cy,
                      dist=[float(v) for v in start.dist])
    seen = {f.name: len(f.of(group)) for f in frames}
    try:
        cal = mm.calibrate_rig(frames, angles, start, cfg, group=group,
                               az_harmonics=az_harmonics, estimate=("f", "c", "k"))
    except ValueError as exc:
        raise CalibrationRefused(str(exc)) from None
    info = {"image_size": list(size), "tiles_seen": seen,
            "frames": [{"name": f.name, "tiles": seen[f.name],
                        "turned_away": [f"{key}: {why}" for key, why in f.dropped]}
                       for f in frames]}
    return cal, info


def report_of(cal: mm.RigCalibration, info: dict[str, Any], visits: list[dict[str, Any]],
              start_info: dict[str, Any], preset: str, run_dir: Path) -> dict[str, Any]:
    """What the UI shows of a solved run — the solver's own account. `ok` is
    the gate's verdict: a run that solved but is not a machine carries
    `ok: False` and the reasons under `refused`, and is never applied."""
    m, summary = cal.model, cal.map.summary
    reasons = list(cal.acceptance.get("reasons", []))
    photos = [v for v in visits if v.get("image")]
    # The longest spans between tile centres: what a ruler on the platform can
    # check. The held-out numbers cannot — they live on this same map, so a
    # map that came out a little small or large passes them untouched.
    spans = sorted(mm.centre_distances(cal.map).items(), key=lambda kv: -kv[1])[:3]
    tilt = math.degrees(m.rocker_correction["rvec"][0]) if m.rocker_correction else None
    return {
        "ok": cal.accepted,
        **({} if cal.accepted else {
            "refused": "the solve finished but the result is not a machine, and nothing "
                       "was changed: " + "; ".join(reasons)}),
        "acceptance": cal.acceptance,
        "when": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preset": preset,
        "run_dir": str(run_dir),
        "group": cal.map.spec.to_json(),
        "photos": {
            "planned": len(visits), "taken": len(photos), "used": cal.frames,
            # (A run solved again from a folder without the sweep's record
            # knows no commanded angles: the encoders' stand in.)
            "lost": [{"az": v.get("az_commanded", v.get("az")),
                      "el": v.get("el_commanded", v.get("el")), "why": v["error"]}
                     for v in visits if v.get("error")],
            # A photograph needs two tiles of the group to say anything.
            "not_used": [f for f in info["frames"] if f["tiles"] < 2],
            # Photographs of a ring the arm sat differently for: read, but
            # kept out of the machine's fit.
            **({"excluded": cal.excluded} if cal.excluded else {}),
        },
        "camera_start": start_info,
        "camera": {"fx": m.camera_fx, "fy": m.camera_fy, "cx": m.camera_cx, "cy": m.camera_cy,
                   "dist": list(m.camera_distortion), "image_size": info["image_size"]},
        "tiles": {
            "mapped": [str(k) for k in cal.map.ids()],
            "unconnected": [str(k) for k in (cal.map.unconnected or [])],
            "suspect": [str(k) for k in (cal.map.suspect or [])],
            "marker_mm": cal.map.spec.marker_mm,
            "spans": [{"a": str(a), "b": str(b), "mm": round(d, 2)} for (a, b), d in spans],
        },
        "machine": {
            "terms": list(cal.terms),
            "turntable_cx_mm": float(m.turntable_axis[0]),
            "rocker_tilt_deg": tilt,
            "el_encoder_scale": m.el_encoder_scale,
            "arm_correction": m.arm_correction,
            "az_harmonics_deg": m.az_encoder_correction,
            "camera_on_arm_mm": [float(v) for v in m.calib_extrinsic["t"]],
            "sigma": {k: float(f"{v:.4g}") for k, v in cal.sigma.items()},
        },
        "rms_model_px": round(cal.rms_model_px, 4),
        "rms_rings_px": round(cal.rms_rings_px, 4),
        "rms_free_px": round(cal.rms_free_px, 4),
        "holdout": cal.holdout,
        "ladder": cal.ladder,
        "rings": cal.rings,
        "frame_warps": cal.frame_warps,
        # Stops visited twice, each against its first visit and per elevation:
        # how far the rig lands from where it was — the floor under any
        # prediction, and what says a ring was photographed in two seatings.
        "repeatability": cal.repeatability,
        "map": {k: summary.get(k) for k in (
            "rms_px", "median_px", "frames_used", "frames_rejected", "rejected_by_reason",
            "tag_sightings_turned_away", "tag_sightings_dropped_as_outliers",
            "points_used", "chess_corners_used") if k in summary},
        "warnings": list(cal.warnings),
    }


def apply(cal: mm.RigCalibration, report: dict[str, Any], zeros: dict[str, float] | None,
          motors: dict[str, Any] | None) -> None:
    """Write a solved rig into the model (persisted): the machine under the
    fields the scan loop reads, the camera, the tile map and its placement,
    and the stamps the staleness check compares against."""
    m = cal.model
    x_t = [float(v) for v in m.calib_extrinsic["t"]]
    model.update(
        calib_extrinsic={"rvec": [float(v) for v in m.calib_extrinsic["rvec"]], "t": x_t},
        calib_map_world={"rvec": [float(v) for v in m.calib_map_world["rvec"]],
                         "t": [float(v) for v in m.calib_map_world["t"]]},
        calib_map=cal.map.to_json(),
        calib_landmarks=landmark_key(calibration_group()),
        turntable_axis=(float(m.turntable_axis[0]), float(m.turntable_axis[1])),
        # Explicitly None when this solve carries no such term, so a
        # correction left by an earlier calibration cannot haunt the chain.
        rocker_correction=m.rocker_correction,
        az_encoder_correction=m.az_encoder_correction,
        el_encoder_scale=m.el_encoder_scale,
        arm_correction=m.arm_correction,
        camera_fx=m.camera_fx, camera_fy=m.camera_fy,
        camera_cx=m.camera_cx, camera_cy=m.camera_cy,
        camera_distortion=[float(v) for v in m.camera_distortion],
        calib_image_size=list(report["camera"]["image_size"]),
        # The drawn arm: where the camera sits on it (pan and tilt stay at
        # the nominal 0 — the solved mount carries the real orientation).
        arm_radius_mm=x_t[0], camera_offset_mm=x_t[2],
        camera_pan_deg=0.0, camera_tilt_deg=0.0,
        calibrated=True, calib_rig_id=model.rig_id,
        calib_encoder_zero=zeros, calib_motor_cal=motors,
        calib_report=report,
    )


def _refused(reason: str, preset: str, total: int, run_dir: Path | None) -> None:
    """Record a refusal where the operator looks for the result: nothing was
    changed, and this is why."""
    _progress("refused", 0, total, reason)
    model.update(calib_last_run={"ok": False, "refused": reason, "preset": preset,
                                 "run_dir": str(run_dir) if run_dir else None})
    _ui_log("E", f"calibration refused: {reason}")


#: What a sweep records about itself beside its photographs, for a solve that
#: comes later (`resolve`).
RUN_INFO = "run.json"
_RUN_SCHEMA = "orbiter.calibration_run"


def _write_run_info(run_dir: Path, info: dict[str, Any]) -> None:
    try:
        (run_dir / RUN_INFO).write_text(json.dumps(info, indent=2), "utf-8")
    except OSError as exc:
        _ui_log("W", f"calibration: could not write {RUN_INFO}: {exc}")


def _read_run_info(run_dir: Path) -> dict[str, Any] | None:
    """What the sweep recorded, or None when the folder has no (readable)
    record — a folder from before the record existed is solved without it."""
    try:
        info = json.loads((run_dir / RUN_INFO).read_text("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return info if isinstance(info, dict) and info.get("schema") == _RUN_SCHEMA else None


def _recorded_stamps(info: dict[str, Any]) -> tuple[dict[str, float] | None,
                                                    dict[str, Any] | None]:
    """The encoder zeros and the motor signature a sweep recorded, each in the
    shape the staleness check reads — or None for one that is not there or is
    not in that shape: a stamp the check would trip over is worse than none."""
    zeros = info.get("encoder_zero")
    if isinstance(zeros, dict):
        zeros = {str(k): float(v) for k, v in zeros.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)
                 and math.isfinite(v)} or None
    else:
        zeros = None
    motors = info.get("motor_cal")
    try:
        motors = {axis: {"steps_per_deg": round(float(motors[axis]["steps_per_deg"]), 3),
                         "compensation": motors[axis].get("compensation")}
                  for axis in ("az", "el")}
        if not all(math.isfinite(m["steps_per_deg"]) for m in motors.values()):
            motors = None
    except (KeyError, TypeError, ValueError, AttributeError):
        motors = None
    return zeros, motors


def saved_run_dir(run: Any) -> Path:
    """The folder of a saved run, from its bare name — a direct child of
    `{storage}/calibrations` with `poses.csv` and photographs in it. Anything
    else is refused: this name comes in over the wire."""
    if not isinstance(run, str) or not run.strip():
        raise CalibrationRefused("give the run as the name of its folder under calibrations/")
    name = run.strip()
    if (any(c in name for c in "/\\:\0") or ".." in name or name in (".", "..")
            or name != Path(name).name):
        raise CalibrationRefused(
            f"{run!r} is not the name of a run: give the folder's bare name, no path")
    root = (settings.storage_dir / "calibrations").resolve()
    path = (root / name).resolve()
    # (`path.name != name`: Windows resolves "x." and "x " to the folder x.)
    if path.parent != root or path.name != name or not path.is_dir():
        raise CalibrationRefused(f"there is no saved run {name!r} under {root}")
    if not (path / "poses.csv").is_file():
        raise CalibrationRefused(
            f"the run {name!r} has no poses.csv: the encoder angles of its photographs "
            "are not there to solve from")
    if not mm.list_images(path):
        raise CalibrationRefused(f"the run {name!r} has no photographs")
    return path


def read_poses(run_dir: Path) -> dict[str, tuple[float, float]]:
    """`poses.csv` of a run: photograph name -> (azimuth, elevation) as the
    encoders gave them, in the order photographed."""
    angles: dict[str, tuple[float, float]] = {}
    try:
        lines = (run_dir / "poses.csv").read_text("utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise CalibrationRefused(f"poses.csv could not be read: {exc}") from None
    for number, line in enumerate(lines, start=1):
        cells = [c.strip() for c in line.split(",")]
        if not line.strip() or (number == 1 and cells[0].lower() == "image"):
            continue
        try:
            name, az, el = cells[0], float(cells[1]), float(cells[2])
        except (IndexError, ValueError):
            raise CalibrationRefused(
                f"poses.csv line {number} is not `image,az,el`: {line!r}") from None
        if not name or name in (".", "..") or name != Path(name).name \
                or not (math.isfinite(az) and math.isfinite(el)):
            raise CalibrationRefused(f"poses.csv line {number} is not usable: {line!r}")
        if name in angles:
            raise CalibrationRefused(
                f"poses.csv lists {name} twice (line {number}): which angles are its?")
        angles[name] = (az, el)
    if not angles:
        raise CalibrationRefused("poses.csv lists no photograph")
    return angles


def _recorded_camera(info: dict[str, Any] | None) -> tuple[mm.Intrinsics, dict[str, Any]] | None:
    """The capture node's camera as the sweep recorded it, when it reported
    one: a later solve starts from the same camera the sweep's did."""
    cam = (info or {}).get("camera_start")
    if not isinstance(cam, dict) or cam.get("source") != "capture_node":
        return None
    try:
        dist = tuple(float(v) for v in (list(cam["dist"]) + [0.0] * 5)[:5])
        values = [float(cam[k]) for k in ("fx", "fy", "cx", "cy")]
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (*values, *dist)) or min(values[:2]) <= 0.0:
        return None
    return (mm.Intrinsics(*values, dist),
            {"source": "capture_node", "detail": str(cam.get("detail", "the intrinsics the "
                                                             "capture node reported"))})


async def _finish(run_dir: Path, angles: dict[str, tuple[float, float]],
                  visits: list[dict[str, Any]], start: mm.Intrinsics,
                  start_info: dict[str, Any], cfg: mm.MapConfig, group: str, preset: str,
                  zeros: dict[str, float] | None, motors: dict[str, Any] | None,
                  do_apply: bool, notes: list[str],
                  resolved: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything after the photographs are in their folder, for a sweep just
    made and for a saved one alike: solve, gate, report, apply, files."""
    total = len(visits)
    try:
        _ui_log("I", f"calibration: {len(angles)} photographs; starting camera from "
                     f"{start_info['detail']}; solving…")
        _progress("solving", total, total,
                  f"solving the rig from {len(angles)} photographs")
        harmonics: bool | str = "auto" if settings.az_harmonic_enabled else False
        try:
            cal, info = await asyncio.to_thread(
                solve, run_dir, angles, start, start_info, cfg, group, harmonics)
            report = report_of(cal, info, visits, start_info, preset, run_dir)
        except CalibrationRefused:
            raise
        except Exception as exc:  # noqa: BLE001 — whatever it was, nothing was solved
            log.exception("calibration: the solve failed")
            raise CalibrationRefused(
                f"the solve failed ({type(exc).__name__}: {exc}) — the photographs are "
                "kept for a look") from exc
    except CalibrationRefused as exc:
        _refused(str(exc), preset, total, run_dir)
        raise
    except asyncio.CancelledError:
        _progress("failed", 0, total, "the run was stopped")
        raise
    except BaseException:
        _progress("failed", 0, total, "the run did not finish")
        raise

    # From here to the end nothing awaits: a Stop cannot land between the
    # calibration being applied and the files and the report saying so.
    report["warnings"] = [*notes, *report["warnings"]]
    if resolved is not None:
        report["resolved"] = resolved
    # The gate first: a result that is not a machine is never applied.
    report["applied"] = bool(do_apply and cal.accepted)
    if report["applied"]:
        apply(cal, report, zeros, motors)
        if model.calibration_status == "stale":
            # A saved run solved for a rig that has since changed.
            _ui_log("W", "calibration: applied, and stale as applied — "
                         f"{model.calibration_stale_reason}")
    model.update(calib_last_run=report)
    try:
        if resolved is not None:
            _keep_earlier(run_dir)
        (run_dir / "report.json").write_text(
            json.dumps({**report, "rig": cal.to_json()}, indent=2), "utf-8")
        mm.save_maps(run_dir / "map.json", [cal.map])
    except OSError as exc:
        _ui_log("W", f"calibration: could not write the run's files: {exc}")
    for note in notes:
        _ui_log("W", f"calibration: {note}")
    if not cal.accepted:
        _progress("refused", 0, total, report["refused"])
        _ui_log("E", f"calibration refused: {report['refused']}")
        for warning in cal.warnings:
            _ui_log("W", f"calibration: {warning}")
        raise CalibrationRefused(report["refused"])
    hold = report["holdout"].get("overall") if report["holdout"] else None
    _progress("done", total, total, "calibration solved")
    _ui_log("I", (
        f"calibration: solved from {cal.frames} photographs — {cal.rms_model_px:.2f} px "
        f"under the machine model, {cal.rms_rings_px:.2f} px with a mount per ring, "
        f"{cal.rms_free_px:.2f} px with free poses"
        + (f"; held-out prediction {hold['reproj_px']:.2f} px, "
           f"{hold['object_rms_mm']:.2f} mm at the platform" if hold else "")
        + ("" if do_apply else " (not applied)")))
    for warning in cal.warnings:
        _ui_log("W", f"calibration: {warning}")
    return report


def _keep_earlier(run_dir: Path) -> None:
    """Before a saved run is solved again: the report and the map of the solve
    before are kept under the time they were written, not overwritten — what
    an earlier solver made of these photographs is evidence too."""
    for name in ("report.json", "map.json"):
        path = run_dir / name
        if not path.is_file():
            continue
        when = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(
            "%Y%m%d-%H%M%S")
        kept, n = run_dir / f"{path.stem}.{when}{path.suffix}", 1
        while kept.exists():                       # two solves within one second
            n += 1
            kept = run_dir / f"{path.stem}.{when}-{n}{path.suffix}"
        path.replace(kept)


async def run(preset: str = "full", do_apply: bool = True) -> dict[str, Any]:
    """The whole calibration run — sweep, then `_finish`; returns its report.
    Raises `CalibrationRefused` (with the reason) when there is no
    calibration to give, `EspHeld` when another client holds the rig."""
    model.update(calib_last_run=None)
    try:
        stops = plan_stops(preset)
        group = calibration_group()
        try:
            cfg = map_config()
        except ValueError as exc:
            raise CalibrationRefused(f"the landmark groups are not valid: {exc}") from None
        # No sweep without a camera that can shoot (and, on a capture node, a
        # locked profile: the intrinsics need one fixed focus) — fail before
        # moving.
        try:
            await camera_io.require_ready()
        except camera_io.CameraError as exc:
            raise CalibrationRefused(str(exc)) from exc
    except CalibrationRefused as exc:
        _refused(str(exc), preset, 0, None)
        raise

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = settings.storage_dir / "calibrations" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    # The angles the solve uses are relative to these — recorded as the sweep
    # starts (re-zeroing is refused while it runs), in the model when the
    # result is applied and in the run's folder for a solve that comes later.
    zeros = dict(model.encoder_zero) or None
    motors = motor_signature(model.motor_cal)
    recorded: dict[str, Any] = {
        "schema": _RUN_SCHEMA, "version": 1, "preset": preset,
        "when": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rig_id": model.rig_id, "group": landmark_key(group),
        "encoder_zero": zeros, "motor_cal": motors}
    _write_run_info(run_dir, recorded)
    lights = model.rig_features.get("lights") or []
    lit = "neutral" in lights
    spec = group_spec(group)
    _ui_log("I", f"calibration: {len(stops)} stops ({preset}) on {spec.describe()}; "
                 f"photographs in {run_dir}")
    # A lease taken away mid-sweep ends the run at once, not at its next move.
    task = asyncio.current_task()
    taken_over = False

    def lease_lost() -> None:
        nonlocal taken_over
        taken_over = True
        if task is not None:
            task.cancel()

    try:
        async with esp.run_lease(on_lost=lease_lost):
            try:
                if lit:
                    if model.laser:
                        await esp.laser(False)
                    await esp.light("neutral")
                angles, visits, record = await _sweep(stops, run_dir)
            finally:
                # Shielded: this also runs when the run itself is cancelled.
                await asyncio.shield(_lights_off(lit))

        caps = None
        try:
            if await camera_io.is_capture_node():
                caps = await camera_io.capabilities()
        except camera_io.CameraError:
            caps = None
        size = await asyncio.to_thread(_image_size, run_dir)
        exif_focal = await asyncio.to_thread(exif_focal_px, run_dir, size)
        start, start_info = starting_camera(size, record, caps, exif_focal)
        _write_run_info(run_dir, {
            **recorded, "visits": visits,
            "camera_start": {**start_info, "fx": start.fx, "fy": start.fy, "cx": start.cx,
                             "cy": start.cy, "dist": [float(v) for v in start.dist]}})
    except CalibrationRefused as exc:
        _refused(str(exc), preset, len(stops), run_dir)
        raise
    except asyncio.CancelledError:
        if not taken_over or task is None:
            _progress("failed", 0, len(stops), "the run was stopped")
            raise
        task.uncancel()
        holder = (model.control or {}).get("label") or (model.control or {}).get("owner")
        reason = (f"control of the rig was taken over{f' by {holder}' if holder else ''} "
                  "during the sweep — nothing was solved")
        _refused(reason, preset, len(stops), run_dir)
        raise CalibrationRefused(reason) from None
    except BaseException:
        _progress("failed", 0, len(stops), "the run did not finish")
        raise
    return await _finish(run_dir, angles, visits, start, start_info, cfg, spec.name, preset,
                         zeros, motors, do_apply, [])


async def resolve(run: str, do_apply: bool = True) -> dict[str, Any]:
    """Solve a saved run again — the photographs and `poses.csv` a sweep left
    in `{storage}/calibrations/<run>` — and go through the same gate, report,
    apply and files as a sweep just made. Nothing moves and nothing is
    photographed: no camera, no lease, the rig may be off. Raises
    `CalibrationRefused` with the reason."""
    model.update(calib_last_run=None)
    run_dir: Path | None = None
    preset = "saved run"
    notes: list[str] = []
    # (So that the progress shown is this run's from its first moment.)
    _progress("solving", 0, 0, "reading the saved run")
    try:
        run_dir = saved_run_dir(run)
        group = calibration_group()
        try:
            cfg = map_config()
        except ValueError as exc:
            raise CalibrationRefused(f"the landmark groups are not valid: {exc}") from None
        angles = read_poses(run_dir)
        recorded = _read_run_info(run_dir)
        if recorded is not None:
            preset = str(recorded.get("preset") or preset)
            if recorded.get("group") and recorded["group"] != landmark_key(group):
                raise CalibrationRefused(
                    "this run was photographed with other tiles configured than the landmark "
                    "group now set: solved with these, it would describe tiles that were not "
                    "on the platform")
            if recorded.get("rig_id") and model.rig_id and recorded["rig_id"] != model.rig_id:
                raise CalibrationRefused(
                    f"this run was photographed on rig {recorded['rig_id']}, this server "
                    f"models rig {model.rig_id}")
        # The stops: as the sweep recorded them, or — from a folder without
        # that record — what poses.csv itself says and no more.
        visits = (recorded or {}).get("visits")
        if not (isinstance(visits, list) and all(isinstance(v, dict) for v in visits)):
            visits = [{"image": name, "az": az, "el": el} if (run_dir / name).is_file()
                      else {"az": az, "el": el,
                            "error": "the photograph is not in the run's folder"}
                      for name, (az, el) in angles.items()]
        # The stamps of the staleness check: what the angles were read under.
        if recorded is not None and "encoder_zero" in recorded and "motor_cal" in recorded:
            zeros, motors = _recorded_stamps(recorded)
            stamps = "recorded by the sweep"
            missing = [what for what, value in (("encoder zeros", zeros),
                                                ("motor calibration", motors)) if not value]
            if missing:
                notes.append(
                    f"the sweep recorded no usable {' and '.join(missing)} (the rig did not "
                    "report them then, or the record is damaged): the calibration carries "
                    "no such stamp and a later change of them will not mark it stale")
        else:
            zeros = dict(model.encoder_zero) or None
            motors = motor_signature(model.motor_cal)
            known = [what for what, value in (("encoder zeros", zeros),
                                              ("motor calibration", motors)) if value]
            unknown = [what for what, value in (("encoder zeros", zeros),
                                                ("motor calibration", motors)) if not value]
            stamps = "the rig's present ones" if not unknown else \
                "none" if not known else f"the rig's present {known[0]} only"
            note = ("this run's folder does not record the encoder zeros and the motor "
                    "calibration its angles were read under (it is from before that record)")
            if known:
                note += (f": the calibration is stamped with the rig's present "
                         f"{' and '.join(known)}, which takes them not to have changed since "
                         "the photographs")
            if unknown:
                note += (f"; the rig does not report its {' and '.join(unknown)} now, so the "
                         "calibration carries no such stamp and a later change of them "
                         "will not mark it stale — a sweep gives that check back")
            notes.append(note)
        _ui_log("I", f"calibration: solving the saved run {run_dir.name} again "
                     f"({len(angles)} photographs listed); nothing moves")
        size = await asyncio.to_thread(_image_size, run_dir)
        again = _recorded_camera(recorded)
        if again is not None:
            start, start_info = again
        else:
            exif_focal = await asyncio.to_thread(exif_focal_px, run_dir, size)
            start, start_info = starting_camera(size, None, None, exif_focal)
    except CalibrationRefused as exc:
        _refused(str(exc), preset, 0, run_dir)
        raise
    except asyncio.CancelledError:
        _progress("failed", 0, 0, "the run was stopped")
        raise
    except BaseException:
        _progress("failed", 0, 0, "the run did not finish")
        raise
    return await _finish(run_dir, angles, visits, start, start_info, cfg,
                         group_spec(group).name, preset, zeros, motors, do_apply, notes,
                         {"run": run_dir.name, "stamps": stamps})


# ── after a calibration ──────────────────────────────────────────────────


def rig_model() -> mm.RigModel | None:
    """The calibrated machine as the model holds it, or None when the rig is
    not calibrated on a tile map. AZ harmonics count only while enabled —
    the same rule every pose in this server follows."""
    if not (model.calibrated and model.calib_extrinsic and model.calib_map_world):
        return None
    axis = model.turntable_axis or (0.0, 0.0)
    return mm.RigModel(
        calib_extrinsic=model.calib_extrinsic, calib_map_world=model.calib_map_world,
        turntable_axis=(float(axis[0]), float(axis[1])),
        rocker_correction=model.rocker_correction,
        az_encoder_correction=(list(model.az_encoder_correction)
                               if settings.az_harmonic_enabled and model.az_encoder_correction
                               else None),
        el_encoder_scale=model.el_encoder_scale,
        arm_correction=model.arm_correction,
        camera_fx=model.camera_fx, camera_fy=model.camera_fy,
        camera_cx=model.camera_cx, camera_cy=model.camera_cy,
        camera_distortion=list(model.camera_distortion or [0.0] * 5),
        group=str((model.calib_map or {}).get("name", model.calib_group)))


@dataclass(frozen=True)
class Look:
    """One photograph at the rig's present pose, and the camera located from
    the tiles in it."""

    photo: bytes
    az: float                       # encoder angles as it was asked for
    el: float
    tile_map: mm.MarkerMap
    loc: mm.Localization | None
    #: Why there is no `loc`.
    why: str = ""
    #: The tiles as they were seen, when the photograph could be read.
    frame: mm.FrameObs | None = None


async def look(rig: mm.RigModel) -> Look:
    """Photograph the platform where the rig stands (no move) and locate the
    camera on the calibration's tile map. A camera that gives no photograph
    raises `camera_io.CameraError`."""
    import cv2

    az, el = float(model.az), float(model.el)
    raw, _record = await camera_io.fetch_photo_with_record()
    size, intr = model.calib_image_size, rig.intrinsics
    tile_map = mm.MarkerMap.from_json(model.calib_map)

    def locate() -> tuple[mm.Localization | None, str, mm.FrameObs | None]:
        # Decoded as the solve decoded its photographs (`cv2.imread`: an EXIF
        # orientation tag is applied): the calibration is for that image.
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None, "the photograph could not be read", None
        if size and [image.shape[1], image.shape[0]] != list(size):
            return None, (f"the photograph is {image.shape[1]}x{image.shape[0]}, the "
                          f"calibration is for {size[0]}x{size[1]}"), None
        frame = mm.detect_frame(image, intr, tile_map.config(), name="now")
        loc = mm.localize(frame, tile_map, intr)
        return loc, "" if loc is not None else (
            f"no tiles seen @ az {az:.0f}° el {el:.0f}° — the platform's tiles must be in view"
        ), frame

    loc, why, frame = await asyncio.to_thread(locate)
    return Look(photo=raw, az=az, el=el, tile_map=tile_map, loc=loc, why=why, frame=frame)


async def test_accuracy() -> dict[str, Any]:
    """One-shot check at the CURRENT rig pose (no move): photograph, locate
    the camera from the tiles it shows, and compare with where the calibrated
    machine puts it from the two encoder angles. The difference — millimetres
    and degrees — is how far the prediction is off right here. Needs the
    tiles in view, so an empty or nearly empty platform. Sets
    `model.calib_test_msg` (timestamped, so the UI always sees a new value)."""
    stamp = datetime.now().strftime("%H:%M:%S")

    def say(level: str, text: str, **extra: Any) -> dict[str, Any]:
        msg = f"Test accuracy ({stamp}): {text}"
        model.update(calib_test_msg=msg)
        _ui_log(level, msg)
        return {"ok": True, "message": msg, **extra}

    rig = rig_model()
    if rig is None or not model.calib_map:
        return say("W", "no calibration — run one first.", located=False)
    busy = model.busy_reason()
    if busy:
        return say("W", f"not now: {busy}.", located=False)
    seen = await look(rig)
    az, el, loc = seen.az, seen.el, seen.loc
    if loc is None:
        return say("W", f"{seen.why}.", located=False)
    _mount, delta_mm, delta_deg = rig.seat(az, el, loc.R, loc.t)
    weak = f" (weak: {'; '.join(loc.reasons)})" if loc.weak else ""
    return say("I", f"@ az {az:.0f}° el {el:.0f}°: Δpos {delta_mm:.2f} mm · "
                    f"Δrot {delta_deg:.3f}°{weak}",
               located=True, delta_mm=delta_mm, delta_deg=delta_deg, az=az, el=el,
               weak=bool(loc.weak))
