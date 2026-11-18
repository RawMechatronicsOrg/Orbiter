"""Named-command dispatch — the single channel for mutating server state.

Every UI action becomes a command here. Handlers validate args, then call
`esp_proxy` (hardware) or mutate `orbiter_model` (state). Model mutations
auto-broadcast scene/model updates via the WS hub, so handlers do not push
anything themselves.

Out of scope for v0.1: the parent project's photogrammetry job orchestration.
The surviving command surface drives the two-axis turntable, captures photos
(manual or motion-planned), and runs the geometry calibration on the marker
map of tiles (calibration.py).
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Awaitable, Callable

import scan_task
from drive import AXES, clamp_hz
from esp_proxy import LIGHT_MODES, TAKEOVER_TTL_S, EspHeld, esp
from geom.angles import EL_MAX, EL_MIN, clamp_el, is_el_valid
from orbiter_model import model, motor_signature

log = logging.getLogger("orbiter.cmd")


class CommandError(RuntimeError):
    """A command was unknown or its arguments were invalid."""


# ── geometry / render-preference commands ──────────────────────────────────

_GEOMETRY_KEYS = (
    "arm_radius_mm", "camera_offset_mm", "base_height_mm",
    "camera_tilt_deg", "camera_pan_deg",
    "el_kinematic_offset_deg", "az_kinematic_offset_deg",
)
_RENDER_KEYS = ("show_axes", "scan_preview", "hide_back_facing",
                "mirror_photo_on_frustum")


async def _cmd_set_machine_config(args: dict[str, Any]) -> dict[str, Any]:
    """Update the rig build parameters (arm/camera/EL/AZ kinematic offsets)."""
    patch = {k: float(args[k]) for k in _GEOMETRY_KEYS if k in args}
    if not patch:
        raise CommandError("set_machine_config: no geometry fields given")
    model.update(**patch)
    return patch


async def _cmd_set_render_pref(args: dict[str, Any]) -> dict[str, Any]:
    patch = {k: bool(args[k]) for k in _RENDER_KEYS if k in args}
    if not patch:
        raise CommandError("set_render_pref: no render fields given")
    model.update(**patch)
    return patch


async def _cmd_set_motion_plan(args: dict[str, Any]) -> dict[str, Any]:
    """Replace the MotionPlanner (the active scan-loop plan).

    Accepts either `{motion_plan: {...}}` or a bare plan dict. The payload is
    validated through `models.MotionPlan` (defaults fill missing fields, so a
    partial plan is fine — e.g. just the discrete sub-plan); the full
    normalised plan is stored on `model.motion_plan` and broadcast over WS.
    """
    from models import MotionPlan

    payload = args.get("motion_plan") if isinstance(args.get("motion_plan"), dict) else args
    try:
        plan = MotionPlan.model_validate(payload)
    except Exception as exc:
        raise CommandError(f"set_motion_plan: invalid plan: {exc}") from exc
    serialised = plan.model_dump(mode="json")
    model.update(motion_plan=serialised)
    return serialised


async def _cmd_set_move_speed(args: dict[str, Any]) -> dict[str, Any]:
    """Set the per-axis closed-loop top step rate — the Machine-config speed
    knobs. Payload (either or both key): ``{az_hz_max: int, el_hz_max: int}``
    in Hz. Each value is clamped to its per-axis band (drive.AXES) and
    persisted on the model; the next /move carries it to the firmware (see
    esp_proxy.move)."""
    patch: dict[str, Any] = {}
    try:
        if "az_hz_max" in args:
            patch["move_hz_max_az"] = clamp_hz("az", float(args["az_hz_max"]))
        if "el_hz_max" in args:
            patch["move_hz_max_el"] = clamp_hz("el", float(args["el_hz_max"]))
    except (TypeError, ValueError, OverflowError) as exc:
        raise CommandError(f"set_move_speed: bad value: {exc}") from exc
    if not patch:
        raise CommandError("set_move_speed: provide az_hz_max and/or el_hz_max")
    model.update(**patch)
    return patch


async def _cmd_set_camera_url(args: dict[str, Any]) -> dict[str, Any]:
    """Update the live still-image URL (IP Webcam etc.) at runtime."""
    url = args.get("url")
    if url is None:
        raise CommandError("set_camera_url: missing 'url'")
    url = str(url).strip()
    model.update(camera_url=url)
    return {"camera_url": url}


async def _cmd_set_camera_preset(args: dict[str, Any]) -> dict[str, Any]:
    """Photo orientation preset `{preset}` — a `camera_adapter.PRESETS` name.
    A capture node follows its sensor orientation (a portrait-mounted phone)
    unless the preset is an explicit `sensor0/90/180/270`, which pins it for
    a phone mounted another way."""
    from camera_adapter import PRESETS
    name = str(args.get("preset", "")).strip()
    if name not in PRESETS:
        raise CommandError(f"set_camera_preset: preset must be one of {sorted(PRESETS)}")
    model.update(camera_preset=name)
    return {"camera_preset": name}


async def _cmd_set_landmark_groups(args: dict[str, Any]) -> dict[str, Any]:
    """Set the landmark groups the tile map is built from — what is printed
    and stuck on the rig (Machine config → Tile map).

    Payload: `{groups: [{name, kind, dictionary, id_first, id_last, squares,
    square_mm, marker_mm, print_scale, prefix}, ...], calib_group?: name}`.
    Sizes are the sheet's as DESIGNED; `print_scale` is what the printer made
    of them (the sheet's 100 mm bar measures 94 mm: 0.94) — the solver works
    with their product, the size on the paper. `calib_group` names the group
    glued to the turntable, the one the rig is calibrated on.

    Refused with the reason when the groups cannot make a map (an unknown
    dictionary, a marker larger than its square, two groups claiming the same
    ids). Changing the tiles of the calibrated group makes the calibration
    stale: it was solved with other tiles.
    """
    import calibration

    busy = model.busy_reason()
    if busy:
        raise CommandError(f"set_landmark_groups: {busy}")
    try:
        groups = calibration.normalise_groups(args.get("groups"))
    except ValueError as exc:
        raise CommandError(f"set_landmark_groups: {exc}") from exc
    names = [g["name"] for g in groups]
    calib_group = str(args.get("calib_group", model.calib_group))
    if calib_group not in names:
        raise CommandError(
            f"set_landmark_groups: the rig is calibrated on group {calib_group!r}, "
            f"which is not among {', '.join(names)}")
    model.update(landmark_groups=groups, calib_group=calib_group)
    return {"landmark_groups": groups, "calib_group": calib_group}


# ── binocular pair (camserver) ─────────────────────────────────────────────
#
# ORIENTATION CONTRACT — the whole point of this config, so read it before
# changing anything here.
#
# An eye's orientation is **flip first, then rotate**: `flip_h` / `flip_v` act
# in the sensor's own frame, and `quarter_turns_cw` is applied to the already
# flipped image. The Stereo tab renders exactly that order with
#
#     transform: rotate(<90*n>deg) scaleX(<±1>) scaleY(<±1>)
#
# (CSS composes right-to-left, so that reads flip-then-rotate). Any future
# server-side path — folding these into the `cv2.remap` map alongside
# undistort and stereo rectification — MUST use the same order. If the preview
# and the CV path disagree, the operator lines the rig up against a picture
# that does not match what the solver sees, and it surfaces later as an
# inexplicable calibration error rather than as an obvious mirror.

#: Per-eye orientation fields and their coercions.
_EYE_COERCE: dict[str, Callable[[Any], Any]] = {
    "camera_id": lambda v: str(v).strip(),
    "quarter_turns_cw": lambda v: int(v) % 4,
    "flip_h": lambda v: bool(v),
    "flip_v": lambda v: bool(v),
    "intrinsics": lambda v: _coerce_intrinsics(v),
    "readout": lambda v: _coerce_readout(v),
}


def _coerce_readout(v: Any) -> dict[str, Any] | None:
    """One eye's rolling-shutter readout time, or None to clear it.

    `seconds` is the time the sensor takes to read one whole frame, signed:
    positive when row 0 is read first. It belongs to one sensor mode, so
    `width`/`height` travel with it like they do on the intrinsics. The
    native app measures it from the board in motion and uses it to take
    every scanned point into the board's frame at its own row's instant.
    """
    if v is None:
        return None
    if not isinstance(v, dict):
        raise CommandError("readout must be an object or null")
    try:
        out: dict[str, Any] = {
            "seconds": float(v["seconds"]),
            "width": int(v["width"]), "height": int(v["height"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CommandError(f"readout needs seconds, width, height: {exc}") from exc
    if not (0.0 < abs(out["seconds"]) < 0.1):
        raise CommandError("readout: seconds must be a non-zero frame readout time")
    if out["width"] <= 0 or out["height"] <= 0:
        raise CommandError("readout: width and height must be positive")
    for key in ("sigma_s", "skew_px", "rms_px"):
        if key in v and v[key] is not None:
            out[key] = float(v[key])
    if "views" in v and v["views"] is not None:
        out["views"] = int(v["views"])
    return out


def _coerce_intrinsics(v: Any) -> dict[str, Any] | None:
    """One eye's solved intrinsics, or None to clear them.

    `width`/`height` are REQUIRED and are not decoration: a camera matrix is
    only valid for the frame size it was solved at. camserver can be
    reconfigured to another resolution between runs, and applying 1280x720
    intrinsics to a 1920x1080 frame yields poses that look plausible and are
    wrong by the ratio of the two. Consumers compare these against the live
    frame and refuse a mismatch.
    """
    if v is None:
        return None
    if not isinstance(v, dict):
        raise CommandError("intrinsics must be an object or null")
    try:
        dist = [float(x) for x in v.get("dist", [])]
        out: dict[str, Any] = {
            "fx": float(v["fx"]), "fy": float(v["fy"]),
            "cx": float(v["cx"]), "cy": float(v["cy"]),
            "dist": dist,
            "width": int(v["width"]), "height": int(v["height"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CommandError(
            f"intrinsics needs numeric fx, fy, cx, cy, width, height: {exc}"
        ) from exc
    if out["width"] <= 0 or out["height"] <= 0:
        raise CommandError("intrinsics width/height must be positive")
    if out["fx"] <= 0 or out["fy"] <= 0:
        raise CommandError("intrinsics fx/fy must be positive")
    # Provenance — how good the solve was and how many views it used. Carried
    # so a later reader can judge the numbers instead of trusting them blindly.
    for key, cast in (("rms_px", float), ("views", int), ("solved_at", str),
                      ("sigma_f", float)):
        if key in v and v[key] is not None:
            try:
                out[key] = cast(v[key])
            except (TypeError, ValueError) as exc:
                raise CommandError(f"intrinsics: bad {key!r}: {exc}") from exc
    return out

#: Rig-level fields (everything that is not one of the two eyes).
_RIG_COERCE: dict[str, Callable[[Any], Any]] = {
    "host": lambda v: str(v).strip().rstrip("/"),
    "token": lambda v: str(v).strip(),
    "baseline_mm": lambda v: float(v),
    "extrinsics": lambda v: _coerce_extrinsics(v),
    "laser_plane": lambda v: _coerce_laser_plane(v),
}


def _coerce_laser_plane(v: Any) -> dict[str, Any] | None:
    """The laser sheet as `n . X = d` in the left camera's frame, mm.

    Meaningful only while the cameras and the laser stay rigidly coupled: the
    plane is fixed in the cameras' frame, not in the world. `width`/`height`
    travel with it for the same reason as on the intrinsics — the frame it is
    expressed in is defined by a camera matrix valid at one resolution.
    """
    if v is None:
        return None
    if not isinstance(v, dict):
        raise CommandError("laser_plane must be an object or null")
    try:
        n = [float(x) for x in v["n"]]
        out: dict[str, Any] = {
            "n": n, "d": float(v["d"]),
            "width": int(v["width"]), "height": int(v["height"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CommandError(f"laser_plane needs n (3), d, width, height: {exc}") from exc
    if len(n) != 3:
        raise CommandError("laser_plane: n must have 3 components")
    if sum(x * x for x in n) < 1e-12:
        raise CommandError("laser_plane: n must not be the zero vector")
    if out["width"] <= 0 or out["height"] <= 0:
        raise CommandError("laser_plane width/height must be positive")
    for key, cast in (("rms_mm", float), ("points", int), ("frames", int)):
        if key in v and v[key] is not None:
            try:
                out[key] = cast(v[key])
            except (TypeError, ValueError) as exc:
                raise CommandError(f"laser_plane: bad {key!r}: {exc}") from exc
    return out


def _coerce_extrinsics(v: Any) -> dict[str, Any] | None:
    """The right eye's pose in the left eye's frame, or None to clear.

    `R` is 3x3 and `T` is in MILLIMETRES. `width`/`height` are required for the
    same reason as on intrinsics: this geometry was solved alongside a specific
    pair of camera matrices, which are only valid at one frame size, so it must
    be refused rather than reused when the resolution changes.
    """
    if v is None:
        return None
    if not isinstance(v, dict):
        raise CommandError("extrinsics must be an object or null")
    try:
        R = [[float(x) for x in row] for row in v["R"]]
        T = [float(x) for x in v["T"]]
        out: dict[str, Any] = {
            "R": R, "T": T,
            "width": int(v["width"]), "height": int(v["height"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise CommandError(f"extrinsics needs R (3x3), T (3), width, height: {exc}") from exc
    if len(R) != 3 or any(len(row) != 3 for row in R) or len(T) != 3:
        raise CommandError("extrinsics: R must be 3x3 and T must have 3 elements")
    if out["width"] <= 0 or out["height"] <= 0:
        raise CommandError("extrinsics width/height must be positive")
    for key, cast in (("rms_px", float), ("views", int), ("baseline_mm", float)):
        if key in v and v[key] is not None:
            try:
                out[key] = cast(v[key])
            except (TypeError, ValueError) as exc:
                raise CommandError(f"extrinsics: bad {key!r}: {exc}") from exc
    return out


def _merge_eye(current: Any, patch: Any, side: str) -> dict[str, Any]:
    """Apply the present keys of `patch` onto one eye's current config."""
    merged = dict(current) if isinstance(current, dict) else {}
    if not isinstance(patch, dict):
        raise CommandError(f"set_stereo_rig: {side!r} must be an object")
    for key, coerce in _EYE_COERCE.items():
        if key in patch:
            try:
                merged[key] = coerce(patch[key])
            except (TypeError, ValueError) as exc:
                raise CommandError(
                    f"set_stereo_rig: bad {side}.{key!r}: {exc}"
                ) from exc
    return merged


async def _cmd_set_stereo_rig(args: dict[str, Any]) -> dict[str, Any]:
    """Update the binocular pair config — the per-run baseline.

    Payload (all optional — only keys present are applied):
      `host`, `token`, `baseline_mm`, `extrinsics`, `laser_plane`,
      `left` / `right`: `{camera_id, quarter_turns_cw, flip_h, flip_v,
      intrinsics, readout}`, where `intrinsics` is `{fx, fy, cx, cy, dist,
      width, height}` (plus optional `rms_px`, `views`, `solved_at`) or null
      to clear, and `readout` is `{seconds, width, height}` (plus optional
      `sigma_s`, `skew_px`, `rms_px`, `views`) or null to clear.

    Which upstream camera is the left eye cannot be derived: camserver's ids
    follow /dev/videoN enumeration and say nothing about physical placement.
    The operator asserts it here and it persists across restarts.
    """
    rig = dict(model.stereo_rig or {})

    for key, coerce in _RIG_COERCE.items():
        if key in args:
            try:
                rig[key] = coerce(args[key])
            except (TypeError, ValueError) as exc:
                raise CommandError(f"set_stereo_rig: bad {key!r}: {exc}") from exc

    if "baseline_mm" in args and rig["baseline_mm"] <= 0:
        raise CommandError("set_stereo_rig: baseline_mm must be positive")

    for side in ("left", "right"):
        if side in args:
            rig[side] = _merge_eye(rig.get(side), args[side], side)

    # Both eyes pointing at one camera is silently wrong rather than visibly
    # broken: the tab shows two live panes that happen to be identical, and
    # every downstream stereo result is nonsense. Refuse it.
    left_id = str((rig.get("left") or {}).get("camera_id") or "")
    right_id = str((rig.get("right") or {}).get("camera_id") or "")
    if left_id and left_id == right_id:
        raise CommandError(
            f"set_stereo_rig: left and right are both {left_id!r} — "
            "the two eyes must be different cameras"
        )

    model.update(stereo_rig=rig)
    return rig


async def _cmd_calibrate_geometry(args: dict[str, Any]) -> dict[str, Any]:
    """Calibrate the rig on the tile map: sweep the EMPTY platform, photograph
    it at each stop, solve the machine, the tile map and the camera together
    (`calibration.run`) — or, with `run`, solve the photographs of a sweep
    already made (`calibration.resolve`).

    Body fields (all optional):
      * `preset` (`"full"` | `"quick"`, default `"full"`) — the sweep:
        three elevation rings by twelve azimuths plus repeats, or the least
        that is still worth solving (see `calibration.PRESETS`).
      * `run` (str) — instead of sweeping, solve the saved run of this name
        again: the bare name of its folder under `{storage}/calibrations`.
        Nothing moves and nothing is photographed — no camera, no lease, the
        rig may be off — and the EL zero is not asked for. `preset` is then
        ignored.
      * `apply` (bool, default `True`) — write the result into the model.
        `False` is a dry run: the report comes back and nothing changes.

    Returns the solver's report (`calibration.report_of`). A run that cannot
    give a calibration — a degenerate set of photographs, a dead camera, a
    result the solver's gate does not accept, a `run` that is not a saved
    run — is a `CommandError` carrying the reason; a rig another client is
    driving is `EspHeld`.
    """
    import calibration

    busy = model.busy_reason()
    if busy:
        raise CommandError(f"calibrate_geometry: {busy}")
    # `run` given at all means "do not sweep": a null or a number there is a
    # mistake to be told about, never a reason to start moving the rig.
    saved = args.get("run")
    if "run" in args and not isinstance(saved, str):
        raise CommandError("calibrate_geometry: `run` is the name of a saved run's folder")
    if saved is None and not model.encoder_zero_initialized:
        raise CommandError(
            "the EL encoder zero is not set — the sweep moves to absolute "
            "elevations, and an unzeroed encoder reads an arbitrary angle. "
            "Level the arm and press Zero EL (Machine config → Step 2) first."
        )
    do_apply = bool(args.get("apply", True))
    preset = str(args.get("preset", "full"))
    global _calibration_task
    model.update(calibration_running=True)
    try:
        _calibration_task = asyncio.current_task()
        try:
            if saved is not None:
                return await calibration.resolve(saved, do_apply=do_apply)
            return await calibration.run(preset=preset, do_apply=do_apply)
        finally:
            # Past this point there is no run left for Stop to end.
            _calibration_task = None
    except asyncio.CancelledError:
        if not _calibration_stopped.is_set():
            raise                      # not the Stop command: a real cancellation
        asyncio.current_task().uncancel()   # type: ignore[union-attr]
        raise CommandError("calibrate_geometry: stopped") from None
    except EspHeld:
        raise                          # keeps who holds the rig, for the UI
    except RuntimeError as exc:        # CalibrationRefused, CameraError, EspError
        raise CommandError(f"calibrate_geometry: {exc}") from exc
    finally:
        _calibration_stopped.clear()
        model.update(calibration_running=False)


#: The task running a geometry-calibration sweep, so `stop` can end it — the
#: sweep has no loop flag of its own, and after a firmware /stop it would
#: otherwise carry on to its next pose.
_calibration_task: asyncio.Task[Any] | None = None
_calibration_stopped = asyncio.Event()


async def shutdown_calibration(timeout_s: float = 10.0) -> None:
    """End a calibration run in flight — for the server's shutdown, while the
    rig link is still up: the run's own teardown switches the light off and
    gives the lease back, which it cannot do once the link is closed."""
    task = _calibration_task
    if task is None or task.done():
        return
    _calibration_stopped.set()
    task.cancel()
    await asyncio.wait({task}, timeout=timeout_s)


def _not_during_calibration(what: str) -> None:
    """The sweep pairs each photograph with the angles the rig stood at, and
    arrives at every stop from one side: a move or a shot from the operator
    in between would spoil the stop it lands on."""
    if model.calibration_running:
        raise CommandError(f"{what}: a geometry calibration is running — Stop ends it")


async def _cmd_reset_calibration(_args: dict[str, Any]) -> dict[str, Any]:
    """Forget the geometry calibration (Machine config → Reset calibration):
    the solved mount, corrections and geometry go back to their defaults, so
    the rig is drawn and posed from the CAD model alone. The way out of a
    calibration solved on other mechanics."""
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"reset_calibration: {busy}")
    model.reset_calibration()
    return {"calibrated": False}


async def _cmd_set_endpoints(args: dict[str, Any]) -> dict[str, Any]:
    """Update endpoint-class settings in one go: `esp_ip`, `camera_url`,
    `esp_autodiscover`. Missing fields are left untouched.

    When `esp_autodiscover` changes, the mDNS browser is started or stopped
    to match — the user gets the new mode immediately without a restart.
    """
    import discovery

    patch: dict[str, Any] = {}
    if "esp_ip" in args:
        patch["esp_ip"] = str(args["esp_ip"]).strip()
    if "camera_url" in args:
        patch["camera_url"] = str(args["camera_url"]).strip()
    if "esp_autodiscover" in args:
        patch["esp_autodiscover"] = bool(args["esp_autodiscover"])
    if not patch:
        raise CommandError("set_endpoints: no fields given")
    model.update(**patch)
    if "esp_autodiscover" in patch:
        await discovery.sync_to_model()
    return patch


async def _cmd_set_active_session(args: dict[str, Any]) -> dict[str, Any]:
    """Switch which previously-saved scan is loaded as the active session.

    Accepts `{scan_id: "..."}` or `{scan_id: null}` to clear. When a scan_id
    is given, its manifest is read and the captures are pushed onto
    `model.loaded_captures` for the 3D viewer; the live `captures` are
    preserved (the active recording is separate from the loaded review).
    """
    import asyncio

    import storage

    scan_id = args.get("scan_id")
    if scan_id is None:
        model.update(loaded_captures=[], loaded_scan_id=None)
        return {"loaded_scan_id": None}

    scan_id = str(scan_id)
    manifest = await asyncio.to_thread(storage.read_manifest, scan_id)
    captures = [c.model_dump(mode="json") for c in manifest.captures]
    model.update(loaded_captures=captures, loaded_scan_id=scan_id)
    return {"loaded_scan_id": scan_id, "captures": len(captures)}


async def _cmd_save_scan_notes(args: dict[str, Any]) -> dict[str, Any]:
    """Patch the active scan's notes field. Marks the scan dirty so the
    autosave loop (or the explicit Save) flushes it to disk.
    ``scan_notes_edited`` makes the manifest write take notes from the model
    — otherwise the on-disk value (REST catalog edits) is kept."""
    notes = str(args.get("notes", ""))
    model.update(scan_notes=notes, scan_notes_edited=True, scan_dirty=True)
    return {"scan_notes": notes}


# ── hardware commands (via the ESP proxy) ──────────────────────────────────

_EL_TRAVEL = f"{EL_MIN:g}…{EL_MAX:+g}°"


def _angle(args: dict[str, Any], key: str) -> float | None:
    """A finite angle from the payload, or None when the key is absent/null
    (that axis does not move)."""
    value = args.get(key)
    if value is None:
        return None
    try:
        deg = float(value)
    except (TypeError, ValueError) as exc:
        raise CommandError(f"{key}: not a number: {value!r}") from exc
    if not math.isfinite(deg):
        raise CommandError(f"{key}: not a finite angle")
    return deg


async def _cmd_move(args: dict[str, Any]) -> dict[str, Any]:
    """Absolute move `{az?, el?}` (deg). EL must lie in its travel — the
    firmware would answer 400, refuse it here with the range in the message."""
    _not_during_calibration("move")
    az = _angle(args, "az")
    el = _angle(args, "el")
    if az is None and el is None:
        raise CommandError("move: give az and/or el")
    if el is not None and not is_el_valid(el):
        raise CommandError(f"move: el {el:g}° is outside the EL travel {_EL_TRAVEL}")
    return await esp.move_and_await(azimuth_deg=az, elevation_deg=el)


async def _cmd_jog(args: dict[str, Any]) -> dict[str, Any]:
    """Bump one axis by a small delta. `{axis: 'az'|'el', delta_deg: float}`.

    An EL jog that would leave the travel stops at the limit instead; one
    that starts outside it (an unzeroed encoder reads anything) is refused
    unless it ends inside."""
    _not_during_calibration("jog")
    axis = str(args.get("axis", "")).lower()
    if axis not in ("az", "el"):
        raise CommandError("jog: axis must be 'az' or 'el'")
    delta = _angle(args, "delta_deg") or 0.0
    if axis == "az":
        return await esp.move_and_await(azimuth_deg=model.az + delta)
    target = model.el + delta
    if not is_el_valid(target):
        if not is_el_valid(model.el):
            raise CommandError(
                f"jog: EL reads {model.el:.1f}°, outside the travel {_EL_TRAVEL} — "
                "zero the EL encoder (Machine config → Step 2)"
            )
        target = clamp_el(target)
        if abs(target - model.el) < 0.05:
            raise CommandError(f"jog: EL is at its {target:+g}° limit")
    return await esp.move_and_await(elevation_deg=target)


async def _cmd_motors(args: dict[str, Any]) -> dict[str, Any]:
    """Enable/disable the stepper drivers — `{enabled: bool}`. UI's
    Motors ON/OFF toggle hits this."""
    if "enabled" not in args:
        raise CommandError("motors: 'enabled' (bool) required")
    return await esp.motors(bool(args["enabled"]))


async def _cmd_light(args: dict[str, Any]) -> dict[str, Any]:
    """Switch the flash LEDs — `{mode}`: one of the modes the rig lists
    (`model.rig_features.lights`; off / cross / parallel / neutral when it
    lists none). One LED is lit at a time."""
    modes = model.rig_features.get("lights") or list(LIGHT_MODES)
    mode = args.get("mode")
    if mode not in modes:
        raise CommandError(f"light: mode must be one of {', '.join(modes)}")
    return await esp.light(mode)


async def _cmd_laser(args: dict[str, Any]) -> dict[str, Any]:
    """Switch the line laser — `{enabled: bool}`. A real boolean only: a
    laser must not come on because a string happened to be truthy."""
    if not isinstance(args.get("enabled"), bool):
        raise CommandError("laser: enabled must be true or false")
    return await esp.laser(args["enabled"])


async def _cmd_stop(_args: dict[str, Any]) -> dict[str, Any]:
    """Stop the rig now, whoever is driving it: end this server's own runs
    (a scan stops at its next point, a calibration sweep is cancelled) so they
    do not start the next move, then the firmware's `POST /stop` — which it
    takes from anyone and which aborts a move, a spin and a motor
    calibration. See `esp_proxy.stop_all` for a firmware without it."""
    scan_task.stop_scan()
    if _calibration_task is not None and not _calibration_task.done():
        _calibration_stopped.set()
        _calibration_task.cancel()
    return await esp.stop_all()


async def _cmd_take_control(args: dict[str, Any]) -> dict[str, Any]:
    """Claim the rig's control lease for this server — `{force?: bool}`.

    Manual commands do not need the lease while nobody holds it. This is for
    when somebody does: with `force` it takes the rig away from the holder
    (the UI asks first), without it it renews a lease this server already has
    — the UI repeats that while its page is open, so the take-over ends when
    the operator leaves instead of on a timer in this process."""
    if not await esp.claim(force=args.get("force") is True, ttl_s=TAKEOVER_TTL_S):
        raise CommandError("take_control: this rig's firmware has no control lease")
    return dict(model.control or {})


async def _cmd_release_control(_args: dict[str, Any]) -> dict[str, Any]:
    """Give the control lease back after a take-over."""
    if esp.run_holds_lease:
        raise CommandError(
            "release_control: a run of this server holds control — stop the run instead")
    await esp.release()
    return dict(model.control or {})


_ZERO_AXES = ("az", "el", "both")
_ZERO_MODES = ("current", "explicit", "reset")


async def _cmd_calibrate_encoder(args: dict[str, Any]) -> dict[str, Any]:
    """Set or reset the firmware encoder zero (Machine config → Step 2).

    `{axis: az|el|both, mode: current|explicit|reset}`: `current` takes the
    present encoder reading as 0, `explicit` takes `az_raw_deg`/`el_raw_deg`,
    `reset` restores the firmware's default zero. Setting the EL zero is what
    makes the rig ready for absolute moves; resetting it undoes that — both
    follow from the offsets the firmware answers with (encoder_init).
    """
    axis = str(args.get("axis", "both"))
    mode = str(args.get("mode", "current"))
    if axis not in _ZERO_AXES:
        raise CommandError(f"calibrate_encoder: axis must be one of {_ZERO_AXES}")
    if mode not in _ZERO_MODES:
        raise CommandError(f"calibrate_encoder: mode must be one of {_ZERO_MODES}")
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"calibrate_encoder: {busy}")
    return await esp.calibrate(
        axis=axis,
        mode=mode,
        az_raw_deg=args.get("az_raw_deg"),
        el_raw_deg=args.get("el_raw_deg"),
    )


async def _cmd_spin(args: dict[str, Any]) -> dict[str, Any]:
    """Continuous rotation `{axis: az|el, dir: cw|ccw, step_hz}` — open loop,
    at a driver step rate inside the axis' speed band (drive.AXES).

    EL needs its zero: the proxy stops an EL spin short of the travel limits
    from the encoder reading, which means nothing on an unzeroed encoder."""
    axis = str(args.get("axis", ""))
    direction = str(args.get("dir", "cw"))
    if axis not in AXES:
        raise CommandError("spin: axis must be 'az' or 'el'")
    if direction not in ("cw", "ccw"):
        raise CommandError("spin: dir must be 'cw' or 'ccw'")
    band = AXES[axis]
    try:
        step_hz = int(args.get("step_hz", band.hz_default))
    except (TypeError, ValueError) as exc:
        raise CommandError(f"spin: bad step_hz: {exc}") from exc
    if not band.hz_min <= step_hz <= band.hz_max:
        raise CommandError(
            f"spin: step_hz must be {band.hz_min}..{band.hz_max} Hz for {axis.upper()}"
        )
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"spin: {busy}")
    if axis == "el":
        if not model.encoder_zero_initialized:
            raise CommandError(
                "spin: zero the EL encoder first (Machine config → Step 2) — the "
                "travel guard reads it"
            )
        if not is_el_valid(model.el):
            raise CommandError(f"spin: EL reads {model.el:.1f}°, outside the travel {_EL_TRAVEL}")
    return await esp.spin(axis, direction, step_hz)


async def _cmd_spin_stop(args: dict[str, Any]) -> dict[str, Any]:
    """Stop continuous rotation: `{axis: az|el|both}` (default both).

    Only axes the firmware reports spinning are sent: its /spin/stop with
    nothing spinning still releases the motion mutex, which a running move
    holds."""
    axis = str(args.get("axis", "both"))
    if axis not in _ZERO_AXES:
        raise CommandError("spin_stop: axis must be 'az', 'el' or 'both'")
    spinning = [a for a in ("az", "el")
                if axis in (a, "both") and getattr(model, f"spinning_{a}")]
    if not spinning:
        return {"status": "ok", "message": "nothing spinning"}
    return await esp.spin_stop("both" if len(spinning) == 2 else spinning[0])


async def _cmd_motor_calibrate(args: dict[str, Any]) -> dict[str, Any]:
    """Run the firmware's motor self-calibration on one axis (Machine config →
    Step 1): `{axis: az|el, arm_removed: bool}`. It measures steps per degree,
    direction and top speed, turning the axis full circle in every phase — so
    EL only with the arm removed. Returns the firmware's 202 at once; the run
    takes minutes and reports on GET /firmware/motor."""
    axis = str(args.get("axis", ""))
    if axis not in AXES:
        raise CommandError("motor_calibrate: axis must be 'az' or 'el'")
    arm_removed = args.get("arm_removed") is True
    if axis == "el" and not arm_removed:
        raise CommandError(
            "motor_calibrate: EL turns full circles — remove the arm and confirm "
            "arm_removed"
        )
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"motor_calibrate: {busy}")
    # The run lives in the firmware and takes minutes: hold the control lease
    # until the firmware says it is over (refused with EspHeld when a phone is
    # driving).
    await esp.acquire_run_lease()
    try:
        result = await esp.motor_calibrate(axis, arm_removed)
    except BaseException:
        await esp.release()
        raise
    esp.release_when(lambda: not (model.motor_cal or {}).get("active"))
    return result


async def _cmd_motor_calibrate_cancel(_args: dict[str, Any]) -> dict[str, Any]:
    """Stop a motor calibration in flight; the previous result stays."""
    return await esp.motor_calibrate_cancel()


async def _cmd_motor_compensation(args: dict[str, Any]) -> dict[str, Any]:
    """`{axis: az|el, enabled: bool}` — apply the axis' measured
    angle-deviation profile or not."""
    axis = str(args.get("axis", ""))
    if axis not in AXES:
        raise CommandError("motor_compensation: axis must be 'az' or 'el'")
    if not isinstance(args.get("enabled"), bool):
        raise CommandError("motor_compensation: enabled must be true or false")
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"motor_compensation: {busy}")
    return await esp.motor_compensation(axis, args["enabled"])


async def _cmd_reboot_firmware(_args: dict[str, Any]) -> dict[str, Any]:
    """Restart the ESP32 firmware. The device drops offline for a few seconds;
    the poll loop flips `esp_online` back when it returns."""
    return await esp.reboot()


# ── scan commands (async server-side tasks) ────────────────────────────────

async def _cmd_take_shot(_args: dict[str, Any]) -> dict[str, Any]:
    _not_during_calibration("take_shot")
    return await scan_task.take_shot()


async def _cmd_delete_capture(args: dict[str, Any]) -> dict[str, Any]:
    """Delete a single capture from the ACTIVE scan session.

    Payload: ``{capture_id: str}`` (preferred) or ``{index: int}`` (fallback,
    matched against the capture's ``index`` field). The mirror of
    ``take_shot`` — it unwinds one capture everywhere take_shot put one:

      1. drop the entry from ``model.captures`` (the live list the scene
         builder turns into frustums + photo cards),
      2. delete the pool files (original + all thumb tiers + meta) via
         ``storage.delete_capture_media``,
      3. rewrite the active manifest from the now-shrunk ``model.captures``
         so an explicit Save / the autosave can't resurrect it — and so the
         shot is gone from disk even before the next save fires,
      4. mark the scan dirty.

    Mutating ``model.captures`` auto-broadcasts a ``model_patch`` AND a scene
    diff (ws_hub rebuilds + diffs build_scene), so the removed ``capture_{i}``
    / ``capture_card_{i}`` nodes vanish from the 3D scene and the UI list with
    no extra push from here.

    Held under ``scan_task.scan_lock()`` — the same lock ``take_shot`` and the
    scan loop hold — so a concurrent capture's read-modify-write of
    ``model.captures`` can't interleave and lose this edit. Refused outright
    while an automated scan loop is running (it owns ``model.captures`` and is
    actively appending; deleting mid-sweep is incoherent), mirroring how
    ``new_scan`` / ``recreate_scan`` refuse.

    Unknown capture_id/index → CommandError, matching how the other handlers
    signal bad args (the UI surfaces it).
    """
    import asyncio

    import storage

    capture_id = args.get("capture_id")
    index = args.get("index")
    if capture_id is None and index is None:
        raise CommandError("delete_capture: 'capture_id' (or 'index') required")
    if model.scan_running:
        raise CommandError("cannot delete a capture while a scan is running")

    async with scan_task.scan_lock():
        # Re-check under the lock: start_scan holds this same lock for the
        # whole sweep, so if a scan began between the guard above and here we'd
        # have blocked until it finished — by which point its captures replaced
        # the list we were asked about. Refuse cleanly rather than act on it.
        if model.scan_running:
            raise CommandError("cannot delete a capture while a scan is running")
        captures = list(model.captures)

        def _matches(c: dict[str, Any]) -> bool:
            if capture_id is not None and c.get("capture_id") == capture_id:
                return True
            # Fall back to index only when no capture_id was supplied, so a
            # mismatched (id, index) pair never deletes the wrong photo.
            if capture_id is None and index is not None and c.get("index") == index:
                return True
            return False

        victim = next((c for c in captures if _matches(c)), None)
        if victim is None:
            raise CommandError(
                f"delete_capture: no capture matching "
                f"capture_id={capture_id!r} index={index!r}"
            )

        cap_id = victim.get("capture_id")
        remaining = [c for c in captures if c is not victim]

        # Mutate the live list FIRST so the broadcast (frustum/card removal)
        # reflects the deletion even if the disk ops below partially fail.
        model.update(captures=remaining)

        # Delete the pool files. Tolerant of already-missing files; a stuck
        # file logs but does not fail the command — the capture is already
        # gone from the model + manifest, which is what the operator sees.
        if cap_id:
            try:
                removed = await asyncio.to_thread(
                    storage.delete_capture_media, str(cap_id)
                )
                if not removed:
                    log.info("delete_capture: no pool files for %s", cap_id)
            except OSError as exc:
                log.warning("delete_capture: pool cleanup for %s failed: %s",
                            cap_id, exc)

        # Rewrite the active manifest from the shrunk model.captures so the
        # deletion is durable immediately (explicit Save / autosave already
        # rebuild captures from model.captures — this just front-runs them).
        # Best-effort: if there's no active scan or its manifest isn't on disk
        # yet, marking the scan dirty is enough — the next save writes the
        # already-correct list.
        if model.current_scan_id:
            try:
                await scan_task.persist_active_manifest_now()
            except FileNotFoundError:
                # Manifest not written yet (brand-new manual session) — the
                # dirty flag below ensures the next save carries the deletion.
                pass
            except Exception:  # noqa: BLE001 — never let a write error crash the cmd
                log.exception("delete_capture: manifest rewrite failed")

        model.update(scan_dirty=True)

    return {"ok": True, "deleted": cap_id, "remaining": len(remaining)}


async def _cmd_save_scan(_args: dict[str, Any]) -> dict[str, Any]:
    """Write the active scan's manifest to disk now (the explicit Save)."""
    return await scan_task.save_active_scan()


async def _cmd_new_scan(args: dict[str, Any]) -> dict[str, Any]:
    """Start a fresh active scan (the 'New' button)."""
    if model.scan_running:
        raise CommandError("cannot start a new scan while a scan is running")
    return await scan_task.new_active_scan(
        machine_captured=bool(args.get("machine_captured", False)),
    )


async def _cmd_recreate_scan(_args: dict[str, Any]) -> dict[str, Any]:
    """Save the current scan, then start a fresh one ('Recreate & Save')."""
    if model.scan_running:
        raise CommandError("cannot recreate while a scan is running")
    return await scan_task.recreate_active_scan()


async def _cmd_start_scan(args: dict[str, Any]) -> dict[str, Any]:
    """Run the MotionPlanner sweep ('Start scan').

    Optionally applies the ``motion_plan`` carried in the payload FIRST (so the
    UI can configure + start in a single click without a set/start race — both
    happen in this one ordered handler), then launches the discrete loop.
    """
    busy = model.busy_reason()
    if busy:
        raise CommandError(f"start_scan: {busy}")
    mp = args.get("motion_plan")
    if mp is not None:
        from models import MotionPlan
        try:
            model.update(
                motion_plan=MotionPlan.model_validate(mp).model_dump(mode="json"),
            )
        except Exception as exc:  # noqa: BLE001
            raise CommandError(f"invalid motion_plan: {exc}") from exc
    try:
        return await scan_task.start_scan()
    except EspHeld:
        raise                    # keeps who holds the rig, for the UI
    except RuntimeError as exc:  # surface the human-readable reason to the UI
        raise CommandError(str(exc)) from exc


async def _cmd_stop_scan(_args: dict[str, Any]) -> dict[str, Any]:
    """Request the running scan to abort at the next iteration ('Stop scan')."""
    return scan_task.stop_scan()


async def _cmd_test_calibration_accuracy(_args: dict[str, Any]) -> dict[str, Any]:
    """Photograph at the CURRENT pose, locate the camera from the tiles in
    view, and compare with where the calibrated machine puts it from the two
    encoder angles — reports the difference (mm / degrees). Result also lands
    in `model.calib_test_msg` and the log panel. Needs a calibration, and the
    platform's tiles in view."""
    import calibration
    return await calibration.test_accuracy()


# ── dispatch table ─────────────────────────────────────────────────────────

_COMMANDS: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = {
    # hardware
    "move": _cmd_move,
    "jog": _cmd_jog,
    "motors": _cmd_motors,
    "light": _cmd_light,
    "laser": _cmd_laser,
    "stop": _cmd_stop,
    "take_control": _cmd_take_control,
    "release_control": _cmd_release_control,
    "spin": _cmd_spin,
    "spin_stop": _cmd_spin_stop,
    "motor_calibrate": _cmd_motor_calibrate,
    "motor_calibrate_cancel": _cmd_motor_calibrate_cancel,
    "motor_compensation": _cmd_motor_compensation,
    "calibrate_encoder": _cmd_calibrate_encoder,
    "reboot_firmware": _cmd_reboot_firmware,
    # scan-loop / capture
    "take_shot": _cmd_take_shot,
    "delete_capture": _cmd_delete_capture,
    "save_scan": _cmd_save_scan,
    "new_scan": _cmd_new_scan,
    "recreate_scan": _cmd_recreate_scan,
    "start_scan": _cmd_start_scan,
    "stop_scan": _cmd_stop_scan,
    "save_scan_notes": _cmd_save_scan_notes,
    "set_active_session": _cmd_set_active_session,
    # config / render
    "set_motion_plan": _cmd_set_motion_plan,
    "set_move_speed": _cmd_set_move_speed,
    "set_machine_config": _cmd_set_machine_config,
    "set_render_pref": _cmd_set_render_pref,
    "set_camera_url": _cmd_set_camera_url,
    "set_camera_preset": _cmd_set_camera_preset,
    "set_landmark_groups": _cmd_set_landmark_groups,
    "set_endpoints": _cmd_set_endpoints,
    "set_stereo_rig": _cmd_set_stereo_rig,
    "calibrate_geometry": _cmd_calibrate_geometry,
    "reset_calibration": _cmd_reset_calibration,
    "test_calibration_accuracy": _cmd_test_calibration_accuracy,
}


def known_commands() -> list[str]:
    return sorted(_COMMANDS)


async def dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a named command. Raises CommandError for an unknown name; handler
    exceptions (bad args, ESP failures) propagate to the caller."""
    handler = _COMMANDS.get(name)
    if handler is None:
        raise CommandError(f"unknown command: {name!r}")
    log.info("command %s %s", name, args)
    return await handler(args)
