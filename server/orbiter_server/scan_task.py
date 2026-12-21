"""Server-side scan orchestration — the MotionPlanner loop.

The active scan-loop plan lives on `model.motion_plan` (see `models.MotionPlan`).
`start_scan` reads it and runs the discrete sweep: elevation rings × azimuth
step. At each ring point the loop waits for the rig to settle and then runs
every checked `action` in order — a plain photo, one with the phone torch, one
under each of the rig's lights, one with the line laser. One stored capture
per action, each recording the light and laser state it was taken under.

Photo bytes always hit the `captures/` pool immediately; only the lightweight
manifest.json gets the dirty / save / autosave treatment (UI shows it as
"unsaved changes").

A capture is two steps: `_take` exposes the photo at the current pose and
`_store` gets it into the pool. The sweep moves the rig on as soon as `_take`
returns and runs `_store` in the background (`_StoreQueue`). With a
CameraStreamer capture node `_take` returns once the frame is exposed and
`_store` pulls the JPEG off the phone, so the transfer overlaps the next move;
with IP Webcam `_take` already includes the transfer.

On a calibrated rig the scan starts with one photograph of the platform's
tiles, which says how the camera sits on the arm today; the scan's poses are
computed with that mount (`_seat_camera`, camera_seat.py).

A plan with `sweep` is a scan with sweeps (docs/SWEEP.md, "Scan with
sweeps"): the stops are as above, and every move from one stop to the next is
a laser sweep the capture node films (`_Film`); the node's files come into
the scan's `sweep/` folder while the scan runs (`_SweepFiles`), and the
rig's machine samples are logged beside them by the server
(`rig_log.RigLog`).
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import hashlib
import logging
import os
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

import storage
from camera_adapter import get_preset
from config import settings
from drive import AXES
from geom.pose import GeomParams, camera_pose_at
from geom.rig import ArmCorrection, MountTransform, scan_extrinsic
from geom.scan_path import plan_scan_path
from geom.transforms import (
    quat_mul,
    roll_about_lens_quat,
    stored_pixel_quat,
)
from models import (
    ACTION_LASER,
    ACTION_LIGHT,
    Capture,
    CaptureMeta,
    CreateScanReq,
    DiscretePlan,
    EncoderZero,
    Geometry,
    Manifest,
    MotionPlan,
    ScanParams,
    ScanPathPoint,
    ScanSummary,
    SweepPlan,
    Vec3,
)
import calibration
import camera_io
import camera_seat
import rig_log
from live_cloud import cloud
from orbiter_model import model
from scanlab_upload import uploads as scanlab
from scene_graph import effective_arm_radius
from session_store import _NODE_FILE as SWEEP_FILE

log = logging.getLogger("orbiter.scan")

_scan_lock = asyncio.Lock()
_abort = asyncio.Event()
_scan_task: asyncio.Task[None] | None = None


def scan_lock() -> asyncio.Lock:
    """The lock serialising scan-loop / capture operations (start_scan,
    take_shot). Exposed so other modules that mutate the active scan's
    captures — e.g. the delete_capture command — can serialise against an
    in-flight capture instead of racing its read-modify-write of
    ``model.captures``."""
    return _scan_lock

#: Settle delay after toggling the torch before exposing — gives the phone
#: camera's auto-exposure a beat so flash frames are not stale.
_ACTION_SETTLE_S = 0.2

# Transient-failure policy: a phone/ESP hiccup must
# not kill a 30-minute sweep. Each move/capture gets `_OP_ATTEMPTS` tries
# with growing backoff; a point that still fails is RECORDED (manifest
# `failed_points`) and skipped. Only `_MAX_CONSECUTIVE_FAILED_POINTS` points
# failing in a row — the rig genuinely down, retrying the rest is pointless
# wear — aborts the scan.
_OP_ATTEMPTS = 3
_OP_BACKOFF_S = (1.0, 3.0)
_MAX_CONSECUTIVE_FAILED_POINTS = 3
#: Photos taken but not yet in the pool. Each one holds the phone's storage
#: (capture node) or memory (IP Webcam); beyond this the sweep waits.
_MAX_PENDING_STORES = 4

_T = TypeVar("_T")


async def _with_retries(op_name: str, fn: Callable[[], Awaitable[_T]]) -> _T:
    """Run ``fn`` with the transient-failure policy; raises the LAST error
    after `_OP_ATTEMPTS` tries."""
    for attempt in range(1, _OP_ATTEMPTS + 1):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001 — every failure mode retries
            # A scan being stopped (Stop, or the rig taken over by another
            # client) does not try again.
            if attempt == _OP_ATTEMPTS or _abort.is_set():
                raise
            delay = _OP_BACKOFF_S[min(attempt - 1, len(_OP_BACKOFF_S) - 1)]
            log.warning("%s failed (attempt %d/%d): %s — retrying in %.0fs",
                        op_name, attempt, _OP_ATTEMPTS, exc, delay)
            await asyncio.sleep(delay)
            if _abort.is_set():
                # Stopped during the pause: the next attempt would switch a
                # light or the laser on again after the operator said stop.
                raise
    raise AssertionError("unreachable")


def _scan_extrinsic() -> dict[str, Any] | None:
    """The camera's mount for the active scan's poses."""
    return scan_extrinsic(model.calib_extrinsic, model.calib_report, model.scan_camera_seat)


def _geom_params() -> GeomParams:
    # Calibrated mount X + rocker when available — capture poses (and the
    # SfM priors built from them) must come from the same calibrated chain
    # the solver verified, not the manual fallback model. The mount is the
    # scan's own where its photograph of the tiles gave one.
    return GeomParams(
        extrinsic=MountTransform.from_dict(_scan_extrinsic()),
        # 0 = not set: the CAD arm's reach, as the scene draws it.
        arm_radius=max(effective_arm_radius(model), 1.0),
        camera_offset=model.camera_offset_mm,
        # Tilt zeroed — see scene_graph._geom_params for the rationale.
        camera_tilt=0.0,
        camera_pan=model.camera_pan_deg,
        turntable_axis=getattr(model, "turntable_axis", None),
        rocker=MountTransform.from_dict(getattr(model, "rocker_correction", None)),
        az_harm=(tuple(model.az_encoder_correction)
                 if settings.az_harmonic_enabled
                 and getattr(model, "az_encoder_correction", None) else None),
        el_scale=getattr(model, "el_encoder_scale", None),
        arm_correction=ArmCorrection.from_dict(getattr(model, "arm_correction", None)),
    )


def _vec3(t: tuple[float, float, float]) -> Vec3:
    return Vec3(x=t[0], y=t[1], z=t[2])


# ── single capture ─────────────────────────────────────────────────────────


@dataclass
class _Taken:
    """A photo exposed at one pose: ``raw`` when it is already here (IP
    Webcam), ``shot_id`` while it is still on the capture node."""

    meta: CaptureMeta
    raw: bytes | None = None
    shot_id: str | None = None


async def _take(
    scan_id: str,
    index: int,
    planned_az: float | None,
    planned_el: float | None,
    action: str | None = None,
    shot_id: str | None = None,
    lit: tuple[str | None, bool | None] | None = None,
) -> _Taken:
    """Expose one photo at the current rig pose. On a capture node this
    returns as soon as the frame is exposed — the rig may move on — and the
    JPEG stays on the phone for `_store`.

    `lit` is the `(light, laser)` the photo is taken under when the caller
    switched them itself; without it the capture records what the rig last
    reported."""
    geom = _geom_params()
    az_act, el_act = model.az, model.el
    pose = camera_pose_at(az_act, el_act, geom)
    # Which camera answers is asked once: the shot and the orientation its
    # pixels are stored in (a node's follows its sensor, IP Webcam's the
    # operator's preset — `camera_io.capture_preset`) must agree.
    is_node = await camera_io.is_capture_node()
    preset = get_preset(await camera_io.capture_preset(is_node))
    raw: bytes | None = None
    # What the rig is lighting the scene with as the photo is exposed: what
    # the action switched on, or — for a photo that leaves the lights alone —
    # what the rig last reported.
    light, laser = lit if lit is not None else (model.light, model.laser)
    if is_node:
        shot_id = shot_id or camera_io.new_shot_id(f"{scan_id}-{index:04d}")
        await camera_io.trigger_shot(shot_id, {
            "scan_id": scan_id, "index": index, "action": action,
            "az_deg": az_act, "el_deg": el_act,
            "light": light, "laser": laser,
        })
    else:
        shot_id = None
        raw = await camera_io.fetch_webcam_photo()

    # Bank the stored camera orientation by the live bracket roll — ONLY on
    # the manual-model path. The calibrated mount X already carries the
    # phone's real roll (it is part of the solved orientation); banking on
    # top of it would rotate the stored pose ~2× off the truth (the same
    # double-counting that put the live frustum 90° off the camera body).
    cam_quat = pose.camera_quat
    roll = model.phone_roll_deg
    if (geom.extrinsic is None and cam_quat is not None
            and model.phone_sensor_online and roll is not None):
        cam_quat = quat_mul(cam_quat, roll_about_lens_quat(roll))

    # The solved pose lives in the SENSOR frame, but original.jpg is saved
    # AFTER the preset's quarter-turn rotation (e.g. sm22 -> 90 deg CW).
    # Re-express the quaternion in the stored-pixel frame so the manifest
    # matches the pixels — frustum renderers and the SfM priors exporter
    # both rely on that invariant.
    if cam_quat is not None:
        cam_quat = stored_pixel_quat(cam_quat, preset.extra_cw_quarter_turns)

    meta = CaptureMeta(
        index=index,
        az_deg=az_act,
        el_deg=el_act,
        camera_xyz_mm=_vec3(pose.camera_xyz_mm),
        look_at_xyz_mm=_vec3(pose.look_at_xyz_mm),
        optical_axis_unit=_vec3(pose.optical_axis_unit),
        camera_quat=list(cam_quat) if cam_quat else None,
        quat_frame="stored" if cam_quat else None,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        planned_az_deg=planned_az,
        planned_el_deg=planned_el,
        camera_preset=preset.name,
        action=action,
        light=light,
        laser=laser,
    )
    return _Taken(meta=meta, raw=raw, shot_id=shot_id)


async def _store(
    scan_id: str,
    taken: _Taken,
    on_stored: Callable[[CaptureMeta, bytes], None] | None = None,
) -> dict[str, Any]:
    """Get a taken photo into the captures pool — pulled off the phone first
    when it is still there — and return the JSON-able Capture dict. The
    phone's copy is released only once the pool holds it. Safe to retry.
    `on_stored` gets the photo as the camera delivered it once the pool holds
    it (again on a retry)."""
    meta, raw = taken.meta, taken.raw
    if raw is None:
        raw, record = await camera_io.fetch_shot(taken.shot_id)
        meta = meta.model_copy(update={"camera_shot": camera_io.shot_summary(record)})
    cap_id, _orig, _thumb, _meta_path, width, height = await asyncio.to_thread(
        storage.save_capture_with_thumb, scan_id, meta, raw,
    )
    if on_stored is not None:
        on_stored(meta, raw)
    if taken.shot_id is not None:
        await camera_io.release_shot(taken.shot_id)
    capture = Capture(
        **meta.model_dump(),
        capture_id=cap_id,
        thumb_url=f"/captures/{cap_id}/thumb",
        full_url=f"/captures/{cap_id}/full",
        meta_url=f"/captures/{cap_id}/meta",
        stored_width=width,
        stored_height=height,
    )
    return capture.model_dump(mode="json")


async def _capture_at(
    scan_id: str,
    index: int,
    planned_az: float | None,
    planned_el: float | None,
    action: str | None = None,
) -> dict[str, Any]:
    """Take one photo at the current rig pose and store it. Returns the
    JSON-able Capture dict."""
    return await _store(scan_id, await _take(scan_id, index, planned_az, planned_el, action))


def _shot_attempts(base_id: str, take: Callable[[str], Awaitable[_T]]) -> Callable[[], Awaitable[_T]]:
    """Adapts a shot for `_with_retries`: retries reuse the shot id — the phone
    never shoots a known id twice, so a lost answer cannot double a frame —
    until the phone reports the shot itself failed; then the next attempt
    needs a fresh id."""
    failed = 0

    async def attempt() -> _T:
        nonlocal failed
        try:
            return await take(base_id if failed == 0 else f"{base_id}-r{failed}")
        except camera_io.ShotError as exc:
            if exc.definitive:
                failed += 1
            raise

    return attempt


class _StoreQueue:
    """Stores taken photos in the background while the sweep moves on, at
    most `_MAX_PENDING_STORES` pending. Transfers run one at a time: one
    already fills the WiFi link, and parallel ones only delay the next shot's
    small request behind them (bench: 800 ms instead of 240 ms on a slow
    link). Captures land in ``captures`` in index order."""

    def __init__(self, scan_id: str, captures: list[dict[str, Any]]) -> None:
        self._scan_id = scan_id
        self._captures = captures
        self._tasks: set[asyncio.Task[None]] = set()
        self._transfer = asyncio.Lock()

    async def add(self, point: ScanPathPoint, action: str, taken: _Taken) -> None:
        while len(self._tasks) >= _MAX_PENDING_STORES:
            await asyncio.wait(self._tasks, return_when=asyncio.FIRST_COMPLETED)
        task = asyncio.create_task(self._store(point, action, taken))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _store(self, point: ScanPathPoint, action: str, taken: _Taken) -> None:
        # A laser still also draws its line into the live cloud.
        on_stored = _to_live_cloud if action == ACTION_LASER else None
        try:
            async with self._transfer:
                cap = await _with_retries(
                    f"store {action} @ point {point.index}",
                    lambda: _store(self._scan_id, taken, on_stored),
                )
        except Exception as exc:  # noqa: BLE001 — the point fails, the sweep goes on
            stage = f"{action} transfer" + (f" (shot {taken.shot_id} left on the phone)"
                                            if taken.shot_id else "")
            _record_failed_point(point, stage, exc)
            await _persist_capture_now()
            return
        bisect.insort(self._captures, cap, key=lambda c: c["index"])
        model.update(scan_progress=len(self._captures), captures=list(self._captures))
        # Write-through: the capture is durable the moment it exists.
        await _persist_capture_now()


def _to_live_cloud(meta: CaptureMeta, raw: bytes) -> None:
    cloud.offer(meta.index, meta.az_deg, meta.el_deg, raw, meta.planned_el_deg)


def _begin_live_cloud(actions: list[str]) -> None:
    """A scan with laser stills draws them into the live cloud as they are
    stored — on a calibrated rig: the cloud needs its poses and tile map. The
    cloud is only a view: whatever goes wrong setting it up leaves the scan
    without one, never stops the scan."""
    if ACTION_LASER not in actions:
        return
    rig = calibration.rig_model()
    if rig is None or not model.calib_map or not model.calib_image_size:
        _ui_log("W", "live cloud: the rig is not calibrated on its tiles — no cloud for this scan")
        return
    try:
        if model.scan_camera_seat:
            rig = replace(rig, calib_extrinsic=_scan_extrinsic())
        cloud.begin(rig, model.calib_map, tuple(model.calib_image_size), _ui_log)
    except Exception as exc:  # noqa: BLE001 — see the docstring
        log.exception("live cloud setup failed")
        cloud.reset()
        _ui_log("W", f"live cloud: off for this scan: {exc!r}")


# ── path + plan helpers ────────────────────────────────────────────────────


def _build_active_path() -> list[ScanPathPoint]:
    """The path to record on the active machine scan's manifest. Converts the
    `geom.scan_path` dataclass to the Pydantic `models.ScanPathPoint` so the
    manifest serialises cleanly."""
    plan = MotionPlan.model_validate(model.motion_plan)
    d = plan.discrete
    raw = plan_scan_path(d.el_start_deg, d.el_max_deg, d.el_steps, d.az_step_deg)
    return [ScanPathPoint(index=p.index, az_deg=p.az_deg, el_deg=p.el_deg) for p in raw]


def _scan_total_for_plan(path: list[ScanPathPoint]) -> int:
    """Expected total capture count for the active plan: points × actions."""
    plan = MotionPlan.model_validate(model.motion_plan)
    n_actions = max(1, len(plan.discrete.actions))
    return len(path) * n_actions


def _create_scan(path: list[ScanPathPoint], machine_captured: bool = False) -> str:
    """Create a scan manifest on disk from the current model state.

    For machine scans we snapshot the MotionPlanner into `motion_plan` and,
    for backward compatibility with the older `params` field, also fill the
    discrete sub-plan's params there.
    """
    enc = model.encoder_zero or {}
    params: ScanParams | None = None
    motion_plan_dict: dict[str, Any] | None = None
    if machine_captured:
        try:
            plan = MotionPlan.model_validate(model.motion_plan)
        except Exception:  # noqa: BLE001 — fall back to defaults if persisted state is bad
            plan = MotionPlan()
        motion_plan_dict = plan.model_dump(mode="json")
        d = plan.discrete
        params = ScanParams(
            el_start_deg=d.el_start_deg,
            el_max_deg=d.el_max_deg,
            el_steps=d.el_steps,
            az_step_deg=d.az_step_deg,
        )
    req = CreateScanReq(
        geometry=Geometry(
            arm_radius_mm=model.arm_radius_mm,
            camera_offset_mm=model.camera_offset_mm,
            base_height_mm=model.base_height_mm,
        ),
        encoder_zero=EncoderZero(
            az_zero_raw_deg=float(enc.get("az_zero_raw_deg", 0.0)),
            el_zero_raw_deg=float(enc.get("el_zero_raw_deg", 0.0)),
        ),
        params=params,
        machine_captured=machine_captured,
        path=path,
        motion_plan=motion_plan_dict,
    )
    return storage.create_scan(req).scan_id


# ── active scan: persistence (explicit Save + debounced autosave) ──────────
#
# Photo bytes are always written to the captures/ pool immediately. Only the
# lightweight manifest.json — the scan *document* — gets the dirty/save
# treatment: it is written by save_active_scan() (explicit Save) or the
# debounced autosave loop, so the UI can warn about unsaved changes.

_AUTOSAVE_DEBOUNCE_S = 4.0
# Created inside the running loop by start_autosave() — an Event built at
# import time would bind to the wrong loop under pytest's per-test loops.
_dirty_event: asyncio.Event | None = None
_autosave_task: asyncio.Task[None] | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _build_manifest() -> Manifest:
    """The active scan's manifest: the on-disk base (created / path / params /
    geometry / motion_plan — fixed at scan creation) with the live captures
    and failed points merged in.

    Fields this session did not touch stay as they are on disk — notes/tags
    can be edited concurrently through the REST catalog routes, and a
    wholesale overwrite from memory is a lost-update bug. ``notes`` is taken
    from the model only when it was actually edited in the Scaner UI this
    session."""
    base = storage.read_manifest(model.current_scan_id)
    update: dict[str, Any] = {
        "machine_captured": model.machine_captured,
        "captures": [Capture.model_validate(c) for c in model.captures],
        "failed_points": list(model.scan_failed_points),
    }
    if model.scan_notes_edited:
        update["notes"] = model.scan_notes
    if model.scan_camera_seat is not None:
        update["camera_seat"] = model.scan_camera_seat
    record = _sweep_record
    if record is not None and record[0] == model.current_scan_id:
        update["sweep"] = record[1]
    return base.model_copy(update=update)


def _write_active_manifest() -> None:
    storage.write_manifest(_build_manifest())


async def persist_active_manifest_now() -> None:
    """Rewrite the active scan's manifest from the current ``model.captures``,
    off the event loop. A bare write (unlike ``save_active_scan`` it does not
    touch the ``scan_dirty`` / ``scan_saved_at`` flags) — used by the
    delete-capture command so a removed shot is durable on disk immediately,
    not just after the next Save/autosave.

    Raises ``FileNotFoundError`` if no manifest exists yet for the active scan
    (e.g. a brand-new manual session before its first persist); the caller
    decides whether that's fatal."""
    await asyncio.to_thread(_write_active_manifest)


def _mark_dirty() -> None:
    """Flag the active scan as having unsaved changes and wake the autosave."""
    model.update(scan_dirty=True)
    if _dirty_event is not None:
        _dirty_event.set()


async def _persist_capture_now() -> None:
    """Write-through: make the just-appended capture durable immediately.

    The debounce-only manifest left a ≤4 s crash window in which pool bytes
    existed but their manifest records did not (the orphaned-captures class
    of bugs). A manifest rewrite is a few-ms `to_thread`
    write at our rates — do it per capture; the debounced autosave stays for
    notes typing. On failure fall back to marking dirty (the autosave loop
    retries)."""
    try:
        await asyncio.to_thread(_write_active_manifest)
        model.update(scan_dirty=False, scan_saved_at=_now())
    except Exception:  # noqa: BLE001 — never let persistence kill the sweep
        log.exception("write-through manifest save failed — autosave will retry")
        _mark_dirty()


def publish_scan_list() -> None:
    """Refresh ``model.scans`` (the Library's ONLY data source) from the
    on-disk scans. Nothing else populates it, so without this saved scans
    never appear in the Library even though they ARE on disk. Cheap — one
    ``list_scans`` call — at startup and after any scan-list mutation
    (save / new / delete / archive)."""
    summaries = [
        ScanSummary(
            scan_id=m.scan_id,
            created=m.created,
            captures_count=len(m.captures),
            archived=m.archived,
            archived_at=m.archived_at,
        ).model_dump(mode="json")
        for m in storage.list_scans()
    ]
    model.update(scans=summaries)


async def save_active_scan() -> dict[str, Any]:
    """Write the active scan's manifest to disk now (the explicit Save)."""
    if not model.current_scan_id:
        return {"saved": False, "reason": "no active scan"}
    scan_id = model.current_scan_id
    await asyncio.to_thread(_write_active_manifest)
    model.update(scan_dirty=False, scan_saved_at=_now())
    publish_scan_list()   # refresh the Library list (new/updated count + saved_at)
    return {"saved": True, "scan_id": scan_id}


async def new_active_scan(machine_captured: bool = False) -> dict[str, Any]:
    """Start a fresh active scan — a new manifest on disk, the model reset.

    Does NOT save the previous active scan; the caller (recreate) or the UI
    is responsible for that. Captures and edits then accumulate into this
    scan until the next new/recreate.
    """
    if machine_captured:
        path = _build_active_path()
        total = _scan_total_for_plan(path)
    else:
        path = []
        total = 0
    scan_id = await asyncio.to_thread(_create_scan, path, machine_captured)
    cloud.reset()
    model.update(
        current_scan_id=scan_id,
        machine_captured=machine_captured,
        captures=[],
        scan_notes="",
        scan_notes_edited=False,
        scan_failed_points=[],
        scan_camera_seat=None,
        scan_progress=0,
        scan_total=total,
        scan_dirty=False,
        scan_saved_at=_now(),
        # Drop any loaded-for-review scan so its yellow frustums don't linger
        # over a fresh recording.
        loaded_captures=[],
        loaded_scan_id=None,
    )
    log.info("new active scan %s (machine_captured=%s, total=%d)",
             scan_id, machine_captured, total)
    publish_scan_list()   # the new scan appears in the Library immediately
    return {"scan_id": scan_id, "machine_captured": machine_captured, "total": total}


async def recreate_active_scan() -> dict[str, Any]:
    """Save the current scan, then start a fresh one ('Recreate & Save')."""
    saved = await save_active_scan()
    started = await new_active_scan(machine_captured=False)
    return {"saved": saved, "started": started}


async def _autosave_loop(dirty: asyncio.Event) -> None:
    """Debounced autosave: once the active scan goes dirty, wait for a quiet
    `_AUTOSAVE_DEBOUNCE_S` window (so a burst of edits coalesces into one
    write) then persist the manifest."""
    while True:
        await dirty.wait()
        while True:
            dirty.clear()
            try:
                await asyncio.wait_for(dirty.wait(), _AUTOSAVE_DEBOUNCE_S)
            except asyncio.TimeoutError:
                break  # quiet for the debounce window → persist now
        if model.scan_dirty and model.current_scan_id:
            try:
                await save_active_scan()
                log.info("autosaved scan %s", model.current_scan_id)
            except Exception:  # noqa: BLE001
                log.exception("autosave failed")


def start_autosave() -> None:
    """Launch the autosave loop. Called once from the app lifespan — the
    dirty Event is created here so it binds to the app's event loop."""
    global _autosave_task, _dirty_event
    if _autosave_task is not None and not _autosave_task.done():
        return
    _dirty_event = asyncio.Event()
    _autosave_task = asyncio.create_task(_autosave_loop(_dirty_event))


async def stop_autosave() -> None:
    """Cancel the autosave loop and FLUSH a dirty active scan — called from
    the app lifespan shutdown. Without the flush even a graceful Ctrl-C
    inside the debounce window lost the last captures' manifest records."""
    global _autosave_task
    if _autosave_task is not None:
        _autosave_task.cancel()
        try:
            await _autosave_task
        except asyncio.CancelledError:
            pass
        _autosave_task = None
    if model.scan_dirty and model.current_scan_id:
        try:
            await save_active_scan()
            log.info("shutdown flush: saved dirty scan %s", model.current_scan_id)
        except Exception:  # noqa: BLE001 — shutdown must not raise
            log.exception("shutdown flush failed for scan %s",
                          model.current_scan_id)


# ── scan execution (discrete sweep) ─────────────────────────────────────────


async def _take_with_action(
    scan_id: str,
    index: int,
    planned_az: float | None,
    planned_el: float | None,
    action: str,
    shot_id: str,
) -> _Taken:
    """Run one MotionPlanner action: prep hardware (phone torch, a rig light,
    the laser), settle, take, tear down. Hardware tear-down runs in `finally`
    so the rig returns to a clean state even on capture failure — a light or
    the laser is never left on by a shot that failed or a scan that was
    stopped or cancelled.

    `photo` leaves the rig's lights as they are (in a plan that also has lit
    actions the scan starts from a dark rig — see `_run_discrete`). A lit
    action switches its LED on (the firmware lights one at a time) and off
    again afterwards, with the laser off; `photo_laser` switches the lights
    off, the laser on, and the laser off again afterwards."""
    from esp_proxy import esp

    want_flash = action == "photo_flash"
    light = ACTION_LIGHT.get(action)
    want_laser = action == ACTION_LASER
    features = model.rig_features
    lit: tuple[str | None, bool | None] | None = None
    model.update(scan_action=action)
    try:
        if want_flash:
            await camera_io.set_torch(True)
            await asyncio.sleep(_ACTION_SETTLE_S)
        if light is not None:
            if model.laser:                  # on although the scan started dark
                await esp.laser(False)
            await esp.light(light)
            lit = (light, False if features.get("laser") else None)
            await asyncio.sleep(settings.scan_light_settle_s)
        elif want_laser:
            if features.get("lights"):
                await esp.light("off")
            await esp.laser(True)
            lit = ("off" if features.get("lights") else None, True)
            await asyncio.sleep(settings.scan_light_settle_s)
        return await _take(scan_id, index, planned_az, planned_el, action=action,
                           shot_id=shot_id, lit=lit)
    finally:
        model.update(scan_action=None)
        if want_flash:
            try:
                await camera_io.set_torch(False)
            except Exception:  # noqa: BLE001
                log.exception("failed to turn torch off after capture")
        if light is not None or want_laser:
            # Shielded: this also runs when the scan task itself is cancelled.
            await asyncio.shield(_rig_outputs_off(light=light is not None, laser=want_laser))


async def _rig_outputs_off(*, light: bool, laser: bool) -> None:
    """Switch the rig's light and/or laser off. Never raises — it runs in
    `finally` — but tries twice and says so in the UI log when an output could
    not be switched off, because that output may still be on. (The firmware
    takes "off" from anyone, with or without the control lease.)"""
    from esp_proxy import esp

    switches: list[tuple[str, Callable[[], Awaitable[Any]]]] = []
    if laser:
        switches.append(("the laser", lambda: esp.laser(False)))
    if light:
        switches.append(("the light", lambda: esp.light("off")))
    for what, switch in switches:
        for attempt in (1, 2):
            try:
                await switch()
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    log.error("could not switch %s off: %s", what, exc)
                    _ui_log("E", f"could not switch {what} off — "
                                 f"it may still be ON: {exc}")


def _check_rig_can(actions: list[str], sweep: SweepPlan | None = None) -> None:
    """Refuse a plan the rig cannot light, before anything moves: a firmware
    without the lights or the laser would otherwise fail the first pose, and
    every pose after it. A plan with sweeps needs the laser, and the light it
    films them under."""
    features = model.rig_features
    have = list(features.get("lights") or [])
    wanted = {ACTION_LIGHT[a] for a in actions if a in ACTION_LIGHT}
    if sweep is not None and sweep.light != "off":
        wanted.add(sweep.light)
    missing = sorted(wanted - set(have))
    laser_use = ("takes laser photos" if ACTION_LASER in actions
                 else "films laser sweeps" if sweep is not None else None)
    wants_laser = laser_use is not None and not features.get("laser")
    if (missing or wants_laser) and not model.esp_online:
        raise RuntimeError(
            "the plan takes photos under the rig's lights or laser, and the rig is "
            "not connected — what it can light is not known yet")
    if missing:
        raise RuntimeError(
            f"the plan takes photos under the {' and '.join(missing)} light, but the "
            f"rig reports {'only ' + ', '.join(have) if have else 'no lights'} — "
            "remove those actions from the plan, or update the rig's firmware")
    if wants_laser:
        raise RuntimeError(
            f"the plan {laser_use}, but the rig reports no laser output — "
            "remove that from the plan, or update the rig's firmware")


async def _check_node_records() -> None:
    """Refuse a plan with sweeps before anything moves when the camera cannot
    film them: only a capture node that lists `record` in its capabilities
    does."""
    if not await camera_io.is_capture_node():
        raise RuntimeError(
            "the plan films laser sweeps, and only a capture node films them — the "
            "camera on camera_url is not one; switch the sweeps off")
    if await camera_io.record_capabilities() is None:
        why = await camera_io.record_refusal()
        raise RuntimeError(
            "the plan films laser sweeps, but the capture node does not record"
            + (f": {why} — switch the sweeps off" if why else
               " (no `record` in its /capabilities) — update its app, or switch the "
               "sweeps off"))


def _record_failed_point(
    point: ScanPathPoint, stage: str, exc: Exception,
) -> None:
    """Append one skipped point to the model's failed-points list (persisted
    as manifest ``failed_points`` on the next write)."""
    entry = {
        "index": point.index,
        "az_deg": point.az_deg,
        "el_deg": point.el_deg,
        "stage": stage,
        "error": str(exc)[:300] or type(exc).__name__,
        "timestamp": _now(),
    }
    model.update(scan_failed_points=[*model.scan_failed_points, entry])
    _ui_log("E", f"scan point {point.index} (az={point.az_deg:.1f} el={point.el_deg:.1f}) "
                 f"FAILED at {stage} after retries: {entry['error']} "
                 "— skipping the point, sweep continues")


def _ui_log(level: str, msg: str) -> None:
    """Mirror a scan line to the server log AND the UI LogPanel — a skipped
    point or an aborted sweep must be seen while it happens. Best-effort: a
    no-op without a running hub (unit tests). `level` ∈ {'I','W','E'}."""
    {"W": log.warning, "E": log.error}.get(level, log.info)(msg)
    try:
        from ws_hub import hub
        hub.emit_log({"level": level, "source": "api", "tag": "scan", "msg": msg})
    except Exception:  # noqa: BLE001
        pass


# ── laser sweeps between the stops (docs/SWEEP.md, "Scan with sweeps") ─────

#: How far the pose stream's azimuth lags the table — its ~10 Hz period, the
#: network, the `/spin/stop` round trip. A sweep stops the spin this long (at
#: its speed) before the target, unless the plan gives `lead_deg`.
_SWEEP_LATENCY_S = 0.15
#: A sweep that has not reached its target after the time it should take ×
#: factor + margin is stopped and recorded as failed; the scan goes on.
_SWEEP_TIMEOUT_FACTOR = 2.0
_SWEEP_TIMEOUT_MARGIN_S = 5.0
#: The first sweep finds which spin direction turns the azimuth up: the
#: reading has to move this far one way or the other.
_DIRECTION_PROBE_DEG = 0.5
#: How often a sweep reads the azimuth (`model.az`, fed by the pose stream).
_SWEEP_WATCH_S = 0.02
#: How often the node is asked for new files while the scan runs — also what
#: keeps its recording from closing for want of the server (60 s).
_SWEEP_FETCH_EVERY_S = 3.0
#: Transfers of one file in one pass (a damaged one is fetched again), and
#: passes over what is left once the recording is closed.
_SWEEP_FETCH_ATTEMPTS = 3
_SWEEP_FINAL_PASSES = 3
#: The longest wait for the server's log of the rig to take its last samples
#: and stop (a third of it while the server shuts down).
_RIG_LOG_STOP_S = 15.0
#: Tries of a record stop or close that got no answer, and the pause between
#: two of them and between two final fetch passes: long enough to ride out a
#: Wi-Fi drop of a second or two.
_RECORD_ATTEMPTS = 3
_RECORD_RETRY_PAUSE_S = 2.0

#: Set by `shutdown`: a run's teardown then does only what must not be left
#: undone — the rig still and dark, the recording closed, the photographs
#: stored — and leaves the sweep files not fetched yet on the capture node.
_shutting_down = False

#: The active scan's sweep record as of its last change: (scan_id, the
#: manifest's `sweep` block). Replaced whole, never changed in place — the
#: manifest is written from a worker thread.
_sweep_record: tuple[str, dict[str, Any]] | None = None


class _SweepTimeout(Exception):
    """A sweep did not reach its target in time."""


class _SweepStopped(Exception):
    """The scan was stopped during a sweep."""


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class _Turned:
    """How far the azimuth has turned since `start`, unwrapped: readings wrap
    at 360 (338 → 12 is +34), and the pose stream moves far less than half a
    turn between two of them."""

    def __init__(self, start: float) -> None:
        self._last = start
        self.deg = 0.0

    def feed(self, az: float) -> float:
        self.deg += _wrap180(az - self._last)
        self._last = az
        return self.deg


def _sweep_step_hz(speed_deg_s: float) -> int:
    """The AZ step rate that turns the table at `speed_deg_s`, from the steps
    per degree drive.py publishes (`model.axes`: the motor calibration's, the
    gear ratio's until there is one)."""
    axis = (model.axes or {}).get("az") or {}
    per_deg = float(axis.get("steps_per_deg") or AXES["az"].steps_per_deg_nominal)
    return max(1, round(speed_deg_s * per_deg))


def _rig_address() -> str:
    """The rig as the capture node is to reach it: the host the proxy talks to."""
    from esp_proxy import esp

    return urlparse(esp.base_url).netloc or model.esp_ip


def _ring_first(path: list[ScanPathPoint], stop: ScanPathPoint) -> ScanPathPoint:
    """The first stop of `stop`'s ring."""
    return next(p for p in path if p.el_deg == stop.el_deg)


async def _spin_stop_az() -> None:
    """Stop the AZ spin. Never raises — it runs in `finally` — but tries twice
    and says so in the UI log when it could not, because the table may still
    be turning (the lease running out stops it on the rig)."""
    from esp_proxy import esp

    for attempt in (1, 2):
        try:
            await esp.spin_stop("az")
            return
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                _ui_log("E", f"could not stop the AZ spin — the table may still be "
                             f"TURNING: {exc}")


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(1 << 20):
            digest.update(piece)
    return path.stat().st_size, digest.hexdigest()


def _commit_file(part: Path, dest: Path) -> None:
    """Give a fetched file its name durably: its bytes on the disk first, then
    the rename (and, on POSIX, the directory entry) — only after this may the
    node's copy go, or a power cut could leave a right-sized file of zeros."""
    with open(part, "r+b") as f:
        os.fsync(f.fileno())
    storage.replace_atomic(part, dest)
    if os.name == "posix":
        fd = os.open(dest.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class _SweepFiles:
    """Brings a recording's files from the capture node into the scan's
    `sweep/` folder: every few seconds while the scan runs, and again once the
    recording is closed. A file is kept only when its size and SHA-256 are the
    ones the node lists (a damaged transfer is fetched again, never stored),
    gets its name only once complete, and is deleted on the node only once it
    is stored here — a file the server could not bring stays on the node."""

    def __init__(self, rec_id: str, folder: Path, transfer: asyncio.Lock,
                 changed: Callable[[], Awaitable[None]]) -> None:
        self.rec_id = rec_id
        self.folder = folder
        self._transfer = transfer
        self._changed = changed
        #: name -> {name, size, sha256}, in the order stored.
        self.stored: dict[str, dict[str, Any]] = {}
        #: Listed by the node but not stored, as of the last pass.
        self.left: list[str] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._watch(), name="orbiter.sweep_files")

    async def _watch(self) -> None:
        quiet = False
        while not self._stop.is_set():
            try:
                await self.fetch()
                quiet = False
            except Exception as exc:  # noqa: BLE001 — tried again on the next pass
                if not quiet:
                    log.warning("sweep files of %s: %s — trying again", self.rec_id, exc)
                quiet = True
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), _SWEEP_FETCH_EVERY_S)

    async def halt(self, *, now: bool = False) -> None:
        """The background passes end: after the file under way, or at once
        (`now` — that file stays on the node for a later pass)."""
        self._stop.set()
        task = self._task
        if task is None or task.done():
            return
        if now:
            task.cancel()
        await asyncio.wait({task})

    async def finish(self) -> str | None:
        """After the close: the background passes end, the rest is fetched,
        in passes `_RECORD_RETRY_PAUSE_S` apart. Returns why the node could
        not be asked, None when it was."""
        await self.halt()
        error: str | None = None
        for attempt in range(1, _SWEEP_FINAL_PASSES + 1):
            if attempt > 1:
                await asyncio.sleep(_RECORD_RETRY_PAUSE_S)
            try:
                await self.fetch()
                error = None
            except Exception as exc:  # noqa: BLE001
                error = str(exc)[:300] or type(exc).__name__
                continue
            if not self.left:
                break
        return error

    async def fetch(self) -> None:
        """One pass: every file the node lists that is not here yet. Raises
        when the node cannot be asked what it holds. A background pass ends
        after the file under way once `halt` is called."""
        status = await camera_io.record_status(self.rec_id)
        background = asyncio.current_task() is self._task
        left: list[str] = []
        stored = False
        for entry in status.get("files") or []:
            if background and self._stop.is_set():
                break
            name = entry.get("name") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not SWEEP_FILE.fullmatch(name):
                log.warning("recording %s lists %r: not a sweep file, left alone",
                            self.rec_id, name)
                continue
            size, sha = entry.get("size"), entry.get("sha256")
            have = self.stored.get(name)
            if have is None:
                if not await self._bring(name, size, sha):
                    left.append(name)
                    continue
                stored = True
            elif (have["size"], have["sha256"]) != (size, sha):
                log.error("recording %s lists %s other than it was stored: the node's "
                          "copy is left alone", self.rec_id, name)
                continue
            # Here: the node may free it (again, when an earlier delete was lost).
            await camera_io.record_delete(self.rec_id, name)
        self.left = left
        if stored:
            await self._changed()

    async def _bring(self, name: str, size: Any, sha: Any) -> bool:
        if not isinstance(size, int) or not isinstance(sha, str):
            log.warning("recording %s lists %s without its size and sha256", self.rec_id, name)
            return False
        sha = sha.lower()
        self.folder.mkdir(parents=True, exist_ok=True)
        dest = self.folder / name
        if dest.exists():
            # Brought by an earlier pass whose delete on the node was lost.
            if await asyncio.to_thread(_file_digest, dest) == (size, sha):
                self.stored[name] = {"name": name, "size": size, "sha256": sha}
                return True
            log.error("sweep/%s on disk differs from the node's: kept as it is, the "
                      "node's copy left on the node", name)
            return False
        part = self.folder / f".{name}.part"
        for attempt in range(1, _SWEEP_FETCH_ATTEMPTS + 1):
            try:
                async with self._transfer:
                    got = await camera_io.record_fetch(self.rec_id, name, part)
            except camera_io.CameraError as exc:
                why = str(exc)
            except BaseException:
                # Cancelled mid-transfer: no partial file is left behind.
                with contextlib.suppress(OSError):
                    part.unlink()
                raise
            else:
                if got == (size, sha):
                    # Durable before the node is told it may free its copy.
                    await asyncio.to_thread(_commit_file, part, dest)
                    self.stored[name] = {"name": name, "size": size, "sha256": sha}
                    return True
                why = (f"{got[0]} bytes, sha256 {got[1][:12]}… where the node lists "
                       f"{size} bytes, {sha[:12]}…")
            with contextlib.suppress(OSError):
                part.unlink()
            log.warning("sweep file %s (attempt %d/%d): %s", name, attempt,
                        _SWEEP_FETCH_ATTEMPTS, why)
        return False


class _Film:
    """The capture node's recording of one scan's sweeps, and the sweeps.

    Opened before anything moves (`open`, so a node that will not film
    refuses the scan at no cost); `sweep` turns the table from one stop on to
    the next with the laser on while the node films; `end` closes the
    recording and brings the rest of its files. The scan's manifest gets the
    record (`record`) as it grows."""

    def __init__(self, rec_id: str, plan: SweepPlan) -> None:
        self.rec_id = rec_id
        self.plan = plan
        self.step_hz = _sweep_step_hz(plan.speed_deg_s)
        self.lead_deg = (plan.lead_deg if plan.lead_deg is not None
                         else plan.speed_deg_s * _SWEEP_LATENCY_S)
        self.camera: dict[str, Any] | None = None
        #: The node's figures of its own rig log (today's wire), or of its
        #: clock exchanges (a hosted node), as it last answered.
        self.rig: dict[str, Any] | None = None
        self.clock: dict[str, Any] | None = None
        #: The spin direction that turns the azimuth up: found by the first
        #: sweep, kept for the scan.
        self.direction: str | None = None
        self.segments: list[dict[str, Any]] = []
        self.closed: dict[str, Any] | None = None
        #: True from a `/record/start` until its `/record/stop` went through —
        #: no still is asked for meanwhile (the node would refuse it).
        self.filming = False
        self._spinning = False
        self.scan_id: str | None = None
        self.files: _SweepFiles | None = None
        #: The server's log of the rig's machine samples (`rig_log`), from
        #: `begin` to `end`; None when the rig has no pose log.
        self.rig_log: rig_log.RigLog | None = None
        #: What `rig_log.merge` wrote, for a node that leaves the samples to
        #: the server.
        self.rig_merge: dict[str, Any] | None = None
        #: Why the node could not be asked for the last files, if it could not.
        self.fetch_error: str | None = None
        self._ended = False
        #: The final fetch passes have run: `files.left` is what stays on the node.
        self._fetched = False

    @classmethod
    async def open(cls, plan: SweepPlan) -> "_Film":
        """Open a recording for the scan about to start. Raises RuntimeError
        with the node's reason when it will not film."""
        film = cls(f"scan-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}", plan)
        body: dict[str, Any] = {"chunk_s": plan.chunk_s, "fps": plan.fps,
                                "bitrate": plan.bitrate, "bitrate_mode": plan.bitrate_mode}
        if plan.exposure_ns is not None:
            body["exposure_ns"] = plan.exposure_ns
        if plan.iso is not None:
            body["iso"] = plan.iso
        try:
            answer = await camera_io.record_open(film.rec_id, _rig_address(), body)
        except camera_io.RecordError as exc:
            if exc.status is None:
                # The answer was lost, not refused: a recording left open on the
                # node would refuse the next scan's.
                await film.abandon()
            raise RuntimeError(f"the capture node will not film the sweeps: {exc}") from exc
        film.camera = answer.get("camera")
        film.rig = answer.get("rig")
        film.clock = answer.get("clock")
        log.info("recording %s open on the capture node (rig %s, %d step Hz, lead %.2f°)",
                 film.rec_id, _rig_address(), film.step_hz, film.lead_deg)
        return film

    async def abandon(self) -> None:
        """Close the recording of a scan that did not start. Never raises."""
        with contextlib.suppress(Exception):
            await camera_io.record_close(self.rec_id)

    def begin(self, scan_id: str, transfer: asyncio.Lock) -> None:
        """The scan runs: its manifest gets the record, its `sweep/` the
        files and the server's log of the rig's samples (unless the rig says
        it has no pose log)."""
        from esp_proxy import esp

        self.scan_id = scan_id
        folder = settings.scans_dir / scan_id / "sweep"
        self.files = _SweepFiles(self.rec_id, folder, transfer, self._files_stored)
        self.files.start()
        if esp.has_pose_log() is not False:
            self.rig_log = rig_log.RigLog(esp.base_url, folder)
            self.rig_log.start()
        self._publish()

    def record(self) -> dict[str, Any]:
        """The manifest's `sweep` block."""
        return {
            "rec_id": self.rec_id,
            "plan": self.plan.model_dump(mode="json"),
            "step_hz": self.step_hz,
            "lead_deg": round(self.lead_deg, 3),
            "camera": self.camera,
            "rig": self.rig,
            "clock": self.clock,
            "direction": self.direction,
            "segments": [dict(s) for s in self.segments],
            "files": [dict(f) for f in (self.files.stored.values() if self.files else ())],
            "closed": self.closed,
            "left_on_node": list(self.files.left) if self.files and self._fetched else [],
            "fetch_error": self.fetch_error,
            "rig_log": self.rig_log.figures() if self.rig_log is not None else None,
            "rig_merge": self.rig_merge,
        }

    def _publish(self) -> None:
        global _sweep_record
        if self.scan_id is not None:
            _sweep_record = (self.scan_id, self.record())

    async def _files_stored(self) -> None:
        self._publish()
        await _persist_capture_now()

    @property
    def _lit(self) -> bool:
        """Whether the sweeps switch a rig light on (it is switched off after each)."""
        return self.plan.light != "off" and bool(model.rig_features.get("lights"))

    # ── one sweep ──

    async def sweep(self, src: ScanPathPoint, dst: ScanPathPoint | None,
                    ring_first: ScanPathPoint | None) -> None:
        """Turn the table from stop `src` on to stop `dst` with the laser on
        while the node films, at `src`'s elevation. A sweep that leaves the
        ring (`ring_first` given) goes on at least to that ring's first stop
        + 360°, so the ring is closed; `dst` None is the closing sweep after
        the last stop. Never raises but for a cancellation: a failed sweep is
        recorded and only loses laser data; the rig is left with the spin
        stopped, the film stopped, the laser and the sweep's light off."""
        planned = (dst.az_deg - src.az_deg) % 360.0 if dst is not None else 0.0
        if ring_first is not None:
            planned = max(planned, ring_first.az_deg + 360.0 - src.az_deg)
        start = model.az
        turned = _Turned(start)
        target = _wrap180(src.az_deg - start) + planned   # from `start`, unwrapped
        travel = target - self.lead_deg
        if travel <= 0:
            return
        to = dst if dst is not None else ring_first
        segment: dict[str, Any] = {
            "from": src.index, "to": to.index if to is not None else None,
            "el_deg": src.el_deg, "az_from_deg": round(start, 3),
            "az_to_deg": round(start + target, 3), "started": _now(),
        }
        deadline = (asyncio.get_running_loop().time() + _SWEEP_TIMEOUT_MARGIN_S
                    + _SWEEP_TIMEOUT_FACTOR * travel / self.plan.speed_deg_s)
        outcome, error = "done", None
        model.update(scan_action="sweep")
        try:
            await self._film_turn(turned, travel, deadline)
        except _SweepTimeout as exc:
            outcome, error = "timeout", str(exc)
        except _SweepStopped:
            outcome = "stopped"
        except asyncio.CancelledError:
            outcome = "stopped"
            raise
        except Exception as exc:  # noqa: BLE001 — the sweep fails, the scan goes on
            outcome, error = ("stopped" if _abort.is_set() else "failed"), str(exc)
        finally:
            # Shielded: this also runs when the scan task itself is cancelled.
            await asyncio.shield(self._halt())
            model.update(scan_action=None)
            segment.update(turned_deg=round(turned.feed(model.az), 3), ended=_now(),
                           outcome=outcome, direction=self.direction)
            if error:
                segment["error"] = error[:300]
            self.segments.append(segment)
            self._publish()
        if outcome in ("timeout", "failed"):
            _ui_log("E", f"sweep from point {src.index} {outcome}: {error} — its laser "
                         "data is lost, the scan goes on")
        await _persist_capture_now()

    async def _film_turn(self, turned: _Turned, travel: float, deadline: float) -> None:
        """Light, laser, film, spin until the azimuth has turned `travel`."""
        from esp_proxy import esp

        if model.rig_features.get("lights"):
            await esp.light(self.plan.light)
        await esp.laser(True)
        try:
            await camera_io.record_start(self.rec_id)
        except camera_io.RecordError as exc:
            self.filming = exc.status is None    # unanswered: it may have started
            raise
        self.filming = True
        direction = self.direction or "cw"
        self._spinning = True
        await esp.spin("az", direction, self.step_hz)
        if self.direction is None:
            moved = await self._watch(turned, lambda deg: abs(deg) >= _DIRECTION_PROBE_DEG,
                                      deadline, "to turn at all")
            if moved < 0:
                await esp.spin_stop("az")
                direction = "ccw" if direction == "cw" else "cw"
                await esp.spin("az", direction, self.step_hz)
            self.direction = direction
            _ui_log("I", f"sweep: the azimuth turns up with spin dir={direction}")
        await self._watch(turned, lambda deg: deg >= travel, deadline, f"to turn {travel:.1f}°")
        await esp.spin_stop("az")
        self._spinning = False

    async def _watch(self, turned: _Turned, done: Callable[[float], bool],
                     deadline: float, what: str) -> float:
        loop = asyncio.get_running_loop()
        while True:
            deg = turned.feed(model.az)
            if done(deg):
                return deg
            if _abort.is_set():
                raise _SweepStopped()
            if loop.time() >= deadline:
                raise _SweepTimeout(f"the table did not manage {what} in time "
                                    f"(turned {deg:.1f}°)")
            await asyncio.sleep(_SWEEP_WATCH_S)

    async def _halt(self) -> None:
        """Spin stopped, film stopped, laser and the sweep's light off — in
        that order. A film stop that got no answer is tried again once the rig
        is dark, `_RECORD_RETRY_PAUSE_S` apart. Never raises."""
        await self._stop_spin()
        await self._stop_film(1)
        await _rig_outputs_off(light=self._lit, laser=True)
        if self.filming:
            await asyncio.sleep(_RECORD_RETRY_PAUSE_S)
            await self._stop_film(_RECORD_ATTEMPTS - 1)
            if self.filming:
                _ui_log("E", "the capture node did not answer the stop of its film — it "
                             "may still be filming, and no photo is taken while it may")

    async def _stop_spin(self) -> None:
        if self._spinning:
            await _spin_stop_az()
            self._spinning = False

    async def _stop_film(self, attempts: int) -> None:
        """`POST /record/stop`, tried `attempts` times `_RECORD_RETRY_PAUSE_S`
        apart while it gets no answer. Never raises."""
        for attempt in range(1, attempts + 1):
            if not self.filming:
                return
            if attempt > 1:
                await asyncio.sleep(_RECORD_RETRY_PAUSE_S)
            try:
                await camera_io.record_stop(self.rec_id)
            except Exception as exc:  # noqa: BLE001
                if not (isinstance(exc, camera_io.RecordError) and exc.status is not None):
                    log.warning("record stop (attempt %d/%d): %s", attempt, attempts, exc)
                    continue
                # Answered: whatever it says, that recording is not filming.
                log.warning("%s", exc)
            self.filming = False

    # ── the end ──

    async def end(self) -> None:
        """However the scan ends: the table stopped and the recording closed
        (which stops the film), the background fetching ended, the server's
        log of the rig stopped. (The light and the laser are switched off
        after each sweep, and once more by the run's own teardown.) The rest
        of the files: `fetch_rest`, once the photographs are stored.
        Idempotent."""
        if self._ended:
            return
        self._ended = True
        await asyncio.shield(self._still_and_close())
        if self.rig_log is not None:
            # After the close: the samples of the film's last moments too.
            await asyncio.shield(asyncio.to_thread(
                self.rig_log.stop, _RIG_LOG_STOP_S / (3 if _shutting_down else 1)))
        if self.files is not None:
            # Shutting down: the file under way is dropped, not waited for.
            await self.files.halt(now=_shutting_down)
        self._publish()

    async def fetch_rest(self) -> None:
        """The files the node still holds, after the close — not while the
        server is shutting down: they stay on the node then."""
        if self.files is None:
            return
        if _shutting_down:
            self.fetch_error = ("the server was shutting down: the files not fetched yet "
                                "stay on the capture node")
            _ui_log("W", f"recording {self.rec_id}: {self.fetch_error}")
        else:
            error = self.fetch_error = await self.files.finish()
            self._fetched = True
            if error is not None:
                _ui_log("E", f"the sweep files of {self.rec_id} could not all be fetched: "
                             f"{error} — they stay on the capture node")
            elif self.files.left:
                _ui_log("E", f"{len(self.files.left)} sweep file(s) of {self.rec_id} did not "
                             "arrive intact — they stay on the capture node")
            await self._merge_rig_log()
        self._publish()
        await _persist_capture_now()

    async def _merge_rig_log(self) -> None:
        """A node that logs only its clock exchanges (`clock_NNNN.jsonl`)
        leaves the rig's samples to the server: the two are joined into
        `rig_NNNN.jsonl`, the layout processing reads. A node that logs the
        rig itself (`rig_NNNN.jsonl`) keeps its log as it is, and the
        server's stays beside it. Never raises."""
        files = self.files
        if files is None:
            return
        clocks = [n for n in files.stored if n.startswith("clock_")]
        if not clocks or any(n.startswith("rig_") for n in files.stored):
            return
        if self.rig_log is not None and self.rig_log.running:
            # Its file is not named yet: a join now would write the exchanges alone,
            # and a later one is refused once rig files exist.
            self.rig_merge = {"files": [], "error": "the server's rig log had not stopped"}
            _ui_log("E", f"recording {self.rec_id}: the server's rig log had not stopped, so "
                         "the clock exchanges were not joined — run `python -m "
                         "orbiter_server.rig_log merge <scan folder>` once it has")
            return
        server_log = self.rig_log.file if self.rig_log is not None else None
        try:
            self.rig_merge = await asyncio.to_thread(rig_log.merge, files.folder, clocks,
                                                     server_log)
        except Exception as exc:  # noqa: BLE001 — the files stay as fetched
            log.exception("rig log of %s: merge failed", self.rec_id)
            self.rig_merge = {"files": [], "error": f"{type(exc).__name__}: {exc}"[:300]}
        if self.rig_merge.get("error"):
            _ui_log("E", f"recording {self.rec_id}: the rig's samples and the node's clock "
                         f"exchanges were not joined: {self.rig_merge['error']}")
        elif not self.rig_merge.get("samples"):
            _ui_log("E", f"recording {self.rec_id}: the server logged no sample of the rig — "
                         "the sweeps have no machine angles")

    async def _still_and_close(self) -> None:
        """The spin stopped, then `POST /record/close` — tried
        `_RECORD_ATTEMPTS` times `_RECORD_RETRY_PAUSE_S` apart while it gets
        no answer (or a 5xx). Never raises; a recording that could not be
        closed is in the manifest (`closed.error`) and told to the operator —
        the node closes it itself after 60 s without the server."""
        await self._stop_spin()
        error: Exception | None = None
        for attempt in range(1, _RECORD_ATTEMPTS + 1):
            if attempt > 1:
                await asyncio.sleep(_RECORD_RETRY_PAUSE_S)
            try:
                answer = await camera_io.record_close(self.rec_id)
            except Exception as exc:  # noqa: BLE001
                error = exc
                log.warning("record close (attempt %d/%d): %s", attempt, _RECORD_ATTEMPTS, exc)
                if isinstance(exc, camera_io.RecordError) and exc.status is not None \
                        and exc.status < 500:
                    break                    # refused: asking again changes nothing
                continue
            self.filming = False
            # The node's final word: the camera block, the rig log's statistics.
            self.camera = answer.get("camera") or self.camera
            self.rig = answer.get("rig") or self.rig
            self.clock = answer.get("clock") or self.clock
            self.closed = {k: answer.get(k) for k in (
                "state", "outcome", "reason", "frames", "chunks", "physical_ids", "error")}
            return
        self.closed = {"error": str(error)[:300]}
        _ui_log("E", f"recording {self.rec_id} could not be closed: {error} — the capture "
                     "node closes it itself after 60 s without the server; until then it "
                     "may still be filming")


# ── how the camera sits today (camera_seat.py) ──────────────────────────────


async def _seat_camera(scan_id: str, path: list[ScanPathPoint]) -> None:
    """Photograph the platform's tiles and take the camera's mount for this
    scan from them (`model.scan_camera_seat`, the manifest's `camera_seat`).

    Only on a rig calibrated on its tiles. Whatever goes wrong with the
    photograph leaves the calibration's mount and the scan goes on, saying so;
    one that shows another rig than the calibration's ends the scan here,
    before its first point (`camera_seat.RigChanged`). A scan stopped on the
    way moves and lights nothing more."""
    rig = calibration.rig_model()
    if rig is None or not model.calib_map or _abort.is_set():
        return
    _ui_log("I", "camera seat: photographing the platform's tiles before the first stop")
    stop = calibration.Stop(camera_seat.AZ_DEG,
                            camera_seat.elevation([p.el_deg for p in path]), approach=True)
    changed: camera_seat.RigChanged | None = None
    photo: bytes | None = None
    try:
        for az, el in calibration.way_to(stop):
            await _with_retries("move to the photograph of the tiles",
                                lambda az=az, el=el: esp_move(az, el))
            if _abort.is_set():
                return
        await asyncio.sleep(settings.scan_move_settle_s)
        if _abort.is_set():
            return
        if await camera_io.is_capture_node():     # tries a photograph again by itself
            seen = await _look_at_tiles(rig)
        else:
            seen = await _with_retries("photograph of the tiles", lambda: _look_at_tiles(rig))
        photo = seen.photo
        seat = await asyncio.to_thread(camera_seat.judge, rig, seen)
    except camera_seat.RigChanged as exc:
        seat, changed = exc.record, exc
    except Exception as exc:  # noqa: BLE001 — the scan does without
        if _abort.is_set():
            return
        log.warning("camera seat: no mount from the tiles", exc_info=True)
        seat = camera_seat.no_seat(str(exc) or type(exc).__name__)
    model.update(scan_camera_seat=seat)
    await _persist_capture_now()
    if photo is not None:
        try:
            await asyncio.to_thread(
                (settings.scans_dir / scan_id / camera_seat.PHOTO_NAME).write_bytes, photo)
        except OSError as exc:
            _ui_log("W", f"camera seat: its photograph was not saved: {exc}")
    if changed is not None:
        raise RuntimeError(f"{changed} — calibrate again, or Reset calibration in Machine "
                           "config, before scanning") from changed
    if seat["mount"] is None:
        _ui_log("W", f"camera seat: {seat['reason']} — the scan's poses use the "
                     "calibration's mount")
    elif seat.get("warning"):
        _ui_log("W", f"camera seat: {seat['warning']}")
    else:
        _ui_log("I", f"camera seat: {seat['moved_mm']:.2f} mm and {seat['moved_deg']:.2f}° from "
                     f"the calibration's, from {seat['tiles']} tiles — taken up for this scan")
    if _abort.is_set():
        return
    # The photograph was taken above the first ring. Go under it, so that the
    # arm comes to it from below, as it does to the rings after it in a plan
    # that goes up and did in the calibration: play leaves it a little elsewhere
    # from the other side. (As far under as the travel allows, and in elevation
    # only: short of the first azimuth lies the encoder's seam.)
    _az, under = calibration.way_to(
        calibration.Stop(path[0].az_deg, path[0].el_deg, approach=True))[0]
    try:
        await esp_move(path[0].az_deg, under)
    except Exception as exc:  # noqa: BLE001 — the move to the stop itself tries again
        _ui_log("W", f"the move under the first ring failed: {exc}")


async def _look_at_tiles(rig: Any) -> calibration.Look:
    """The photograph of the tiles where the rig stands: under the neutral
    light, as the calibration took its own, unless a light is on already. (A
    laser left on by hand stays on: its line hides nothing of a tile.)"""
    from esp_proxy import esp

    lights = model.rig_features.get("lights") or []
    switch = "neutral" in lights and model.light in (None, "off")
    try:
        if switch:
            await esp.light("neutral")
            await asyncio.sleep(settings.scan_light_settle_s)
        return await calibration.look(rig)
    finally:
        if switch:
            # Shielded: this also runs when the scan task itself is cancelled.
            await asyncio.shield(_rig_outputs_off(light=True, laser=False))


async def _run_discrete(scan_id: str, plan: DiscretePlan, film: _Film | None = None) -> None:
    """Discrete loop: ring-grid points × per-point actions.

    Transient camera/ESP failures retry (`_with_retries`); a point that
    still fails is recorded in `failed_points` and SKIPPED — one hiccup must
    not discard the rest of a 30-minute sweep. Only
    `_MAX_CONSECUTIVE_FAILED_POINTS` failures in a row abort the scan.

    With `plan.sweep` every move between two stops is a laser sweep filmed
    on `film`, the recording `start_scan` opened (opened here when not
    given); it is closed and its files brought in however the scan ends."""
    path = plan_scan_path(
        plan.el_start_deg, plan.el_max_deg, plan.el_steps, plan.az_step_deg,
    )
    actions: list[str] = list(plan.actions) or ["photo"]
    captures: list[dict[str, Any]] = []
    stores = _StoreQueue(scan_id, captures)
    log.info("discrete scan %s started — %d points × %d actions%s",
             scan_id, len(path), len(actions), " with sweeps" if plan.sweep else "")
    if plan.sweep is not None or any(a in ACTION_LIGHT or a == ACTION_LASER for a in actions):
        # A plan that lights its own photos starts from a dark rig: whatever
        # light or laser was left on by hand would otherwise be in the first
        # pose's plain photos and in no later ones (a lit action ends with the
        # light off), and a laser left on would be in every lit photo.
        features = model.rig_features
        await _rig_outputs_off(light=bool(features.get("lights")),
                               laser=bool(features.get("laser")))
    try:
        if plan.sweep is not None:
            if film is None:
                film = await _Film.open(plan.sweep)
            # One big transfer at a time: the sweep files queue with the photos.
            film.begin(scan_id, stores._transfer)
        await _seat_camera(scan_id, path)
        _begin_live_cloud(actions)
        await _sweep(scan_id, path, actions, stores, film)
    finally:
        if film is not None:
            await film.end()
        # Photos already taken still get stored, also after an abort or a
        # failure — they are on the phone or in memory, not yet in the pool.
        # Before the rest of the sweep files: those keep on the node, and a
        # server shutting down has time for the photos only.
        await stores.drain()
        if film is not None:
            await film.fetch_rest()


async def _sweep(
    scan_id: str,
    path: list[ScanPathPoint],
    actions: list[str],
    stores: _StoreQueue,
    film: _Film | None = None,
) -> None:
    """The move → take loop of `_run_discrete`; stores run in ``stores``.

    With a `film`, the rig arrives at each stop from the one before it (on
    the same ring or the ring before) by a sweep, and the last stop is
    followed by a sweep that closes its ring. A stop the rig did not reach is
    left by a plain move."""
    next_index = 0
    consecutive_failed = 0
    #: The stop the rig stands on — where the next sweep starts.
    at: ScanPathPoint | None = None
    for point in path:
        if _abort.is_set():
            log.info("scan %s aborted at point %d/%d",
                     scan_id, point.index, len(path))
            break

        if film is not None and at is not None:
            leaving = at.el_deg != point.el_deg
            await film.sweep(at, point, _ring_first(path, at) if leaving else None)
            if _abort.is_set():
                log.info("scan %s aborted at point %d/%d", scan_id, point.index, len(path))
                break
        at = None

        try:
            await _with_retries(
                f"move to az={point.az_deg:.1f} el={point.el_deg:.1f}",
                lambda p=point: esp_move(p.az_deg, p.el_deg),
            )
        except Exception as exc:  # noqa: BLE001 — point failure, not scan failure
            _record_failed_point(point, "move", exc)
            await _persist_capture_now()
            consecutive_failed += 1
            if consecutive_failed >= _MAX_CONSECUTIVE_FAILED_POINTS:
                raise RuntimeError(
                    f"{consecutive_failed} consecutive points failed — "
                    "rig looks down, aborting the scan"
                ) from exc
            continue
        at = point

        # Let the arm come to rest before the first photo, and let the pose
        # stream report where it rested — the capture records the live
        # encoder angles (see ORBITER_SCAN_MOVE_SETTLE_S in config.py).
        await asyncio.sleep(settings.scan_move_settle_s)

        # Stills are taken between the sweeps, never while the node films.
        point_ok = not (film is not None and film.filming)
        if not point_ok:
            _record_failed_point(point, "photos", RuntimeError(
                "the capture node did not answer the stop of its film"))
            await _persist_capture_now()
        for action in (actions if point_ok else ()):
            if _abort.is_set():
                break
            index = next_index
            try:
                taken = await _with_retries(
                    f"capture {action} @ point {point.index}",
                    _shot_attempts(
                        f"{scan_id}-{index:04d}",
                        lambda shot_id, p=point, a=action, i=index:
                            _take_with_action(scan_id, i, p.az_deg, p.el_deg, a, shot_id),
                    ),
                )
            except Exception as exc:  # noqa: BLE001 — skip this point's action
                _record_failed_point(point, action, exc)
                await _persist_capture_now()
                point_ok = False
                break
            next_index += 1
            # The rig moves on now; the photo reaches the pool in the background.
            await stores.add(point, action, taken)

        if point_ok:
            consecutive_failed = 0
        else:
            consecutive_failed += 1
            if consecutive_failed >= _MAX_CONSECUTIVE_FAILED_POINTS:
                raise RuntimeError(
                    f"{consecutive_failed} consecutive points failed — "
                    "rig looks down, aborting the scan"
                )

    if film is not None and at is not None and not _abort.is_set():
        # The last ring is closed too: on to its first stop + 360°.
        await film.sweep(at, None, _ring_first(path, at))


async def _run_motion_plan(scan_id: str, plan: MotionPlan, film: _Film | None = None) -> None:
    """Outer scan-runner: hold the scan lock, run the discrete sweep, ensure a
    final manifest save + hardware idle state on exit. `film` is the
    recording `start_scan` opened for a plan with sweeps."""
    from esp_proxy import esp

    try:
        async with _scan_lock:
            model.update(scan_running=True)
            log.info("scan %s started", scan_id)
            try:
                await _run_discrete(scan_id, plan.discrete, film=film)
            except Exception as exc:  # noqa: BLE001
                log.exception("scan %s failed", scan_id)
                _ui_log("E", f"scan {scan_id} aborted: {exc}")
            finally:
                model.update(scan_running=False)
                # Belt-and-braces: make sure the torch is off when the loop returns.
                try:
                    await camera_io.set_torch(False)
                except Exception:  # noqa: BLE001
                    log.debug("torch-off teardown failed", exc_info=True)
                # …the table, if a sweep left it turning…
                sweep = plan.discrete.sweep
                if sweep is not None and model.spinning_az:
                    await asyncio.shield(_spin_stop_az())
                # …and the rig's light and laser, if this plan used them (a
                # plan that did not leaves the operator's lighting alone).
                used = plan.discrete.actions
                lit = (any(a in ACTION_LIGHT for a in used)
                       or (sweep is not None and sweep.light != "off"))
                lasered = ACTION_LASER in used or sweep is not None
                if lit or lasered:
                    await asyncio.shield(_rig_outputs_off(light=lit, laser=lasered))
                model.update(scan_action=None)
                await save_active_scan()
                log.info("scan %s finished", scan_id)
    finally:
        scanlab.end(scan_id)
        # The control lease `start_scan` took for this run — given back
        # however the run ends.
        await asyncio.shield(esp.release())


async def start_scan() -> dict[str, Any]:
    """Validate the MotionPlanner, open a fresh active scan, launch the loop.
    Raises with a human-readable message if anything's off."""
    global _scan_task, _shutting_down
    if _scan_lock.locked():
        raise RuntimeError("a scan is already running")
    _shutting_down = False
    if model.calibration_running:
        raise RuntimeError("a geometry calibration is running")
    if model.calibration_status == "stale":
        # Its mount transform still drives every capture pose; scanning with it
        # would record poses for a rig that is not on the bench.
        raise RuntimeError(
            f"the geometry calibration no longer matches the rig "
            f"({model.calibration_stale_reason}) — recalibrate, or Reset "
            "calibration in Machine config, before scanning"
        )

    try:
        plan = MotionPlan.model_validate(model.motion_plan)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"motion_plan is invalid: {exc}") from exc

    if not plan.discrete.actions:
        raise RuntimeError("no capture actions selected in the discrete plan")
    check = plan_scan_path(
        plan.discrete.el_start_deg, plan.discrete.el_max_deg,
        plan.discrete.el_steps, plan.discrete.az_step_deg,
    )
    if not check:
        raise RuntimeError("discrete plan is empty — check params")
    sweep = plan.discrete.sweep
    _check_rig_can(list(plan.discrete.actions), sweep)

    await camera_io.require_ready()
    if sweep is not None:
        await _check_node_records()

    # The sweep drives the rig for a long time: hold its control lease, and
    # stop the sweep if another client takes the rig over. Raises EspHeld —
    # before a scan is opened — when someone else is driving now.
    from esp_proxy import esp

    _abort.clear()
    await esp.acquire_run_lease(on_lost=_abort.set)
    film: _Film | None = None
    try:
        if sweep is not None:
            # Before anything moves and before a scan is opened: a node that
            # will not film refuses here, with its reason, at no cost.
            film = await _Film.open(sweep)
        info = await new_active_scan(machine_captured=True)
        scan_id = info["scan_id"]
        scanlab.begin(scan_id)
        _scan_task = asyncio.create_task(_run_motion_plan(scan_id, plan, film))
    except BaseException:
        if film is not None:
            await asyncio.shield(film.abandon())
        await esp.release()   # no run to give it back later
        raise
    return {"scan_id": scan_id, "total": info["total"], "mode": plan.mode}


async def esp_move(az: float, el: float) -> None:
    """Move the rig — imported lazily so this module has no esp_proxy cycle."""
    from esp_proxy import esp

    await esp.move_and_await(azimuth_deg=az, elevation_deg=el)


def stop_scan() -> dict[str, Any]:
    """Request the running scan to abort at the next iteration."""
    _abort.set()
    return {"stopping": _scan_lock.locked()}


async def shutdown(timeout_s: float = 15.0) -> None:
    """The server is stopping: end a running scan first, while the link to
    the rig is still open. The scan's own teardown — the light and the laser
    off, the manifest saved, the control lease released — needs that link;
    left to the event loop's shutdown it would run after the proxy closed and
    could leave a light or the laser on. In the time it has, the teardown
    closes a recording and stores the photographs taken; sweep files not
    fetched yet stay on the capture node (`_shutting_down`)."""
    global _shutting_down
    task = _scan_task
    if task is None or task.done():
        return
    _shutting_down = True
    _abort.set()
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout_s)
    except (asyncio.CancelledError, asyncio.TimeoutError):
        pass
    except Exception:  # noqa: BLE001 — the run's failure is its own, logged there
        log.exception("the scan ended with an error during shutdown")


async def take_shot() -> dict[str, Any]:
    """Capture one photo at the current pose. Opens a manual active scan if
    none exists. Refuses while an automated scan is running."""
    if _scan_lock.locked():
        raise RuntimeError("cannot take a manual shot during a scan")
    async with _scan_lock:
        if not model.current_scan_id:
            await new_active_scan(machine_captured=False)
        scan_id = model.current_scan_id
        captures = list(model.captures)
        capture = await _capture_at(scan_id, len(captures), None, None)
        captures.append(capture)
        model.update(captures=captures)
        # Write-through: durable immediately (same policy as the scan loop).
        await _persist_capture_now()
        return {"scan_id": scan_id, "capture_id": capture["capture_id"]}
