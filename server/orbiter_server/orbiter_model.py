"""Authoritative in-memory model state — the server owns it (Viser-pattern).

`ModelState` holds everything the frontend zustand stores used to hold:
  * live machine state (az/el/motion + firmware encoder zero) — fed by `esp_proxy`,
  * rig build parameters (arm/camera/EL/AZ kinematic offsets) persisted to
    `data/orbiter_state.json`,
  * scan parameters + render preferences.

Mutations go through `update(**patch)`, which persists the config-like fields
and fans the patch out to subscribers (the WebSocket hub).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

from config import settings
from drive import AXES, axes_info
from encoder_init import el_zero_set
from markermap.core import arm_correction_table

log = logging.getLogger("orbiter.model")

# Fields that survive a restart (the former localStorage keys). Live machine
# fields are NOT persisted — they are re-read from the device on startup.
PERSISTED_FIELDS: frozenset[str] = frozenset({
    "arm_radius_mm", "camera_offset_mm", "base_height_mm",
    "camera_tilt_deg", "camera_pan_deg", "turntable_axis",
    "el_kinematic_offset_deg", "az_kinematic_offset_deg",
    "camera_preset", "camera_url", "esp_ip", "esp_autodiscover",
    # camera intrinsics (solved by the calibration) and the image size they
    # are for
    "camera_fx", "camera_fy", "camera_cx", "camera_cy", "camera_distortion",
    "calib_image_size",
    # The landmark groups printed and stuck on (the tile map's input), and
    # which of them the rig is calibrated on.
    "landmark_groups", "calib_group",
    # Set True once a geometry calibration has been applied; the UI keys a
    # "not calibrated" warning off it. `calib_rig_id` records which mechanics
    # (rig GLB) it was solved on, `calib_encoder_zero` with which encoder
    # zeros, `calib_landmarks` with which tiles; `calib_map` is the tile map
    # itself and `calib_map_world` its placement; `calib_report` is the
    # solver's account of the run.
    "calibrated", "calib_extrinsic", "calib_map_world", "calib_map", "calib_landmarks",
    "calib_report", "calib_rig_id", "calib_encoder_zero", "calib_motor_cal",
    # Whether the EL encoder zero has been set (see encoder_init.py).
    "encoder_zero_initialized",
    # EL-axis tilt solved by the calibration.
    "rocker_correction",
    # AZ-encoder harmonics [h0, h1, h2, h3] (deg) solved by the calibration.
    "az_encoder_correction",
    # EL encoder scale k (el_true = k·el) solved by the calibration.
    "el_encoder_scale",
    # What the arm does beside turning about its hinge, as the calibration
    # measured it.
    "arm_correction",
    "motion_plan",
    # Binocular pair config — the per-run baseline the operator sets in the
    # Stereo tab (which camera is left/right, per-eye flips + rotation).
    "stereo_rig",
    # Per-axis closed-loop top step rate (Hz) — the UI speed knobs.
    "move_hz_max_az", "move_hz_max_el",
    "show_axes", "scan_preview", "hide_back_facing", "mirror_photo_on_frustum",
    # The laser plane in the camera frame, solved from a scan's laser stills
    # (live_cloud.py) and kept for the scans after it.
    "laser_plane_camera",
})


# What a geometry calibration writes (calibration.apply) and so what
# `reset_calibration` puts back to the defaults. `arm_radius_mm = 0` means
# "use the CAD arm" (scene_graph.effective_arm_radius).
CALIBRATION_FIELDS: tuple[str, ...] = (
    "calibrated", "calib_rig_id", "calib_encoder_zero", "calib_motor_cal",
    "calib_extrinsic", "calib_map_world", "calib_map", "calib_landmarks",
    "calib_report", "calib_last_run",
    "rocker_correction", "az_encoder_correction", "el_encoder_scale", "arm_correction",
    "calib_test_msg",
    "arm_radius_mm", "camera_offset_mm", "camera_tilt_deg", "camera_pan_deg",
    "turntable_axis",
)


# Inputs of the derived fields (`ModelState._derived`).
_DERIVED_FROM: frozenset[str] = frozenset({
    "calibrated", "calib_rig_id", "rig_id", "encoder_zero", "calib_encoder_zero",
    "motor_cal", "calib_motor_cal",
    "calib_map", "calib_map_world", "calib_extrinsic", "calib_landmarks",
    "landmark_groups", "calib_group",
})


def _default_landmark_groups() -> list[dict[str, Any]]:
    """The tiles on the Orbiter's platform, as the documented example: seven
    ChArUco 3x3 tiles P1..P7 of DICT_5X5_100, ids 70-97 (tile Pn owns ids
    70+4(n-1) .. 73+4(n-1)). The sheet was designed with 24 mm squares and
    17.76 mm markers and came out of the printer at 94 % — its 100 mm bar
    measures 94 mm — so the sizes on the paper are 22.56 mm and 16.694 mm.

    A group is entered as designed plus the print scale: `square_mm` and
    `marker_mm` are the sheet's nominal sizes, `print_scale` is what the
    ruler says the printer made of them. Never re-enter the sizes for a
    print that came out small: measure the bar and set the scale."""
    return [{
        "name": "platform", "kind": "tile", "dictionary": "DICT_5X5_100",
        "id_first": 70, "id_last": 97, "squares": [3, 3],
        "square_mm": 24.0, "marker_mm": 17.76, "print_scale": 0.94, "prefix": "P",
    }]


def landmark_key(group: dict[str, Any] | None) -> dict[str, Any] | None:
    """What of a landmark group a tile map depends on, at the sizes on the
    paper: a calibration solved with other values describes other tiles."""
    if not isinstance(group, dict):
        return None
    try:
        scale = float(group.get("print_scale", 1.0))
        return {
            "name": str(group["name"]), "kind": str(group.get("kind", "tile")),
            "dictionary": str(group["dictionary"]),
            "id_first": int(group["id_first"]), "id_last": int(group["id_last"]),
            "squares": [int(v) for v in group.get("squares", (3, 3))],
            "square_mm": round(float(group.get("square_mm", 0.0)) * scale, 4),
            "marker_mm": round(float(group["marker_mm"]) * scale, 4),
            "prefix": str(group.get("prefix", "")),
        }
    except (KeyError, TypeError, ValueError):
        return None


def motor_signature(motor_cal: dict[str, Any] | None) -> dict[str, Any] | None:
    """What of the firmware's motor calibration shapes the angles it reports
    (it runs every reading through it): per axis the steps/° of the result
    and whether its deviation profile is applied. None when unknown."""
    if not motor_cal:
        return None
    return {
        axis: {
            "steps_per_deg": round(float((motor_cal.get(axis) or {}).get("steps_per_deg") or 0.0), 3),
            "compensation": (motor_cal.get(axis) or {}).get("compensation"),
        }
        for axis in ("az", "el")
    }


def _default_motion_plan() -> dict[str, Any]:
    """Defaults match `models.MotionPlan` — kept inline so this module
    doesn't import models.py (avoids a circular import via commands.py)."""
    return {
        "mode": "discrete",
        "discrete": {
            "el_start_deg": 0.0,
            "el_max_deg": 60.0,
            "el_steps": 4,
            "az_step_deg": 20.0,
            "actions": ["photo"],
        },
    }


#: One eye's orientation policy. `quarter_turns_cw` is 0..3; flips are applied
#: in the sensor frame BEFORE the rotation. See `commands._cmd_set_stereo_rig`
#: for the authoritative ordering contract.
_DEFAULT_EYE: dict[str, Any] = {
    "camera_id": "",
    "quarter_turns_cw": 0,
    "flip_h": False,
    "flip_v": False,
}


def _default_stereo_rig() -> dict[str, Any]:
    """Defaults for the binocular camserver pair (see `stereo_proxy.py`).

    `camera_id` starts empty on purpose: the ids camserver reports (`cam2`,
    `cam5`, ...) follow /dev/videoN enumeration order and say nothing about
    which lens is physically on the left. The UI seeds the selects from the
    upstream camera list but writes nothing until the operator applies.
    """
    return {
        "host": "http://192.168.0.222:8088",
        "token": "",
        "left":  dict(_DEFAULT_EYE),
        "right": dict(_DEFAULT_EYE),
        # Nominal inter-camera distance from a tape measure. A real
        # stereoCalibrate supersedes this; it exists so the rig has a sane
        # scale before any calibration has been run.
        "baseline_mm": 200.0,
    }


@dataclass
class ModelState:
    # ── live machine state (from esp_proxy; not persisted) ─────────────────
    esp_online: bool = False
    az: float = 0.0
    el: float = 0.0
    # Commanded pose for an in-flight /move (None when idle). Shown on the UI navball.
    move_target_az: float | None = None
    move_target_el: float | None = None
    motion_state: str = "unknown"      # idle | moving | spinning | error | unknown
    motors_on: bool = False
    # Per-axis continuous spin (firmware POST /spin), from the pose stream.
    spinning_az: bool = False
    spinning_el: bool = False
    # Raw /state.runner snapshot: {id, status, kind, result}.
    runner: dict[str, Any] | None = None
    # Flash LEDs and line laser as /state reports them. None = this firmware
    # does not report the field (a build from before it had the output).
    light: str | None = None
    laser: bool | None = None
    # Who holds the rig's control lease (firmware /control/claim), as /state
    # reports it: {"owner": None} when free, else {owner, label, expires_in_s,
    # mine} — `mine` is True when the holder is this server. None = a
    # firmware without the lease. A phone app drives the same rig in parallel
    # with this server; this is how the UI says who is driving.
    control: dict[str, Any] | None = None
    # What the rig can do, from GET /health `capabilities` and the /state
    # fields: {lights: [mode names] | None, laser, stop, control_lease}. The UI
    # shows a control only when its entry says the rig has it.
    rig_features: dict[str, Any] = field(default_factory=lambda: {
        "lights": None, "laser": False, "stop": False, "control_lease": False})
    # Firmware-reported encoder zero offsets (az/el raw degrees).
    encoder_zero: dict[str, float] = field(default_factory=dict)
    # Phone IMU (from IP Webcam /sensors.json), published by phone_sensor:
    #   * phone_el_deg — the phone's estimate of the RIG ELEVATION, already in
    #     the rig EL frame (= lens_pitch + 90 for this lens-⊥-arm mount; see
    #     phone_sensor.LENS_TO_EL_OFFSET_DEG). Drives the navball phone marker;
    #     the UI must NOT re-derive it. (It is a redundant indicator only —
    #     EL zeroing is done manually via the firmware Zero EL command.)
    #   * phone_lens_pitch_deg — raw elevation of the back-camera optical
    #     axis (device -Z) above the world horizon (diagnostic).
    #   * phone_roll_deg — bank around the lens axis (live frustum bank).
    # All None while the sensor stream is silent or the camera URL isn't set.
    phone_el_deg: float | None = None
    phone_lens_pitch_deg: float | None = None
    phone_roll_deg: float | None = None
    phone_sensor_online: bool = False
    # The phone camera as `camera_io.monitor` last saw it (not persisted):
    #   * camera_kind — none (no URL) | offline | ipwebcam | capture_node,
    #   * camera_node — the capture node's state, mode (locked / metering),
    #     profile and shots on the phone (`camera_io._node_summary`); None
    #     unless camera_kind is capture_node,
    #   * camera_quarter_turns — clockwise quarter-turns the capture pipeline
    #     applies to this camera's frames; the live preview turns the same.
    camera_kind: str = "none"
    camera_node: dict[str, Any] | None = None
    camera_quarter_turns: int = 0

    # ── rig build params (persisted) ───────────────────────────────────────
    arm_radius_mm: float = 0.0
    camera_offset_mm: float = 80.0
    base_height_mm: float = 45.0
    camera_tilt_deg: float = 0.0
    camera_pan_deg: float = 0.0
    # AZ rotation-axis eccentricity in the platform XY plane (mm) when the
    # turntable axis is not through the object-frame origin. Fed to the
    # calibration hand-eye A matrix and the compute_camera_pose_x 6-DOF path.
    # None = axis at the origin (the common case). Operator-measured; set it
    # by editing orbiter_state.json. (Persisted as a [cx, cy] list in JSON.)
    turntable_axis: tuple[float, float] | None = None
    camera_preset: str = "native"
    camera_url: str = ""
    esp_ip: str = ""
    # When True, the server runs an mDNS browser for `_orbiter._tcp.local.`
    # and auto-fills `esp_ip` whenever the firmware announces itself. Can be
    # toggled from the UI for fully-manual control.
    esp_autodiscover: bool = True
    # ── camera intrinsics (the calibration's starting point, then its result) ──
    # Defaults are a reasonable guess for a 1920×1080 IP Webcam stream at
    # ~50° HFOV. Replace with values from a proper intrinsics calibration
    # if metric accuracy matters.
    camera_fx: float = 1500.0
    camera_fy: float = 1500.0
    camera_cx: float = 960.0
    camera_cy: float = 540.0
    # OpenCV distortion: (k1, k2, p1, p2, k3). Zero = no distortion model.
    camera_distortion: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    # Image size [width, height] the intrinsics above were solved at. A
    # camera matrix is only valid at one size; None until a calibration ran.
    calib_image_size: list[int] | None = None

    # ── landmark groups: the tiles the calibration looks at ──
    # Each group is a set of printed landmarks that do not move against each
    # other (`markermap/`): its dictionary, id range, tile layout, the sizes
    # as designed and the print scale. The ONLY thing entered by hand — and a
    # size error scales every distance the solver reports by the same factor,
    # so the print scale is measured, not assumed. See `_default_landmark_groups`
    # for the platform's tiles, the documented example.
    landmark_groups: list[dict[str, Any]] = field(default_factory=_default_landmark_groups)
    # The group glued to the turntable: the one the rig is calibrated on.
    calib_group: str = "platform"
    # True once a geometry calibration has been applied (set by
    # calibration.apply). Persisted so the UI can show a "not calibrated"
    # warning on a fresh rig that has never been solved.
    calibrated: bool = False
    # `rig_id` (see below) of the mechanics the calibration was solved on.
    # None for a calibration that predates the stamp. When it differs from
    # the running `rig_id` the solve describes other mechanics — see
    # `calibration_status`.
    calib_rig_id: str | None = None
    # The firmware encoder zeros (`encoder_zero`) the calibration was solved
    # with. Its angles are relative to them, so a re-zero invalidates it.
    calib_encoder_zero: dict[str, float] | None = None
    # `motor_signature` of the firmware motor calibration during the sweep:
    # a new motor calibration or a toggled deviation profile shifts every
    # angle the firmware reports, so it invalidates the solve too.
    calib_motor_cal: dict[str, Any] | None = None
    # Derived (see `_derived`): `none` (never calibrated), `current`, or
    # `stale` with the reason — solved on other mechanics, before the stamps
    # existed, or with other encoder zeros. Not persisted.
    calibration_status: str = "none"
    calibration_stale_reason: str = ""
    # True while a calibration run is under way (commands; not persisted).
    calibration_running: bool = False
    # Where a run is: {"phase": sweep|solving|done|refused|failed, "done",
    # "total", "message"} (runtime only).
    calib_progress: dict[str, Any] | None = None
    # The camera's mount on the arm, X (camera frame -> EL frame), as
    # {"rvec": [...], "t": [...]}. None until a calibration runs.
    calib_extrinsic: dict[str, Any] | None = None
    # The tile map the calibration solved (`markermap.core.MarkerMap.to_json`)
    # and its placement in the world (map frame -> world, {"rvec", "t"}) —
    # together what locates the camera from a photograph of the platform.
    # `calib_map_world` stands where the single board's `calib_board_world`
    # stood; a state file from that calibration has neither, and is reported
    # as needing calibration (`_calibration_verdict`).
    calib_map: dict[str, Any] | None = None
    calib_map_world: dict[str, Any] | None = None
    # `landmark_key` of the group the map was solved with: other tile sizes
    # are other tiles.
    calib_landmarks: dict[str, Any] | None = None
    # The solver's account of the applied calibration (`calibration.report_of`):
    # held-out prediction error per ring, what each term buys, what was turned
    # away and why. Persisted with it. `calib_last_run` is the same for the
    # last run of this session whether or not it was applied — a refused run
    # says why there (runtime only).
    calib_report: dict[str, Any] | None = None
    calib_last_run: dict[str, Any] | None = None
    # EL-axis correction solved by the calibration: the real elevation axis is
    # tilted relative to the ideal Rz·Ry model. Stored as {"rvec": [rx, 0, 0],
    # "t": [0, 0, 0]} and inserted before the EL rotation in every FK chain
    # (rig.build_rig_graph). None = ideal axis.
    rocker_correction: dict[str, Any] | None = None
    # AZ-encoder harmonics [h0, h1, h2, h3] in degrees:
    # az_true = az + h0·sin(az) + h1·cos(az) + h2·sin(2az) + h3·cos(2az)
    # (AS5600 magnet eccentricity). Applied on the calibrated pose path
    # (geom/pose.py) while ORBITER_AZ_HARMONIC_ENABLED is on, and solved only
    # then. None = encoder taken as exact.
    az_encoder_correction: list[float] | None = None
    # EL encoder scale k (el_true = k·el) solved by the calibration. Also
    # absorbs a linear camera-bracket sag about the EL axis (identical
    # signature). None = exact (1.0).
    el_encoder_scale: float | None = None
    # What the arm does beside turning about its one hinge, as the calibration
    # measured it: {"el_deg": [...], "rot_deg": [[x, y, z], ...], "shift_mm":
    # [[x, y, z], ...]}, a small turn and shift at each elevation the encoder
    # reads (geom/rig.ArmCorrection). None = an arm that is one hinge.
    arm_correction: dict[str, list] | None = None
    # Last "Test accuracy" result — a human string for the UI (runtime only).
    calib_test_msg: str = ""
    # Whether the firmware holds an EL zero of its own — derived from the
    # reported `encoder_zero` (encoder_init.el_zero_set); persisted only as
    # the last known value while the device is away. Until it is set the EL
    # encoder reads an arbitrary angle and the calibration sweep is refused.
    encoder_zero_initialized: bool = False
    # Operator-tunable EL correction (deg) added to `model.el` in every
    # pose/kinematic calculation. Lets the operator dial out a constant EL
    # encoder zero bias without re-running the firmware encoder-zero op
    # mid-session.
    el_kinematic_offset_deg: float = 0.0
    # Same idea for AZ — added to `model.az` everywhere it drives geometry
    # (platform_spin in scene_graph). A miscalibrated AZ zero rotates the
    # whole accumulated cloud by a constant.
    az_kinematic_offset_deg: float = 0.0

    # Identity of the mechanics this server models: a hash of the rig GLB it
    # loads (geom.rig_model.rig_identity). Set at startup; not persisted.
    rig_id: str = ""

    # The firmware's motor self-calibration summary (GET /state → motor_cal):
    # {active, az: {valid, steps_per_deg, max_speed_dps, dir_sign}, el: ...}.
    # None while the firmware has not reported one (older builds). A move on
    # an axis without a valid result is refused (esp_proxy.move).
    motor_cal: dict[str, Any] | None = None
    # Per-axis drive facts + EL travel for the UI (drive.axes_info): steps
    # per degree for the °/s readouts (from motor_cal when measured), the
    # speed-knob band, the EL limits.
    axes: dict[str, Any] = field(default_factory=axes_info)

    # ── motion speed (persisted) ───────────────────────────────────────────
    # Per-axis closed-loop top step rate (Hz) sent to the firmware with every
    # /move as az_hz_max / el_hz_max. The firmware clamps and falls back to its
    # compiled defaults (CL_HZ_MAX_AZ/EL) when these are 0. Operator-tunable via
    # the Machine-config speed knobs; defaults are the firmware caps.
    move_hz_max_az: int = AXES["az"].hz_default
    move_hz_max_el: int = AXES["el"].hz_default

    # ── scan plan + progress ───────────────────────────────────────────────
    # The MotionPlanner — the active scan-loop plan (discrete sweep).
    # See `models.MotionPlan`; persisted with the other config-like fields.
    motion_plan: dict[str, Any] = field(default_factory=_default_motion_plan)

    # ── binocular camera pair (camserver) ──────────────────────────────────
    # Which upstream camera is the left/right eye plus each eye's orientation
    # policy. Independent of the phone capture path (`camera_url`); see
    # stereo_proxy.py and routes/stereo.py.
    stereo_rig: dict[str, Any] = field(default_factory=_default_stereo_rig)

    scan_running: bool = False
    scan_progress: int = 0
    scan_total: int = 0
    # The capture action the scan loop is carrying out right now (a
    # `models.CaptureAction`, e.g. `photo_cross`), None between photos — the
    # UI says which light the current photo uses.
    scan_action: str | None = None
    current_scan_id: str | None = None
    # True while the active scan is an automated scan-loop run; False for a
    # manual shot-by-shot session.
    machine_captured: bool = False
    # ── active scan: unsaved-changes tracking (not persisted) ──────────────
    # The manifest.json is written by the explicit Save command or the
    # debounced autosave; `scan_dirty` flags changes not yet on disk.
    scan_notes: str = ""
    # True once notes were edited in the Scaner UI this session — only then
    # does the manifest write take notes from the model; otherwise the
    # on-disk value (possibly edited via the library service) is kept.
    scan_notes_edited: bool = False
    scan_dirty: bool = False
    scan_saved_at: str | None = None
    # Points the scan loop skipped after exhausting retries — JSON-able
    # dicts persisted as manifest `failed_points` (see scan_task).
    scan_failed_points: list[dict[str, Any]] = field(default_factory=list)
    # Where the camera sits for the active scan, from its photograph of the
    # tiles (camera_seat.py) — the manifest's `camera_seat`; None without one.
    scan_camera_seat: dict[str, Any] | None = None
    # Captures of the active/just-finished scan — JSON-able Capture dicts
    # (pose + thumbnail URLs). Rendered as frustums by the scene builder.
    captures: list[dict[str, Any]] = field(default_factory=list)
    # A previously-stored scan opened for review. Loaded captures are in their
    # own absolute world frame — rendered at the scene root, NOT under the
    # rotating platform (the live/loaded split).
    loaded_captures: list[dict[str, Any]] = field(default_factory=list)
    loaded_scan_id: str | None = None
    # The live laser cloud of the active scan (live_cloud.py): how many points
    # it has, and a counter that moves with every change — the scene builder
    # reads the points from live_cloud itself. Not persisted.
    live_cloud_points: int = 0
    live_cloud_rev: int = 0
    # {"normal", "d_mm", "inliers", "rms_mm", "calibration", "solved_at"}: the
    # laser plane in the camera frame, and under which calibration (its
    # report's `when`) it was solved (persisted).
    laser_plane_camera: dict[str, Any] | None = None
    # Scan summaries for the browser panel — refreshed on demand
    # (scan_task.publish_scan_list).
    scans: list[dict[str, Any]] = field(default_factory=list)

    # ── render preferences (persisted) ─────────────────────────────────────
    show_axes: bool = True
    scan_preview: bool = False
    hide_back_facing: bool = False
    mirror_photo_on_frustum: bool = False

    # ── runtime-only (not a dataclass field for serialisation) ─────────────

    def __post_init__(self) -> None:
        # Serialises multi-step command sequences (scan loop).
        self.lock = asyncio.Lock()
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

    # ── serialisation ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Full state as a plain dict (for /debug/model and the WS `model` msg)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def _persist_path(self) -> Path:
        return settings.storage_dir / "orbiter_state.json"

    def save(self) -> None:
        """Atomically write the persisted subset to disk."""
        path = self._persist_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = {k: getattr(self, k) for k in PERSISTED_FIELDS}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls) -> "ModelState":
        """Construct from the persisted file if present, else defaults."""
        state = cls()
        path = state._persist_path()
        if not path.exists():
            return state
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not read %s: %s — using defaults", path, exc)
            return state
        for key, value in data.items():
            if key in PERSISTED_FIELDS:
                setattr(state, key, value)
        try:
            arm_correction_table(state.arm_correction)
        except ValueError as exc:
            # Every pose needs the table, and without it they would be wrong
            # and look right: the calibration goes as a whole.
            report = state.calib_report if isinstance(state.calib_report, dict) else {}
            log.error("%s: %s — the geometry calibration is dropped. Calibrate again, or solve "
                      "the saved run again (%s)", path, exc,
                      report.get("run_dir", "its folder is not recorded"))
            for key, value in state._uncalibrated().items():
                setattr(state, key, value)
        for key, value in state._derived(set(_DERIVED_FROM)).items():
            setattr(state, key, value)
        return state

    # ── geometry calibration ───────────────────────────────────────────────

    def _calibration_verdict(self) -> tuple[str, str]:
        if not self.calibrated:
            return "none", ""
        if not self.calib_map or not self.calib_map_world:
            # A state file from the single-board calibration this server no
            # longer has: its numbers load, but nothing here can check or
            # reproduce them, so the rig is to be calibrated again.
            return "stale", (
                "solved by the single-board calibration, which this server no longer "
                "has — calibrate on the tile map")
        then_tiles = self.calib_landmarks
        now_tiles = next((landmark_key(g) for g in self.landmark_groups
                          if isinstance(g, dict) and g.get("name") == self.calib_group), None)
        if then_tiles and now_tiles != then_tiles:
            return "stale", "solved with other tiles than the landmark group now configured"
        if not self.calib_rig_id or self.calib_rig_id != self.rig_id:
            return "stale", (
                f"solved on rig {self.calib_rig_id or 'unknown (unstamped)'}, this "
                f"server models rig {self.rig_id or '?'}"
            )
        then, now = self.calib_encoder_zero or {}, self.encoder_zero or {}
        moved = [
            axis.upper() for axis in ("az", "el")
            if isinstance(then.get(f"{axis}_zero_raw_deg"), (int, float))
            and isinstance(now.get(f"{axis}_zero_raw_deg"), (int, float))
            and abs(then[f"{axis}_zero_raw_deg"] - now[f"{axis}_zero_raw_deg"]) > 0.01
        ]
        if moved:
            return "stale", f"the {' and '.join(moved)} encoder zero changed since it was solved"
        then_mc, now_mc = self.calib_motor_cal, motor_signature(self.motor_cal)
        if then_mc and now_mc:
            changed = [
                axis.upper() for axis in ("az", "el")
                if abs(then_mc[axis]["steps_per_deg"] - now_mc[axis]["steps_per_deg"]) > 1e-3
                or (then_mc[axis]["compensation"] is not None
                    and now_mc[axis]["compensation"] is not None
                    and then_mc[axis]["compensation"] != now_mc[axis]["compensation"])
            ]
            if changed:
                return "stale", (f"the {' and '.join(changed)} motor calibration changed "
                                 "since it was solved")
        return "current", ""

    def _derived(self, changed: set[str]) -> dict[str, Any]:
        """Fields computed from others, for the ones `changed` affects."""
        out: dict[str, Any] = {}
        if "encoder_zero" in changed:
            el_set = el_zero_set(self.encoder_zero)
            if el_set is not None:
                out["encoder_zero_initialized"] = el_set
        if changed & _DERIVED_FROM:
            out["calibration_status"], out["calibration_stale_reason"] = (
                self._calibration_verdict())
        return {k: v for k, v in out.items() if getattr(self, k) != v}

    def busy_reason(self) -> str | None:
        """What would make an operation that takes over the rig (spin, an
        update, a motor calibration, a calibration reset) unsafe now."""
        if self.scan_running:
            return "a scan is running"
        if self.calibration_running:
            return "a geometry calibration is running"
        if (self.motor_cal or {}).get("active"):
            return "a motor calibration is running"
        return None

    def reset_calibration(self) -> None:
        """Drop the geometry calibration and everything it solved, back to the
        defaults: the rig is then drawn from the CAD model alone. Camera
        intrinsics are left alone — they belong to the camera, not to the
        mechanics."""
        self.update(**self._uncalibrated())

    def _uncalibrated(self) -> dict[str, Any]:
        """The calibration's fields at their defaults."""
        defaults = {f.name: f for f in fields(self)}

        def default(name: str) -> Any:
            f = defaults[name]
            return f.default_factory() if f.default_factory is not MISSING else f.default

        return {name: default(name) for name in CALIBRATION_FIELDS}

    # ── mutation + change notification ─────────────────────────────────────

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a callback invoked with the patch dict on every update."""
        self._subscribers.append(callback)

    def update(self, **patch: Any) -> None:
        """Apply a patch, persist if a config field changed, notify subscribers."""
        changed: dict[str, Any] = {}
        for key, value in patch.items():
            if not hasattr(self, key):
                log.warning("update: unknown field %r ignored", key)
                continue
            if getattr(self, key) != value:
                setattr(self, key, value)
                changed[key] = value
        if not changed:
            return
        derived = self._derived(set(changed))
        for key, value in derived.items():
            setattr(self, key, value)
        changed.update(derived)
        if any(k in PERSISTED_FIELDS for k in changed):
            try:
                self.save()
            except OSError as exc:
                log.error("failed to persist model state: %s", exc)
        for cb in self._subscribers:
            try:
                cb(changed)
            except Exception:  # noqa: BLE001 — a bad subscriber must not break updates
                log.exception("model subscriber raised")


# Process-wide singleton. esp_proxy, the WS hub and command handlers all
# import and share this instance.
model = ModelState.load()
