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

log = logging.getLogger("orbiter.model")

# Fields that survive a restart (the former localStorage keys). Live machine
# fields are NOT persisted — they are re-read from the device on startup.
PERSISTED_FIELDS: frozenset[str] = frozenset({
    "arm_radius_mm", "camera_offset_mm", "base_height_mm",
    "camera_tilt_deg", "camera_pan_deg", "turntable_axis",
    "arm_cross_slide_mm", "arm_laser_slide_mm", "arm_phone_slide_mm", "arm_phone_tilt_deg",
    "el_kinematic_offset_deg", "az_kinematic_offset_deg",
    "camera_preset", "camera_url", "esp_ip", "esp_autodiscover",
    # camera intrinsics + ChArUco board params (used by calibration.py)
    "camera_fx", "camera_fy", "camera_cx", "camera_cy", "camera_distortion",
    "charuco_squares_x", "charuco_squares_y",
    "charuco_square_length_mm", "charuco_marker_length_mm", "aruco_dict_id",
    # Set True once a ChArUco geometry calibration has been applied; the UI
    # keys a "not calibrated" warning off it. `calib_rig_id` records which
    # mechanics (rig GLB) it was solved on, `calib_encoder_zero` with which
    # encoder zeros.
    "calibrated", "calib_extrinsic", "calib_board_world", "calib_rig_id",
    "calib_encoder_zero", "calib_motor_cal", "calib_arm_fit",
    # Whether the EL encoder zero has been set (see encoder_init.py).
    "encoder_zero_initialized",
    # EL-axis correction (tilt + transverse offset) from the hand-eye refine.
    "rocker_correction",
    # AZ-encoder first-harmonic correction [a_c, a_s] (deg) from the refine.
    "az_encoder_correction",
    # EL encoder scale k (el_true = k·el) from the refine.
    "el_encoder_scale",
    "motion_plan",
    # Binocular pair config — the per-run baseline the operator sets in the
    # Stereo tab (which camera is left/right, per-eye flips + rotation).
    "stereo_rig",
    # Per-axis closed-loop top step rate (Hz) — the UI speed knobs.
    "move_hz_max_az", "move_hz_max_el",
    "show_axes", "scan_preview", "hide_back_facing", "mirror_photo_on_frustum",
})


# What a geometry calibration writes (calibration.apply_result) and so what
# `reset_calibration` puts back to the defaults. The arm settings a calibration
# fits (`arm_*`) are left out on purpose: they are where the clamps physically
# are, still the best guess for the camera after the solve is dropped, and a
# calibration writes them only from a fit the CAD arm explains
# (`calibration.arm_fit_problems`). The v2 tape-measure fields (`arm_radius_mm`
# and the camera offsets) no longer place the camera.
CALIBRATION_FIELDS: tuple[str, ...] = (
    "calibrated", "calib_rig_id", "calib_encoder_zero", "calib_motor_cal",
    "calib_extrinsic", "calib_board_world", "calib_arm_fit",
    "rocker_correction", "az_encoder_correction", "el_encoder_scale",
    "calib_test_msg",
    "arm_radius_mm", "camera_offset_mm", "camera_tilt_deg", "camera_pan_deg",
    "turntable_axis",
)


# Inputs of the derived fields (`ModelState._derived`).
_DERIVED_FROM: frozenset[str] = frozenset({
    "calibrated", "calib_rig_id", "rig_id", "encoder_zero", "calib_encoder_zero",
    "motor_cal", "calib_motor_cal",
})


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
    # The two-beam arm's adjustments (geom/arm.py), in Fusion joint values:
    # the cross clamp along the orbit arm, the laser and phone clamps along the
    # tube, the phone's tilt about it. None = as in the CAD model. Set by hand
    # (set_machine_config) or by a geometry calibration (the cross, phone and
    # tilt it fits to the solved camera mount; the camera does not see the
    # laser clamp). Until a calibration they place the camera; after one they
    # place the CAD arm, and with it the laser.
    arm_cross_slide_mm: float | None = None
    arm_laser_slide_mm: float | None = None
    arm_phone_slide_mm: float | None = None
    arm_phone_tilt_deg: float | None = None
    # The arm as the CAD export has it (geom/arm.py): `settings` (the model's
    # values, what None stands for), `limits` per setting, `el_model_deg`.
    # Set at startup for the UI; not persisted.
    arm_model: dict[str, Any] | None = None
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
    # ── camera intrinsics (used by calibration.py for ChArUco hand-eye) ──
    # Defaults are a reasonable guess for a 1920×1080 IP Webcam stream at
    # ~50° HFOV. Replace with values from a proper intrinsics calibration
    # if metric accuracy matters.
    camera_fx: float = 1500.0
    camera_fy: float = 1500.0
    camera_cx: float = 960.0
    camera_cy: float = 540.0
    # OpenCV distortion: (k1, k2, p1, p2, k3). Zero = no distortion model.
    camera_distortion: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    # ── ChArUco calibration board geometry ──
    # Defaults match the physical board taped to the rig: 8×8 ChArUco,
    # DICT_5X5_100, measured square = 36 mm (printed at 1.2× of a 30 mm
    # source), marker = 26.64 mm (= 36 × 22.2/30, keeping the source's 74 %
    # marker/square ratio). MEASURE your printed board with a ruler and set
    # these (Machine config → Board) — a 20 % size error biases every distance
    # the solver reports (camera mount, board placement) by the same 20 %.
    # Regenerate at https://calib.io/pages/camera-calibration-pattern-generator
    charuco_squares_x: int = 8
    charuco_squares_y: int = 8
    charuco_square_length_mm: float = 36.0
    charuco_marker_length_mm: float = 26.64
    # ArUco dictionary id (cv2.aruco.DICT_* int constant; 5 = DICT_5X5_100, the
    # default printed board). Persisted so the board spec is fully data-driven
    # — together with the square/marker sizes it is the ONLY user input the
    # photo-based calibration needs (intrinsics and axis are solved from photos).
    aruco_dict_id: int = 5    # DICT_5X5_100
    # True once a ChArUco geometry calibration has been applied (set by
    # calibration.apply_result). Persisted so the UI can show a "not
    # calibrated" warning on a fresh rig that has never been solved.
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
    # True while a ChArUco calibration sweep runs (commands; not persisted).
    calibration_running: bool = False
    # Calibration internals persisted for the post-calibration "Test accuracy"
    # check: the hand-eye X (camera↔arm) and the board-in-world reference pose
    # Z_ref, each as {"rvec": [...], "t": [...]}. None until a calibration runs.
    calib_extrinsic: dict[str, Any] | None = None
    calib_board_world: dict[str, Any] | None = None
    # The arm fit of the last calibration (`calibration.fit_arm`): the arm
    # settings the solved mount implies and what the CAD chain leaves
    # unexplained (lens position mm, optical axis deg, roll deg).
    calib_arm_fit: dict[str, Any] | None = None
    # EL-axis correction solved by the hand-eye refine: the real elevation
    # axis is tilted / offset relative to the ideal Rz·Ry model. Stored as
    # {"rvec": [rx, 0, rz], "t": [px, 0, pz]} and inserted before the EL
    # rotation in every FK chain (rig.build_rig_graph). None = ideal axis.
    rocker_correction: dict[str, Any] | None = None
    # AZ-encoder first-harmonic correction [a_c, a_s] in degrees:
    # az_true = az + a_c·sin(az) + a_s·cos(az) (AS5600 magnet eccentricity).
    # Applied by every FK consumer via calibration.az_encoder_corrected.
    # None = encoder taken as exact.
    az_encoder_correction: list[float] | None = None
    # EL encoder scale k (el_true = k·el) from the refine. Also absorbs a
    # linear camera-bracket sag about the EL axis (identical signature).
    # None = exact (1.0).
    el_encoder_scale: float | None = None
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
    # Captures of the active/just-finished scan — JSON-able Capture dicts
    # (pose + thumbnail URLs). Rendered as frustums by the scene builder.
    captures: list[dict[str, Any]] = field(default_factory=list)
    # A previously-stored scan opened for review. Loaded captures are in their
    # own absolute world frame — rendered at the scene root, NOT under the
    # rotating platform (the live/loaded split).
    loaded_captures: list[dict[str, Any]] = field(default_factory=list)
    loaded_scan_id: str | None = None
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
        for key, value in state._derived(set(_DERIVED_FROM)).items():
            setattr(state, key, value)
        return state

    # ── geometry calibration ───────────────────────────────────────────────

    def _calibration_verdict(self) -> tuple[str, str]:
        if not self.calibrated:
            return "none", ""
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
        defaults = {f.name: f for f in fields(self)}

        def default(name: str) -> Any:
            f = defaults[name]
            return f.default_factory() if f.default_factory is not MISSING else f.default

        self.update(**{name: default(name) for name in CALIBRATION_FIELDS})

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
