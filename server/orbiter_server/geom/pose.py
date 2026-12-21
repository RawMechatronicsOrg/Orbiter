"""Camera-pose math. See COORDINATES.md §5.

  p_local(el=0) = (r_arm, 0, 0) + cameraOffset · stem_dir
  R_el rotates around -Y_W so +el lifts the camera toward +Z_W
  R_az rotates around +Z_W
  camera = R_az(az) · R_el(el) · p_local

Two pose models:
  * compute_camera_pose   — 4-param tape-measure model (position + optical axis,
    no roll).
  * compute_camera_pose_x — full 6-DOF model from a calibrated mount transform X.
    `T_cam->world = Az_C(az)·D(el)·El(el)·X`, evaluated through the `rig.py`
    frame graph (pytransform3d).
`camera_pose_at` picks X when available, else the manual model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .angles import deg2rad
from .rig import (
    FRAME_AZ,
    FRAME_CAMERA,
    FRAME_CAMERA_OBJ,
    ArmCorrection,
    MountTransform,
    build_rig_graph,
)
from .transforms import RX180, Quat, Vec3, homogeneous, matrix_to_quat, quat_to_matrix

__all__ = [
    "Vec3", "Quat", "ArmCorrection", "MountTransform", "Pose", "GeomParams",
    "compute_camera_pose", "compute_camera_pose_x", "camera_pose_at",
    "turntable_split_at",
]


@dataclass(frozen=True)
class Pose:
    """Camera pose. `camera_quat` is a three.js object-frame quaternion (x,y,z,w)
    whose -Z axis lies along the optical axis (set by the 6-DOF path; the manual
    fallback fills it with a level-camera assumption)."""

    camera_xyz_mm: Vec3
    look_at_xyz_mm: Vec3
    optical_axis_unit: Vec3
    camera_quat: Quat | None = None


@dataclass(frozen=True)
class GeomParams:
    """Inputs for `camera_pose_at` — the calibrated X plus the manual model."""

    extrinsic: MountTransform | None
    arm_radius: float
    camera_offset: float
    camera_tilt: float = 0.0
    camera_pan: float = 0.0
    # Turntable rotation axis (world XY, mm); used only on the calibrated path.
    turntable_axis: tuple[float, float] | None = None
    # EL-axis correction (tilt + transverse offset) solved by the hand-eye
    # refine; used only on the calibrated path. See rig.build_rig_graph.
    rocker: MountTransform | None = None
    # AZ-encoder harmonic correction in degrees, matching calibration's
    # `az_encoder_corrected` (THE canonical definition): a 2-tuple (a_s1, a_c1)
    # — az + a_s1·sin(az) + a_c1·cos(az) — is first-harmonic only; a 4-tuple
    # (a_s1, a_c1, a_s2, a_c2) adds the second harmonic. Applied on the calibrated path before the frame graph
    # is built. None = encoder taken as exact.
    az_harm: tuple[float, ...] | None = None
    # EL encoder scale k (el_true = k·el); None = exact. Applied alongside
    # az_harm on the calibrated path.
    el_scale: float | None = None
    # What the arm does beside turning about its hinge, as the calibration
    # measured it; used only on the calibrated path. See rig.ArmCorrection.
    # None = an arm that is one hinge.
    arm_correction: ArmCorrection | None = None


def _js_round(x: float, decimals: int) -> float:
    """Round half toward +Inf, matching JavaScript `Math.round` (pose.ts uses
    `Math.round(x * 10**d) / 10**d`)."""
    f = 10.0**decimals
    return math.floor(x * f + 0.5) / f


def compute_camera_pose(
    az_deg: float,
    el_deg: float,
    arm_radius: float,
    camera_offset: float,
    camera_tilt_deg: float = 0.0,
    camera_pan_deg: float = 0.0,
) -> Pose:
    """4-parameter manual pose model (no roll). Port of `computeCameraPose`."""
    az, el = deg2rad(az_deg), deg2rad(el_deg)
    tilt, pan = deg2rad(camera_tilt_deg), deg2rad(camera_pan_deg)
    s_t, c_t = math.sin(tilt), math.cos(tilt)
    s_p, c_p = math.sin(pan), math.cos(pan)
    s_e, c_e = math.sin(el), math.cos(el)
    s_a, c_a = math.sin(az), math.cos(az)

    # Camera body vectors after the 2-axis joint Rc = R_z(pan)·R_y(tilt).
    stem_x = -s_t * c_p
    stem_y = -s_t * s_p
    stem_z = c_t

    ax = arm_radius + camera_offset * stem_x
    ay = camera_offset * stem_y
    azl = camera_offset * stem_z

    # R_el (about -Y): rotates X-Z, keeps Y.
    x_l = ax * c_e - azl * s_e
    y_l = ay
    z_l = ax * s_e + azl * c_e

    # R_az (about +Z): rotates X-Y.
    camera = (
        _js_round(x_l * c_a - y_l * s_a, 3),
        _js_round(x_l * s_a + y_l * c_a, 3),
        _js_round(z_l, 3),
    )

    # Optical axis: Rc·(-1,0,0), then R_el, then R_az.
    o_x, o_y, o_z = -c_t * c_p, -c_t * s_p, -s_t
    ox_e = o_x * c_e - o_z * s_e
    oy_e = o_y
    oz_e = o_x * s_e + o_z * c_e
    optical_x = ox_e * c_a - oy_e * s_a
    optical_y = ox_e * s_a + oy_e * c_a
    optical_z = oz_e

    r = max(arm_radius, 1.0)
    look_at = (
        _js_round(camera[0] + optical_x * r, 3),
        _js_round(camera[1] + optical_y * r, 3),
        _js_round(camera[2] + optical_z * r, 3),
    )
    return Pose(
        camera_xyz_mm=camera,
        look_at_xyz_mm=look_at,
        optical_axis_unit=(
            _js_round(optical_x, 6),
            _js_round(optical_y, 6),
            _js_round(optical_z, 6),
        ),
    )


def compute_camera_pose_x(
    az_deg: float,
    el_deg: float,
    x: MountTransform,
    turntable_axis: tuple[float, float] | None = None,
    rocker: MountTransform | None = None,
    correction: MountTransform | None = None,
) -> Pose:
    """Full 6-DOF pose from the calibrated mount transform X, via the rig graph.
    `T_cam->world = Az_C(az)·D·T_rocker·El(el)·X` — Az_C rotates about the
    vertical line through the turntable axis; `rocker` is the solved EL-axis
    tilt/offset correction (None = ideal axis), `correction` the arm's own at
    this elevation (None = an arm that is one hinge)."""
    graph = build_rig_graph(az_deg, el_deg, x, turntable_axis, rocker=rocker,
                            correction=correction)
    c = np.asarray(graph.position(FRAME_CAMERA), dtype=float)
    optical = graph.rotation(FRAME_CAMERA) @ np.array([0.0, 0.0, 1.0])
    r = max(float(np.linalg.norm(c)), 1.0)
    return Pose(
        camera_xyz_mm=(_js_round(c[0], 3), _js_round(c[1], 3), _js_round(c[2], 3)),
        look_at_xyz_mm=(
            _js_round(c[0] + optical[0] * r, 3),
            _js_round(c[1] + optical[1] * r, 3),
            _js_round(c[2] + optical[2] * r, 3),
        ),
        optical_axis_unit=(
            _js_round(optical[0], 6),
            _js_round(optical[1], 6),
            _js_round(optical[2], 6),
        ),
        camera_quat=graph.quat(FRAME_CAMERA_OBJ),
    )


def _level_camera_quat(camera: Vec3, look_at: Vec3) -> Quat:
    """Quaternion for the manual model's level-camera assumption (world +Z up).
    Replicates `THREE.Object3D.lookAt` for a non-camera object: the object's
    +Z axis points toward the subject."""
    cam = np.asarray(camera, dtype=float)
    tgt = np.asarray(look_at, dtype=float)
    up = np.array([0.0, 0.0, 1.0])
    z = tgt - cam
    if float(z @ z) == 0.0:
        z = np.array([0.0, 0.0, 1.0])
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    if float(x @ x) == 0.0:
        if abs(up[2]) == 1.0:
            z[0] += 1e-4
        else:
            z[2] += 1e-4
        z = z / np.linalg.norm(z)
        x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    rot = np.column_stack((x, y, z))       # columns = local axes
    return matrix_to_quat(rot)


def _arm_correction_at(el_deg: float, geom: GeomParams) -> MountTransform | None:
    """The arm's correction at an elevation as the encoder READS it."""
    return None if geom.arm_correction is None else geom.arm_correction.at(el_deg)


def _calibrated_angles(az_deg: float, el_deg: float, geom: GeomParams) -> tuple[float, float]:
    """Encoder angles with the calibrated path's corrections applied: the AZ
    harmonics and the EL scale."""
    if geom.az_harm is not None and any(geom.az_harm):
        # Same harmonic model as calibration.az_encoder_corrected — core
        # can't import it across the server layer, so the formula is
        # mirrored here. 2 coeffs = first harmonic; 4 = first + second.
        h = geom.az_harm
        r = math.radians(az_deg)
        az_deg = az_deg + h[0] * math.sin(r) + h[1] * math.cos(r)
        if len(h) >= 4:
            az_deg += h[2] * math.sin(2 * r) + h[3] * math.cos(2 * r)
    if geom.el_scale is not None:
        el_deg = el_deg * geom.el_scale
    return az_deg, el_deg


def camera_pose_at(az_deg: float, el_deg: float, geom: GeomParams) -> Pose:
    """Unified camera-pose accessor. Uses the calibrated extrinsic X when
    present (exact, roll included), else the manual model with a level-camera
    roll assumption."""
    if geom.extrinsic is not None:
        correction = _arm_correction_at(el_deg, geom)
        az_deg, el_deg = _calibrated_angles(az_deg, el_deg, geom)
        return compute_camera_pose_x(
            az_deg, el_deg, geom.extrinsic, geom.turntable_axis, geom.rocker, correction,
        )
    p = compute_camera_pose(
        az_deg, el_deg,
        geom.arm_radius, geom.camera_offset, geom.camera_tilt, geom.camera_pan,
    )
    return Pose(
        camera_xyz_mm=p.camera_xyz_mm,
        look_at_xyz_mm=p.look_at_xyz_mm,
        optical_axis_unit=p.optical_axis_unit,
        camera_quat=_level_camera_quat(p.camera_xyz_mm, p.look_at_xyz_mm),
    )


def turntable_split_at(
    az_deg: float, el_deg: float, geom: GeomParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Split the camera pose at the turntable's stationary base.

    `T_world<-camera = T_world<-base(az) · T_base<-camera(el)`: the first factor
    is the azimuth spin alone (about the turntable axis), the second is the arm
    at that elevation and does not depend on the azimuth. The base is the `az`
    frame of the rig graph — it holds still while the platform (world) turns.
    This is the shape of a COLMAP rig: `rig_from_world` per frame (the spin),
    `sensor_from_rig` per sensor (one per elevation ring).

    Returns the two 4x4 transforms `(T_world<-base, T_base<-camera)`, the
    camera being the OpenCV frame (X right, Y down, Z forward).
    """
    if geom.extrinsic is not None:
        az_c, el_c = _calibrated_angles(az_deg, el_deg, geom)
        graph = build_rig_graph(az_c, el_c, geom.extrinsic,
                                geom.turntable_axis, rocker=geom.rocker,
                                correction=_arm_correction_at(el_deg, geom))
        return graph.matrix(FRAME_AZ), graph.matrix(FRAME_CAMERA, FRAME_AZ)

    # Manual model: the azimuth spins about the world origin, so the base is
    # the world at az = 0 and the arm part is the pose there.
    world_from_base = homogeneous(
        quat_to_matrix((0.0, 0.0, math.sin(math.radians(az_deg) / 2),
                        math.cos(math.radians(az_deg) / 2))),
        (0.0, 0.0, 0.0),
    )
    at_zero = camera_pose_at(0.0, el_deg, geom)
    quat = at_zero.camera_quat or (0.0, 0.0, 0.0, 1.0)
    base_from_camera = homogeneous(quat_to_matrix(quat) @ RX180, at_zero.camera_xyz_mm)
    return world_from_base, base_from_camera
