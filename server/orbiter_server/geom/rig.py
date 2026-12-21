"""Rig kinematics as a frame graph (pytransform3d `TransformManager`).

The kinematic chain of the turntable, described **once** and queried for any
frame's pose:

    world ──Az(az) about C──▶ az ──D·El(-el)──▶ el ──X──▶ camera ──RX180──▶ camera_obj

  * `Az` is the azimuth rotation about the *vertical line through the
    turntable axis* `C = (cx, cy)` — so an eccentric board placement is
    handled exactly (`Translate(C)·Rz(az)·Translate(-C)`).
  * `El` is the elevation rotation about -Y.
  * `D` is what the arm does beside that rotation, as the calibration measured
    it at this elevation (`ArmCorrection`); identity for an arm that is one
    hinge.
  * `X` is the constant camera mount transform (`MountTransform`), in the
    manual model derived from the arm/offset/tilt/pan parameters.
  * `camera` is the OpenCV camera frame (X right, Y down, Z forward);
    `camera_obj` is the three.js object frame the renderer wants.

`T_cam->world = Az_C(az)·D(el)·El(el)·X` — the same relation `pose.py` documents,
now expressed as graph edges instead of hand-composed matrices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from pytransform3d.transform_manager import TransformManager
from scipy.spatial.transform import Rotation

from markermap.core import arm_correction_table

from .transforms import (
    RX180,
    Quat,
    Vec3,
    el_matrix,
    homogeneous,
    matrix_to_quat,
    rotvec_to_matrix,
)

# Frame names — use the constants, not bare strings, so a typo is a NameError.
FRAME_WORLD = "world"
FRAME_AZ = "az"
FRAME_EL = "el"
FRAME_CAMERA = "camera"          # OpenCV camera frame (Z forward)
FRAME_CAMERA_OBJ = "camera_obj"  # three.js object frame (renderer quaternion)
FRAME_BOARD = "board"


@dataclass(frozen=True)
class MountTransform:
    """A constant 6-DOF transform: translation (mm) + rotation vector (rad)."""

    t: Vec3
    rvec: Vec3

    def as_matrix(self) -> np.ndarray:
        """4x4 homogeneous transform."""
        return homogeneous(rotvec_to_matrix(self.rvec), self.t)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MountTransform | None":
        """Build from the persisted `{"rvec": [...], "t": [...]}` form the
        model stores (calib_extrinsic / rocker_correction / board_world).
        None / malformed → None, so callers can fall back gracefully."""
        if not d:
            return None
        try:
            t = tuple(float(v) for v in d["t"])
            rvec = tuple(float(v) for v in d["rvec"])
        except (KeyError, TypeError, ValueError):
            return None
        if len(t) != 3 or len(rvec) != 3:
            return None
        return cls(t=t, rvec=rvec)  # type: ignore[arg-type]


@dataclass(frozen=True)
class ArmCorrection:
    """How the arm really stands at each elevation, against the one hinge the
    model has: a small turn and shift of the whole arm, in the frame the table
    turns in. A table over the elevation the encoder READS (before the EL
    scale), as `markermap.core` solves it: straight lines between its entries,
    the end entries held beyond them."""

    el_deg: tuple[float, ...]        # rising
    rot_deg: tuple[Vec3, ...]        # rotation vector at each, degrees
    shift_mm: tuple[Vec3, ...]

    def at(self, el_deg: float) -> MountTransform:
        """The correction at one elevation reading."""
        def value(rows: tuple[Vec3, ...], unit: float = 1.0) -> Vec3:
            x, y, z = (unit * float(np.interp(el_deg, self.el_deg, column))
                       for column in zip(*rows))
            return (x, y, z)

        return MountTransform(t=value(self.shift_mm),
                              rvec=value(self.rot_deg, math.pi / 180.0))

    @classmethod
    def from_dict(cls, d: dict | None) -> "ArmCorrection | None":
        """Build from the persisted `{"el_deg", "rot_deg", "shift_mm"}` form
        (`arm_correction`). None → None: an arm that is one hinge. A table
        that cannot be used raises ValueError (see `arm_correction_table`)."""
        table = arm_correction_table(d)
        if table is None:
            return None
        el, rows = table
        return cls(el_deg=tuple(el.tolist()),
                   rot_deg=tuple(map(tuple, np.degrees(rows[:, :3]).tolist())),
                   shift_mm=tuple(map(tuple, rows[:, 3:].tolist())))


def scan_extrinsic(calib_extrinsic: dict | None, calib_report: dict | None,
                   seat: dict | None) -> dict | None:
    """The camera mount the poses of ONE scan are computed with, as a dict
    (`calib_extrinsic`'s form): the one the scan's own photograph of the tiles
    gave (`seat`, the manifest's `camera_seat`), or the calibration's when
    there is none. A seat completes the calibration it was measured under and
    no other, so under any other the calibration's own mount stands."""
    if not calib_extrinsic or not seat or not seat.get("mount"):
        return calib_extrinsic
    report = calib_report if isinstance(calib_report, dict) else {}
    return seat["mount"] if seat.get("calibration") == report.get("when") else calib_extrinsic


class RigGraph:
    """Thin query wrapper around a `TransformManager`. Every accessor takes a
    frame name (see the `FRAME_*` constants) and an optional reference frame."""

    def __init__(self, tm: TransformManager) -> None:
        self.tm = tm

    def matrix(self, frame: str, ref: str = FRAME_WORLD) -> np.ndarray:
        """4x4 transform mapping points in `frame` into `ref`."""
        return self.tm.get_transform(frame, ref)

    def position(self, frame: str, ref: str = FRAME_WORLD) -> Vec3:
        """Origin of `frame` expressed in `ref`."""
        m = self.tm.get_transform(frame, ref)
        return (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))

    def rotation(self, frame: str, ref: str = FRAME_WORLD) -> np.ndarray:
        """3x3 rotation of `frame` relative to `ref`."""
        return self.tm.get_transform(frame, ref)[:3, :3]

    def quat(self, frame: str, ref: str = FRAME_WORLD) -> Quat:
        """Orientation of `frame` relative to `ref` as a quaternion (x,y,z,w)."""
        return matrix_to_quat(self.rotation(frame, ref))


def _az_about_axis(az_deg: float, axis_xy: tuple[float, float]) -> np.ndarray:
    """Azimuth rotation about the vertical line through `axis_xy`. The composite
    `Translate(C)·Rz(az)·Translate(-C)` has rotation `Rz` and translation
    `C − Rz·C`."""
    c = np.array([axis_xy[0], axis_xy[1], 0.0])
    rz = Rotation.from_euler("z", az_deg, degrees=True).as_matrix()
    return homogeneous(rz, c - rz @ c)


def build_rig_graph(
    az_deg: float,
    el_deg: float,
    mount: MountTransform,
    turntable_axis: tuple[float, float] | None = None,
    board: MountTransform | None = None,
    rocker: MountTransform | None = None,
    correction: MountTransform | None = None,
) -> RigGraph:
    """Build the rig frame graph at a given encoder pose.

    `turntable_axis` offsets the azimuth rotation axis; `board`, when given,
    adds a `board` frame at its world placement so board-relative queries work.

    `rocker` is the EL-axis correction solved by the hand-eye refine: the real
    elevation axis is neither exactly horizontal nor through the AZ axis, so a
    constant transform is inserted BEFORE the elevation rotation:
    `T_el<-az = T_rocker · Ry(-el)`. Its observable DOF are the out-of-
    horizontal tilt (rvec = (rx, 0, 0)) and the radial offset (t = (px, 0, 0)).
    Everything else is degenerate: rotation about Z / translation along Z
    commute with the azimuth spin and are absorbed by the board placement;
    ry is an EL-zero shift and py lies along the EL axis — both absorbed by
    the camera mount. None = the ideal axis (legacy behaviour, exact).

    `correction` is the arm's correction at this elevation
    (`ArmCorrection.at`); it moves the arm as a whole, before the rocker.
    """
    tm = TransformManager(strict_check=False)

    tm.add_transform(FRAME_AZ, FRAME_WORLD,
                     _az_about_axis(az_deg, turntable_axis or (0.0, 0.0)))
    el_edge = homogeneous(el_matrix(el_deg), (0.0, 0.0, 0.0))
    if rocker is not None:
        el_edge = rocker.as_matrix() @ el_edge
    if correction is not None:
        el_edge = correction.as_matrix() @ el_edge
    tm.add_transform(FRAME_EL, FRAME_AZ, el_edge)
    tm.add_transform(FRAME_CAMERA, FRAME_EL, mount.as_matrix())
    tm.add_transform(FRAME_CAMERA_OBJ, FRAME_CAMERA,
                     homogeneous(RX180, (0.0, 0.0, 0.0)))

    if board is not None:
        tm.add_transform(FRAME_BOARD, FRAME_WORLD, board.as_matrix())

    return RigGraph(tm)
