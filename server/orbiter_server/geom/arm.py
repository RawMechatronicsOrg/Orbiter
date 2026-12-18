"""The v4 two-beam arm as a kinematic chain, read from the CAD export.

What the elevation rotor carries (cad/v4/README.md, "The FreeCAD assembly"):

    EL rotor ── 25x25 orbit arm
      └─ cross slide, along the orbit arm ──▶ cross clamp + D25 tube
           ├─ laser slide, along the tube ──▶ laser mount
           │     (tube base clamp :1, collet mount, ball, line laser 12x30)
           └─ phone slide along the tube
              + phone tilt about it ──────▶ phone clamp
                 (tube base clamp :2, jaws, Galaxy S24 dummy)

Everything here is taken from the export, nothing is measured by eye:

  * the joints (point, axis, range from the pose the model is in) from
    `cad/v4/freecad/build_report.json`, in FreeCAD's frame, moved into the
    GLB's frame by `azimuth_axis_shift_mm` of `cad/v4/assembly/Orbiter.json`;
  * the elevation the model was exported at from the direction of the cross
    clamp's slider, which runs along the orbit arm (el = 0 is the arm level:
    that is where the operator zeroes the EL encoder, `encoder_init.py`);
  * the camera from the phone dummy's lens glass in the GLB: the middle of
    the three rear lenses, the S24's main (wide) camera;
  * the laser from the dummy's brass body and its glass rod lens.

A setting is the value of its Fusion joint, so the numbers match the Fusion
document: the model sits at cross 38.408 mm, laser −136.344 mm, phone
−234.152 mm and tilt −14.997° (Fusion "Orbiter" v270, `kinematic_joints.json`
of the Fusion export). `build_report.json` gives each range relative to that
pose; adding the two gives the Fusion limits (−8…+60 mm, ±15°, as the README
says).

The chain ends in the mounts the rest of the server already uses: a camera
mount X (camera frame in the EL frame, `rig.MountTransform`), so a pose is
`Az(az)·El(el)·X` exactly as for a calibrated X (`pose.compute_camera_pose_x`).
The EL frame is the server's math frame at el = 0: origin where the azimuth
and elevation axes cross, +X the arm's direction at az = el = 0 (world +Y),
+Z up; world → math is a −90° turn about Z (the inverse of
`scene_graph._MATH_YAW_CCW_DEG`).

Frames of the two tools:

  * camera — OpenCV (x right, y down, z forward) in the sensor's own
    landscape orientation: Android rear cameras are mounted 90° to the
    portrait screen, so image +x points to the phone's bottom edge and +y to
    its left edge (seen from the screen). Same orientation as a calibrated X;
    the capture pipeline turns it into the stored pixels' frame.
  * laser — origin on the rod lens, z along the beam, x along the rod lens'
    axis (the normal of the fan: a rod lens spreads the beam across its own
    axis), y the direction the fan spreads in. The ball joint is not a joint
    of the model: the laser points as it does in the CAD; the real plane
    comes from a laser calibration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from .rig import MountTransform
from .rig_model import RigModel, load_rig, rig_glb_path
from .transforms import el_matrix, homogeneous, matrix_to_rotvec, rotvec_to_matrix

AZ_ROTOR = "ORB_ROTOR_base"
EL_ROTOR = "ORB_ROTOR_elevation"

CROSS, LASER, PHONE = "cross", "laser", "phone"

#: Setting → (build_report joint, the build_report range key, Fusion value
#: in the exported model).
_SETTINGS: dict[str, tuple[str, str, float]] = {
    "cross_slide_mm": ("Cross clamp on OrbitArm", "slide_mm_from_model", 38.408),
    "laser_slide_mm": ("Laser clamp on tube", "slide_mm_from_model", -136.344),
    "phone_slide_mm": ("Phone clamp on tube", "slide_mm_from_model", -234.152),
    "phone_tilt_deg": ("Phone clamp on tube", "turn_deg_from_model", 345.003 - 360.0),
}

#: The parts of each moving link, by a piece of their GLB node name. They are
#: flat children of the elevation rotor; the counts are those of the FreeCAD
#: links (`build_report.json` → assembly.links), which the tests check.
_LINK_PARTS: dict[str, tuple[str, ...]] = {
    CROSS: ("Cross Clamp 25sq-D25", "Tube D25x1.5"),
    LASER: ("Tube Base Clamp D25:1", "Laser Ball Collet Mount", "Laser Ball on Collet Mount"),
    PHONE: ("Tube Base Clamp D25:2", "Phone Tube Group", "Phone holder centre screw"),
}
LINK_NAMES = {CROSS: "Cross clamp and tube", LASER: "Laser mount", PHONE: "Phone clamp"}

#: The two clamps that slide on the tube, one part of each link: they share
#: the tube, so their slides must leave them apart (`ArmModel.clamp_gap_mm`).
_TUBE_CLAMPS = {LASER: "Tube Base Clamp D25:1", PHONE: "Tube Base Clamp D25:2"}

_PHONE_NODE = "Galaxy S24"
_LASER_NODE = "Line Laser 12x30"

#: Lever (mm) that turns an optical-axis error into millimetres for the fit:
#: about the lens-to-subject distance, so 1° weighs like ~4 mm of position.
_AXIS_LEVER_MM = 240.0

#: World (GLB, Z up) → math frame rotation: −90° about Z, (x, y, z) → (y, −x, z).
_WORLD_TO_MATH = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class ArmSettings:
    """The arm's adjustments, in Fusion joint values (mm, degrees)."""

    cross_slide_mm: float
    laser_slide_mm: float
    phone_slide_mm: float
    phone_tilt_deg: float

    def as_dict(self) -> dict[str, float]:
        return {f.name: float(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class Joint:
    name: str
    point: tuple[float, float, float]   # on the axis, world mm, model pose
    axis: tuple[float, float, float]    # unit, world, model pose


@dataclass(frozen=True)
class ArmFit:
    """The arm settings that best explain a calibrated camera mount.

    `position_mm` / `axis_deg` are what the CAD chain cannot explain at those
    settings: how far the calibrated lens sits from the chain's, and the
    angle between the optical axes. `roll_deg` is the turn about the optical
    axis between the two camera frames; it is not fitted (a quarter turn there
    is the image orientation, not the arm). `at_limit` names settings the fit
    pushed to a joint limit, `clamp_gap_mm` is the gap left between the two
    tube clamps (negative: they would overlap)."""

    settings: ArmSettings
    position_mm: float
    axis_deg: float
    roll_deg: float
    at_limit: tuple[str, ...]
    clamp_gap_mm: float

    def as_dict(self) -> dict:
        return {
            "settings": self.settings.as_dict(),
            "position_mm": round(self.position_mm, 3),
            "axis_deg": round(self.axis_deg, 3),
            "roll_deg": round(self.roll_deg, 2),
            "at_limit": list(self.at_limit),
            "clamp_gap_mm": round(self.clamp_gap_mm, 2),
        }


# ── small geometry helpers ─────────────────────────────────────────────────

def _translate(v: np.ndarray) -> np.ndarray:
    return homogeneous(np.eye(3), v)


def _turn_about_line(point: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    """Rotation by `deg` (right hand) about the line through `point` along `axis`."""
    r = Rotation.from_rotvec(axis * math.radians(deg)).as_matrix()
    return homogeneous(r, point - r @ point)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _principal_axes(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre (middle of the extents along the axes) and the principal axes as
    rows, largest spread first. The mean of the vertices would lean toward
    wherever the mesh is dense; the middle of the extents does not."""
    mean = v.mean(axis=0)
    _, _, vt = np.linalg.svd(v - mean, full_matrices=False)
    proj = (v - mean) @ vt.T
    mid = (proj.min(axis=0) + proj.max(axis=0)) / 2.0
    return mean + mid @ vt, vt


def _pieces(verts: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """Vertex sets of the connected pieces of one mesh (one material of a
    part holds several bodies: the phone's three lens glasses are one mesh)."""
    keys, inverse = np.unique(np.round(verts, 4), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    f = inverse[faces]
    n = len(keys)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    count, label = connected_components(
        coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    return [keys[label == i] for i in range(count)]


def _frame(origin: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return homogeneous(np.column_stack((x, y, z)), origin)


# ── reading the export ─────────────────────────────────────────────────────

def _node_under(rig: RigModel, parent: str, piece: str) -> str:
    hits = [n for n in rig.children(parent) if piece in n]
    if len(hits) != 1:
        raise ValueError(f"expected one node named like {piece!r} under {parent}, found {hits}")
    return hits[0]


def _camera_in_model(rig: RigModel) -> np.ndarray:
    """World ← camera of the S24's main camera, at the model pose."""
    node = _node_under(rig, EL_ROTOR, _PHONE_NODE)
    meshes = rig.meshes(node)
    body_centre, body_axes = _principal_axes(np.vstack([v for _, v, _ in meshes]))
    # The lens glasses: the three small round pieces of the black glass.
    lenses = [
        p for material, v, f in meshes if "Black" in material
        for p in _pieces(v, f) if 8.0 < float(np.ptp(p, axis=0).max()) < 12.0
    ]
    if len(lenses) != 3:
        raise ValueError(f"expected the S24's three rear lenses, found {len(lenses)}")
    long_axis = body_axes[0]
    centres = [_principal_axes(p)[0] for p in lenses]
    centres.sort(key=lambda c: float(c @ long_axis))
    top = _unit(long_axis if float((centres[1] - body_centre) @ long_axis) > 0 else -long_axis)
    main = centres[1]                       # top to bottom: ultra wide, wide, tele
    glass = next(p for p in lenses if np.allclose(_principal_axes(p)[0], main))
    z = _principal_axes(glass)[1][2]        # the glass disc's normal
    if float((main - body_centre) @ z) < 0:
        z = -z                              # out of the back
    up = _unit(top - (top @ z) * z)
    screen = -z
    right = np.cross(up, screen)            # the phone's right edge, seen from the screen
    return _frame(main, -up, -right, z)


def _laser_in_model(rig: RigModel) -> np.ndarray:
    """World ← laser frame (see the module docstring), at the model pose."""
    node = _node_under(rig, EL_ROTOR, _LASER_NODE)
    meshes = rig.meshes(node)
    body = np.vstack([v for material, v, _ in meshes if "Brass" in material])
    glass = np.vstack([v for material, v, _ in meshes if "Glass" in material])
    body_centre, body_axes = _principal_axes(body)
    rod_centre, rod_axes = _principal_axes(glass)
    z = body_axes[0]
    if float((rod_centre - body_centre) @ z) < 0:
        z = -z
    x = _unit(rod_axes[0] - (rod_axes[0] @ z) * z)
    return _frame(rod_centre, x, np.cross(z, x), z)


class ArmModel:
    """The v4 arm: settings → link motions, camera and laser mounts, and the
    fit of settings to a calibrated camera mount."""

    def __init__(self, rig: RigModel, report: dict, export: dict) -> None:
        shift = np.asarray(export["azimuth_axis_shift_mm"], dtype=float)
        joints = {j["name"]: j for j in report["assembly"]["joints"]}
        self.link_counts = dict(report["assembly"]["links"])

        def joint(name: str) -> Joint:
            j = joints[name]
            return Joint(name, tuple(np.asarray(j["origin_mm"], float) + shift),
                         tuple(_unit(np.asarray(j["axis"], float))))

        self.joints = {name: joint(name) for name in
                       ("Elevation shaft", "Cross clamp on OrbitArm",
                        "Laser clamp on tube", "Phone clamp on tube")}

        model_values, limits = {}, {}
        for key, (name, rng, value) in _SETTINGS.items():
            lo, hi = joints[name][rng]
            model_values[key] = value
            limits[key] = (value + float(lo), value + float(hi))
        self.model_settings = ArmSettings(**model_values)
        self.limits: dict[str, tuple[float, float]] = limits

        # The AZ-EL crossing, as the scene graph anchors its math frame there.
        el = self.joints["Elevation shaft"]
        if abs(abs(el.axis[0]) - 1.0) > 1e-6:
            raise ValueError(f"the elevation axis is not along world X: {el.axis}")
        az_origin = rig.node_origin(AZ_ROTOR) or (0.0, 0.0, 0.0)
        if abs(el.point[1] - az_origin[1]) > 0.01:
            raise ValueError("the elevation axis does not cross the azimuth axis")
        # The scene turns the elevation rotor about its node; the chain must
        # turn about the same line.
        el_node = rig.node_origin(EL_ROTOR)
        if el_node is None or max(abs(el.point[1] - el_node[1]), abs(el.point[2] - el_node[2])) > 0.01:
            raise ValueError(f"the elevation joint {el.point} is not on the rotor node's axis {el_node}")
        self.anchor = np.array([az_origin[0], az_origin[1], el.point[2]])

        # Elevation of the export: the arm's outward direction is opposite to
        # the cross clamp's slider axis (a positive slide runs toward the EL
        # shaft: at −8 mm the clamp ends at the arm's tip).
        out = _WORLD_TO_MATH @ -np.asarray(self.joints["Cross clamp on OrbitArm"].axis)
        self.el_model_deg = math.degrees(math.atan2(out[2], out[0]))

        self.links = {
            link: tuple(n for n in rig.children(EL_ROTOR) if any(p in n for p in pieces))
            for link, pieces in _LINK_PARTS.items()
        }
        # Each tube clamp's extent along the tube at the model pose, from the
        # tube joint's origin. Both clamps slide along the same line.
        tube = self.joints["Phone clamp on tube"]
        laser_joint = self.joints["Laser clamp on tube"]
        if not (np.allclose(tube.axis, laser_joint.axis, atol=1e-6)
                and np.allclose(tube.point, laser_joint.point, atol=0.01)):
            raise ValueError("the laser and phone clamps do not slide along the same line")
        axis = np.asarray(tube.axis)
        self._clamp_span: dict[str, tuple[float, float]] = {}
        for link, piece in _TUBE_CLAMPS.items():
            node = next(n for n in self.links[link] if n.endswith(piece))
            along = np.vstack([v for _, v, _ in rig.meshes(node)]) @ axis - float(np.asarray(tube.point) @ axis)
            self._clamp_span[link] = (float(along.min()), float(along.max()))
        self.camera_model = _camera_in_model(rig)
        self.laser_model = _laser_in_model(rig)
        # math (EL frame at el = 0) ← world at the model pose
        to_math = homogeneous(_WORLD_TO_MATH, -_WORLD_TO_MATH @ self.anchor)
        self._el_frame_from_model = homogeneous(el_matrix(-self.el_model_deg), (0, 0, 0)) @ to_math

    # ── settings ──────────────────────────────────────────────────────────

    def settings(self, **values: float | None) -> ArmSettings:
        """Settings from the given values, the model's for those missing or
        None. Raises ValueError outside a joint's range."""
        out = self.model_settings.as_dict()
        for key, value in values.items():
            if key not in out:
                raise ValueError(f"unknown arm setting {key!r}")
            if value is not None:
                lo, hi = self.limits[key]
                if not lo - 1e-6 <= float(value) <= hi + 1e-6:
                    raise ValueError(f"{key} = {value} is outside {lo:.3f} … {hi:.3f}")
                out[key] = float(value)
        return ArmSettings(**out)

    def settings_lenient(self, **values: float | None) -> tuple[ArmSettings, tuple[str, ...]]:
        """`settings`, except that a value outside its joint's range is
        dropped alone (the model's value is used for it) instead of raising.
        Returns the settings and the dropped keys."""
        good, dropped = {}, []
        for key, value in values.items():
            if key not in self.limits:
                raise ValueError(f"unknown arm setting {key!r}")
            try:
                self.settings(**{key: value})
                good[key] = value
            except ValueError:
                dropped.append(key)
        return self.settings(**good), tuple(dropped)

    def clamp_gap_mm(self, s: ArmSettings) -> float:
        """Gap along the tube between the laser clamp and the phone clamp at
        `s`; negative when they would overlap (either clamp may be the outer
        one). The jaws and the laser mount stand off the tube at other angles
        and are not checked."""
        m = self.model_settings
        l_lo, l_hi = (v + s.laser_slide_mm - m.laser_slide_mm for v in self._clamp_span[LASER])
        p_lo, p_hi = (v + s.phone_slide_mm - m.phone_slide_mm for v in self._clamp_span[PHONE])
        return max(l_lo - p_hi, p_lo - l_hi)

    # ── the chain ─────────────────────────────────────────────────────────

    def link_motions(self, s: ArmSettings) -> dict[str, np.ndarray]:
        """For each link, the 4x4 world transform that moves its parts from
        where the model has them to where `s` puts them (model elevation)."""
        m = self.model_settings
        cross = self.joints["Cross clamp on OrbitArm"]
        tube = self.joints["Phone clamp on tube"]
        laser = self.joints["Laser clamp on tube"]
        t_cross = _translate(np.asarray(cross.axis) * (s.cross_slide_mm - m.cross_slide_mm))
        t_laser = _translate(np.asarray(laser.axis) * (s.laser_slide_mm - m.laser_slide_mm))
        t_phone = _translate(np.asarray(tube.axis) * (s.phone_slide_mm - m.phone_slide_mm)) \
            @ _turn_about_line(np.asarray(tube.point), np.asarray(tube.axis),
                               s.phone_tilt_deg - m.phone_tilt_deg)
        return {CROSS: t_cross, LASER: t_cross @ t_laser, PHONE: t_cross @ t_phone}

    def camera_world(self, s: ArmSettings) -> np.ndarray:
        """World ← camera at the model's elevation."""
        return self.link_motions(s)[PHONE] @ self.camera_model

    def laser_world(self, s: ArmSettings) -> np.ndarray:
        """World ← laser at the model's elevation."""
        return self.link_motions(s)[LASER] @ self.laser_model

    def _mount(self, world_T: np.ndarray) -> MountTransform:
        m = self._el_frame_from_model @ world_T
        return MountTransform(t=tuple(float(v) for v in m[:3, 3]),
                              rvec=tuple(float(v) for v in matrix_to_rotvec(m[:3, :3])))

    def camera_mount(self, s: ArmSettings) -> MountTransform:
        """Camera mount X: camera frame in the EL frame, for `Az·El·X`."""
        return self._mount(self.camera_world(s))

    def laser_mount(self, s: ArmSettings) -> MountTransform:
        """The laser's frame in the EL frame, the same way."""
        return self._mount(self.laser_world(s))

    # ── calibration ───────────────────────────────────────────────────────

    def fit(self, x: MountTransform, laser_slide_mm: float | None = None) -> ArmFit:
        """The cross slide, phone slide and phone tilt that put the chain's
        camera closest to a calibrated mount `x` (lens position and optical
        axis; roll is left out, see `ArmFit`). The laser slide is not seen by
        the camera calibration and is passed through."""
        keys = ("cross_slide_mm", "phone_slide_mm", "phone_tilt_deg")
        target_p = np.asarray(x.t, dtype=float)
        target_r = rotvec_to_matrix(x.rvec)
        base = self.settings(laser_slide_mm=laser_slide_mm)

        def chain(p: np.ndarray) -> np.ndarray:
            s = ArmSettings(**{**base.as_dict(), **dict(zip(keys, p))})
            m = self._el_frame_from_model @ self.camera_world(s)
            return m

        def residual(p: np.ndarray) -> np.ndarray:
            m = chain(p)
            return np.concatenate([m[:3, 3] - target_p,
                                   _AXIS_LEVER_MM * (m[:3, 2] - target_r[:, 2])])

        lo = np.array([self.limits[k][0] for k in keys])
        hi = np.array([self.limits[k][1] for k in keys])
        x0 = np.clip([getattr(self.model_settings, k) for k in keys], lo, hi)
        sol = least_squares(residual, x0, bounds=(lo, hi), x_scale=[10.0, 10.0, 5.0])
        m = chain(sol.x)
        z_c, z_t = m[:3, 2], target_r[:, 2]
        axis_deg = math.degrees(math.acos(float(np.clip(z_c @ z_t, -1.0, 1.0))))
        x_c, x_t = m[:3, 0], target_r[:, 0]
        roll = math.degrees(math.atan2(float(np.cross(x_c, x_t) @ z_t), float(x_c @ x_t)))
        span = hi - lo
        at_limit = tuple(k for k, v, a, b, w in zip(keys, sol.x, lo, hi, span)
                         if min(v - a, b - v) < 1e-3 * w)
        settings = ArmSettings(**{**base.as_dict(), **dict(zip(keys, map(float, sol.x)))})
        return ArmFit(settings=settings,
                      position_mm=float(np.linalg.norm(m[:3, 3] - target_p)),
                      axis_deg=axis_deg, roll_deg=roll, at_limit=at_limit,
                      clamp_gap_mm=self.clamp_gap_mm(settings))


def _export_files(glb: Path) -> tuple[Path, Path]:
    """The export report next to the GLB and the FreeCAD build report of the
    same export (`cad/v4/assembly/Orbiter.glb` → `cad/v4/freecad/`)."""
    return glb.with_suffix(".json"), glb.parent.parent / "freecad" / "build_report.json"


@lru_cache(maxsize=2)
def load_arm(glb_path: str | Path | None = None) -> ArmModel:
    """The arm of the rig GLB the server uses (or of `glb_path`). Raises
    FileNotFoundError when the export has no build report beside it (a GLB
    copied without its `cad/v4` folder) and ValueError when the report has no
    joints (the v2 export)."""
    glb = rig_glb_path() if glb_path is None else Path(glb_path).resolve()
    export, report = _export_files(glb)
    for path in (export, report):
        if not path.is_file():
            raise FileNotFoundError(f"arm data not found: {path} (next to {glb})")
    report_data = json.loads(report.read_text(encoding="utf-8"))
    if "joints" not in (report_data.get("assembly") or {}):
        raise ValueError(f"{report} has no arm joints: not a v4 export")
    return ArmModel(load_rig(glb), report_data,
                    json.loads(export.read_text(encoding="utf-8")))
