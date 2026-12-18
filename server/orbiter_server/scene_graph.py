"""Scene-graph builder — turns `ModelState` into an abstract node tree.

This is the ONLY server module with Orbiter domain knowledge about the 3D
scene; the frontend renderer is domain-agnostic and just draws whatever nodes
arrive. A node is a plain JSON-serialisable dict (see `_node`); the node
taxonomy mirrors Viser's (frame / grid / mesh / line_segments / point_cloud /
image_plane / camera_frustum / label).

The rig is drawn in the static world frame (visual az = 0); only the platform
disc (and scan-preview points) rotate with the live azimuth.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from geom.arm import ArmModel, ArmSettings, load_arm
from geom.machine_model import compute_rig
from config import settings
from geom.pose import GeomParams, camera_pose_at
from geom.rig import FRAME_CAMERA, MountTransform, build_rig_graph
from geom.rig_model import load_rig, to_three_name
from geom.scan_path import plan_scan_path
from geom.transforms import (
    matrix_to_quat,
    quat_mul as _quat_mul,
    quat_to_matrix as _quat_to_matrix,
)
from orbiter_model import ModelState

log = logging.getLogger("orbiter.scene_graph")

Node = dict[str, Any]


def _node(
    node_id: str,
    node_type: str,
    props: dict[str, Any],
    *,
    parent: str | None = None,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quaternion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    visible: bool = True,
    pickable: bool = False,
) -> Node:
    """Build one scene node. `transform` is local (relative to `parent`)."""
    return {
        "id": node_id,
        "parent": parent,
        "type": node_type,
        "transform": {
            "position": list(position),
            "quaternion": list(quaternion),
            "scale": list(scale),
        },
        "visible": visible,
        "pickable": pickable,
        "props": props,
    }


def _rot_z(deg: float) -> tuple[float, float, float, float]:
    """Quaternion for a rotation about +Z by `deg`."""
    half = math.radians(deg) / 2.0
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _to_platform_local(
    pos: tuple[float, float, float],
    az_deg: float,
    math_anchor: tuple[float, float, float],
    subj_centre: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Re-frame a stored OBJECT/math-frame camera position
    (`camera_pose_at(az, el).camera_xyz_mm`) into the `platform_spin` LOCAL
    frame, so that under platform_spin it renders EXACTLY where the LIVE camera
    sits at that azimuth (and then rotates with the disc).

    The live-camera path maps math→world as `math_anchor + Rz90·p` (scene
    build, the `cam_world` line) while platform_spin applies `Rz(−az)`. Solving
    for the local position that lands on the live camera at the capture az:
        local = Rz(az)·(math_anchor − subj_centre) + Rz90·p
    (numerically verified to coincide with the live camera to ~0 mm). The
    matching orientation is `_quat_mul(_rot_z(90), stored_quat)`.
    """
    a = math.radians(az_deg)
    ca, sa = math.cos(a), math.sin(a)
    dx = math_anchor[0] - subj_centre[0]
    dy = math_anchor[1] - subj_centre[1]
    dz = math_anchor[2] - subj_centre[2]
    # Rz(az)·(dx,dy,dz)  +  Rz90·pos   (Rz90: (x,y,z) → (−y, x, z))
    return (
        ca * dx - sa * dy - pos[1],
        sa * dx + ca * dy + pos[0],
        dz + pos[2],
    )


def _rot_x(deg: float) -> tuple[float, float, float, float]:
    """Quaternion for a rotation about +X by `deg`."""
    half = math.radians(deg) / 2.0
    return (math.sin(half), 0.0, 0.0, math.cos(half))


def _slug(name: str) -> str:
    """`ORB_ROTOR_base` -> `orb_rotor_base`, `OrbitArm:1` -> `orbitarm_1` —
    colon isn't friendly in a node id."""
    return name.replace(":", "_").lower()


def _mesh(
    node_id: str,
    primitive: dict[str, Any],
    color: str,
    *,
    parent: str | None = None,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quaternion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    mat_type: str = "standard",
    pickable: bool = False,
    extra_mat: dict[str, Any] | None = None,
) -> Node:
    material: dict[str, Any] = {"type": mat_type, "color": color}
    if extra_mat:
        material.update(extra_mat)
    return _node(
        node_id, "mesh",
        {"primitive": primitive, "material": material},
        parent=parent, position=position, quaternion=quaternion, pickable=pickable,
    )


_ARM_SETTINGS = ("cross_slide_mm", "laser_slide_mm", "phone_slide_mm", "phone_tilt_deg")


def arm_settings(model: ModelState, arm: ArmModel | None = None) -> ArmSettings:
    """The arm settings of the model (`arm_*` fields, None = the CAD model's
    value). A stored value outside its joint's range (saved against a GLB
    with other limits) is dropped alone, to the CAD model's value, rather
    than failing the scene."""
    arm = arm if arm is not None else load_arm()
    values = {k: getattr(model, f"arm_{k}", None) for k in _ARM_SETTINGS}
    settings, dropped = arm.settings_lenient(**values)
    if dropped:
        log.warning("arm settings out of range, the CAD model's used: %s", ", ".join(dropped))
    return settings


def calibration_applies(model: ModelState) -> bool:
    """Whether the stored geometry calibration was solved on the mechanics
    this server models (`calib_rig_id == rig_id`). One solved on another rig
    GLB (a v2 calibration on the v4 arm) describes a camera mount and EL-axis
    corrections of other mechanics, so no pose may use it."""
    return bool(model.calib_rig_id) and model.calib_rig_id == model.rig_id


def geom_params(model: ModelState) -> GeomParams:
    """Inputs of every camera pose the server computes (scene, scan preview,
    capture manifests). The mount X and the encoder/EL-axis corrections are
    the calibrated ones when a geometry calibration solved on this rig has
    been applied; otherwise X is the v4 arm chain's at the arm settings
    (`geom/arm.py`): the CAD lens of the phone where the clamps put it, with
    no corrections. The tape-measure fields (arm radius, camera offset, pan)
    of the v2 arm are no longer used for poses."""
    calib = calibration_applies(model)
    extrinsic = MountTransform.from_dict(model.calib_extrinsic) if calib else None
    if extrinsic is None:
        extrinsic = load_arm().camera_mount(arm_settings(model))
    return GeomParams(
        extrinsic=extrinsic,
        arm_radius=max(model.arm_radius_mm, 1.0),
        camera_offset=model.camera_offset_mm,
        camera_tilt=0.0,
        camera_pan=model.camera_pan_deg,
        turntable_axis=getattr(model, "turntable_axis", None),
        rocker=MountTransform.from_dict(model.rocker_correction) if calib else None,
        az_harm=(tuple(model.az_encoder_correction)
                 if calib and settings.az_harmonic_enabled
                 and model.az_encoder_correction else None),
        el_scale=model.el_encoder_scale if calib else None,
    )


#: Rig nodes of the v4 GLB (`cad/v4/export_glb.py`). Each rotor empty sits on
#: its axis and parents everything that turns with it, so its subtree is
#: hidden in the static model and re-drawn under a spinning frame. The arm's
#: moving links (`geom/arm.py`) are hidden in the elevation rotor's subtree
#: and re-drawn under frames that carry the arm settings.
_AZ_ROTOR = "ORB_ROTOR_base"         # spindle, 112T pulley, platform insert; about world +Z
_EL_ROTOR = "ORB_ROTOR_elevation"    # shaft, pulley, bar insert, orbit arm and its arm; about world +X
_PLATFORM_PART = "BottomBody:1 / BasePlatformInsert Taper:1"   # the 120 mm platform disc

#: Yaw of the math camera model (deg about world +Z, CCW from above): math +X
#: (the arm direction at az = el = 0) lands on world +Y, where the CAD orbit
#: arm points. Applied at the `rig_math` anchor (NOT at the rig parent), so
#: only the math-frame nodes (camera, frustum, laser) rotate - the static CAD
#: bodies and captures stay put.
_MATH_YAW_CCW_DEG = 90.0

#: Length (mm) of the laser fan drawn from the laser, and its half-angle. A
#: picture only: the real plane comes from a laser calibration.
_LASER_DRAW_MM = 260.0
_LASER_DRAW_HALF_DEG = 30.0


def _link_frame(motion: np.ndarray, pivot: tuple[float, float, float]):
    """Local transform of an arm-link frame under `orbit_spin` (which sits at
    `pivot`), for a link that `motion` moves (world, model pose): with the
    parts' cad_part offset by the same pivot, world = pivot + R_spin·L(p − pivot)
    must equal pivot + R_spin·(motion(p) − pivot)."""
    rot = motion[:3, :3]
    c = np.asarray(pivot, dtype=float)
    t = rot @ c + motion[:3, 3] - c
    return tuple(float(v) for v in t), matrix_to_quat(rot)


def build_scene(model: ModelState) -> list[Node]:
    """Compute the full scene-node list from the current model state.

    Tree (logical groups under one `world` root for the Scene Explorer):

        world
        |- overlays      axes + grid
        |- rig           the machine itself
        |  |- rig_cad        the static GLB
        |  |- platform_spin  rotating subject parts + disc
        |  |- orbit_spin     elevation rotor: shaft, orbit arm and the
        |  |                 arm links (arm_cross / arm_laser / arm_phone)
        |  |- rig_math       math frame: rig_camera, live_frustum, live_laser
        |- capture_layer captures + loaded captures + scan preview
    """
    nodes: list[Node] = []

    # ── world overlays ─────────────────────────────────────────────────────
    nodes.append(_node("overlays", "frame", {}))
    nodes.append(_node("axes", "frame", {"axesLength": 40.0},
                       parent="overlays", visible=model.show_axes))
    nodes.append(_node(
        "grid", "grid",
        {"size": 320.0, "divisions": 16, "color": "#1e3a5a"},
        parent="overlays",
        position=(0.0, 0.0, 0.0),
    ))

    nodes.append(_node("rig", "frame", {}))
    nodes.append(_node("capture_layer", "frame", {}))

    # ── CAD rig — geometry queried from Orbiter.glb (server-side) ─────────
    rig_cad = load_rig()
    _CAD_URL = "/config/rig.glb"
    _CAD_SCALE_MM = 1000.0

    nodes.append(_node(
        "rig_cad", "cad_model",
        {
            "url": _CAD_URL,
            "scale": _CAD_SCALE_MM,
            "convert_y_up": True,
            "hide_parts": [to_three_name(n) for n in (_AZ_ROTOR, _EL_ROTOR)],
        },
        parent="rig",
        position=(0.0, 0.0, 0.0),
    ))

    # ── subject-disk spin (model.az + operator offset around Z) ───────────
    subj_centre = rig_cad.node_origin(_AZ_ROTOR) or (0.0, 0.0, 0.0)
    nodes.append(_node(
        "platform_spin", "frame", {},
        parent="rig",
        position=subj_centre,
        quaternion=_rot_z(
            -(model.az + float(getattr(model, "az_kinematic_offset_deg", 0.0)))
        ),
    ))
    nodes.append(_node(
        f"part_{_slug(_AZ_ROTOR)}", "cad_part",
        {
            "url": _CAD_URL,
            "part_name": to_three_name(_AZ_ROTOR),
            "scale": _CAD_SCALE_MM,
            "convert_y_up": True,
            "pivot_offset": list(subj_centre),
        },
        parent="platform_spin",
    ))

    # ── orbit arm spin (rotation about the elevation axis, world +X) ──────
    # The elevation axis crosses the azimuth axis (both rotor origins have
    # y = 0 in the GLB), so the AZ-EL intersection is the azimuth axis at the
    # elevation axis' height. The GLB has the arm at the elevation it was
    # exported at (`arm.el_model_deg`), so the rotor turns by the difference.
    arm = load_arm()
    arm_now = arm_settings(model, arm)
    geom = geom_params(model)
    orbit_centre = rig_cad.node_origin(_EL_ROTOR) or (0.0, 0.0, 0.0)
    math_anchor = (subj_centre[0], subj_centre[1], orbit_centre[2])

    el_with_offset = model.el + float(getattr(model, "el_kinematic_offset_deg", 0.0))
    rig = compute_rig(
        el_deg=el_with_offset,
        arm_radius_mm=geom.arm_radius,
        camera_offset_mm=geom.camera_offset,
        camera_tilt_deg=geom.camera_tilt,
        camera_pan_deg=geom.camera_pan,
        extrinsic=geom.extrinsic,
        turntable_axis=geom.turntable_axis,
        rocker=geom.rocker,
    )

    nodes.append(_node(
        "orbit_spin", "frame", {},
        parent="rig",
        position=orbit_centre,
        quaternion=_rot_x(el_with_offset - arm.el_model_deg),
    ))
    link_parts = {link: [to_three_name(n) for n in names] for link, names in arm.links.items()}
    nodes.append(_node(
        f"part_{_slug(_EL_ROTOR)}", "cad_part",
        {
            "url": _CAD_URL,
            "part_name": to_three_name(_EL_ROTOR),
            "scale": _CAD_SCALE_MM,
            "convert_y_up": True,
            "pivot_offset": list(orbit_centre),
            "hide_parts": [n for names in link_parts.values() for n in names],
        },
        parent="orbit_spin",
    ))
    # The arm's links, each under a frame that moves it from where the model
    # has it to where the arm settings put it.
    for link, motion in arm.link_motions(arm_now).items():
        position, quaternion = _link_frame(motion, orbit_centre)
        nodes.append(_node(f"arm_{link}", "frame", {}, parent="orbit_spin",
                           position=position, quaternion=quaternion))
        nodes.append(_node(
            f"part_arm_{link}", "cad_part",
            {
                "url": _CAD_URL,
                "part_names": link_parts[link],
                "scale": _CAD_SCALE_MM,
                "convert_y_up": True,
                "pivot_offset": list(orbit_centre),
            },
            parent=f"arm_{link}",
        ))

    # ── subject disk — on top of the platform insert ──────────────────────
    insert_top = rig_cad.part_top_centre(_PLATFORM_PART) or (0.0, 0.0, 0.0)
    disc_height = 15.0
    disc_local = (
        insert_top[0] - subj_centre[0],
        insert_top[1] - subj_centre[1],
        insert_top[2] - subj_centre[2] + disc_height / 2.0,
    )
    nodes.append(_node(
        "platform_disc", "disc_dial",
        {
            "radius": 140.0,
            "height": disc_height,
            "ground_color": "#0e0e12",
            "marks_color": "#f5f5f7",
            "label_color": "#ffffff",
            "tick_step_deg": 5,
            "major_step_deg": 30,
            "label_step_deg": 10,
            "label_major_px": 46,
            "label_minor_px": 22,
        },
        parent="platform_spin",
        position=disc_local,
    ))

    # `rig_math`: anchor for the camera math (camera, frustum, laser). Sits
    # at the AZ-EL axes intersection with a 90 CCW yaw so math +X (arm
    # direction at az=el=0) lands on world +Y.
    nodes.append(_node(
        "rig_math", "frame", {},
        parent="rig",
        position=math_anchor,
        quaternion=_rot_z(_MATH_YAW_CCW_DEG),
    ))

    # The camera: the phone's lens where the arm chain (or the calibration)
    # puts it. Its quaternion is in the sensor's orientation (the phone's ~90°
    # portrait roll is part of the mount), so the frustum takes the sensor's
    # landscape aspect.
    nodes.append(_node(
        "rig_camera", "frame", {},
        parent="rig_math",
        position=rig.camera_pos, quaternion=rig.camera_quat, pickable=True,
    ))
    from camera_stream import stream as _cam_stream
    _frustum_props: dict[str, Any] = {
        "scale": 18.0, "color": "#f97316", "lineWidth": 1.6,
    }
    _aspect = _cam_stream.frame_aspect()
    if _aspect is not None:
        _frustum_props["aspect"] = 1.0 / _aspect if _aspect < 1.0 else _aspect
    nodes.append(_node(
        "live_frustum", "camera_frustum",
        _frustum_props,
        parent="rig_math",
        position=rig.camera_pos, quaternion=rig.camera_quat,
    ))
    nodes.extend(_laser_nodes(arm, arm_now, el_with_offset, geom))

    # ── scan-path preview (planned camera positions) ──────────────────────
    if model.scan_preview:
        nodes.extend(_scan_preview_nodes(model, math_anchor, subj_centre))

    # ── captured frames — show ONE scan at a time. While a saved scan is open
    #    for review (loaded_captures), hide the active recording's frustums so
    #    the two don't overlap ("two scans open"); show only the review. ──────
    if not model.loaded_captures:
        nodes.extend(_capture_nodes(model, math_anchor, subj_centre))

    # ── loaded scan — frustums + photo cards in the absolute world frame ──
    nodes.extend(_loaded_capture_nodes(model, math_anchor))

    # Anything still parent-less goes under `world` as a safety net.
    for n in nodes:
        if n["parent"] is None:
            n["parent"] = "world"
    return [_node("world", "frame", {}), *nodes]


def _laser_nodes(arm: ArmModel, arm_now: ArmSettings, el_deg: float,
                 geom: GeomParams) -> list[Node]:
    """The line laser at the current elevation, in the math frame: its beam
    and the edges of its fan, as the CAD has the laser on its ball."""
    graph = build_rig_graph(0.0, el_deg, arm.laser_mount(arm_now), rocker=geom.rocker)
    position = graph.position(FRAME_CAMERA)
    half = math.radians(_LASER_DRAW_HALF_DEG)
    reach = _LASER_DRAW_MM
    edge = (0.0, reach * math.sin(half), reach * math.cos(half))
    points = [
        [0.0, 0.0, 0.0], [0.0, 0.0, reach],
        [0.0, 0.0, 0.0], list(edge),
        [0.0, 0.0, 0.0], [edge[0], -edge[1], edge[2]],
        list(edge), [edge[0], -edge[1], edge[2]],
    ]
    return [
        _node("live_laser", "frame", {}, parent="rig_math",
              position=position, quaternion=graph.quat(FRAME_CAMERA)),
        _node("live_laser_fan", "line_segments",
              {"points": points, "color": "#ef4444", "transparent": True, "opacity": 0.8},
              parent="live_laser"),
    ]


#: Distance (units) from a capture frustum's apex to its base along the local
#: optical axis (-Z). Shared by the frustum (`scale`) and the photo card so the
#: card lands on the frustum base.
_CAPTURE_FRUSTUM_SCALE = 14.0


def _frustum_with_card(
    *,
    fid: str,
    cid: str,
    apex_pos: tuple[float, float, float],
    stored_quat,
    sw,
    sh,
    url: str | None,
    parent: str,
    color: str,
) -> list[Node]:
    """Emit a wireframe camera frustum + (optional) textured photo card for one
    capture. `apex_pos` is the apex in the PARENT frame; `stored_quat` is the
    capture's object-frame three.js quaternion (we apply the +90° math→world
    yaw the live camera uses). Aspect from stored_width/height (portrait photo
    → tall frustum). Shared by live captures (platform frame) and loaded-review
    captures (scene root), so both render identically."""
    frustum_quat = _quat_mul(_rot_z(90.0), tuple(stored_quat))
    aspect = (float(sw) / float(sh)) if (sw and sh and sw > 0 and sh > 0) else None
    fprops: dict[str, Any] = {
        "scale": _CAPTURE_FRUSTUM_SCALE, "color": color, "lineWidth": 1.2,
    }
    if aspect is not None:
        fprops["aspect"] = aspect
    out = [_node(
        fid, "camera_frustum", fprops,
        parent=parent, position=apex_pos, quaternion=frustum_quat, pickable=True,
    )]
    if url:
        a = aspect if aspect is not None else 1.4
        card_w, card_h = (12.0, 12.0 / a) if a >= 1.0 else (12.0 * a, 12.0)
        # Slide the card to the frustum base: apex + R(quat)·(0, 0, -scale).
        fwd = _quat_to_matrix(frustum_quat) @ np.array(
            [0.0, 0.0, -_CAPTURE_FRUSTUM_SCALE],
        )
        card_pos = (
            apex_pos[0] + float(fwd[0]),
            apex_pos[1] + float(fwd[1]),
            apex_pos[2] + float(fwd[2]),
        )
        out.append(_node(
            cid, "image_plane",
            {"url": url, "width": card_w, "height": card_h},
            parent=parent, position=card_pos, quaternion=frustum_quat,
            pickable=True,
        ))
    return out


def _loaded_capture_nodes(
    model: ModelState,
    math_anchor: tuple[float, float, float],
) -> list[Node]:
    """Frustums + photo cards for a stored scan opened for review. They sit at
    the scene root (NOT under the rotating platform), but use the SAME math→world
    map as the live camera — `math_anchor + Rz90·p` plus the +90° yaw on the
    quaternion — so orientation matches and thumbnails show. Fixes the old
    wrong-rotation / no-thumbnail review render."""
    out: list[Node] = []
    for i, cap in enumerate(model.loaded_captures):
        xyz = cap.get("camera_xyz_mm") or {}
        px, py, pz = xyz.get("x", 0.0), xyz.get("y", 0.0), xyz.get("z", 0.0)
        # math→world: math_anchor + Rz90·p  (Rz90: (x,y,z) → (−y, x, z)) — the
        # exact map build_scene applies to the live camera position.
        apex_pos = (math_anchor[0] - py, math_anchor[1] + px, math_anchor[2] + pz)
        cap_index = cap.get("index", i)
        out.extend(_frustum_with_card(
            fid=f"loaded_{cap_index}",
            cid=f"loaded_card_{cap_index}",
            apex_pos=apex_pos,
            stored_quat=cap.get("camera_quat") or [0.0, 0.0, 0.0, 1.0],
            sw=cap.get("stored_width"),
            sh=cap.get("stored_height"),
            url=cap.get("thumb_tiny_url") or cap.get("thumb_url"),
            parent="capture_layer",
            color="#fbbf24",
        ))
    return out


def _capture_nodes(
    model: ModelState,
    math_anchor: tuple[float, float, float],
    subj_centre: tuple[float, float, float],
) -> list[Node]:
    """A wireframe frustum + a textured photo card per captured frame.

    Captures live in the platform frame so they swirl with the disc as the
    live azimuth changes. The stored object-frame pose is re-framed into
    platform_spin-local so each frustum lands exactly on the LIVE camera at its
    capture azimuth (see `_to_platform_local`) — no more 90°/offset desync from
    the live camera.

    For each capture we emit:
      * `capture_{index}`      — the wireframe frustum (apex at the camera).
      * `capture_card_{index}` — an `image_plane` textured with the capture's
        thumbnail, placed at the frustum BASE and facing the same way, so the
        photo is visible at the frustum.
    The two share the SAME index so the UI can map either id back to the
    capture.
    """
    out: list[Node] = []
    for i, cap in enumerate(model.captures):
        xyz = cap.get("camera_xyz_mm") or {}
        pos = (xyz.get("x", 0.0), xyz.get("y", 0.0), xyz.get("z", 0.0))
        az0 = float(cap.get("az_deg", 0.0))
        cap_index = cap.get("index", i)
        # Re-frame into platform_spin-local so the frustum lands on the LIVE
        # camera at its capture azimuth (see `_to_platform_local`).
        out.extend(_frustum_with_card(
            fid=f"capture_{cap_index}",
            cid=f"capture_card_{cap_index}",
            apex_pos=_to_platform_local(pos, az0, math_anchor, subj_centre),
            stored_quat=cap.get("camera_quat") or [0.0, 0.0, 0.0, 1.0],
            sw=cap.get("stored_width"),
            sh=cap.get("stored_height"),
            url=cap.get("thumb_tiny_url") or cap.get("thumb_url"),
            parent="platform_spin",
            color="#22d3ee",
        ))
    return out


def _scan_preview_nodes(
    model: ModelState,
    math_anchor: tuple[float, float, float],
    subj_centre: tuple[float, float, float],
) -> list[Node]:
    """A point-cloud preview of the active MotionPlanner path — the discrete
    ring-grid sampled at each planned camera position. The cloud sits under
    the rotating platform so it swirls with the live AZ."""
    mp = model.motion_plan or {}
    d = mp.get("discrete") or {}
    path = plan_scan_path(
        float(d.get("el_start_deg", 0.0)),
        float(d.get("el_max_deg", 60.0)),
        int(d.get("el_steps", 4)),
        float(d.get("az_step_deg", 20.0)),
    )
    if not path:
        return []
    geom = geom_params(model)
    positions: list[float] = []
    for pt in path:
        pose = camera_pose_at(pt.az_deg, pt.el_deg, geom)
        positions.extend(
            _to_platform_local(
                pose.camera_xyz_mm, pt.az_deg, math_anchor, subj_centre,
            )
        )
    # Node type is `point_cloud` (the UI registry name); a `points` type would
    # render as an empty group and the preview would be invisible.
    return [_node(
        "scan_preview", "point_cloud",
        {"positions": positions, "color": "#a78bfa", "pointSize": 5.0},
        parent="platform_spin",
    )]


def diff(prev: dict[str, Node], nodes: list[Node]) -> dict[str, Any]:
    """Compute a scene_update payload (added / updated / removed)."""
    cur = {n["id"]: n for n in nodes}
    added = [n for nid, n in cur.items() if nid not in prev]
    removed = [nid for nid in prev if nid not in cur]
    updated: list[dict[str, Any]] = []
    for nid, n in cur.items():
        old = prev.get(nid)
        if old is None or old == n:
            continue
        patch: dict[str, Any] = {"id": nid}
        for key in ("parent", "type", "transform", "props", "visible", "pickable"):
            if old.get(key) != n.get(key):
                patch[key] = n[key]
        updated.append(patch)
    return {"added": added, "updated": updated, "removed": removed}
