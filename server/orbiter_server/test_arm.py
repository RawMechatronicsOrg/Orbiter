"""The v4 two-beam arm chain (`geom/arm.py`) against the CAD export.

The chain is built from `cad/v4/freecad/build_report.json` (joints) and the
GLB (lens, laser). These tests check it against what the GLB's meshes say on
their own: that the joint axes run along the parts they move along, that each
range ends where a part meets another, and that the chain puts the camera
where the GLB has the lens.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geom.arm import CROSS, LASER, LINK_NAMES, PHONE, load_arm
from geom.pose import compute_camera_pose_x
from geom.rig import MountTransform
from geom.rig_model import load_rig

CAD = Path(__file__).resolve().parents[2] / "cad"
GLB = CAD / "v4" / "assembly" / "Orbiter.glb"


@pytest.fixture(scope="module")
def arm():
    return load_arm(GLB)


@pytest.fixture(scope="module")
def rig():
    return load_rig(GLB)


def _verts(rig, piece: str) -> np.ndarray:
    hits = [n for n in rig.children("ORB_ROTOR_elevation") if n.endswith(piece)]
    assert len(hits) == 1, hits
    return np.vstack([v for _, v, _ in rig.meshes(hits[0])])


def _long_axis(v: np.ndarray) -> np.ndarray:
    _, _, vt = np.linalg.svd(v - v.mean(axis=0), full_matrices=False)
    return vt[0]


def _moved(motion: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v @ motion[:3, :3].T + motion[:3, 3]


def _math_to_world(arm, p) -> np.ndarray:
    """The scene's math → world map: anchor + Rz(90°)·p."""
    return arm.anchor + np.array([-p[1], p[0], p[2]])


# ── the joints against the meshes ──────────────────────────────────────────

def _centreline(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Direction from the centre of one end face of a straight part to the
    other's, the ends taken along `axis`. (Principal axes would lean toward
    the holes and slots of the part.)"""
    p = v @ axis
    lo, hi = v[p < p.min() + 1.0], v[p > p.max() - 1.0]
    d = (hi.min(axis=0) + hi.max(axis=0)) / 2 - (lo.min(axis=0) + lo.max(axis=0)) / 2
    return d / np.linalg.norm(d)


def test_joint_axes_run_along_the_parts(arm, rig) -> None:
    tube = _verts(rig, "Tube D25x1.5:1")
    orbit_arm = np.vstack([v for _, v, _ in rig.meshes("OrbitArm:1")])
    for name in ("Laser clamp on tube", "Phone clamp on tube"):
        axis = np.asarray(arm.joints[name].axis)
        assert float(axis @ _centreline(tube, axis)) == pytest.approx(1.0, abs=1e-9)
    axis = np.asarray(arm.joints["Cross clamp on OrbitArm"].axis)
    assert float(axis @ _centreline(orbit_arm, axis)) == pytest.approx(1.0, abs=1e-9)
    assert arm.joints["Elevation shaft"].axis == pytest.approx((-1.0, 0.0, 0.0))


def test_tube_joint_line_is_the_tube_centreline(arm, rig) -> None:
    tube = _verts(rig, "Tube D25x1.5:1")
    lo, hi = tube.min(axis=0), tube.max(axis=0)
    point = np.asarray(arm.joints["Phone clamp on tube"].point)
    assert point[1:] == pytest.approx(((lo + hi) / 2)[1:], abs=0.05)
    assert hi[0] - lo[0] == pytest.approx(500.0, abs=0.05)   # README: a 500 mm tube


def test_elevation_axis_is_the_rotor_node(arm, rig) -> None:
    node = np.asarray(rig.node_origin("ORB_ROTOR_elevation"))
    assert arm.anchor == pytest.approx([0.0, 0.0, node[2]], abs=0.01)
    assert np.asarray(arm.joints["Elevation shaft"].point)[1:] == pytest.approx(node[1:], abs=0.01)


def test_links_are_the_freecad_links(arm) -> None:
    for link, parts in arm.links.items():
        assert len(parts) == arm.link_counts[LINK_NAMES[link]], (link, parts)
    assert any("Galaxy S24" in n for n in arm.links[PHONE])
    assert any("Line Laser" in n for n in arm.links[LASER])
    assert not set(arm.links[CROSS]) & (set(arm.links[PHONE]) | set(arm.links[LASER]))
    assert not set(arm.links[PHONE]) & set(arm.links[LASER])


def test_ranges_are_the_fusion_limits(arm) -> None:
    lim = arm.limits
    assert lim["cross_slide_mm"] == pytest.approx((-8.0, 60.0), abs=0.01)
    assert lim["laser_slide_mm"] == pytest.approx((-371.1, 2.9), abs=0.01)
    assert lim["phone_slide_mm"] == pytest.approx((-333.1, 40.9), abs=0.01)
    assert lim["phone_tilt_deg"] == pytest.approx((-15.0, 15.0), abs=0.01)


def test_range_ends_meet_the_parts(arm, rig) -> None:
    """The ranges end where a clamp meets something, which pins the sign of
    every slide: the cross clamp at −8 mm ends at the orbit arm's tip, the
    phone clamp runs from the tube's free end to the cross clamp."""
    axis = -np.asarray(arm.joints["Cross clamp on OrbitArm"].axis)   # outward
    pivot = arm.anchor
    tip = float(((np.vstack([v for _, v, _ in rig.meshes("OrbitArm:1")]) - pivot) @ axis).max())
    cross = _verts(rig, "Cross Clamp 25sq-D25:1")
    at_tip = _moved(arm.link_motions(arm.settings(cross_slide_mm=-8.0))[CROSS], cross)
    assert float(((at_tip - pivot) @ axis).max()) == pytest.approx(tip, abs=0.5)

    tube = _verts(rig, "Tube D25x1.5:1")
    clamp = _verts(rig, "Tube Base Clamp D25:2")
    lo, hi = arm.limits["phone_slide_mm"]
    at_end = _moved(arm.link_motions(arm.settings(phone_slide_mm=lo))[PHONE], clamp)
    at_cross = _moved(arm.link_motions(arm.settings(phone_slide_mm=hi))[PHONE], clamp)
    assert at_end[:, 0].min() == pytest.approx(tube[:, 0].min(), abs=0.5)
    assert at_cross[:, 0].max() == pytest.approx(cross[:, 0].min(), abs=0.5)


def test_settings_outside_a_range_are_refused(arm) -> None:
    with pytest.raises(ValueError):
        arm.settings(phone_tilt_deg=20.0)
    with pytest.raises(ValueError):
        arm.settings(elbow_deg=1.0)
    assert arm.settings(cross_slide_mm=None) == arm.model_settings


# ── the camera and the laser ───────────────────────────────────────────────

def test_model_elevation_is_the_arm_in_the_glb(arm, rig) -> None:
    v = np.vstack([v for _, v, _ in rig.meshes("OrbitArm:1")])
    d = _long_axis(v)
    d = d if d[1] > 0 else -d                       # outward: toward +Y
    assert arm.el_model_deg == pytest.approx(math.degrees(math.atan2(d[2], d[1])), abs=0.05)
    assert arm.el_model_deg == pytest.approx(26.82, abs=0.01)


def test_camera_at_the_model_pose_is_the_glb_lens(arm) -> None:
    """Az·El·X at the exported elevation puts the lens where the GLB has it;
    at el = 0 it is that lens turned down about the elevation axis."""
    x = arm.camera_mount(arm.model_settings)
    lens = arm.camera_model[:3, 3]
    pose = compute_camera_pose_x(0.0, arm.el_model_deg, x)
    assert _math_to_world(arm, pose.camera_xyz_mm) == pytest.approx(lens, abs=0.5)

    turn = Rotation.from_euler("x", -arm.el_model_deg, degrees=True).as_matrix()
    level = arm.anchor + turn @ (lens - arm.anchor)
    pose0 = compute_camera_pose_x(0.0, 0.0, x)
    assert _math_to_world(arm, pose0.camera_xyz_mm) == pytest.approx(level, abs=0.5)


def test_camera_is_the_middle_lens_looking_out_of_the_back(arm, rig) -> None:
    cam = arm.camera_model
    phone = _verts(rig, "Galaxy S24 (dummy) (1):1")
    centre = (phone.min(axis=0) + phone.max(axis=0)) / 2
    # The lens is on the back, which faces the subject (−Y in the model).
    assert float((cam[:3, 3] - centre) @ cam[:3, 2]) > 0
    assert cam[1, 2] < -0.9
    # Sensor frame: image +x toward the phone's bottom (down in the model).
    assert cam[2, 0] < -0.9
    assert np.linalg.det(cam[:3, :3]) == pytest.approx(1.0, abs=1e-9)


def test_tilt_turns_the_phone_about_the_tube(arm) -> None:
    tube = arm.joints["Phone clamp on tube"]
    p0, a = np.asarray(tube.point), np.asarray(tube.axis)

    def off_axis(s) -> float:
        d = arm.camera_world(s)[:3, 3] - p0
        return float(np.linalg.norm(d - (d @ a) * a))

    lo, hi = arm.limits["phone_tilt_deg"]
    base = off_axis(arm.model_settings)
    for tilt in (lo, 0.0, hi):
        s = arm.settings(phone_tilt_deg=tilt)
        assert off_axis(s) == pytest.approx(base, abs=1e-9)
    z0 = arm.camera_world(arm.settings(phone_tilt_deg=lo))[:3, 2]
    z1 = arm.camera_world(arm.settings(phone_tilt_deg=hi))[:3, 2]
    assert math.degrees(math.acos(float(z0 @ z1))) == pytest.approx(hi - lo, abs=1e-4)


def test_laser_rides_the_cross_clamp_and_its_own_slide(arm) -> None:
    m = arm.model_settings
    l0 = arm.laser_world(m)[:3, 3]
    moved = arm.laser_world(arm.settings(cross_slide_mm=m.cross_slide_mm + 10.0,
                                         laser_slide_mm=m.laser_slide_mm + 20.0))[:3, 3]
    expect = (l0 + 10.0 * np.asarray(arm.joints["Cross clamp on OrbitArm"].axis)
              + 20.0 * np.asarray(arm.joints["Laser clamp on tube"].axis))
    assert moved == pytest.approx(expect, abs=1e-9)
    # The phone does not move with the laser clamp.
    assert arm.camera_world(arm.settings(laser_slide_mm=-300.0)) == pytest.approx(
        arm.camera_world(m))


def test_laser_frame_from_the_rod_lens(arm) -> None:
    las = arm.laser_model
    # The rod lens lies along the tube (world X): the fan is across it.
    assert abs(las[0, 0]) == pytest.approx(1.0, abs=1e-3)
    assert np.linalg.det(las[:3, :3]) == pytest.approx(1.0, abs=1e-9)
    assert las[:3, 3] == pytest.approx([-37.9, 96.31, 257.43], abs=0.05)


# ── the fit ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("values", [
    {"cross_slide_mm": 10.0, "phone_slide_mm": -110.0, "phone_tilt_deg": -3.7},
    {"cross_slide_mm": 55.0, "phone_slide_mm": -300.0, "phone_tilt_deg": 12.0},
    {"cross_slide_mm": 0.0, "phone_slide_mm": 20.0, "phone_tilt_deg": 0.0},
])
def test_fit_recovers_the_settings(arm, values) -> None:
    truth = arm.settings(**values)
    fit = arm.fit(arm.camera_mount(truth), laser_slide_mm=-200.0)
    for key, value in values.items():
        assert getattr(fit.settings, key) == pytest.approx(value, abs=1e-3)
    assert fit.settings.laser_slide_mm == -200.0
    assert fit.position_mm < 1e-3 and fit.axis_deg < 1e-3


def test_fit_reports_what_the_cad_cannot_explain(arm) -> None:
    """A camera 3 mm off the chain across the tube and arm (the one direction
    no slide moves it), turned 90° about its lens: the fit leaves the 3 mm,
    and reports the quarter turn as roll instead of fitting it."""
    truth = arm.settings(cross_slide_mm=20.0, phone_slide_mm=-150.0, phone_tilt_deg=5.0)
    x = arm.camera_mount(truth)
    r = Rotation.from_rotvec(x.rvec).as_matrix()
    across = np.array([0.0, 0.0, 1.0])   # math Z: across the arm (X) and the tube (Y)
    quarter = r @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
    off = MountTransform(t=tuple(np.asarray(x.t) + 3.0 * across),
                         rvec=tuple(Rotation.from_matrix(quarter).as_rotvec()))
    fit = arm.fit(off)
    assert abs(fit.roll_deg) == pytest.approx(90.0, abs=0.5)
    assert 0.5 < fit.position_mm <= 3.0 + 1e-6


def test_v2_glb_has_no_arm() -> None:
    with pytest.raises(ValueError, match="no arm joints"):
        load_arm(CAD / "v2" / "assembly" / "Orbiter.glb")


# ── the calibration and the commands ──────────────────────────────────────

def test_calibration_writes_the_fitted_arm(arm, tmp_path, monkeypatch) -> None:
    """A solved mount fits the arm, and applying the result moves the CAD arm
    (and the laser on it) to the fitted settings; the laser slide is kept."""
    import calibration
    from config import settings as cfg
    from orbiter_model import model

    monkeypatch.setattr(cfg, "storage_dir", tmp_path)
    monkeypatch.setattr(calibration, "load_arm", lambda: arm)
    truth = arm.settings(cross_slide_mm=30.0, phone_slide_mm=-120.0, phone_tilt_deg=-4.0)
    x = arm.camera_mount(truth)
    assert calibration.fit_arm(None) is None
    fit = calibration.fit_arm(x, laser_slide_mm=-100.0)
    assert fit["settings"]["phone_slide_mm"] == pytest.approx(-120.0, abs=1e-3)

    result = calibration.CalibrationResult(
        arm_radius_mm=0.0, camera_offset_mm=0.0, camera_tilt_deg=0.0, camera_pan_deg=0.0,
        n_views=1, n_attempted=1, rms_translation_mm=None, rms_rotation_deg=None,
        extrinsic=x, board_world=MountTransform(t=(0.0, 0.0, 0.0), rvec=(0.0, 0.0, 0.0)),
        arm_fit=fit,
    )
    saved = {k: getattr(model, k) for k in (
        "arm_cross_slide_mm", "arm_laser_slide_mm", "arm_phone_slide_mm", "arm_phone_tilt_deg",
        "calib_arm_fit")}
    try:
        model.update(arm_laser_slide_mm=-100.0)
        calibration.apply_result(result)
        assert model.arm_cross_slide_mm == pytest.approx(30.0, abs=1e-3)
        assert model.arm_phone_tilt_deg == pytest.approx(-4.0, abs=1e-3)
        assert model.arm_laser_slide_mm == -100.0
        assert model.calib_arm_fit == fit
        assert calibration.result_dict(result)["arm_fit"] == fit
    finally:
        model.reset_calibration()
        model.update(**saved)


def test_set_machine_config_checks_the_arm_ranges(arm, tmp_path, monkeypatch) -> None:
    import asyncio

    import commands
    from config import settings as cfg
    from orbiter_model import model

    monkeypatch.setattr(cfg, "storage_dir", tmp_path)
    monkeypatch.setattr("geom.arm.load_arm", lambda: arm)
    saved = model.arm_phone_tilt_deg
    try:
        asyncio.run(commands._cmd_set_machine_config({"arm_phone_tilt_deg": 5.0}))
        assert model.arm_phone_tilt_deg == 5.0
        with pytest.raises(commands.CommandError, match="outside"):
            asyncio.run(commands._cmd_set_machine_config({"arm_phone_tilt_deg": 40.0}))
        assert model.arm_phone_tilt_deg == 5.0
        asyncio.run(commands._cmd_set_machine_config({"arm_phone_tilt_deg": None}))
        assert model.arm_phone_tilt_deg is None
    finally:
        model.update(arm_phone_tilt_deg=saved)


def test_a_bad_arm_fit_is_not_written(arm, tmp_path, monkeypatch) -> None:
    """A mount the CAD arm cannot explain (here 20 mm off the chain's lens)
    is kept for display, but the arm settings stay as they were."""
    import calibration
    from config import settings as cfg
    from orbiter_model import model

    monkeypatch.setattr(cfg, "storage_dir", tmp_path)
    monkeypatch.setattr(calibration, "load_arm", lambda: arm)
    good = arm.camera_mount(arm.settings(cross_slide_mm=30.0))
    off = MountTransform(t=tuple(np.asarray(good.t) + (0.0, 0.0, 20.0)), rvec=good.rvec)
    fit = calibration.fit_arm(off)
    assert not fit["applied"]
    assert any("lens" in p for p in fit["problems"])

    result = calibration.CalibrationResult(
        arm_radius_mm=0.0, camera_offset_mm=0.0, camera_tilt_deg=0.0, camera_pan_deg=0.0,
        n_views=1, n_attempted=1, rms_translation_mm=None, rms_rotation_deg=None,
        extrinsic=off, board_world=MountTransform(t=(0.0, 0.0, 0.0), rvec=(0.0, 0.0, 0.0)),
        arm_fit=fit,
    )
    saved = {k: getattr(model, k) for k in (
        "arm_cross_slide_mm", "arm_phone_slide_mm", "arm_phone_tilt_deg", "calib_arm_fit")}
    try:
        model.update(arm_cross_slide_mm=None, arm_phone_slide_mm=-200.0, arm_phone_tilt_deg=None)
        calibration.apply_result(result)
        assert model.calib_arm_fit == fit
        assert model.arm_cross_slide_mm is None
        assert model.arm_phone_slide_mm == -200.0
    finally:
        model.reset_calibration()
        model.update(**saved)


def test_the_tube_clamps_must_stay_apart(arm) -> None:
    """The laser and phone clamps share the tube: at the model pose they are
    ~100 mm apart; slid onto each other they overlap; slid past each other
    (the clamps taken off and put back the other way round) they are apart."""
    assert arm.clamp_gap_mm(arm.model_settings) == pytest.approx(99.8, abs=0.5)
    m = arm.model_settings
    touching = arm.settings(laser_slide_mm=m.laser_slide_mm - 99.8)
    assert arm.clamp_gap_mm(touching) == pytest.approx(0.0, abs=0.5)
    onto = arm.settings(laser_slide_mm=m.laser_slide_mm - 135.8)   # one on the other
    assert arm.clamp_gap_mm(onto) == pytest.approx(-36.0, abs=0.5)
    past = arm.settings(laser_slide_mm=m.laser_slide_mm - 234.0)
    assert arm.clamp_gap_mm(past) == pytest.approx(62.2, abs=0.5)


def test_set_machine_config_refuses_overlapping_clamps(arm, tmp_path, monkeypatch) -> None:
    import asyncio

    import commands
    from config import settings as cfg
    from orbiter_model import model

    monkeypatch.setattr(cfg, "storage_dir", tmp_path)
    monkeypatch.setattr("geom.arm.load_arm", lambda: arm)
    saved = {k: getattr(model, k) for k in commands._ARM_KEYS}
    try:
        model.update(arm_laser_slide_mm=None, arm_phone_slide_mm=None)
        with pytest.raises(commands.CommandError, match="overlap"):
            asyncio.run(commands._cmd_set_machine_config(
                {"arm_laser_slide_mm": arm.model_settings.laser_slide_mm - 100.0}))
        assert model.arm_laser_slide_mm is None
    finally:
        model.update(**saved)


def test_a_stale_stored_arm_value_is_dropped_alone(arm, tmp_path, monkeypatch) -> None:
    """A stored value outside its range (saved against other limits) falls
    back to the CAD value on its own, and does not block edits of the others:
    the edit resets it."""
    import asyncio

    import commands
    import scene_graph
    from config import settings as cfg
    from orbiter_model import model

    monkeypatch.setattr(cfg, "storage_dir", tmp_path)
    monkeypatch.setattr("geom.arm.load_arm", lambda: arm)
    saved = {k: getattr(model, k) for k in commands._ARM_KEYS}
    try:
        model.update(arm_cross_slide_mm=500.0, arm_phone_tilt_deg=5.0)
        s = scene_graph.arm_settings(model, arm)
        assert s.cross_slide_mm == arm.model_settings.cross_slide_mm
        assert s.phone_tilt_deg == 5.0
        asyncio.run(commands._cmd_set_machine_config({"arm_phone_tilt_deg": 6.0}))
        assert model.arm_phone_tilt_deg == 6.0
        assert model.arm_cross_slide_mm is None
    finally:
        model.update(**saved)


def test_a_calibration_of_other_mechanics_places_no_camera(arm, monkeypatch) -> None:
    """A stored calibration solved on another rig GLB (a v2 one on the v4
    arm) is ignored for poses: the camera comes from the arm chain, with no
    rocker or encoder corrections. One solved on this rig is used."""
    import scene_graph
    from orbiter_model import ModelState

    monkeypatch.setattr(scene_graph, "load_arm", lambda: arm)
    stored = dict(
        calibrated=True,
        calib_extrinsic={"rvec": [0.1, 0.0, 0.0], "t": [1.0, 2.0, 3.0]},
        rocker_correction={"rvec": [0.01, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        az_encoder_correction=[0.1, 0.2],
        el_encoder_scale=1.01,
        arm_phone_tilt_deg=5.0,
    )
    other = ModelState(**stored, calib_rig_id="v2rig", rig_id="v4rig")
    geom = scene_graph.geom_params(other)
    chain = arm.camera_mount(arm.settings(phone_tilt_deg=5.0))
    assert np.allclose(geom.extrinsic.t, chain.t) and np.allclose(geom.extrinsic.rvec, chain.rvec)
    assert geom.rocker is None and geom.az_harm is None and geom.el_scale is None

    same = ModelState(**stored, calib_rig_id="v4rig", rig_id="v4rig")
    geom = scene_graph.geom_params(same)
    assert geom.extrinsic.t == (1.0, 2.0, 3.0)
    assert geom.rocker is not None and geom.el_scale == 1.01


def test_the_server_reads_only_the_v4_export(monkeypatch) -> None:
    """Without `ORBITER_RIG_GLB` the server reads the repo's v4 GLB, never a
    loose `server/Orbiter.glb` (an old v2 copy there would stop it at start)."""
    from geom.rig_model import rig_glb_path

    monkeypatch.delenv("ORBITER_RIG_GLB", raising=False)
    assert rig_glb_path() == GLB.resolve()
