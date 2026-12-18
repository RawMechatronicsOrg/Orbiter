"""The v4 rig GLB (`cad/v4/assembly/Orbiter.glb`) as the server reads it.

Pins the axes the scene graph and the camera math rely on: the azimuth axis is
the world Z axis, the elevation axis runs along world X through it, and the
orbit arm points along +Y, raised to the elevation the model was exported at
(26.82°, `geom/arm.py`). Numbers are from the Fusion model, v270.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from geom.rig_model import load_rig, to_three_name

GLB = Path(__file__).resolve().parents[2] / "cad" / "v4" / "assembly" / "Orbiter.glb"


@pytest.fixture(scope="module")
def rig():
    return load_rig(GLB)


def test_azimuth_axis_is_world_z(rig) -> None:
    assert rig.node_origin("ORB_ROTOR_base") == pytest.approx((0.0, 0.0, 0.0), abs=1e-3)


def test_elevation_axis_crosses_the_azimuth_axis(rig) -> None:
    x, y, z = rig.node_origin("ORB_ROTOR_elevation")
    assert y == pytest.approx(0.0, abs=0.01)
    assert z == pytest.approx(127.178, abs=0.01)
    assert x > 150.0  # the elevation drive stands beside the platform, on +X


def test_rotors_own_the_moving_parts(rig) -> None:
    def under(rotor: str) -> set[str]:
        return set(rig._children[rotor])

    assert {"BottomBody:1 / BaseSpindle:1", "BottomBody:1 / BasePulley GT2 112T:1",
            "BottomBody:1 / BasePlatformInsert Taper:1"} <= under("ORB_ROTOR_base")
    assert {"ElevationDrive:1 / ElevationShaft:1", "ElevationDrive:1 / ReplacablePulley:1",
            "ElevationDrive:1 / BarMountInsert:1", "OrbitArm:1"} <= under("ORB_ROTOR_elevation")


def test_platform_is_the_120_mm_disc_on_the_axis(rig) -> None:
    box = rig.part_aabb("BottomBody:1 / BasePlatformInsert Taper:1")
    assert box.extents[0] == pytest.approx(120.0, abs=0.1)
    assert box.extents[1] == pytest.approx(120.0, abs=0.1)
    assert box.centre[:2] == pytest.approx((0.0, 0.0), abs=0.01)
    assert box.max[2] == pytest.approx(118.64, abs=0.01)


def test_arm_tip_is_on_the_tube_centreline(rig) -> None:
    arm = rig.part_aabb("OrbitArm:1")
    tip = rig.part_end_centre("OrbitArm:1", axis=1, sign=+1)
    assert tip[0] == pytest.approx((arm.min[0] + arm.max[0]) / 2, abs=0.01)
    pivot = rig.node_origin("ORB_ROTOR_elevation")
    # The orbit arm reaches 225 mm from the axis; the model has it raised.
    reach = math.hypot(tip[1] - pivot[1], tip[2] - pivot[2])
    assert reach == pytest.approx(225.0, abs=1.0)


def test_scene_spins_the_rotor_subtrees(monkeypatch) -> None:
    import camera_stream
    import scene_graph
    from geom.arm import load_arm
    from orbiter_model import ModelState

    monkeypatch.setattr(scene_graph, "load_rig", lambda: load_rig(GLB))
    monkeypatch.setattr(scene_graph, "load_arm", lambda: load_arm(GLB))
    monkeypatch.setattr(camera_stream.stream, "frame_aspect", lambda: None)
    nodes = {n["id"]: n for n in scene_graph.build_scene(ModelState(el=30.0))}

    rig_glb, arm = load_rig(GLB), load_arm(GLB)
    hidden = nodes["rig_cad"]["props"]["hide_parts"]
    assert hidden == ["ORB_ROTOR_base", "ORB_ROTOR_elevation"]
    assert all(to_three_name(n) == n for n in hidden)
    assert nodes["rig_cad"]["props"]["url"] == "/config/rig.glb"
    assert nodes["part_orb_rotor_base"]["parent"] == "platform_spin"
    assert nodes["part_orb_rotor_elevation"]["parent"] == "orbit_spin"
    assert nodes["orbit_spin"]["transform"]["position"] == pytest.approx(
        list(rig_glb.node_origin("ORB_ROTOR_elevation")))
    # The math anchor is the AZ-EL axes intersection.
    assert nodes["rig_math"]["transform"]["position"] == pytest.approx([0.0, 0.0, 127.178], abs=0.01)
    # The rotor turns the GLB's arm from its exported elevation to el = 30°.
    qx, _, _, qw = nodes["orbit_spin"]["transform"]["quaternion"]
    assert math.degrees(2 * math.atan2(qx, qw)) == pytest.approx(30.0 - arm.el_model_deg, abs=1e-6)
    # The arm's links are drawn apart from the rotor, under their own frames.
    rotor_hidden = set(nodes["part_orb_rotor_elevation"]["props"]["hide_parts"])
    for link in ("cross", "laser", "phone"):
        parts = nodes[f"part_arm_{link}"]["props"]["part_names"]
        assert set(parts) <= rotor_hidden
        assert nodes[f"part_arm_{link}"]["parent"] == f"arm_{link}"
        assert nodes[f"arm_{link}"]["parent"] == "orbit_spin"
    # The camera is the arm chain's: at the model's own elevation it would be
    # the GLB's lens; at 30° it is that lens turned about the EL axis.
    cam = nodes["rig_camera"]["transform"]["position"]
    lens = arm.camera_model[:3, 3] - arm.anchor
    turn = math.radians(30.0 - arm.el_model_deg)
    c, s_ = math.cos(turn), math.sin(turn)
    world = (lens[0], c * lens[1] - s_ * lens[2], s_ * lens[1] + c * lens[2])
    assert (-cam[1], cam[0], cam[2]) == pytest.approx(world, abs=0.5)


def test_scene_moves_the_arm_links(monkeypatch) -> None:
    """A phone clamp moved 50 mm along the tube: its frame carries the 50 mm,
    the camera moves with it, the cross clamp's frame stays."""
    import camera_stream
    import scene_graph
    from geom.arm import load_arm
    from orbiter_model import ModelState

    monkeypatch.setattr(scene_graph, "load_rig", lambda: load_rig(GLB))
    monkeypatch.setattr(scene_graph, "load_arm", lambda: load_arm(GLB))
    monkeypatch.setattr(camera_stream.stream, "frame_aspect", lambda: None)
    arm = load_arm(GLB)
    at = arm.model_settings.phone_slide_mm
    before = {n["id"]: n for n in scene_graph.build_scene(ModelState(el=arm.el_model_deg))}
    after = {n["id"]: n for n in scene_graph.build_scene(
        ModelState(el=arm.el_model_deg, arm_phone_slide_mm=at + 50.0))}
    assert after["arm_phone"]["transform"]["position"] == pytest.approx([50.0, 0.0, 0.0], abs=1e-6)
    assert after["arm_cross"]["transform"]["position"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    c0 = before["rig_camera"]["transform"]["position"]
    c1 = after["rig_camera"]["transform"]["position"]
    # +50 mm along world X is −50 along math Y.
    assert [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]] == pytest.approx([0.0, -50.0, 0.0], abs=1e-6)
