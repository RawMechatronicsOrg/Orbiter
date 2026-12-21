"""A geometry calibration is stamped with the mechanics it was solved on.

The persisted state outlives a change of mechanics (v1 to v2): the stamp is
what lets the server and the UI tell a current calibration from one that
describes another rig, and `reset_calibration` is the way back to the CAD.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

import calibration
import commands
import scan_task
import scene_graph
import sfm_export
from config import settings
from geom.pose import camera_pose_at, turntable_split_at
from geom.rig_model import rig_identity
from geom.transforms import RX180, quat_to_matrix
from markermap import core as mm
from orbiter_model import (
    CALIBRATION_FIELDS,
    ModelState,
    landmark_key,
    model,
    motor_signature,
)


@pytest.fixture(autouse=True)
def _tmp_storage(tmp_path, monkeypatch):
    """Model updates persist; keep them out of the checkout."""
    monkeypatch.setattr(settings, "storage_dir", tmp_path)


def _calibrated(state: ModelState, rig: str | None) -> None:
    state.update(
        calibrated=True, calib_rig_id=rig, arm_radius_mm=292.2,
        camera_offset_mm=41.0, turntable_axis=(3.0, 0.0),
        calib_extrinsic={"rvec": [0.1, 0.0, 0.0], "t": [1.0, 2.0, 3.0]},
        calib_map_world={"rvec": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        calib_map={"schema": "orbiter.markermap", "name": "platform", "landmarks": []},
        calib_landmarks=landmark_key(state.landmark_groups[0]),
        calib_report={"ok": True},
        rocker_correction={"rvec": [0.01, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        el_encoder_scale=1.02, az_encoder_correction=[0.1, 0.2],
        arm_correction={"el_deg": [25.0], "rot_deg": [[0.1, 0.0, 0.0]],
                        "shift_mm": [[0.0, 0.5, 0.0]]},
        calib_test_msg="dR 0.1 deg", camera_fx=1234.0,
    )


def test_rig_identity_is_a_content_hash(tmp_path) -> None:
    a = tmp_path / "a.glb"
    b = tmp_path / "b.glb"
    a.write_bytes(b"glTF one")
    b.write_bytes(b"glTF two")
    assert len(rig_identity(a)) == 12
    assert rig_identity(a) == rig_identity(str(a))
    assert rig_identity(a) != rig_identity(b)


def test_status_follows_the_stamp() -> None:
    state = ModelState(rig_id="aaaa")
    assert state.calibration_status == "none"
    _calibrated(state, "aaaa")
    assert state.calibration_status == "current"
    state.update(rig_id="bbbb")
    assert state.calibration_status == "stale"
    # A calibration from before the stamp existed is stale too.
    state.update(calib_rig_id=None, rig_id="aaaa")
    assert state.calibration_status == "stale"


def test_reset_restores_the_defaults_but_keeps_intrinsics() -> None:
    state = ModelState(rig_id="aaaa")
    _calibrated(state, "zzzz")
    state.reset_calibration()
    fresh = ModelState()
    for name in CALIBRATION_FIELDS:
        assert getattr(state, name) == getattr(fresh, name), name
    assert state.calibration_status == "none"
    assert state.camera_fx == 1234.0


def test_reset_command_and_scan_guard(monkeypatch) -> None:
    monkeypatch.setattr(model, "rig_id", "aaaa")
    _calibrated(model, "old-mechanics")
    try:
        with pytest.raises(RuntimeError, match="no longer matches"):
            asyncio.run(scan_task.start_scan())
        asyncio.run(commands.dispatch("reset_calibration", {}))
        assert model.calibration_status == "none"
        assert model.arm_radius_mm == 0.0
    finally:
        model.reset_calibration()


@pytest.mark.parametrize("correction", [None, {
    "el_deg": [24.0, 44.0, 64.0],
    "rot_deg": [[0.4, -0.1, 0.2], [0.1, 0.2, -0.3], [-0.6, 0.0, 0.1]],
    "shift_mm": [[0.2, 0.9, 0.1], [0.0, 0.1, 0.4], [-0.3, -1.4, -0.2]],
}], ids=["one hinge", "corrected arm"])
def test_every_pose_is_the_solved_machines(monkeypatch, correction) -> None:
    """A solved machine, applied, then read back by each of the places that
    pose a camera from it - the scan loop, the scene, the COLMAP export, the
    marker map's own model: all of them say what the solver said. A term lost
    on the way to one of them leaves that one quietly wrong."""
    monkeypatch.setattr(settings, "az_harmonic_enabled", True)
    solved = mm.RigModel(
        calib_extrinsic={"rvec": [1.37, -1.39, -1.15], "t": [242.0, 3.0, 17.0]},
        calib_map_world={"rvec": [0.0, 0.0, 0.1], "t": [3.0, -2.0, -40.0]},
        turntable_axis=(3.0, 0.0),
        rocker_correction={"rvec": [0.012, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        az_encoder_correction=[0.3, -0.2, 0.1, 0.05], el_encoder_scale=1.015,
        arm_correction=correction, camera_fx=2771.0, camera_fy=2771.0, camera_cx=2040.0,
        camera_cy=1530.0, camera_distortion=[0.0] * 5)
    cal = SimpleNamespace(model=solved, map=SimpleNamespace(
        to_json=lambda: {"name": "platform", "landmarks": []}))
    camera = {k: getattr(model, k) for k in ("camera_fx", "camera_fy", "camera_cx", "camera_cy",
                                             "camera_distortion", "calib_image_size")}
    try:
        calibration.apply(cal, {"camera": {"image_size": [4080, 3060]}}, None, None)
        assert model.arm_correction == correction
        state = model.to_dict()
        assert state["arm_correction"] == correction
        # Below the table of corrections, at an entry, between two, above it.
        for az, el in ((0.0, 0.0), (40.0, 24.0), (211.0, 51.0), (300.0, 80.0)):
            want = solved.world_from_camera(az, el)
            np.testing.assert_allclose(calibration.rig_model().world_from_camera(az, el), want,
                                       atol=1e-9)
            for geom in (scan_task._geom_params(), scene_graph._geom_params(model),
                         sfm_export._geom_params_from_state(state)):
                pose = camera_pose_at(az, el, geom)
                np.testing.assert_allclose(pose.camera_xyz_mm, want[:3, 3], atol=2e-3)
                np.testing.assert_allclose(quat_to_matrix(pose.camera_quat) @ RX180,
                                           want[:3, :3], atol=1e-5)
                world_from_base, base_from_camera = turntable_split_at(az, el, geom)
                np.testing.assert_allclose(world_from_base @ base_from_camera, want, atol=2e-3)
        # The drawn camera too, at azimuth 0 and with the table's axis at the
        # middle of the disc. It is drawn at the elevation as read: no scale.
        solved.el_encoder_scale, solved.az_encoder_correction = None, None
        model.update(el=25.0)
        nodes = {n["id"]: n for n in scene_graph.build_scene(model)}
        want = solved.world_from_camera(0.0, 25.0)[:3, 3] - [3.0, 0.0, 0.0]
        np.testing.assert_allclose(nodes["rig_camera"]["transform"]["position"], want, atol=2e-3)
    finally:
        model.update(el=0.0, **camera)
        model.reset_calibration()


@pytest.mark.parametrize("table", [
    {"el_deg": [25.0]}, {"el_deg": [45.0, 25.0], "rot_deg": [[0.0] * 3] * 2,
                         "shift_mm": [[0.0] * 3] * 2}, "x"])
def test_a_state_file_with_a_table_that_cannot_be_used_loads_uncalibrated(
        tmp_path, caplog, table) -> None:
    """The scene is built from the model as the server starts, so a table that
    raises there would keep it from starting. Without the table every pose
    would be wrong: the whole calibration goes, and the log says why."""
    state = ModelState(rig_id="aaaa")
    _calibrated(state, "aaaa")
    assert ModelState.load().arm_correction == state.arm_correction
    path = tmp_path / "orbiter_state.json"
    path.write_text(json.dumps({**json.loads(path.read_text("utf-8")), "arm_correction": table}),
                    "utf-8")
    got = ModelState.load()
    assert not got.calibrated and got.calibration_status == "none"
    assert got.arm_correction is None and got.calib_extrinsic is None
    assert got.camera_fx == 1234.0                # the camera's, not the mechanics'
    assert "the arm's correction" in caplog.text and "Calibrate again" in caplog.text
    scene_graph.build_scene(got)


def test_a_re_zeroed_encoder_makes_the_calibration_stale() -> None:
    state = ModelState(rig_id="aaaa")
    state.update(encoder_zero={"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 126.2})
    _calibrated(state, "aaaa")
    state.update(calib_encoder_zero=dict(state.encoder_zero))
    assert state.calibration_status == "current"
    state.update(encoder_zero={"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 131.0})
    assert state.calibration_status == "stale"
    assert "EL encoder zero changed" in state.calibration_stale_reason
    state.update(encoder_zero={"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 126.2})
    assert state.calibration_status == "current"


def test_a_changed_motor_calibration_makes_the_calibration_stale() -> None:
    def mc(spd: float, comp: bool | None) -> dict:
        axis = {"valid": True, "steps_per_deg": spd, "max_speed_dps": 40.0,
                "dir_sign": 1, "compensation": comp}
        return {"active": False, "az": dict(axis), "el": dict(axis)}

    state = ModelState(rig_id="aaaa")
    state.update(motor_cal=mc(61.08, True))
    _calibrated(state, "aaaa")
    state.update(calib_motor_cal=motor_signature(state.motor_cal))
    assert state.calibration_status == "current"
    state.update(motor_cal=mc(61.08, None))     # /state carries no compensation
    assert state.calibration_status == "current"
    state.update(motor_cal=mc(61.08, False))    # profile switched off
    assert state.calibration_status == "stale"
    assert "motor calibration changed" in state.calibration_stale_reason
    state.update(motor_cal=mc(61.2, True))      # a new motor calibration
    assert state.calibration_status == "stale"


def test_busy_reason_covers_scan_calibration_and_motor_calibration() -> None:
    state = ModelState()
    assert state.busy_reason() is None
    state.update(calibration_running=True)
    assert "geometry calibration" in state.busy_reason()
    state.update(calibration_running=False, motor_cal={"active": True})
    assert "motor calibration" in state.busy_reason()
