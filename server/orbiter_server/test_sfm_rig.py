"""The turntable as a COLMAP rig: `geom.pose.turntable_split_at` and
`sfm_export.build_rig`.

Pure math — no files. The split must reassemble the exact capture pose, its
base factor must depend on the azimuth alone and its arm factor on the
elevation alone (that is what lets COLMAP share one arm pose per ring), and
`build_rig` must group captures by ring and reproduce every stored pose as
`sensor_from_rig · rig_from_world`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geom.pose import (
    ArmCorrection,
    GeomParams,
    MountTransform,
    camera_pose_at,
    turntable_split_at,
)
from geom.transforms import RX180, quat_to_matrix
from sfm_export import build_rig

# A calibrated chain with every correction switched on: an eccentric AZ axis,
# a tilted / offset EL axis, an EL scale, AZ harmonics and the arm's correction.
_GEOM = GeomParams(
    extrinsic=MountTransform(t=(212.0, 3.0, 17.0), rvec=(1.37, -1.39, -1.15)),
    arm_radius=212.0,
    camera_offset=17.0,
    turntable_axis=(-18.7, 2.5),
    rocker=MountTransform(t=(1.5, 0.0, 0.0), rvec=(-0.039, 0.0, 0.0)),
    az_harm=(0.3, -0.2),
    el_scale=0.92,
    arm_correction=ArmCorrection(el_deg=(20.0, 50.0), rot_deg=((0.3, -0.1, 0.2), (-0.4, 0.1, 0.0)),
                                 shift_mm=((0.5, 1.0, -0.2), (0.0, -1.2, 0.3))),
)
_MANUAL = GeomParams(extrinsic=None, arm_radius=212.0, camera_offset=17.0,
                     camera_tilt=0.0, camera_pan=3.0)


def _pose_matrix(az: float, el: float, geom: GeomParams) -> np.ndarray:
    """T_world<-camera (OpenCV camera) from the unsplit pose accessor."""
    p = camera_pose_at(az, el, geom)
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(p.camera_quat) @ RX180
    m[:3, 3] = p.camera_xyz_mm
    return m


@pytest.mark.parametrize("geom", [_GEOM, _MANUAL], ids=["calibrated", "manual"])
@pytest.mark.parametrize("az,el", [(0.0, 0.0), (37.0, 22.5), (211.0, 60.0), (330.0, 75.0)])
def test_split_reassembles_the_capture_pose(geom, az, el):
    world_from_base, base_from_cam = turntable_split_at(az, el, geom)
    np.testing.assert_allclose(world_from_base @ base_from_cam,
                               _pose_matrix(az, el, geom), atol=2e-3)


@pytest.mark.parametrize("geom", [_GEOM, _MANUAL], ids=["calibrated", "manual"])
def test_base_factor_is_the_spin_and_arm_factor_the_elevation(geom):
    wb_a, bc_a = turntable_split_at(40.0, 15.0, geom)
    wb_b, bc_b = turntable_split_at(40.0, 60.0, geom)
    wb_c, bc_c = turntable_split_at(250.0, 15.0, geom)
    np.testing.assert_allclose(wb_a, wb_b, atol=1e-9)    # same az, other el
    np.testing.assert_allclose(bc_a, bc_c, atol=2e-3)    # same el, other az
    # The spin is a pure rotation about the vertical.
    np.testing.assert_allclose(wb_a[:3, :3] @ [0, 0, 1], [0, 0, 1], atol=1e-12)


def _capture(az: float, el: float, planned_el: float | None, geom: GeomParams):
    p = camera_pose_at(az, el, geom)
    x, y, z = p.camera_xyz_mm
    return SimpleNamespace(
        az_deg=az, el_deg=el, planned_el_deg=planned_el,
        camera_xyz_mm=SimpleNamespace(x=x, y=y, z=z),
        camera_quat=list(p.camera_quat),
    )


def _cam_from_world(pose: dict) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([pose["qx"], pose["qy"], pose["qz"], pose["qw"]]).as_matrix()
    m[:3, 3] = [pose["tx"], pose["ty"], pose["tz"]]
    return m


def test_build_rig_groups_rings_and_reproduces_every_pose():
    caps = [
        _capture(az, el_meas, el_plan, _GEOM)
        for el_plan, el_meas in ((0.0, 0.09), (30.0, 29.86), (75.0, 74.86))
        for az in (0.0, 47.3, 133.0, 301.9)
    ]
    rig, per_image = build_rig(caps, _GEOM)

    assert [s["el_deg"] for s in rig["sensors"]] == [0.0, 30.0, 75.0]
    assert [s["images"] for s in rig["sensors"]] == [4, 4, 4]
    assert [img["ring"] for img in per_image] == [0] * 4 + [1] * 4 + [2] * 4
    assert rig["split_check"]["max_position_mm"] < 2e-3
    assert rig["split_check"]["max_rotation_deg"] < 1e-3

    for cap, img in zip(caps, per_image):
        sensor = _cam_from_world(rig["sensors"][img["ring"]])
        cam_from_world = sensor @ _cam_from_world(img["rig_from_world"])
        np.testing.assert_allclose(np.linalg.inv(cam_from_world),
                                   _pose_matrix(cap.az_deg, cap.el_deg, _GEOM), atol=2e-3)


def test_build_rig_without_a_plan_rings_by_measured_elevation():
    caps = [_capture(az, el, None, _MANUAL) for el in (10.2, 9.8, 45.1) for az in (0.0, 90.0)]
    rig, per_image = build_rig(caps, _MANUAL)
    assert [s["el_deg"] for s in rig["sensors"]] == [10.0, 45.0]
    assert [img["ring"] for img in per_image] == [0, 0, 0, 0, 1, 1]
