"""The live laser cloud (live_cloud.py) on a synthetic rig: the laser plane
solved from where the line crosses the mapped tiles, only once two rings
have crossed them; the object's line lands on the object; the line found in
a full-size still; and the cloud placed on the scene's spinning platform."""

from __future__ import annotations

import asyncio
import math

import cv2
import numpy as np
import pytest

import live_cloud as lc
import scene_graph
from markermap import core as mm
from markermap import synth
from orbiter_model import model

SIZE = (4080, 3060)
#: The object: a flat top this high above the tiles, this wide round the axis.
TOP_MM, TOP_RADIUS_MM = 40.0, 50.0


def _rig(level: bool = False) -> mm.RigModel:
    """The synthetic machine; its tile map tilted a little on the table, or
    `level` — then one ring sees the table as one plane, the case the plane's
    checks are for."""
    truth = synth.rig_truth(harmonics=False)
    return mm.RigModel(
        calib_extrinsic={"rvec": list(truth["X_r"]), "t": list(truth["X_t"])},
        calib_map_world={"rvec": [0.0, 0.0, 0.4] if level else [0.01, -0.02, 0.4],
                         "t": [4.0, -3.0, -25.0]},
        turntable_axis=(truth["cx"], 0.0),
        rocker_correction={"rvec": [truth["rx"], 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        el_encoder_scale=truth["k"],
        camera_fx=3080.0, camera_fy=3080.0, camera_cx=2039.5, camera_cy=1529.5,
        camera_distortion=[0.05, -0.04, 0.0, 0.0, 0.0])


def _calib_map() -> dict:
    tiles = synth.platform_tiles(np.random.default_rng(3), n=7, radius=95.0)
    return {"square_mm": 22.56, "squares": [3, 3],
            "landmarks": [{"id": f"P{i + 1}", "R": R.tolist(), "t_mm": t.tolist()}
                          for i, (R, t) in enumerate(tiles.values())]}


def _laser(rig: mm.RigModel) -> lc.Plane:
    """A line laser 62 mm below the lens, its fan through the point on the
    optical axis at the distance of the turntable and turned 6 deg about the
    lens axis off the camera's x axis, as a mounted one is: a fan exactly
    along x crosses the table on parallel lines at every elevation."""
    R, t = rig.camera_from_map(0.0, 45.0)
    reach = float(np.linalg.norm(t))
    B, C = np.array([0.0, 62.0, 0.0]), np.array([0.0, 0.0, reach])
    turn = math.radians(6.0)
    n = np.cross([math.cos(turn), math.sin(turn), 0.0], C - B)
    n /= np.linalg.norm(n)
    d = float(n @ B)
    return lc.Plane(-n, -d) if d < 0 else lc.Plane(n, d)


def _line_on(laser: lc.Plane, n: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """The line where the laser plane meets the plane n . X = d (camera frame)."""
    u = np.cross(laser.n, n)
    u /= np.linalg.norm(u)
    A = np.stack([laser.n, n, u])
    return np.linalg.solve(A, np.array([laser.d, d, 0.0])), u


def _project(rig: mm.RigModel, X: np.ndarray) -> np.ndarray:
    intr = rig.intrinsics
    p, _ = cv2.projectPoints(X.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), intr.K, intr.D)
    p = p.reshape(-1, 2)
    inside = (p[:, 0] >= 0) & (p[:, 0] < SIZE[0]) & (p[:, 1] >= 0) & (p[:, 1] < SIZE[1])
    return p[inside & (X[:, 2] > 0)]


def _stripe(rig: mm.RigModel, calib_map: dict, laser: lc.Plane, az: float, el: float,
            noise_px: float = 0.15, seed: int = 0) -> np.ndarray:
    """The pixels of the laser line at (az, el): on each tile, and on the
    object's flat top (no occlusion — the cloud need not know)."""
    R, t = rig.camera_from_map(az, el)
    pts = []
    for tile in lc.tiles_of(calib_map):
        Rc, tc = R @ tile.R, R @ tile.t + t
        p0, u = _line_on(laser, Rc[:, 2], float(Rc[:, 2] @ tc))
        X = p0[None, :] + np.arange(-400.0, 400.0, 0.3)[:, None] * u[None, :]
        local = (X - tc) @ Rc
        keep = (np.abs(local[:, 0]) < tile.half) & (np.abs(local[:, 1]) < tile.half)
        pts.append(X[keep])
    # The top: n_map . X = TOP_MM in the map frame (tiles at z = 0).
    nz = R @ np.array([0.0, 0.0, 1.0])
    p0, u = _line_on(laser, nz, TOP_MM + float(nz @ t))
    X = p0[None, :] + np.arange(-400.0, 400.0, 0.3)[:, None] * u[None, :]
    Xm = (X - t) @ R                                   # camera -> map
    axis_m = rig.axis_in_map()[0]
    keep = np.hypot(Xm[:, 0] - axis_m[0], Xm[:, 1] - axis_m[1]) < TOP_RADIUS_MM
    pts.append(X[keep])
    px = _project(rig, np.concatenate(pts))
    return px + np.random.default_rng(seed).normal(0.0, noise_px, px.shape)


@pytest.fixture
def scene() -> tuple[mm.RigModel, dict, lc.Plane]:
    rig = _rig()
    return rig, _calib_map(), _laser(rig)


def _feed(core: lc.CloudCore, rig, calib_map, laser, rings: list[float],
          az_step: int = 30, start: int = 0) -> int:
    i = start
    for el in rings:
        for az in range(0, 360, az_step):
            core.add(i, float(az), el, _stripe(rig, calib_map, laser, az, el, seed=i), SIZE, ring=el)
            i += 1
    return i


def _angle_deg(a: lc.Plane, b: lc.Plane) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(a.n @ b.n)))))


def _strays(rig: mm.RigModel, calib_map: dict, az: float, el: float, per_tile: int,
            rng: np.random.Generator) -> np.ndarray:
    """Pixels of points scattered over the tiles, off the laser line: what a
    glint, or the line on an object standing on a tile, gives."""
    R, t = rig.camera_from_map(az, el)
    pts = []
    for tile in lc.tiles_of(calib_map):
        local = np.c_[rng.uniform(-0.8, 0.8, (per_tile, 2)) * tile.half, np.zeros(per_tile)]
        pts.append((local @ tile.R.T + tile.t) @ R.T + t)
    return _project(rig, np.concatenate(pts))


def test_the_plane_is_solved_from_two_rings_of_tile_crossings(scene) -> None:
    rig, calib_map, laser = scene
    core = lc.CloudCore(rig, calib_map, SIZE)
    _feed(core, rig, calib_map, laser, [30.0, 50.0])
    plane = core.solve()
    assert plane is not None and core.plane is plane
    assert _angle_deg(plane, laser) < 0.05
    assert abs(plane.d - laser.d) < 0.15
    assert plane.rms_mm < 0.3


def test_one_ring_is_not_enough_for_a_plane(scene) -> None:
    rig, calib_map, laser = scene
    core = lc.CloudCore(rig, calib_map, SIZE)
    _feed(core, rig, calib_map, laser, [40.0])
    assert core.solve() is None
    assert core.plane is None and all(len(layer) == 0 for layer in core.layers())


def test_the_cloud_is_the_object_not_the_table(scene) -> None:
    rig, calib_map, laser = scene
    core = lc.CloudCore(rig, calib_map, SIZE)
    _feed(core, rig, calib_map, laser, [30.0, 50.0])
    core.solve()
    P, table = core.layers()
    assert len(P) > 200
    # Every point is the top, within the voxel and the noise; none is a tile.
    assert np.all(np.abs(P[:, 2] - TOP_MM) < 1.5)
    # x, y about the turntable axis: the top is centred on it.
    assert np.hypot(P[:, 0], P[:, 1]).max() < TOP_RADIUS_MM + 3.0
    # The tiles' line is the table layer, on the table and round the axis.
    assert len(table) > 100
    assert np.abs(table[:, 2]).max() < 1.0
    assert np.hypot(table[:, 0], table[:, 1]).min() > 50.0


def test_a_stored_plane_draws_from_the_first_still(scene) -> None:
    rig, calib_map, laser = scene
    core = lc.CloudCore(rig, calib_map, SIZE, plane=laser)
    # At 50 deg the line crosses the top (at 40 it falls on the tiles only).
    core.add(0, 0.0, 50.0, _stripe(rig, calib_map, laser, 0.0, 50.0), SIZE)
    assert core.solve() is None          # one still, one ring: nothing to solve yet
    P = core.layers()[0]
    assert len(P) > 20
    assert np.all(np.abs(P[:, 2] - TOP_MM) < 1.5)


@pytest.mark.parametrize("size", [(1920, 1080), (2040, 1530)])
def test_a_still_of_another_size_is_refused(scene, size) -> None:
    rig, calib_map, laser = scene
    core = lc.CloudCore(rig, calib_map, SIZE)
    with pytest.raises(ValueError, match="calibration is for 4080x3060"):
        core.add(0, 0.0, 40.0, np.array([[10.0, 10.0]]), size)


def test_one_ring_read_as_two_gives_no_plane() -> None:
    """A level table, one ring whose readings straddle a half degree: told
    apart they are two "rings", but their crossings are one line, in the
    ring's table plane — no plane comes of them."""
    rig = _rig(level=True)
    calib_map, laser = _calib_map(), _laser(rig)
    core = lc.CloudCore(rig, calib_map, SIZE)
    for i, az in enumerate(range(0, 360, 20)):
        el = 49.4 if i % 2 else 49.6
        core.add(i, float(az), el, _stripe(rig, calib_map, laser, az, el, seed=i), SIZE, ring=el)
    assert len([n for n in core.rings().values() if n >= lc.MIN_RING_HITS]) == 2
    assert core.solve() is None and core.plane is None


def test_the_plan_tells_one_ring_from_two() -> None:
    rig = _rig(level=True)
    calib_map, laser = _calib_map(), _laser(rig)
    core = lc.CloudCore(rig, calib_map, SIZE)
    for i, az in enumerate(range(0, 360, 20)):
        el = 49.4 if i % 2 else 49.6
        core.add(i, float(az), el, _stripe(rig, calib_map, laser, az, el, seed=i), SIZE, ring=49.5)
    assert list(core.rings()) == [49.5]
    assert core.solve() is None


def test_stray_crossings_on_one_ring_do_not_make_the_table_the_plane() -> None:
    """Many stills on one ring with stray tile crossings, few on another: the
    ring's table holds all of its crossings, stray and true — a RANSAC that
    counts inliers picks it, 25 deg off the laser — but the plane is still the
    laser's."""
    rig = _rig(level=True)
    calib_map, laser = _calib_map(), _laser(rig)
    core = lc.CloudCore(rig, calib_map, SIZE)
    rng = np.random.default_rng(5)
    for i, az in enumerate(range(0, 360, 30)):
        px = np.concatenate([_stripe(rig, calib_map, laser, az, 30.0, seed=i),
                             _strays(rig, calib_map, az, 30.0, 20, rng)])
        core.add(i, float(az), 30.0, px, SIZE, ring=30.0)
    _feed(core, rig, calib_map, laser, [50.0], az_step=120, start=100)
    plane = core.solve()
    assert plane is not None
    assert _angle_deg(plane, laser) < 0.3 and abs(plane.d - laser.d) < 0.5


def test_a_tag_map_and_suspect_tiles() -> None:
    tag_map = {"kind": "tag", "marker_mm": 30.0, "tag_side_mm": 30.0,
               "landmarks": [{"id": 1, "R": np.eye(3).tolist(), "t_mm": [0.0, 0.0, 0.0]},
                             {"id": 2, "R": np.eye(3).tolist(), "t_mm": [50.0, 0.0, 0.0],
                              "suspect": True}]}
    tiles = lc.tiles_of(tag_map)
    assert len(tiles) == 1 and tiles[0].half == 15.0


def test_a_scans_stills_reach_the_view_and_a_new_scan_drops_the_old_ones(
        scene, monkeypatch: pytest.MonkeyPatch) -> None:
    rig, calib_map, laser = scene
    # The plane a scan under this calibration left behind.
    for name, value in (("calib_report", {"when": "T1"}),
                        ("laser_plane_camera", laser.to_json("T1")),
                        ("live_cloud_points", 0), ("live_cloud_rev", 0)):
        monkeypatch.setattr(model, name, value)
    lines = {0: _stripe(rig, calib_map, laser, 0.0, 50.0),
             1: _stripe(rig, calib_map, laser, 30.0, 50.0)}
    still = iter([lines[0], lines[1]])
    monkeypatch.setattr(lc, "stripe_pixels", lambda _bgr: next(still))
    blank = cv2.imencode(".jpg", np.zeros((SIZE[1], SIZE[0], 3), np.uint8))[1].tobytes()
    said: list[str] = []

    async def go() -> None:
        cloud = lc.LiveCloud()
        cloud.begin(rig, calib_map, SIZE, lambda _level, msg: said.append(msg))
        rev = cloud.rev
        cloud.offer(0, 0.0, 50.0, blank)
        await asyncio.gather(*cloud._tasks)
        assert cloud.rev > rev and len(cloud.snapshot()[1]) > 20
        assert model.live_cloud_points == len(cloud.snapshot()[1])
        # A still of a scan that has ended is not drawn into the next one.
        cloud.offer(1, 30.0, 50.0, blank)
        cloud.reset()
        await asyncio.gather(*cloud._tasks)
        assert len(cloud.snapshot()[1]) == 0 and model.live_cloud_points == 0

    asyncio.run(go())
    assert "laser plane from" in said[0]


def test_a_plane_of_another_calibration_is_not_used(scene, monkeypatch: pytest.MonkeyPatch) -> None:
    rig, calib_map, laser = scene
    monkeypatch.setattr(model, "calib_report", {"when": "T2"})
    monkeypatch.setattr(model, "laser_plane_camera", laser.to_json("T1"))
    monkeypatch.setattr(model, "live_cloud_points", 0)
    monkeypatch.setattr(model, "live_cloud_rev", 0)
    cloud = lc.LiveCloud()
    cloud.begin(rig, calib_map, SIZE, lambda *_a: None)
    assert cloud._core is not None and cloud._core.plane is None


def test_the_line_is_found_in_a_full_size_still() -> None:
    w, h = SIZE
    u = np.arange(w)
    truth = 1500.4 + 0.05 * (u - w / 2)
    rows = np.arange(h)[:, None]
    glow = 200.0 * np.exp(-0.5 * ((rows - truth[None, :]) / 4.0) ** 2)
    img = np.full((h, w, 3), 12.0)
    img[:, :, 2] += glow                     # pink, as the phone films the laser (BGR)
    img[:, :, 0] += 0.7 * glow
    px = lc.stripe_pixels(np.clip(img, 0, 255).astype(np.uint8))
    assert len(px) > 0.9 * lc.STRIPE_WIDTH
    expect = 1500.4 + 0.05 * (px[:, 0] - w / 2)
    assert np.abs(px[:, 1] - expect).max() < 0.5


def test_the_cloud_sits_on_the_drawn_platform() -> None:
    """A point on the axis at the table lands on the disc's centre top; the
    platform frame turns into the spin frame as the scene turns a capture's
    position (`_to_platform_local`, whose AZ term vanishes on the axis)."""
    top = 133.5
    P = np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0], [-55.5, 4.25, 80.0]])
    flat = np.reshape(lc.platform_positions(P, top), (-1, 3))
    assert np.allclose(flat[0], [0.0, 0.0, top])
    on_axis = (0.0, 0.0, 0.0)
    for p, got in zip(P[1:], flat[1:]):
        turned = scene_graph._to_platform_local((p[0], p[1], 0.0), 0.0, on_axis, on_axis)
        assert np.allclose(got, [turned[0], turned[1], top + p[2]], atol=0.05)


def test_the_scene_sets_the_cloud_on_the_disc(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc.cloud, "snapshot", lambda: (
        7, np.array([[0.0, 0.0, 12.0]]), np.array([[30.0, 0.0, -0.5]])))
    nodes = {n["id"]: n for n in scene_graph.build_scene(model)}
    disc = nodes["platform_disc"]
    live, table = nodes["live_cloud"], nodes["live_cloud_table"]
    assert live["parent"] == table["parent"] == "platform_spin" == disc["parent"]
    top = disc["transform"]["position"][2] + disc["props"]["height"] / 2.0
    assert np.allclose(live["props"]["positions"], [0.0, 0.0, top + 12.0], atol=0.05)
    assert np.allclose(table["props"]["positions"], [0.0, 30.0, top - 0.5], atol=0.05)


def test_a_laser_scan_starts_when_its_cloud_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cloud is a view: a failure setting it up costs the scan its cloud,
    never the scan."""
    import scan_task

    said: list[tuple[str, str]] = []
    monkeypatch.setattr(scan_task, "_ui_log", lambda level, msg: said.append((level, msg)))
    monkeypatch.setattr(scan_task.calibration, "rig_model", lambda: object())
    monkeypatch.setattr(model, "calib_map", {"kind": "tile", "landmarks": []})
    monkeypatch.setattr(model, "calib_image_size", [4080, 3060])
    monkeypatch.setattr(model, "live_cloud_points", 0)
    monkeypatch.setattr(model, "live_cloud_rev", 0)

    def broken(*_a, **_k):
        raise KeyError("square_mm")

    monkeypatch.setattr(lc.cloud, "begin", broken)
    scan_task._begin_live_cloud(["photo_laser"])          # does not raise
    assert said and said[-1][0] == "W" and "off for this scan" in said[-1][1]
    assert lc.cloud._core is None


def test_a_plane_without_a_calibration_id_is_not_reused(scene, monkeypatch: pytest.MonkeyPatch) -> None:
    rig, calib_map, laser = scene
    monkeypatch.setattr(model, "calib_report", {})
    monkeypatch.setattr(model, "laser_plane_camera", laser.to_json(None))
    monkeypatch.setattr(model, "live_cloud_points", 0)
    monkeypatch.setattr(model, "live_cloud_rev", 0)
    cloud = lc.LiveCloud()
    cloud.begin(rig, calib_map, SIZE, lambda *_a: None)
    assert cloud._core is not None and cloud._core.plane is None


def test_a_still_finished_after_the_scan_ended_is_dropped(scene, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    rig, calib_map, laser = scene
    for name, value in (("calib_report", {"when": "T1"}),
                        ("laser_plane_camera", laser.to_json("T1")),
                        ("live_cloud_points", 0), ("live_cloud_rev", 0)):
        monkeypatch.setattr(model, name, value)
    line = _stripe(rig, calib_map, laser, 0.0, 50.0)
    started, release = threading.Event(), threading.Event()

    def slow(core, index, az, el, raw, ring):
        started.set()
        release.wait(5)
        core.add(index, az, el, line, SIZE, ring)
        return core.solve(), core.layers()

    monkeypatch.setattr(lc.LiveCloud, "_work", staticmethod(slow))

    async def go() -> None:
        cloud = lc.LiveCloud()
        cloud.begin(rig, calib_map, SIZE, lambda *_a: None)
        cloud.offer(0, 0.0, 50.0, b"", 50.0)
        while not started.is_set():
            await asyncio.sleep(0.01)
        cloud.reset()                      # the scan ends while the still is worked out
        release.set()
        await asyncio.gather(*cloud._tasks)
        assert all(len(layer) == 0 for layer in cloud.snapshot()[1:])

    asyncio.run(go())


def test_the_cloud_is_not_drawn_over_a_scan_opened_for_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lc.cloud, "snapshot", lambda: (
        9, np.array([[0.0, 0.0, 12.0]]), np.array([[30.0, 0.0, -0.5]])))
    assert "live_cloud" in {n["id"] for n in scene_graph.build_scene(model)}
    monkeypatch.setattr(model, "loaded_captures", [{"index": 0}])
    ids = {n["id"] for n in scene_graph.build_scene(model)}
    assert "live_cloud" not in ids and "live_cloud_table" not in ids
