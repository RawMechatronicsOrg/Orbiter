"""The marker map: landmarks solved from synthetic views, and from rendered images.

Two kinds of scene. The synthetic ones project known landmark points through
known camera poses and add pixel noise, so every number the solver returns has
a truth to be held against — landmark positions, camera poses, the turntable
axis. The rendered ones paint real ArUco and ChArUco bitmaps — OpenCV's own —
into a frame through a homography, lens distortion included, and go through
the actual detector: they are what says the corner order, the landmark frames
and the undistortion agree with OpenCV's, which no amount of projecting our own
points with our own model could.

Landmarks come in two kinds (bare tags, ChArUco tiles) and in named rigid
groups; the first half of this file is the bare-tag case the prototype began
with, the second half tiles, groups, two dictionaries in one frame, and the
axis of a platform that turns in front of a room that does not.

The tolerances are stated next to what was measured when they were set, at the
noise each test uses. They are a few times the measured error — tight enough
that a sign error or a lost factor fails, loose enough that a different random
stream does not.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tomllib
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

import orbiter_server  # noqa: F401  (puts the server package's directory on sys.path)

from markermap import core as mm
from markermap import synth
from orbiter_native import markermapcli as cli

SIZE = (1920, 1080)
INTR = mm.Intrinsics(1400.0, 1400.0, 960.0, 540.0)
SIDE = 60.0
TAGS = mm.TAGS
CFG = mm.MapConfig(groups=(TAGS,))
LOCAL = mm.tag_corners_local(SIDE)
Z = np.array([0.0, 0.0, 1.0])


# ── scenes ────────────────────────────────────────────────────────────────

def look_at(eye, target, roll=0.0, up=(0.0, 0.0, 1.0)):
    """world→camera (R, t) for a camera at `eye` looking at `target`."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    c, s = math.cos(roll), math.sin(roll)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ np.asarray(eye, float)


def make_scene(rng, n_tags=10, planar=False, extent=220.0, first_id=70, centre=(0.0, 0.0)):
    """Bare-tag poses tag→world scattered over a table, faces up; tilted and at
    different heights unless `planar`."""
    poses, centres, tid = {}, [], first_id
    while len(poses) < n_tags:
        c = np.array([centre[0] + rng.uniform(-extent, extent),
                      centre[1] + rng.uniform(-extent, extent), 0.0])
        if any(np.linalg.norm(c - o) < SIDE * 1.5 for o in centres):
            continue
        centres.append(c.copy())
        R = mm._exp(np.array([0.0, 0.0, rng.uniform(-math.pi, math.pi)]))
        if not planar:
            tilt = np.append(rng.normal(size=2), 0.0)
            tilt *= math.radians(rng.uniform(5, 35)) / np.linalg.norm(tilt)
            R = mm._exp(tilt) @ R
            c[2] = rng.uniform(0, 80)
        poses[tid] = (R, c)
        tid += 1
    return poses


def seen_points(R, t, layout, intr=INTR, size=SIZE, hide=()):
    """What an ideal camera at world→camera (R, t) sees of `layout`, a list of
    `(spec, {key: landmark→world pose})`: `(markers, chess)` as
    `frame_from_markers` takes them, noise-free.

    A marker counts when it faces the camera and lies wholly in the image. A
    tile's chessboard corner counts when two of the markers next to it do —
    the rule OpenCV's interpolation follows (`minMarkers = 2`). `hide` is a
    set of `(dictionary, marker id)` to drop, a hand over part of a tile.
    """
    markers, chess = {}, {}
    for spec, poses in layout:
        for key, (Rl, tl) in poses.items():
            geo = spec.geometry(key)
            facing = R @ Rl[:, 2]
            centres = []
            for mid, c in zip(geo.marker_ids, geo.marker_corners):
                if (spec.dictionary, mid) in hide:
                    continue
                pts = c @ Rl.T + tl
                cam = pts @ R.T + t
                if (cam[:, 2] <= 50).any() or facing @ cam.mean(axis=0) >= 0:
                    continue
                uv = mm.project(intr.K, R, t, pts)
                if (uv < 0).any() or (uv[:, 0] > size[0] - 1).any() \
                        or (uv[:, 1] > size[1] - 1).any():
                    continue
                markers.setdefault(spec.dictionary, {})[mid] = uv
                centres.append(c.mean(axis=0))
            for i, p in enumerate(geo.chess):
                if sum(np.linalg.norm(c - p) < 0.75 * spec.square_mm for c in centres) >= 2:
                    chess.setdefault((spec.name, key), {})[i] = \
                        mm.project(intr.K, R, t, (p @ Rl.T + tl)[None])[0]
    return markers, chess


def observe(name, R, t, layout, noise_px, rng, cfg, intr=INTR, size=SIZE, hide=()):
    """A FrameObs of `layout` with pixel noise: `noise_px` on marker corners,
    and on chessboard corners that divided by `chess_weight` — the weight is
    the ratio of the two, and here the data keeps its word."""
    markers, chess = seen_points(R, t, layout, intr, size, hide)
    if noise_px:
        for found in markers.values():
            for mid in found:
                found[mid] = found[mid] + rng.normal(scale=noise_px, size=(4, 2))
        for found in chess.values():
            for i in found:
                found[i] = found[i] + rng.normal(scale=noise_px / cfg.chess_weight, size=2)
    return mm.frame_from_markers(name, size, markers, intr, cfg, chess)


def view(name, poses, R, t, noise_px, rng, cfg=CFG):
    """Bare tags only: a FrameObs of the tags that face the camera."""
    return observe(name, R, t, [(TAGS, poses)], noise_px, rng, cfg)


def random_camera(rng, aim_spread=150.0, dist=(450, 800), elev=(25, 75), centre=(0.0, 0.0),
                  azimuth=(0.0, 360.0)):
    az = math.radians(rng.uniform(*azimuth))
    el, d = math.radians(rng.uniform(*elev)), rng.uniform(*dist)
    target = np.array([centre[0] + rng.uniform(-aim_spread, aim_spread),
                       centre[1] + rng.uniform(-aim_spread, aim_spread), 20.0])
    eye = target + d * np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el),
                                 math.sin(el)])
    return look_at(eye, target, roll=rng.uniform(-0.3, 0.3))


def shoot(rng, poses, n_frames, noise_px, **kw):
    frames, truth = [], {}
    for k in range(n_frames):
        R, t = random_camera(rng, **kw)
        frames.append(view(f"f{k:04d}", poses, R, t, noise_px, rng))
        truth[f"f{k:04d}"] = (R, t)
    return frames, truth


def in_gauge(poses, ref):
    """Every landmark's true pose expressed in landmark `ref`'s own frame —
    which is the frame a map with that gauge landmark is in."""
    Rr, tr = poses[ref]
    return {k: (Rr.T @ R, Rr.T @ (t - tr)) for k, (R, t) in poses.items()}


def true_map(poses, ref=None, spec=TAGS) -> mm.MarkerMap:
    ref = min(poses, key=mm._order) if ref is None else ref
    return mm.MarkerMap(spec=spec, poses=in_gauge(poses, ref), frame=f"{spec.kind}:{ref}")


def tag_errors(m: mm.MarkerMap, poses):
    """(centre error mm, orientation error deg) per landmark against the truth."""
    truth = in_gauge(poses, m.reference)
    pos = np.array([np.linalg.norm(m.poses[k][1] - truth[k][1]) for k in m.ids()])
    ang = np.array([mm._angle_deg(m.poses[k][0], truth[k][0]) for k in m.ids()])
    return pos, ang


def gauge_pose(R, t, poses, ref):
    """A world→camera pose re-expressed as gauge-frame→camera."""
    Rr, tr = poses[ref]
    return R @ Rr, R @ tr + t


# ── the maths under everything ────────────────────────────────────────────

def test_exp_log_round_trip_including_half_turns():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = rng.normal(size=3)
        r *= rng.uniform(0, math.pi) / np.linalg.norm(r)
        R = mm._exp(r)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.allclose(mm._exp(mm._log(R)), R, atol=1e-9)
    axis = np.array([0.6, 0.0, 0.8])
    assert np.allclose(mm._exp(mm._log(mm._exp(axis * math.pi))), mm._exp(axis * math.pi),
                       atol=1e-6)
    assert np.allclose(mm._exp(np.zeros(3)), np.eye(3))


def test_exp_matches_opencv_rodrigues():
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = rng.normal(size=3)
        assert np.allclose(mm._exp(r), cv2.Rodrigues(r)[0], atol=1e-12)


def test_analytic_jacobian_matches_finite_differences():
    """Tags and tiles together, weights other than one, a fixed landmark and a
    fixed frame: every block of the Jacobian against central differences."""
    rng = np.random.default_rng(2)
    n_lm, n_fr, P = 4, 5, 60
    f_idx, l_idx = rng.integers(0, n_fr, P), rng.integers(0, n_lm, P)
    local = np.column_stack([rng.uniform(-60, 60, (P, 2)), np.zeros(P)])
    prob = mm._Problem(
        INTR.K, f_idx, l_idx, local, rng.uniform(0, 1000, (P, 2)), rng.choice([1.0, 2.0], P),
        rng.normal(scale=0.6, size=(n_lm, 3)), rng.normal(scale=150, size=(n_lm, 3)),
        rng.normal(scale=0.3, size=(n_fr, 3)) + np.array([2.5, 0.3, 0.1]),
        rng.normal(scale=20, size=(n_fr, 3)) + np.array([0, 0, 900.0]),
        np.array([False, True, True, True]), np.array([True, True, False, True, True]))
    x = prob.x0()
    assert len(x) == 6 * 3 + 6 * 4
    J = prob.jacobian(x)
    num = np.zeros_like(J)
    for j in range(len(x)):
        h = 1e-6 * max(1.0, abs(x[j]))
        e = np.zeros(len(x))
        e[j] = h
        num[:, j] = (prob.residuals(x + e) - prob.residuals(x - e)) / (2 * h)
    scale = np.abs(num).max(axis=0) + 1e-9
    assert np.abs((J - num) / scale).max() < 1e-5
    assert np.allclose(prob.jacobian(x, sparse=True).toarray(), J)
    # The weight multiplies the residual and nothing else.
    assert np.allclose(prob.residuals(x).reshape(-1, 2), prob.errors(x) * prob.w[:, None])


# ── the map, bare tags ────────────────────────────────────────────────────

def test_noise_free_views_give_the_exact_map():
    rng = np.random.default_rng(3)
    poses = make_scene(rng, 8)
    frames, _ = shoot(rng, poses, 30, 0.0)
    res = mm.build_map(frames, INTR, CFG)
    pos, ang = tag_errors(res.map, poses)
    assert len(res.map.poses) == 8
    assert pos.max() < 1e-3 and ang.max() < 1e-3
    assert res.map.summary["rms_px"] < 1e-3


def test_non_coplanar_tags_are_recovered_under_pixel_noise():
    """Half a pixel of corner noise, 10 tags at different heights and tilts,
    60 views. Measured when written: centres 0.12 mm mean / 0.21 mm worst,
    orientation 0.10 deg worst, cameras 0.7 mm mean."""
    rng = np.random.default_rng(5)
    poses = make_scene(rng, 10)
    frames, truth = shoot(rng, poses, 60, 0.5)
    res = mm.build_map(frames, INTR, CFG)
    m = res.map
    assert m.ids() == sorted(poses) and not m.unconnected and not m.suspect
    pos, ang = tag_errors(m, poses)
    assert pos.mean() < 0.3 and pos.max() < 0.6
    assert ang.max() < 0.3
    # The rms is a corner DISTANCE, so sqrt(2) x the per-axis noise.
    assert 0.5 < m.summary["rms_px"] < 0.9
    # Every tag is still a rigid square of the stated side.
    for c in m.corners.values():
        assert c.shape == (4, 3)
        assert np.allclose(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1), SIDE, atol=1e-6)
    cam = []
    for name, (R, t) in res.frame_poses.items():
        Rg, tg = gauge_pose(*truth[name], poses, m.reference)
        cam.append(np.linalg.norm(-R.T @ t + Rg.T @ tg))
        assert mm._angle_deg(R, Rg) < 0.6
    assert np.mean(cam) < 1.5


def test_a_flat_layout_is_recovered_and_stays_flat():
    """All tags on one plane — the case with a mirror pose per frame. Measured
    when written, at 0.5 px: centres 0.12 mm mean / 0.23 mm worst."""
    rng = np.random.default_rng(5)
    poses = make_scene(rng, 10, planar=True)
    frames, _ = shoot(rng, poses, 60, 0.5)
    res = mm.build_map(frames, INTR, CFG)
    pos, ang = tag_errors(res.map, poses)
    assert pos.mean() < 0.3 and pos.max() < 0.7 and ang.max() < 0.5
    heights = np.concatenate([c[:, 2] for c in res.map.corners.values()])
    assert np.abs(heights).max() < 0.8          # the gauge tag's plane is z = 0


def test_heavy_noise_on_a_flat_layout_does_not_leave_frames_on_the_mirror_side():
    """At 2 px some frames start on the wrong side of the plane; left there the
    solve ends at ~10 px rms and tags centimetres off (seen before the repair
    pass existed)."""
    rng = np.random.default_rng(5)
    poses = make_scene(rng, 10, planar=True)
    frames, truth = shoot(rng, poses, 60, 2.0)
    res = mm.build_map(frames, INTR, CFG)
    pos, _ = tag_errors(res.map, poses)
    assert res.map.summary["frames_moved_off_a_mirror_pose"] > 0     # the pass did run
    assert res.map.summary["rms_px"] < 3.5
    assert pos.max() < 2.5
    # And no frame is left on the mirror side: a twin is tens of degrees off.
    for name, (R, t) in res.frame_poses.items():
        Rg, _ = gauge_pose(*truth[name], poses, res.map.reference)
        assert mm._angle_deg(R, Rg) < 3.0


def test_the_gauge_tag_defines_the_frame():
    rng = np.random.default_rng(7)
    poses = make_scene(rng, 6)
    frames, _ = shoot(rng, poses, 30, 0.2)
    res = mm.build_map(frames, INTR, CFG, reference_id=73)
    assert res.map.frame == "tag:73" and res.map.reference == 73
    assert res.map.summary["reference_tag"] == 73
    assert np.allclose(res.map.corners[73], LOCAL, atol=1e-9)
    # Asked for and never seen: said, not silently swapped for another.
    with pytest.raises(ValueError, match="asked for as the map's frame"):
        mm.build_map(frames, INTR, CFG, reference_id=99)


def test_tags_never_seen_with_the_main_group_are_reported_not_fatal():
    rng = np.random.default_rng(8)
    near = make_scene(rng, 6)
    far = make_scene(rng, 2, extent=60.0, first_id=90, centre=(5000.0, 0.0))
    frames, _ = shoot(rng, near, 25, 0.3)
    more, _ = shoot(rng, far, 6, 0.3, centre=(5000.0, 0.0), aim_spread=20.0)
    for i, f in enumerate(more):
        f.name = f"far{i:02d}"
    res = mm.build_map(frames + more, INTR, CFG)
    assert res.map.ids() == sorted(near)
    assert res.map.unconnected == [90, 91]
    reasons = res.map.summary["rejected_by_reason"]
    assert reasons.get("tags not connected to the main group", 0) >= 1


def test_a_tag_whose_every_sighting_is_wild_leaves_the_map_instead_of_lying_in_it():
    """Found in review: two sightings of one tag, both wrong and in opposite
    directions, were both dropped as outliers — and the tag stayed in the map
    at whatever the first solve had left in its parameters, 69 metres from the
    truth, unflagged, with zero observations."""
    rng = np.random.default_rng(3)
    poses = make_scene(rng, 8)
    frames, used = [], 0
    for k in range(40):
        R, t = random_camera(rng)
        corners = seen_points(R, t, [(TAGS, poses)])[0].get(TAGS.dictionary, {})
        corners = {i: c + rng.normal(scale=0.3, size=(4, 2)) for i, c in corners.items()}
        if 77 in corners:
            if used < 2 and len(corners) >= 3:
                corners[77] = corners[77] + (25.0 if used == 0 else -25.0)
                used += 1
            else:
                del corners[77]
        frames.append(mm.frame_from_corners(f"f{k:02d}", SIZE, corners, INTR, CFG))
    assert used == 2
    m = mm.build_map(frames, INTR, CFG).map
    assert 77 not in m.poses and 77 in m.unconnected
    assert m.summary["tags_lost_to_outliers"] == [77]
    assert m.summary["tag_sightings_dropped_as_outliers"] >= 2
    pos, _ = tag_errors(m, poses)
    assert len(pos) == 7 and pos.max() < 0.6     # and the rest are where they should be
    assert all(m.observations[k] > 0 for k in m.ids())


def test_frames_are_rejected_with_reasons():
    rng = np.random.default_rng(9)
    poses = make_scene(rng, 5)
    frames, _ = shoot(rng, poses, 20, 0.2)
    one = view("lonely", {70: poses[70]}, *look_at(poses[70][1] + [0, 0, 400.0],
                                                    poses[70][1], up=(0, 1, 0)), 0.0, rng)
    assert one.ids() == [70]
    frames += [one, mm.FrameObs("blank", SIZE), mm.FrameObs("small", (640, 480),
                                                             dropped=[(-1, "image is 640x480")])]
    res = mm.build_map(frames, INTR, CFG)
    by = {r["name"]: r["reason"] for r in res.map.summary["frames_rejected"]}
    assert by["lonely"] == "only one tag"
    assert by["blank"] == "no usable tags"
    assert by["small"].startswith("image is 640x480")
    assert res.map.summary["frames_total"] == len(frames)


def test_nothing_to_build_from_is_an_error_that_says_so():
    with pytest.raises(ValueError, match="two or more landmarks"):
        mm.build_map([mm.FrameObs("a", SIZE)], INTR, CFG)
    with pytest.raises(ValueError, match="must be unique"):
        mm.build_map([mm.FrameObs("a", SIZE), mm.FrameObs("a", SIZE)], INTR, CFG)


def test_tiny_and_grazing_tags_are_turned_away():
    rng = np.random.default_rng(10)
    pose = {70: (np.eye(3), np.zeros(3))}
    far = view("far", pose, *look_at(np.array([0, 0, 6000.0]), np.zeros(3), up=(0, 1, 0)),
               0.0, rng)
    assert far.tags == [] and far.dropped == [(70, "too small")]
    low = view("low", pose, *look_at(np.array([500.0, 0, 80.0]), np.zeros(3)), 0.0, rng)
    assert low.tags == [] and low.dropped == [(70, "grazing angle")]
    fine = view("fine", pose, *look_at(np.array([300.0, 0, 400.0]), np.zeros(3)), 0.0, rng)
    assert fine.ids() == [70] and 30 < fine.tags[0].view_angle_deg < 45
    other = mm.frame_from_corners("ids", SIZE, {12: fine.tags[0].corners}, INTR, CFG)
    assert other.tags == [] and other.dropped == []      # not one of ours: not even counted
    # One corner dragged well off the square: the four no longer fit a plane.
    # (Four points leave the fit only two numbers of slack, so this gate
    # catches a corner that is grossly wrong, not one that is a little off.)
    bent = fine.tags[0].corners.copy()
    bent[2] += [45.0, -30.0]
    crooked = mm.frame_from_corners("bent", SIZE, {70: bent}, INTR, CFG)
    assert crooked.tags == [] and crooked.dropped == [(70, "not planar")]


def test_map_json_carries_the_schema_and_survives_a_round_trip(tmp_path):
    rng = np.random.default_rng(11)
    poses = make_scene(rng, 5)
    frames, _ = shoot(rng, poses, 20, 0.3)
    m = mm.build_map(frames, INTR, CFG).map
    path = tmp_path / "map.json"
    m.save(path)
    data = json.loads(path.read_text())
    assert data["schema"] == "orbiter.markermap" and data["version"] == 2
    assert data["units"] == "mm" and len(data["groups"]) == 1
    g = data["groups"][0]
    assert g["name"] == "tags" and g["kind"] == "tag"
    assert g["dictionary"] == "DICT_5X5_100" and g["tag_side_mm"] == 60.0
    for tag in g["landmarks"]:
        assert set(tag) >= {"id", "corners_mm", "rms_px", "observations", "R", "t_mm"}
        assert np.asarray(tag["corners_mm"]).shape == (4, 3)
        assert tag["observations"] > 0 and tag["marker_ids"] == [tag["id"]]
    s = g["summary"]
    assert {"rms_px", "frames_total", "frames_used", "frames_rejected",
            "rejected_by_reason"} <= set(s)
    back = mm.MarkerMap.load(path)
    assert back.ids() == m.ids() and back.frame == m.frame and back.spec == m.spec
    for i in m.ids():
        assert np.allclose(back.corners[i], m.corners[i], atol=1e-3)
    (tmp_path / "bad.json").write_text(json.dumps(dict(data, schema="something.else")))
    with pytest.raises(ValueError, match="not a marker map"):
        mm.load_maps(tmp_path / "bad.json")
    (tmp_path / "new.json").write_text(json.dumps(dict(data, version=99)))
    with pytest.raises(ValueError, match="version 99"):
        mm.load_maps(tmp_path / "new.json")
    with pytest.raises(ValueError, match="no group 'room'"):
        mm.MarkerMap.load(path, group="room")


# ── the camera ────────────────────────────────────────────────────────────

def test_localiser_recovers_known_camera_poses_and_its_sigma_is_the_right_size():
    """Against the true map, 0.5 px noise, cameras 450-800 mm away seeing
    several tags. Measured when written: position 0.5 mm median, orientation
    0.05 deg median, and rms(error / sigma) 0.99 for position, 0.99 for
    orientation — a covariance a factor sqrt(2) too wide (as it was before
    review) reads 0.70 here."""
    rng = np.random.default_rng(12)
    poses = make_scene(rng, 10)
    m = true_map(poses)
    pos_err, rot_err, zp, zr = [], [], [], []
    for k in range(120):
        R, t = random_camera(rng)
        f = view(f"q{k}", poses, R, t, 0.5, rng)
        if len(f.tags) < 3:
            continue
        loc = mm.localize(f, m, INTR)
        Rg, tg = gauge_pose(R, t, poses, m.reference)
        e = np.linalg.norm(loc.camera_centre + Rg.T @ tg)
        a = mm._angle_deg(loc.R, Rg)
        pos_err.append(e)
        rot_err.append(a)
        zp.append(e / loc.sigma_pos_mm)
        zr.append(a / loc.sigma_rot_deg)
        assert loc.n_tags == len(f.tags) and set(loc.tag_rms_px) == set(f.ids())
        assert loc.n_points == 4 * len(f.tags) and loc.group == "tags"
        assert not loc.weak, loc.reasons
    assert len(pos_err) > 60
    assert np.median(pos_err) < 1.5 and np.max(pos_err) < 6.0
    assert np.median(rot_err) < 0.15 and np.max(rot_err) < 0.6
    assert 0.8 < np.sqrt(np.mean(np.square(zp))) < 1.25
    assert 0.8 < np.sqrt(np.mean(np.square(zr))) < 1.25


def test_localiser_is_exact_without_noise_and_ignores_unknown_tags():
    rng = np.random.default_rng(13)
    poses = make_scene(rng, 8)
    m = true_map({i: poses[i] for i in list(poses)[:6]}, ref=70)
    R, t = random_camera(rng)
    f = view("q", poses, R, t, 0.0, rng)
    loc = mm.localize(f, m, INTR)
    Rg, tg = gauge_pose(R, t, poses, 70)
    assert np.allclose(loc.R, Rg, atol=1e-7) and np.allclose(loc.t, tg, atol=1e-4)
    assert loc.rms_px < 1e-5 and loc.n_tags <= 6
    assert mm.localize(mm.FrameObs("empty", SIZE), m, INTR) is None


def test_one_tag_gives_a_pose_and_calls_it_weak():
    rng = np.random.default_rng(14)
    poses = {70: (np.eye(3), np.zeros(3))}
    m = true_map(poses)
    R, t = look_at(np.array([60.0, -40.0, 1300.0]), np.zeros(3), up=(0, 1, 0))
    loc = mm.localize(view("q", poses, R, t, 0.5, rng), m, INTR)
    assert loc is not None and loc.n_tags == 1 and loc.weak
    assert any("one tag" in r for r in loc.reasons)
    # Small, nearly face-on: the mirror pose was found and fits nearly as well.
    assert loc.ambiguity_ratio < 3.0


def test_a_small_far_cluster_is_weak_though_its_rms_is_fine():
    rng = np.random.default_rng(15)
    poses = {70: (np.eye(3), np.array([-45.0, 0, 0])), 71: (np.eye(3), np.array([45.0, 0, 0]))}
    m = true_map(poses)
    near = mm.localize(view("near", poses, *look_at(np.array([150.0, -200.0, 450.0]),
                                                     np.zeros(3)), 0.5, rng), m, INTR)
    far = mm.localize(view("far", poses, *look_at(np.array([500.0, -700.0, 1800.0]),
                                                   np.zeros(3)), 0.5, rng), m, INTR)
    assert far.rms_px < 1.5                       # nothing wrong with the fit itself
    assert far.weak and far.coverage < 0.02
    assert any("small cluster" in r for r in far.reasons)
    assert far.sigma_pos_mm > 5 * near.sigma_pos_mm
    assert near.coverage > far.coverage * 5


# ── the turntable, one group and a fixed camera ───────────────────────────

AXIS_POINT = np.array([15.0, -10.0, 0.0])        # in the platform frame; axis is its +z


def turned(poses, angle_deg):
    """Platform-frame landmark poses with the platform turned right-handed
    about +z through AXIS_POINT: where they are in the world."""
    A = mm._exp(np.array([0.0, 0.0, math.radians(angle_deg)]))
    return {k: (A @ R, A @ (t - AXIS_POINT) + AXIS_POINT) for k, (R, t) in poses.items()}


def turntable_views(rng, poses, angles_deg, noise_px, eye=(520.0, 60.0, 380.0),
                    aim=(0.0, 0.0, 20.0)):
    """A fixed camera; the platform (and the tags on it) turned by each angle."""
    Rc, tc = look_at(np.array(eye), np.array(aim))
    frames = [view(f"t{k:03d}", turned(poses, a), Rc, tc, noise_px, rng)
              for k, a in enumerate(angles_deg)]
    return frames, (Rc, tc)


def axis_truth(poses, ref):
    """The axis in landmark `ref`'s frame: (direction, a point on it)."""
    Rr, tr = poses[ref]
    return Rr.T @ Z, Rr.T @ (AXIS_POINT - tr)


def line_distance(point, d, a):
    v = point - a
    return float(np.linalg.norm(v - d * (v @ d)))


def angle_between(a, b):
    return math.degrees(math.acos(min(1.0, float(a @ b))))


def test_axis_is_found_from_a_full_turn():
    """36 images, 10 degrees apart, 0.5 px noise, true map. Measured when
    written: direction 0.004 deg, position 0.01 mm, radius 0.01 mm."""
    rng = np.random.default_rng(20)
    poses = make_scene(rng, 10, extent=160.0)
    m = true_map(poses)
    cmd = np.arange(36) * 10.0
    frames, (Rc, tc) = turntable_views(rng, poses, cmd, 0.5)
    by_name = {f.name: a for f, a in zip(frames, cmd)}
    fit = mm.fit_axis(frames, m, INTR, table_angles_deg=by_name)
    d, a = axis_truth(poses, m.reference)
    assert fit.mode == "fixed-camera"
    assert angle_between(fit.direction, d) < 0.05
    assert line_distance(fit.origin, d, a) < 0.3
    eye = -Rc.T @ tc
    assert abs(fit.radius_mm - line_distance(eye, Z, AXIS_POINT)) < 1.0
    assert fit.span_deg > 340 and not fit.warnings and len(fit.used) >= 30
    assert fit.direction_sigma_deg < 0.05 and fit.point_sigma_mm < 0.3
    # One axis explains the images about as well as a free pose per image.
    assert fit.rms_axis_px < 1.25 * fit.rms_free_px + 0.05
    assert fit.radial_rms_mm < 2.0 and fit.axial_rms_mm < 2.0
    # The table check: +10 commanded is +10 seen, right-handed about "up".
    assert fit.table["sign"] == 1 and fit.table["rms_deg"] < 0.05
    assert abs(fit.table["measured_per_commanded"] - 1.0) < 1e-3
    # Image by image, by NAME: the angle seen is the angle commanded, up to
    # the first used image's own (which is the zero).
    first = by_name[fit.used[0]]
    for name in fit.used:
        assert abs(mm._wrap_deg(fit.angles_deg[name] - (by_name[name] - first))) < 0.1
    # The same axis as the fixed camera sees it: a line through the world's
    # AXIS_POINT along world z, in camera coordinates.
    assert angle_between(fit.direction_observer, Rc @ Z) < 0.05
    assert line_distance(fit.origin_observer, Rc @ Z, Rc @ AXIS_POINT + tc) < 0.3


def test_axis_frame_puts_z_on_the_axis_and_the_origin_in_the_tag_plane():
    rng = np.random.default_rng(21)
    poses = make_scene(rng, 9, planar=True, extent=150.0)
    m = true_map(poses, ref=72)
    frames, _ = turntable_views(rng, poses, np.arange(24) * 15.0, 0.3)
    fit = mm.fit_axis(frames, m, INTR)
    in_axis = m.transformed(fit.R_axis, fit.t_axis, "axis")
    assert in_axis.frame == "axis" and in_axis.reference is None
    assert np.allclose(fit.R_axis @ fit.direction, [0, 0, 1], atol=1e-9)
    assert np.allclose(fit.R_axis @ fit.origin + fit.t_axis, 0, atol=1e-9)
    # Flat tags on a platform square to the axis: every corner at z = 0, and
    # the axis is where the platform frame said — AXIS_POINT from each tag.
    z = np.concatenate([c[:, 2] for c in in_axis.corners.values()])
    assert np.abs(z).max() < 0.3
    for tid, (_, centre) in poses.items():
        r_true = np.linalg.norm((centre - AXIS_POINT)[:2])
        r_seen = np.linalg.norm(in_axis.poses[tid][1][:2])
        assert abs(r_true - r_seen) < 0.3
    # The observer pose handed out in that frame reprojects the first image.
    f0 = next(f for f in frames if f.name == fit.used[0])
    for t in f0.tags:
        err = mm.project(INTR.K, fit.observer_R, fit.observer_t,
                         in_axis.corners[t.id]) - t.corners
        assert np.abs(err).max() < 2.0


def test_table_turning_the_other_way_is_reported_as_sign_minus_one():
    rng = np.random.default_rng(22)
    poses = make_scene(rng, 8, extent=150.0)
    m = true_map(poses)
    went = -np.arange(18) * 20.0                 # the platform really went backwards
    frames, _ = turntable_views(rng, poses, went, 0.3)
    fit = mm.fit_axis(frames, m, INTR,
                      table_angles_deg={f.name: 20.0 * k for k, f in enumerate(frames)})
    d, _ = axis_truth(poses, m.reference)
    assert fit.direction @ d > 0.999             # still "up", out of the tags' faces
    assert fit.table["sign"] == -1 and fit.table["rms_deg"] < 0.05


def test_a_short_arc_is_fitted_but_warned_about():
    rng = np.random.default_rng(23)
    poses = make_scene(rng, 8, extent=150.0)
    m = true_map(poses)
    frames, _ = turntable_views(rng, poses, np.arange(6) * 4.0, 0.3)
    fit = mm.fit_axis(frames, m, INTR)
    assert fit.span_deg < 30 and any("short arc" in w for w in fit.warnings)
    with pytest.raises(ValueError, match="three or more"):
        mm.fit_axis(frames[:2], m, INTR)


def test_axis_from_a_map_that_was_itself_built_from_noisy_views():
    """The whole chain: build the map by hand-held views, then turn it.
    Measured when written: direction 0.025 deg, position 0.07 mm — the map's
    own error, which the axis inherits, is most of it."""
    rng = np.random.default_rng(24)
    poses = make_scene(rng, 10, extent=160.0)
    frames, _ = shoot(rng, poses, 50, 0.5)
    m = mm.build_map(frames, INTR, CFG).map
    turn, _ = turntable_views(rng, poses, np.arange(36) * 10.0, 0.5)
    fit = mm.fit_axis(turn, m, INTR)
    d, a = axis_truth(poses, m.reference)
    assert angle_between(fit.direction, d) < 0.15
    assert line_distance(fit.origin, d, a) < 0.8


# ── a tag that moved ──────────────────────────────────────────────────────

def test_the_flag_rule_wants_a_consistent_excess_not_one_bad_frame():
    quiet = {70: [0.5] * 20, 71: [0.6] * 20, 72: [0.4] * 20}
    assert mm.flag_outlier_tags(quiet) == {}
    one_bad = {**quiet, 73: [0.5] * 19 + [40.0]}
    assert mm.flag_outlier_tags(one_bad) == {}
    moved = {**quiet, 73: [9.0] * 20}
    assert list(mm.flag_outlier_tags(moved)) == [73]
    half = {**quiet, 73: [0.5] * 12 + [9.0] * 8}
    info = mm.flag_outlier_tags(half)[73]
    assert info["frac_over"] == 0.4 and info["bar_px"] == 2.0
    assert mm.flag_outlier_tags({**quiet, 73: [9.0, 9.0]}) == {}           # too few to say


def test_a_tag_moved_after_mapping_is_flagged_and_measured():
    rng = np.random.default_rng(30)
    poses = make_scene(rng, 9)
    m = true_map(poses)
    after = dict(poses)
    R, c = poses[74]
    after[74] = (R, c + np.array([8.0, -6.0, 0.0]))          # knocked 10 mm sideways
    frames, _ = shoot(rng, after, 40, 0.5)
    moved, per_tag = mm.check_moved(frames, m, INTR)
    assert [t.id for t in moved] == [74]
    assert moved[0].frac_over > 0.9 and moved[0].median_px > 5.0
    assert moved[0].shift_mm == pytest.approx(10.0, abs=0.6)
    assert moved[0].rotation_deg < 0.5
    assert set(per_tag) == set(poses)
    # And with nothing moved, nothing is flagged.
    frames, _ = shoot(rng, poses, 40, 0.5)
    assert mm.check_moved(frames, m, INTR)[0] == []


def test_a_tag_moved_during_the_mapping_pass_is_marked_suspect_in_the_map():
    rng = np.random.default_rng(31)
    poses = make_scene(rng, 9)
    after = dict(poses)
    R, c = poses[75]
    after[75] = (R, c + np.array([12.0, 0.0, 0.0]))
    first, _ = shoot(rng, poses, 35, 0.5)
    second, _ = shoot(rng, after, 25, 0.5)
    for i, f in enumerate(second):
        f.name = f"late{i:03d}"
    m = mm.build_map(first + second, INTR, CFG).map
    assert m.suspect == [75]
    assert "75" in m.summary["suspect_tags"]
    assert m.to_json()["landmarks"][m.ids().index(75)]["suspect"] is True
    # The others are untouched by it: the robust loss kept the map.
    pos, _ = tag_errors(m, poses)
    others = [p for i, p in zip(m.ids(), pos) if i != 75]
    assert max(others) < 0.8


# ── groups and tiles: what they are ───────────────────────────────────────

ROOM, PLATFORM = mm.ROOM, mm.PLATFORM
RIG = mm.MapConfig()                             # the two built-in groups
#: The platform tiles as designed, before the printer made them 94 %.
DESIGN = mm.GroupSpec(name="platform", kind="tile", dictionary="DICT_5X5_100", id_first=70,
                      id_last=97, marker_mm=17.76, square_mm=24.0, prefix="P")


def test_the_built_in_groups_are_the_tiles_on_the_walls_and_on_the_platform():
    assert [g.name for g in RIG.groups] == ["room", "platform"]
    assert (ROOM.kind, ROOM.dictionary, ROOM.square_mm) == ("tile", "DICT_4X4_50", 45.0)
    assert ROOM.keys() == [f"C{n}" for n in range(1, 9)] and list(ROOM.ids()) == list(range(32))
    assert ROOM.marker_mm == pytest.approx(0.74 * 45.0)       # assumed, not on the caption
    # Designed 24 / 17.76 mm, printed at 94 %: the spec holds what is on paper.
    assert (PLATFORM.dictionary, PLATFORM.square_mm, PLATFORM.marker_mm) == \
        ("DICT_5X5_100", 22.56, 16.694)
    printed = DESIGN.scaled(0.94)
    assert printed.square_mm == pytest.approx(22.56) and printed.marker_mm == pytest.approx(
        16.694, abs=1e-3)
    assert ROOM.scaled(1.0) == ROOM                           # the room is at true scale
    assert PLATFORM.keys() == [f"P{n}" for n in range(1, 8)]
    assert list(PLATFORM.ids()) == list(range(70, 98))
    # Tile Cn owns ids 4(n-1)..4n-1 — the printed C4 says 12-15.
    assert ROOM.marker_ids("C4") == (12, 13, 14, 15) and ROOM.key_of(13) == "C4"
    assert PLATFORM.marker_ids("P1") == (70, 71, 72, 73)
    assert PLATFORM.marker_ids("P7") == (94, 95, 96, 97) and PLATFORM.key_of(97) == "P7"
    assert ROOM.key_of(32) is None and PLATFORM.key_of(98) is None
    assert ROOM.geometry("C4").size_mm == (135.0, 135.0)
    assert PLATFORM.geometry("P1").size_mm == pytest.approx((67.68, 67.68))
    assert ROOM.ids_per_tile == 4 and TAGS.ids_per_tile == 1
    assert TAGS.key_of(70) == 70 and TAGS.key_of(69) is None


@pytest.mark.parametrize("spec,key", [(ROOM, "C4"), (DESIGN, "P1"), (DESIGN, "P7")])
def test_tile_geometry_is_the_pattern_opencv_prints_and_detects(spec, key):
    """The described tile: four corner squares and the centre black, one
    marker in each edge-middle white square, four inner chessboard corners.
    Checked against OpenCV's own rendering of the board, three ways: the
    colour of each square, where the detector finds each marker, and where it
    interpolates each chessboard corner."""
    geo = spec.geometry(key)
    sq, w = spec.square_mm, geo.size_mm[0]
    ids = spec.marker_ids(key)
    assert geo.marker_ids == ids and geo.marker_corners.shape == (4, 4, 3)
    assert geo.chess.shape == (4, 3) and w == 3 * sq
    assert np.allclose(geo.marker_corners[..., 2], 0) and np.allclose(geo.chess[:, 2], 0)

    # Our frame is centred, y up: the first marker sits in the TOP edge-middle
    # square, then left, right, bottom — and each is a square of marker_mm.
    centres = geo.marker_corners.mean(axis=1)[:, :2]
    assert np.allclose(centres, [[0, sq], [-sq, 0], [sq, 0], [0, -sq]], atol=1e-4)
    for c in geo.marker_corners:
        assert np.allclose(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1), spec.marker_mm,
                           atol=1e-4)
        assert c[0][0] < c[1][0] and c[0][1] > c[3][1]          # TL is left of TR, above BL
    assert np.allclose(geo.chess[:, :2], [[-sq / 2, sq / 2], [sq / 2, sq / 2],
                                          [-sq / 2, -sq / 2], [sq / 2, -sq / 2]], atol=1e-4)

    ppm = 20                                         # pixels per millimetre
    n = round(w * ppm)
    board = cv2.aruco.CharucoBoard((3, 3), sq, spec.marker_mm,
                                   cv2.aruco.getPredefinedDictionary(
                                       getattr(cv2.aruco, spec.dictionary)),
                                   np.array(ids, np.int32))
    img = board.generateImage((n, n), marginSize=0, borderBits=1)

    def to_px(p):                                    # our frame → image pixel centres
        p = np.asarray(p, float)
        return np.stack([(p[..., 0] + w / 2) * ppm - 0.5, (w / 2 - p[..., 1]) * ppm - 0.5], -1)

    # 1. Square colours, sampled in each square's corner where no marker reaches.
    black = [[img[round((r + 0.06) * sq * ppm), round((c + 0.06) * sq * ppm)] < 128
              for c in range(3)] for r in range(3)]
    assert black == [[True, False, True], [False, True, False], [True, False, True]]

    # 2. The markers, where the detector finds them (unrefined corners sit on
    # the outermost black pixel centres: half a pixel inside the true edge).
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, spec.dictionary)))
    quads, found, _ = det.detectMarkers(img)
    assert sorted(found.ravel().tolist()) == list(ids)
    for quad, mid in zip(quads, found.ravel()):
        want = to_px(geo.marker_corners[ids.index(int(mid))][:, :2])
        assert np.abs(quad.reshape(4, 2) - want).max() < 1.6     # < 0.08 mm

    # 3. The chessboard corners, where OpenCV interpolates them.
    cc, cids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img)
    assert cids.ravel().tolist() == [0, 1, 2, 3]
    assert np.abs(cc.reshape(4, 2) - to_px(geo.chess[:, :2])).max() < 1.1


def test_group_specs_refuse_what_cannot_be_a_group():
    with pytest.raises(ValueError, match="kind"):
        mm.GroupSpec(name="x", kind="board")
    with pytest.raises(ValueError, match="larger than its marker"):
        mm.GroupSpec(name="x", kind="tile", square_mm=20.0, marker_mm=20.0)
    with pytest.raises(ValueError, match="do not fill one tile"):
        mm.GroupSpec(name="x", kind="tile", id_first=0, id_last=2, square_mm=30, marker_mm=20)
    with pytest.raises(ValueError, match="id range"):
        mm.GroupSpec(name="x", id_first=9, id_last=3)
    # One marker cannot belong to two groups; the same ids in ANOTHER dictionary can.
    with pytest.raises(ValueError, match="both claim"):
        mm.MapConfig(groups=(PLATFORM, TAGS))        # 5X5_100 70-97 and 70-99
    with pytest.raises(ValueError, match="unique"):
        mm.MapConfig(groups=(ROOM, ROOM))
    other = mm.GroupSpec(name="other", dictionary="DICT_4X4_50", id_first=70, id_last=99)
    with pytest.raises(ValueError, match="both claim"):
        mm.MapConfig(groups=(ROOM, mm.GroupSpec(name="o", dictionary="DICT_4X4_50",
                                                id_first=30, id_last=40)))
    cfg = mm.MapConfig(groups=(PLATFORM, other))
    assert cfg.group("other") is other and cfg.dictionaries() == ["DICT_4X4_50", "DICT_5X5_100"]
    with pytest.raises(ValueError, match="say which one"):
        cfg.group()
    with pytest.raises(ValueError, match="no group"):
        cfg.group("room")
    # A trailing run too short for a tile is not a tile.
    odd = mm.GroupSpec(name="odd", kind="tile", id_first=0, id_last=9, square_mm=30,
                       marker_mm=20, prefix="T")
    assert odd.keys() == ["T1", "T2"] and list(odd.ids()) == list(range(8))
    assert odd.key_of(8) is None
    assert mm.GroupSpec.from_json(json.loads(json.dumps(ROOM.to_json()))) == ROOM
    assert mm.GroupSpec.from_json(json.loads(json.dumps(TAGS.to_json()))) == TAGS


# ── tiles, synthetic ──────────────────────────────────────────────────────

platform_tiles = synth.platform_tiles


def room_tiles(rng, spec=ROOM):
    """Eight static tiles round the turntable: four lying on the bench just
    outside the platform, slightly tilted, and four standing on a wall behind
    it facing the camera side (+x): tile→world poses."""
    poses = {}
    keys = spec.keys()
    for k in range(4):
        a = math.radians(45 + 90 * k) + rng.uniform(-0.1, 0.1)
        tilt = np.append(rng.normal(size=2), 0.0)
        tilt *= math.radians(rng.uniform(3, 15)) / np.linalg.norm(tilt)
        R = mm._exp(tilt) @ mm._exp(np.array([0.0, 0.0, rng.uniform(-math.pi, math.pi)]))
        poses[keys[k]] = (R, np.array([235 * math.cos(a), 235 * math.sin(a), -15.0]))
    wall = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])    # z_tile = +x
    for k in range(4):
        R = mm._exp(rng.normal(scale=0.12, size=3)) @ wall
        poses[keys[4 + k]] = (R, np.array([-330.0, -255 + 170 * k + rng.uniform(-15, 15),
                                           rng.uniform(70, 150)]))
    return poses


def rig_camera(rng):
    """A camera on the +x side of the turntable, at the Orbiter's working
    distance, looking at the platform with the wall behind it."""
    return random_camera(rng, aim_spread=25.0, dist=(430, 560), elev=(32, 55),
                         azimuth=(-55.0, 55.0))


def test_tiles_are_mapped_from_marker_corners_and_chessboard_corners():
    """Seven 68 mm tiles round the platform rim, 40 views at 430-560 mm,
    0.5 px on marker corners and a sixth of that on chessboard corners.
    Measured when written: tile centres 0.04 mm mean / 0.06 mm worst, tilt
    0.05 deg worst."""
    rng = np.random.default_rng(50)
    poses = platform_tiles(rng)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames = [observe(f"f{k:02d}", *rig_camera(rng), [(PLATFORM, poses)], 0.5, rng, cfg)
              for k in range(40)]
    full = [o for f in frames for o in f.tags if o.n_markers == 4]
    assert full and all(o.n_chess == 4 and len(o.uv) == 20 for o in full)
    assert all(set(o.weights.tolist()) == {1.0, cfg.chess_weight} for o in full)
    assert cfg.chess_weight == 6.0
    res = mm.build_map(frames, INTR, cfg)
    m = res.map
    assert m.ids() == PLATFORM.keys() and m.frame.startswith("tile:P") and not m.suspect
    assert m.summary["chess_corners_used"] > 300
    pos, ang = tag_errors(m, poses)
    assert pos.mean() < 0.15 and pos.max() < 0.3 and ang.max() < 0.2
    # A tile's points in the map: 16 marker corners then 4 chessboard corners,
    # rigid, at the printed spacing.
    pts = m.corners["P3"]
    assert pts.shape == (20, 3)
    assert np.allclose(np.linalg.norm(pts[0] - pts[1]), PLATFORM.marker_mm, atol=1e-4)
    assert np.allclose(np.linalg.norm(pts[16] - pts[17]), PLATFORM.square_mm, atol=1e-4)


def test_chessboard_corners_make_the_map_better_than_marker_corners_alone():
    """The reason tiles carry them. Same scene, same marker noise; with the
    chessboard corners left out the tile centres are measurably worse."""
    def run(with_chess):
        rng = np.random.default_rng(51)
        poses = platform_tiles(rng)
        cfg = mm.MapConfig(groups=(PLATFORM,))
        frames = []
        for k in range(30):
            R, t = rig_camera(rng)
            markers, chess = seen_points(R, t, [(PLATFORM, poses)])
            for found in markers.values():
                for mid in found:
                    found[mid] = found[mid] + rng.normal(scale=0.8, size=(4, 2))
            for found in chess.values():
                for i in found:
                    found[i] = found[i] + rng.normal(scale=0.2, size=2)
            frames.append(mm.frame_from_markers(f"f{k}", SIZE, markers, INTR, cfg,
                                                chess if with_chess else None))
        return tag_errors(mm.build_map(frames, INTR, cfg).map, poses)[0].mean()

    assert run(True) < 0.75 * run(False)


def test_a_partly_hidden_tile_still_counts_and_is_still_mapped():
    """Tile P2 never shows more than two of its four markers — the object in
    the middle of the platform is in the way. Two markers give eight corners
    and the one chessboard corner between them."""
    rng = np.random.default_rng(52)
    poses = platform_tiles(rng)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    two = {("DICT_5X5_100", 76), ("DICT_5X5_100", 77)}        # P2's right and bottom markers
    one = two | {("DICT_5X5_100", 75)}                        # … and its left one as well
    frames = [observe(f"f{k:02d}", *rig_camera(rng), [(PLATFORM, poses)], 0.4, rng, cfg,
                      hide=one if k % 3 == 0 else two) for k in range(40)]
    seen = [o for f in frames for o in f.tags if o.id == "P2"]
    assert len(seen) > 10
    assert all(o.n_markers <= 2 for o in seen)
    assert any(o.n_markers == 2 and o.n_chess == 1 and len(o.uv) == 9 for o in seen)
    assert any(o.n_markers == 1 and o.n_chess == 0 and len(o.uv) == 4 for o in seen)
    m = mm.build_map(frames, INTR, cfg).map
    pos, ang = tag_errors(m, poses)
    at = m.ids().index("P2")
    assert "P2" in m.poses and pos[at] < 0.4 and ang[at] < 0.6
    assert pos.max() < 0.4


def test_localising_on_tiles_and_what_one_tile_alone_is_worth():
    rng = np.random.default_rng(53)
    poses = platform_tiles(rng)
    m = true_map(poses, ref="P1", spec=PLATFORM)
    cfg = m.config()
    errs = []
    for k in range(40):
        R, t = rig_camera(rng)
        f = observe(f"q{k}", R, t, [(PLATFORM, poses)], 0.5, rng, cfg)
        loc = mm.localize(f, m, INTR)
        if loc is None or loc.n_tags < 3:
            continue
        Rg, tg = gauge_pose(R, t, poses, "P1")
        errs.append((np.linalg.norm(loc.camera_centre + Rg.T @ tg), mm._angle_deg(loc.R, Rg)))
        assert loc.group == "platform" and loc.n_points >= 12
    errs = np.array(errs)
    assert len(errs) > 25
    assert np.median(errs[:, 0]) < 0.4 and np.median(errs[:, 1]) < 0.05  # measured 0.06 mm, 0.008 deg
    # One whole tile, close: twenty points on a 72 mm square is a small board,
    # not a lone tag, and is not called "one tag".
    R, t = look_at(poses["P1"][1] + np.array([90.0, 30.0, 260.0]), poses["P1"][1])
    f = observe("one", R, t, [(PLATFORM, {"P1": poses["P1"]})], 0.5, rng, cfg)
    loc = mm.localize(f, m, INTR)
    assert loc.n_tags == 1 and loc.n_points == 20
    assert not any("one tag" in r for r in loc.reasons)
    # The same tile from far away is weak, and says why.
    R, t = look_at(poses["P1"][1] + np.array([300.0, 100.0, 900.0]), poses["P1"][1])
    cfg_far = mm.MapConfig(groups=(PLATFORM,), min_side_px=10.0)
    far = mm.localize(observe("far", R, t, [(PLATFORM, {"P1": poses["P1"]})], 0.5, rng,
                              cfg_far), m, INTR)
    assert far.weak and far.coverage < 0.02


def test_a_moved_tile_is_flagged_by_name():
    rng = np.random.default_rng(54)
    poses = platform_tiles(rng)
    m = true_map(poses, ref="P1", spec=PLATFORM)
    after = dict(poses)
    R, c = poses["P5"]
    after["P5"] = (R, c + np.array([3.0, 4.0, 0.0]))
    frames = [observe(f"f{k:02d}", *rig_camera(rng), [(PLATFORM, after)], 0.4, rng, m.config())
              for k in range(30)]
    moved, per = mm.check_moved(frames, m, INTR)
    assert [t.id for t in moved] == ["P5"]
    assert moved[0].shift_mm == pytest.approx(5.0, abs=0.3)
    assert set(per) <= set(PLATFORM.keys())


# ── two groups, one of which turns ────────────────────────────────────────

def rig_frames(rng, plat, room, angles, noise_px, cameras=None, cfg=RIG):
    """Frames of the room and the platform turned by each angle. With no
    `cameras`, a different hand-held camera for every frame."""
    frames, cams = [], []
    for k, a in enumerate(angles):
        R, t = cameras[k] if cameras is not None else rig_camera(rng)
        frames.append(observe(f"r{k:03d}", R, t,
                              [(ROOM, room), (PLATFORM, turned(plat, a))], noise_px, rng, cfg))
        cams.append((R, t))
    return frames, cams


def test_two_dictionaries_in_one_frame_and_strangers_ignored():
    """Room tiles (4X4_50) and platform tiles (5X5_100) in the same frame, plus
    what else lies about: a ChArUco calibration board's markers (5X5_100 ids
    0-69) and 4X4_50 ids nobody printed. Each marker goes to its group by
    dictionary AND id; the strangers are not landmarks, not rejections,
    nothing."""
    rng = np.random.default_rng(60)
    plat, room = platform_tiles(rng), room_tiles(rng)
    R, t = look_at(np.array([420.0, 60.0, 330.0]), np.array([0.0, 0.0, 10.0]))
    markers, chess = seen_points(R, t, [(ROOM, room), (PLATFORM, plat)])
    assert set(markers) == {"DICT_4X4_50", "DICT_5X5_100"}
    clean = mm.frame_from_markers("clean", SIZE, markers, INTR, RIG, chess)
    assert len(clean.of("room")) >= 3 and len(clean.of("platform")) >= 5
    assert all(o.id.startswith("C") for o in clean.of("room"))
    assert all(o.id.startswith("P") for o in clean.of("platform"))
    quad = next(iter(markers["DICT_5X5_100"].values()))
    busy = {"DICT_4X4_50": {**markers["DICT_4X4_50"], 40: quad + 3.0, 49: quad - 5.0},
            "DICT_5X5_100": {**markers["DICT_5X5_100"], 0: quad + 7.0, 33: quad, 69: quad,
                             98: quad, 99: quad},
            "DICT_6X6_250": {5: quad}}
    noisy = mm.frame_from_markers("busy", SIZE, busy, INTR, RIG, chess)
    assert [(o.group, o.id, len(o.uv)) for o in noisy.tags] == \
        [(o.group, o.id, len(o.uv)) for o in clean.tags]
    assert noisy.dropped == clean.dropped
    # The same id means different things in different dictionaries: 4X4_50
    # id 12 is room tile C4; 5X5_100 id 12 is nobody.
    only = mm.frame_from_markers("x", SIZE, {"DICT_5X5_100": {12: markers["DICT_4X4_50"][
        next(iter(markers["DICT_4X4_50"]))]}}, INTR, RIG)
    assert only.tags == []
    # A group for the bare tags of another id range sits beside the tiles.
    three = mm.MapConfig(groups=(ROOM, PLATFORM, mm.GroupSpec(
        name="spare", dictionary="DICT_5X5_100", id_first=98, id_last=99, marker_mm=17.76)))
    assert [o.id for o in mm.frame_from_markers("y", SIZE, busy, INTR, three).of("spare")] \
        == [98, 99]


def test_each_group_is_mapped_on_its_own_while_the_platform_turns():
    """Fifty hand-held frames; between any two the table has turned by some
    unknown amount. One rigid world cannot explain them — the platform tiles
    have moved against the room's — but neither map needs it to. Measured
    when written, 0.4 px: platform tiles 0.08 mm worst, room tiles 0.06 mm
    worst."""
    rng = np.random.default_rng(61)
    plat, room = platform_tiles(rng), room_tiles(rng)
    frames, _ = rig_frames(rng, plat, room, rng.uniform(0, 360, 50), 0.4)
    built, skipped = mm.build_maps(frames, INTR, RIG)
    assert set(built) == {"room", "platform"} and skipped == {}
    mp, mr = built["platform"].map, built["room"].map
    assert mp.ids() == PLATFORM.keys() and mp.spec == PLATFORM
    assert set(mr.ids()) <= set(ROOM.keys()) and len(mr.poses) >= 6
    pos, ang = tag_errors(mp, plat)
    assert pos.max() < 0.3 and ang.max() < 0.2
    pos, ang = tag_errors(mr, room)
    assert pos.max() < 2.0 and ang.max() < 0.5
    assert mp.summary["rms_px"] < 1.0 and mr.summary["rms_px"] < 1.0
    assert not mp.suspect and not mr.suspect


def test_one_rigid_world_cannot_hold_a_platform_that_turns():
    """The same thing with the groups taken away. Twelve tiles of ONE group:
    seven on the platform, five on the bench round it; the table turns
    between frames. As one map the solve cannot close — it ends with pixels
    of residual and says which tiles it could not place — and as two maps,
    the same frames, it is exact to the noise."""
    rng = np.random.default_rng(67)
    whole = mm.GroupSpec(name="all", kind="tile", dictionary="DICT_4X4_50", id_first=0,
                         id_last=47, marker_mm=16.694, square_mm=22.56, prefix="T")
    turning = mm.GroupSpec(name="turning", kind="tile", dictionary="DICT_4X4_50", id_first=0,
                           id_last=27, marker_mm=16.694, square_mm=22.56, prefix="T")
    still = mm.GroupSpec(name="still", kind="tile", dictionary="DICT_4X4_50", id_first=28,
                         id_last=47, marker_mm=16.694, square_mm=22.56, prefix="S")
    plat = platform_tiles(rng, spec=turning)
    bench = {}
    for k, key in enumerate(still.keys()):
        a = math.radians(72 * k + 20)
        bench[key] = (mm._exp(np.array([0.0, 0.0, rng.uniform(-3, 3)])),
                      np.array([200 * math.cos(a), 200 * math.sin(a), -10.0]))
    both = mm.MapConfig(groups=(turning, still))
    cams = [rig_camera(rng) for _ in range(40)]
    angles = rng.choice([0.0, 80.0, 170.0, 260.0], 40)
    # The same detections, read once as two groups and once as one.
    two, one = [], []
    for k, ((R, t), a) in enumerate(zip(cams, angles)):
        layout = [(turning, turned(plat, a)), (still, bench)]
        markers, chess = seen_points(R, t, layout)
        for found in markers.values():
            for mid in found:
                found[mid] = found[mid] + rng.normal(scale=0.3, size=(4, 2))
        two.append(mm.frame_from_markers(f"f{k:02d}", SIZE, markers, INTR, both))
        one.append(mm.frame_from_markers(f"f{k:02d}", SIZE, markers, INTR,
                                         mm.MapConfig(groups=(whole,))))
    built, _ = mm.build_maps(two, INTR, both)
    assert tag_errors(built["turning"].map, plat)[0].max() < 0.5
    assert tag_errors(built["still"].map, bench)[0].max() < 0.8
    assert built["turning"].map.summary["rms_px"] < 0.8
    m = mm.build_map(one, INTR, mm.MapConfig(groups=(whole,))).map
    troubled = len(m.suspect) + len(m.unconnected) + (12 - len(m.poses))
    assert m.summary["rms_px"] > 3.0 or troubled >= 2


def test_a_group_nobody_filmed_is_skipped_and_the_other_is_still_built(tmp_path):
    rng = np.random.default_rng(62)
    plat = platform_tiles(rng)
    frames = [observe(f"f{k:02d}", *rig_camera(rng), [(PLATFORM, plat)], 0.3, rng, RIG)
              for k in range(20)]
    built, skipped = mm.build_maps(frames, INTR, RIG)
    assert set(built) == {"platform"} and "room" in skipped
    assert "two or more landmarks of group 'room'" in skipped["room"]
    # Two groups in one file, each in its own frame, and back again.
    room = room_tiles(rng)
    frames, _ = rig_frames(rng, plat, room, np.zeros(25), 0.3)
    built, _ = mm.build_maps(frames, INTR, RIG)
    path = tmp_path / "map.json"
    mm.save_maps(path, [b.map for b in built.values()])
    data = json.loads(path.read_text())
    assert [g["name"] for g in data["groups"]] == ["room", "platform"]
    tile = data["groups"][1]["landmarks"][0]
    assert tile["id"] == "P1" and tile["marker_ids"] == [70, 71, 72, 73]
    assert np.asarray(tile["corners_mm"]).shape == (16, 3)
    assert np.asarray(tile["chess_mm"]).shape == (4, 3)
    assert data["groups"][1]["square_mm"] == 22.56 and data["groups"][1]["prefix"] == "P"
    back = mm.load_maps(path)
    assert set(back) == {"room", "platform"} and back["platform"].spec == PLATFORM
    for name in back:
        for k in back[name].ids():
            assert np.allclose(back[name].poses[k][1], built[name].map.poses[k][1], atol=1e-3)
    assert mm.config_for(back.values()).groups == (ROOM, PLATFORM)
    with pytest.raises(ValueError, match="say which one"):
        mm.MarkerMap.load(path)
    assert mm.MarkerMap.load(path, group="room").name == "room"


def room_axis_truth(room, ref):
    """The table's axis in the room map's frame."""
    Rr, tr = room[ref]
    return Rr.T @ Z, Rr.T @ (AXIS_POINT - tr)


def test_axis_from_platform_against_room_with_a_camera_that_moves():
    """The platform's pose in the room, image by image, is a rotation about
    the table's axis — wherever the camera was. 30 hand-held images, table at
    12-degree steps, true maps, 0.4 px. Measured when written: direction
    0.002 deg, position 0.003 mm in the platform frame; in the room frame
    0.001 deg and 0.01 mm. Without the room, the same images give an axis
    1.7 degrees and 5 mm off at 100 px of residual."""
    rng = np.random.default_rng(63)
    plat, room = platform_tiles(rng), room_tiles(rng)
    mp = true_map(plat, ref="P1", spec=PLATFORM)
    mr = true_map(room, ref="C1", spec=ROOM)
    cmd = np.arange(30) * 12.0
    frames, _ = rig_frames(rng, plat, room, cmd, 0.4)
    by_name = {f.name: a for f, a in zip(frames, cmd)}
    fit = mm.fit_axis(frames, mp, INTR, table_angles_deg=by_name, reference=mr)
    assert fit.mode == "two-groups" and len(fit.used) >= 20
    d, a = axis_truth(plat, "P1")
    assert angle_between(fit.direction, d) < 0.1
    assert line_distance(fit.origin, d, a) < 0.2
    dr, ar = room_axis_truth(room, "C1")
    assert angle_between(fit.direction_observer, dr) < 0.15
    assert line_distance(fit.origin_observer, dr, ar) < 0.5
    assert fit.table["sign"] == 1 and fit.table["rms_deg"] < 0.05
    assert abs(fit.table["measured_per_commanded"] - 1.0) < 1e-3
    first = by_name[fit.used[0]]
    for name in fit.used:
        assert abs(mm._wrap_deg(fit.angles_deg[name] - (by_name[name] - first))) < 0.15
    assert fit.rms_axis_px < 1.25 * fit.rms_free_px + 0.05 and not fit.warnings
    # Flat tiles on a plate square to the axis: in the axis frame they lie at
    # z = 0, at their true distance from the axis.
    in_axis = mp.transformed(fit.R_axis, fit.t_axis, "axis")
    for key, (_, centre) in plat.items():
        assert abs(in_axis.poses[key][1][2]) < 0.1
        assert abs(np.linalg.norm(in_axis.poses[key][1][:2])
                   - np.linalg.norm((centre - AXIS_POINT)[:2])) < 0.2

    # The same images WITHOUT the room, as if the camera had stood still: the
    # camera's own wandering is read as the table's, and the fit says so
    # rather than returning a confident wrong axis.
    alone = mm.fit_axis(frames, mp, INTR, table_angles_deg=by_name)
    assert alone.mode == "fixed-camera"
    assert alone.rms_axis_px > 5 * fit.rms_axis_px
    assert any("doubles the reprojection error" in w for w in alone.warnings)


def test_axis_two_ways_agree_when_the_camera_does_stand_still():
    rng = np.random.default_rng(64)
    plat, room = platform_tiles(rng), room_tiles(rng)
    mp = true_map(plat, ref="P1", spec=PLATFORM)
    mr = true_map(room, ref="C1", spec=ROOM)
    cam = look_at(np.array([430.0, 50.0, 330.0]), np.array([0.0, 0.0, 10.0]))
    cmd = np.arange(24) * 15.0
    frames, _ = rig_frames(rng, plat, room, cmd, 0.4, cameras=[cam] * len(cmd))
    with_room = mm.fit_axis(frames, mp, INTR, reference=mr)
    fixed = mm.fit_axis(frames, mp, INTR)
    d, a = axis_truth(plat, "P1")
    for fit in (with_room, fixed):
        assert angle_between(fit.direction, d) < 0.1 and line_distance(fit.origin, d, a) < 0.2
    assert angle_between(with_room.direction, fixed.direction) < 0.1
    assert np.linalg.norm(with_room.origin - fixed.origin) < 0.2
    # Fixed camera: the observer is the camera, and the radius its circle's.
    assert abs(fixed.radius_mm - line_distance(-cam[0].T @ cam[1], Z, AXIS_POINT)) < 1.0


def test_axis_needs_images_that_show_both_groups():
    rng = np.random.default_rng(65)
    plat, room = platform_tiles(rng), room_tiles(rng)
    mp = true_map(plat, ref="P1", spec=PLATFORM)
    mr = true_map(room, ref="C1", spec=ROOM)
    only_platform = mm.MapConfig(groups=(PLATFORM,))
    frames = [observe(f"f{k}", *rig_camera(rng), [(PLATFORM, turned(plat, 20.0 * k))], 0.3,
                      rng, only_platform) for k in range(8)]
    with pytest.raises(ValueError, match="show both groups"):
        mm.fit_axis(frames, mp, INTR, reference=mr)


def test_the_whole_chain_on_two_groups_maps_then_axis():
    """Nothing given but frames: both maps built from a hand-held pass during
    which the table was turned now and then, and the axis from a second pass.
    Measured when written, 0.4 px: direction 0.008 deg, position 0.015 mm."""
    rng = np.random.default_rng(66)
    plat, room = platform_tiles(rng), room_tiles(rng)
    frames, _ = rig_frames(rng, plat, room, rng.choice([0.0, 70.0, 160.0, 250.0], 50), 0.4)
    built, _ = mm.build_maps(frames, INTR, RIG)
    mp, mr = built["platform"].map, built["room"].map
    turn, _ = rig_frames(rng, plat, room, np.arange(30) * 12.0, 0.4)
    for i, f in enumerate(turn):
        f.name = f"turn{i:03d}"
    fit = mm.fit_axis(turn, mp, INTR, reference=mr)
    d, a = axis_truth(plat, mp.reference)
    assert angle_between(fit.direction, d) < 0.15
    assert line_distance(fit.origin, d, a) < 0.3
    dr, ar = room_axis_truth(room, mr.reference)
    assert angle_between(fit.direction_observer, dr) < 0.3
    assert line_distance(fit.origin_observer, dr, ar) < 1.5


# ── real bitmaps, through the real detector ───────────────────────────────

RENDER_SIZE = (1280, 720)
RENDER_INTR = mm.Intrinsics(1000.0, 1000.0, 640.0, 360.0, (-0.12, 0.05, 0.0005, -0.0005, 0.0))
_PPM = synth.PPM                                  # bitmap pixels per millimetre
landmark_bitmap = synth.landmark_bitmap


def render(layout, R, t, intr=RENDER_INTR, size=RENDER_SIZE, seed=0) -> np.ndarray:
    """`synth.render` with this file's default camera."""
    return synth.render(layout, R, t, intr, size, seed)


def camera_json(path, intr, size):
    path.write_text(json.dumps({"width": size[0], "height": size[1], "fx": intr.fx,
                                "fy": intr.fy, "cx": intr.cx, "cy": intr.cy,
                                "dist": list(intr.dist)}))


def rendered_scene():
    rng = np.random.default_rng(40)
    poses = make_scene(rng, 6, extent=130.0)
    return rng, poses


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """Bare tags: a mapping pass and a turntable pass as image files on disk,
    with the intrinsics beside them — what the CLI is pointed at."""
    root = tmp_path_factory.mktemp("markermap")
    rng, poses = rendered_scene()
    (root / "pass").mkdir()
    (root / "turn").mkdir()
    truth = {}
    for k in range(16):
        R, t = random_camera(rng, aim_spread=60.0, dist=(420, 600), elev=(35, 75))
        name = f"p{k:02d}.png"
        cv2.imwrite(str(root / "pass" / name), render([(TAGS, poses)], R, t, seed=k))
        truth[name] = (R, t)
    Rc, tc = look_at(np.array([330.0, 40.0, 420.0]), np.array([0.0, 0.0, 20.0]))
    for k in range(12):
        cv2.imwrite(str(root / "turn" / f"t{k:02d}.png"),
                    render([(TAGS, turned(poses, 30.0 * k))], Rc, tc, seed=100 + k))
    camera_json(root / "camera.json", RENDER_INTR, RENDER_SIZE)
    return root, poses, truth


def test_detector_finds_rendered_tags_with_the_corner_order_the_solver_assumes():
    _, poses = rendered_scene()
    R, t = look_at(np.array([120.0, -200.0, 520.0]), np.array([0.0, 0.0, 20.0]))
    img = render([(TAGS, poses)], R, t)
    frame = mm.detect_frame(img, RENDER_INTR, CFG, name="one")
    assert len(frame.tags) >= 4
    for tag in frame.tags:
        Rt, tt = poses[tag.id]
        want = mm.project(RENDER_INTR.K, R, t, LOCAL @ Rt.T + tt)
        # Same corner, same order, after undistortion — to a fraction of a pixel.
        assert np.abs(tag.corners - want).max() < 0.8
        assert len(tag.cands) >= 1 and tag.cands[0][2] < 1.0
    # Without undistortion the corners are pixels off at this distortion.
    raw = mm.detect_frame(img, mm.Intrinsics(1000, 1000, 640, 360), CFG)
    worst = max(np.abs(tag.corners - mm.project(RENDER_INTR.K, R, t,
                                                LOCAL @ poses[tag.id][0].T + poses[tag.id][1])).max()
                for tag in raw.tags)
    assert worst > 2.0
    # These are 5X5_100 ids 70-75. A config whose only group is in another
    # dictionary sees nothing, and so does one in the SAME dictionary that
    # owns other ids.
    assert mm.detect_frame(img, RENDER_INTR, mm.MapConfig(groups=(ROOM,))).tags == []
    others = mm.GroupSpec(name="others", dictionary="DICT_5X5_100", id_first=0, id_last=69)
    assert mm.detect_frame(img, RENDER_INTR, mm.MapConfig(groups=(others,))).tags == []


def test_rendered_images_through_detection_to_a_map(rendered):
    """End to end on pixels. Measured when written: tag centres 0.5 mm worst
    against the scene the images were rendered from, nearly all of it one
    thing — the map comes out 0.25 % too large, because the sub-pixel refiner
    pulls every corner of a blurred tag about 0.2 px inward, the tags look
    smaller than they are, and so the solver puts them further apart."""
    root, poses, truth = rendered
    frames = mm.detect_folder(root / "pass", RENDER_INTR, CFG, expect_size=RENDER_SIZE)
    assert len(frames) == 16 and sum(len(f.tags) >= 2 for f in frames) >= 12
    res = mm.build_map(frames, RENDER_INTR, CFG)
    m = res.map
    assert m.ids() == sorted(poses) and not m.suspect
    assert m.summary["rms_px"] < 1.0
    pos, ang = tag_errors(m, poses)
    assert pos.max() < 1.5 and ang.max() < 1.0
    for name, (R, t) in res.frame_poses.items():
        Rg, tg = gauge_pose(*truth[name], poses, m.reference)
        assert np.linalg.norm(-R.T @ t + Rg.T @ tg) < 4.0
        assert mm._angle_deg(R, Rg) < 0.5


def test_images_of_the_wrong_size_are_refused_not_rescaled(rendered, tmp_path):
    root, _, _ = rendered
    small = cv2.resize(cv2.imread(str(root / "pass" / "p00.png")), (640, 360))
    cv2.imwrite(str(tmp_path / "small.png"), small)
    (tmp_path / "notes.txt").write_text("not an image")
    frames = mm.detect_folder(tmp_path, RENDER_INTR, CFG, expect_size=RENDER_SIZE)
    assert len(frames) == 1 and frames[0].tags == []
    assert "intrinsics are for 1280x720" in frames[0].dropped[0][1]


RIG_SIZE = (1600, 1200)
RIG_INTR = mm.Intrinsics(1150.0, 1150.0, 800.0, 600.0, (-0.10, 0.04, 0.0004, -0.0003, 0.0))


def rendered_rig_scene():
    """A small rig that fits a rendered frame: three platform tiles on the rim
    and three room tiles on the bench round it, on wedges."""
    rng = np.random.default_rng(70)
    plat = platform_tiles(rng, n=3, radius=78.0)
    room = {}
    for k, key in enumerate(ROOM.keys()[:3]):
        a = math.radians(60 + 120 * k)
        tilt = np.append(rng.normal(size=2), 0.0)
        tilt *= math.radians(rng.uniform(8, 18)) / np.linalg.norm(tilt)
        R = mm._exp(tilt) @ mm._exp(np.array([0.0, 0.0, rng.uniform(-math.pi, math.pi)]))
        room[key] = (R, np.array([215 * math.cos(a), 215 * math.sin(a), 0.0]))
    return rng, plat, room


@pytest.fixture(scope="module")
def rendered_rig(tmp_path_factory):
    """Tiles of both built-in groups as image files: a hand-held mapping pass
    during which the table sits at one of three angles, and a turntable pass
    from a fixed camera."""
    root = tmp_path_factory.mktemp("rig")
    rng, plat, room = rendered_rig_scene()
    (root / "pass").mkdir()
    (root / "turn").mkdir()
    for k in range(14):
        R, t = random_camera(rng, aim_spread=20.0, dist=(520, 640), elev=(48, 78))
        layout = [(ROOM, room), (PLATFORM, turned(plat, [0.0, 100.0, 215.0][k % 3]))]
        cv2.imwrite(str(root / "pass" / f"p{k:02d}.png"),
                    render(layout, R, t, RIG_INTR, RIG_SIZE, seed=k))
    cam = look_at(np.array([250.0, 60.0, 560.0]), np.array([0.0, 0.0, 0.0]))
    for k in range(10):
        layout = [(ROOM, room), (PLATFORM, turned(plat, 36.0 * k))]
        cv2.imwrite(str(root / "turn" / f"t{k:02d}.png"),
                    render(layout, *cam, RIG_INTR, RIG_SIZE, seed=300 + k))
    camera_json(root / "camera.json", RIG_INTR, RIG_SIZE)
    return root, plat, room, cam


def test_detector_reads_tiles_of_two_dictionaries_and_interpolates_their_corners():
    """One rendered frame with tiles of both groups, and beside them a bare
    5X5_100 tag with an id from the ChArUco boards' range and a 4X4_50 tag no
    tile owns. Measured when written, over the rig's frames: marker corners
    0.25 px median, chessboard corners 0.07 px median — which is why they
    carry the higher weight."""
    rng, plat, room = rendered_rig_scene()
    R, t = look_at(np.array([60.0, -40.0, 760.0]), np.array([0.0, 0.0, 0.0]), up=(0, 1, 0))
    stray5 = mm.GroupSpec(name="stray5", dictionary="DICT_5X5_100", id_first=5, id_last=5,
                          marker_mm=24.0)
    stray4 = mm.GroupSpec(name="stray4", dictionary="DICT_4X4_50", id_first=44, id_last=44,
                          marker_mm=24.0)
    # In the middle of the platform, clear of the tiles on its rim.
    strays = [(stray5, {5: (np.eye(3), np.array([-18.0, 10.0, 0.0]))}),
              (stray4, {44: (np.eye(3), np.array([18.0, -12.0, 0.0]))})]
    layout = [(ROOM, room), (PLATFORM, plat)]
    img = render(layout + strays, R, t, RIG_INTR, RIG_SIZE)
    # The strays really are in the picture and readable …
    everything = mm.MapConfig(groups=(ROOM, PLATFORM, stray5, stray4))
    assert {o.id for o in mm.detect_frame(img, RIG_INTR, everything).tags} >= {5, 44}
    # … and with only the two tile groups configured they are nothing at all.
    frame = mm.detect_frame(img, RIG_INTR, RIG, name="mixed")
    assert sorted(o.id for o in frame.of("room")) == ["C1", "C2", "C3"]
    assert sorted(o.id for o in frame.of("platform")) == ["P1", "P2", "P3"]
    assert len(frame.tags) == 6 and frame.dropped == []
    world = {**{("room", k): v for k, v in room.items()},
             **{("platform", k): v for k, v in plat.items()}}
    marker_err, chess_err = [], []
    for o in frame.tags:
        assert o.n_markers == 4 and o.n_chess == 4 and len(o.uv) == 20
        Rl, tl = world[(o.group, o.id)]
        err = np.linalg.norm(o.uv - mm.project(RIG_INTR.K, R, t, o.local @ Rl.T + tl), axis=1)
        marker_err += list(err[o.weights == 1.0])
        chess_err += list(err[o.weights != 1.0])
        assert o.cands[0][2] < 1.0
    assert np.median(marker_err) < 0.5 and np.max(marker_err) < 1.5
    assert np.median(chess_err) < 0.25 and np.max(chess_err) < 0.6
    assert np.median(chess_err) < 0.7 * np.median(marker_err)


def test_rendered_tiles_through_detection_to_two_maps_and_the_axis(rendered_rig):
    """End to end on pixels, tiles, two groups. Measured when written: room
    tile centres 0.16 mm worst, platform tile centres 0.33 mm worst, axis
    direction 0.013 deg and position 0.18 mm. The platform's figures are
    mostly this test's own renderer: a 22.56 mm square does not land on whole
    bitmap pixels at 8 px/mm, so the rendered tile is a few parts per thousand
    off the size it is solved as; the room's 45 mm squares do."""
    root, plat, room, _ = rendered_rig
    frames = mm.detect_folder(root / "pass", RIG_INTR, RIG, expect_size=RIG_SIZE)
    assert len(frames) == 14
    built, skipped = mm.build_maps(frames, RIG_INTR, RIG)
    assert set(built) == {"room", "platform"} and not skipped
    mp, mr = built["platform"].map, built["room"].map
    assert mp.ids() == ["P1", "P2", "P3"] and mr.ids() == ["C1", "C2", "C3"]
    assert mp.summary["chess_corners_used"] > 50 and mr.summary["chess_corners_used"] > 50
    assert mp.summary["rms_px"] < 0.8 and mr.summary["rms_px"] < 0.8
    pos, ang = tag_errors(mp, plat)
    assert pos.max() < 0.5 and ang.max() < 0.5
    pos, ang = tag_errors(mr, room)
    assert pos.max() < 1.5 and ang.max() < 0.5
    turn = mm.detect_folder(root / "turn", RIG_INTR, RIG, expect_size=RIG_SIZE)
    fit = mm.fit_axis(turn, mp, RIG_INTR, reference=mr,
                      table_angles_deg={f.name: 36.0 * k for k, f in enumerate(turn)})
    d, a = axis_truth(plat, mp.reference)
    assert fit.mode == "two-groups" and len(fit.used) == 10
    assert angle_between(fit.direction, d) < 0.3
    assert line_distance(fit.origin, d, a) < 0.5
    assert fit.table["sign"] == 1 and fit.table["rms_deg"] < 0.15


# ── the command line ──────────────────────────────────────────────────────

def run_cli(*argv):
    lines = []
    code = cli.main([str(a) for a in argv], out=lines.append)
    return code, "\n".join(lines)


def test_cli_build_localize_axis_check_end_to_end_on_bare_tags(rendered, tmp_path):
    root, poses, _ = rendered
    cam = root / "camera.json"
    map_path = tmp_path / "map.json"

    code, text = run_cli("build", root / "pass", "--intrinsics", cam, "--out", map_path,
                         "--group", "tags")
    assert code == 0, text
    assert "[tags] map of 6 tags" in text and "wrote" in text
    m = mm.MarkerMap.load(map_path)
    assert m.ids() == sorted(poses) and m.name == "tags"
    # The old flags mean the same group.
    code, text = run_cli("build", root / "pass", "--intrinsics", cam, "--ids", "70-99",
                         "--side", "60", "--out", tmp_path / "again.json")
    assert code == 0 and mm.MarkerMap.load(tmp_path / "again.json").ids() == m.ids()

    code, text = run_cli("localize", map_path, root / "turn" / "t00.png", "--intrinsics", cam)
    assert code == 0, text
    assert "camera centre in the map" in text and "WEAK" not in text
    code, text = run_cli("localize", map_path, root / "turn" / "t00.png", "--intrinsics", cam,
                         "--json")
    loc = json.loads(text)["tags"]
    assert code == 0 and loc["tags"] >= 3 and loc["weak"] is False
    # The turntable camera stands 330, 40, 420 from the platform origin.
    Rr, tr = poses[m.reference]
    centre = Rr.T @ (np.array([330.0, 40.0, 420.0]) - tr)
    assert np.linalg.norm(np.array(loc["camera_centre_mm"]) - centre) < 5.0

    axis_json, axis_map = tmp_path / "axis.json", tmp_path / "map_axis.json"
    code, text = run_cli("axis", map_path, root / "turn", "--intrinsics", cam, "--step-deg", 30,
                         "--out", axis_json, "--map-out", axis_map)
    assert code == 0, text
    assert "measured against: the fixed camera" in text
    fit = json.loads(axis_json.read_text())
    d, a = axis_truth(poses, m.reference)
    assert fit["mode"] == "fixed-camera"
    assert angle_between(np.array(fit["direction"]), d) < 0.3
    assert line_distance(np.array(fit["origin_mm"]), d, a) < 1.5
    assert fit["table"]["sign"] == 1 and fit["table"]["rms_deg"] < 0.2
    assert fit["images_used"] >= 10
    in_axis = mm.MarkerMap.load(axis_map)
    assert in_axis.frame == "axis" and in_axis.axis["radius_mm"] == fit["radius_mm"]

    # Every second photo is two steps of the table, not one (found in review:
    # the commanded angles ignored --every and the table was blamed for a
    # factor of two).
    code, text = run_cli("axis", map_path, root / "turn", "--intrinsics", cam, "--step-deg", 30,
                         "--every", 2, "--out", axis_json)
    assert code == 0, text
    table = json.loads(axis_json.read_text())["table"]
    assert table["images"] == 6 and abs(table["measured_per_commanded"] - 1.0) < 0.01
    assert table["rms_deg"] < 0.2

    code, text = run_cli("check", map_path, root / "turn", "--intrinsics", cam)
    assert code == 0, text
    assert "nothing stands out" in text


def test_cli_end_to_end_on_the_two_built_in_groups(rendered_rig, tmp_path):
    """No --group anywhere: build finds the room and the platform; axis takes
    the platform alone, with the fixed camera."""
    root, plat, room, cam_pose = rendered_rig
    cam = root / "camera.json"
    map_path = tmp_path / "map.json"
    code, text = run_cli("build", root / "pass", "--intrinsics", cam, "--out", map_path)
    assert code == 0, text
    assert "group room: 8 ChArUco 3x3 tiles C1..C8, DICT_4X4_50 ids 0-31" in text
    assert "group platform: 7 ChArUco 3x3 tiles P1..P7, DICT_5X5_100 ids 70-97" in text
    assert "[room] map of 3 tiles" in text and "[platform] map of 3 tiles" in text
    assert "chessboard corners" in text
    maps = mm.load_maps(map_path)
    assert set(maps) == {"room", "platform"}

    code, text = run_cli("localize", map_path, root / "turn" / "t00.png", "--intrinsics", cam,
                         "--json")
    locs = json.loads(text)
    assert code == 0 and set(locs) == {"room", "platform"}
    assert locs["room"]["tags"] == 3 and locs["platform"]["tags"] == 3
    assert locs["room"]["points"] == 60 and not locs["room"]["weak"]
    # The room does not turn, so the camera's place in it is the camera's place.
    Rr, tr = room[maps["room"].reference]
    eye = -cam_pose[0].T @ cam_pose[1]
    assert np.linalg.norm(np.array(locs["room"]["camera_centre_mm"]) - Rr.T @ (eye - tr)) < 3.0
    code, text = run_cli("localize", map_path, root / "turn" / "t00.png", "--intrinsics", cam,
                         "--group", "platform")
    assert code == 0 and "[platform]" in text and "[room]" not in text

    # The Orbiter's own path: the platform and a camera that stands still.
    # The room is in the map and in the pictures, and is not used.
    axis_json, axis_map = tmp_path / "axis.json", tmp_path / "map_axis.json"
    code, text = run_cli("axis", map_path, root / "turn", "--intrinsics", cam, "--step-deg", 36,
                         "--out", axis_json, "--map-out", axis_map)
    assert code == 0, text
    assert "turning group: platform; measured against: the fixed camera" in text
    fit = json.loads(axis_json.read_text())
    d, a = axis_truth(plat, maps["platform"].reference)
    assert fit["mode"] == "fixed-camera" and fit["images_used"] == 10
    assert angle_between(np.array(fit["direction"]), d) < 0.3
    assert line_distance(np.array(fit["origin_mm"]), d, a) < 0.5
    assert fit["table"]["sign"] == 1 and abs(fit["table"]["measured_per_commanded"] - 1) < 0.01
    after = mm.load_maps(axis_map)
    assert after["platform"].frame == "axis" and after["room"].frame == maps["room"].frame
    # The optional extra, for a bench that has a second group: the platform
    # against the room. Same axis, and it comes out in the room's frame too.
    code, text = run_cli("axis", map_path, root / "turn", "--intrinsics", cam,
                         "--reference", "room", "--out", axis_json)
    assert code == 0 and "measured against: group room" in text
    both = json.loads(axis_json.read_text())
    assert both["mode"] == "two-groups"
    assert angle_between(np.array(both["direction"]), np.array(fit["direction"])) < 0.3
    dr, ar = room_axis_truth(room, maps["room"].reference)
    assert angle_between(np.array(both["direction_in_observer"]), dr) < 0.4
    assert line_distance(np.array(both["origin_in_observer_mm"]), dr, ar) < 1.5

    code, text = run_cli("check", map_path, root / "pass", "--intrinsics", cam)
    assert code == 0, text
    assert "[room] nothing stands out" in text and "[platform] nothing stands out" in text
    assert run_cli("axis", map_path, root / "turn", "--intrinsics", cam,
                   "--group", "room", "--reference", "room")[0] == 2
    assert run_cli("localize", map_path, root / "turn" / "t00.png", "--intrinsics", cam,
                   "--group", "bench")[0] == 2


def test_cli_refuses_what_an_operator_can_fix(rendered, tmp_path):
    root, _, _ = rendered
    cam = root / "camera.json"
    tags = ("--group", "tags")
    assert run_cli("build", root / "pass", *tags)[0] == 2                 # no intrinsics
    assert run_cli("build", tmp_path / "nowhere", "--intrinsics", cam)[0] == 2
    (tmp_path / "empty").mkdir()
    assert run_cli("build", tmp_path / "empty", "--intrinsics", cam)[0] == 2
    assert run_cli("build", root / "pass", "--intrinsics", cam, "--dict", "DICT_NOPE")[0] == 2
    assert run_cli("build", root / "pass", "--intrinsics", cam, "--group", "nonsense")[0] == 2
    # --free-aspect is part of estimating the camera, not a thing on its own.
    assert run_cli("build", root / "pass", "--intrinsics", cam, "--free-aspect", *tags)[0] == 2
    # A group is a range; "70,80" used to be read as 70 to 80 (found in review).
    assert run_cli("build", root / "pass", "--intrinsics", cam, "--ids", "70,80")[0] == 2
    # One marker in two groups.
    assert run_cli("build", root / "pass", "--intrinsics", cam, "--group", "platform",
                   "--group", "tags")[0] == 2
    assert run_cli("localize", tmp_path / "no.json", root / "pass" / "p00.png",
                   "--intrinsics", cam)[0] == 2
    assert run_cli("sheet", "--out", tmp_path / "tags.svg")[0] == 2
    assert run_cli("sheet", "--out", tmp_path / "t.pdf", "--ids", "70-200")[0] == 2
    assert not (tmp_path / "t.pdf").exists()
    # Intrinsics for another resolution: every image is the wrong size.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"width": 1920, "height": 1080, "fx": 1400, "fy": 1400,
                                 "cx": 960, "cy": 540, "dist": [0, 0, 0, 0, 0]}))
    assert run_cli("build", root / "pass", "--intrinsics", other, *tags)[0] == 2
    # Ran, and there is nothing to build from: these photos hold bare tags,
    # and the default groups are tiles of other ids.
    code, text = run_cli("build", root / "pass", "--intrinsics", cam,
                         "--out", tmp_path / "m.json")
    assert code == 1 and "[room] no map" in text and "[platform] no map" in text
    assert not (tmp_path / "m.json").exists()


def test_cli_group_camera_and_angle_arguments(tmp_path):
    assert cli.parse_group("room") is ROOM and cli.parse_group("platform") is PLATFORM
    assert cli.parse_group("tags") is TAGS
    g = cli.parse_group("bench:tile:DICT_4X4_50:0-31:45:33.3:C")
    assert g == mm.GroupSpec(name="bench", kind="tile", dictionary="DICT_4X4_50", id_first=0,
                             id_last=31, marker_mm=33.3, square_mm=45.0, prefix="C")
    g = cli.parse_group("small:tile:DICT_5X5_100:70-97:24")
    assert g.marker_mm == pytest.approx(0.74 * 24) and g.prefix == "S" and g.n_tiles == 7
    g = cli.parse_group("spare:tag:DICT_5X5_100:98-99:20")
    assert (g.kind, g.id_first, g.id_last, g.marker_mm) == ("tag", 98, 99, 20.0)
    for bad in ("x", "a:tile:DICT_4X4_50:0-31", "a:board:DICT_4X4_50:0-3:20",
                "a:tag:DICT_NOPE:0-3:20", "a:tag:DICT_4X4_50:0,2:20",
                "a:tile:DICT_4X4_50:0-31:20:30"):
        with pytest.raises(cli.Refused):
            cli.parse_group(bad)

    p = cli.build_parser()
    args = p.parse_args(["build", "x", "--camera", "1000,1001,640,360,-0.1,0.02,0,0,0"])
    intr, size = cli._intrinsics(args)
    assert (intr.fx, intr.fy, intr.cx, intr.cy) == (1000, 1001, 640, 360)
    assert intr.dist == (-0.1, 0.02, 0, 0, 0) and size is None
    assert cli._build_config(args).groups == (ROOM, PLATFORM)          # the default
    args = p.parse_args(["build", "x", "--side", "40"])
    assert cli._build_config(args).groups == (mm.GroupSpec(marker_mm=40.0),)
    nested = tmp_path / "eye.json"
    nested.write_text(json.dumps({"intrinsics": {"width": 1280, "height": 720, "fx": 900,
                                                 "fy": 901, "cx": 600, "cy": 350,
                                                 "dist": [0.1, 0, 0, 0, 0]}}))
    intr, size = mm.load_intrinsics(nested)
    assert size == (1280, 720) and intr.fy == 901 and intr.dist[0] == 0.1
    matrix = tmp_path / "k.json"
    matrix.write_text(json.dumps({"K": [[800, 0, 320], [0, 810, 240], [0, 0, 1]]}))
    intr, size = mm.load_intrinsics(matrix)
    assert (intr.fx, intr.fy, intr.cx, intr.cy) == (800, 810, 320, 240) and size is None
    assert intr.dist == (0.0,) * 5
    assert cli.parse_ids("70-72,80") == [70, 71, 72, 80]
    angles = tmp_path / "angles.csv"
    angles.write_text("image,deg\na.png,0\nsub/b.png, 12.5\n")
    assert cli.read_angles(angles) == {"a.png": 0.0, "b.png": 12.5}


# ── the printable sheet ───────────────────────────────────────────────────

def pdf_streams(path):
    """A sheet PDF's page content streams, after checking the file's skeleton:
    every cross-reference entry must point at the object it is the entry for."""
    raw = path.read_bytes()
    assert raw.startswith(b"%PDF-1.4") and raw.rstrip().endswith(b"%%EOF")
    xref = int(raw[raw.rindex(b"startxref") + 9:raw.rindex(b"%%EOF")].strip())
    assert raw[xref:xref + 4] == b"xref"
    lines = raw[xref:].split(b"\n")
    count = int(lines[1].split()[1])
    assert lines[2] == b"0000000000 65535 f "
    for n in range(1, count):
        entry = lines[2 + n]
        assert len(entry) == 19 and entry.endswith(b" 00000 n ")       # 20 bytes with the \n
        at = int(entry[:10])
        assert raw[at:at + len(f"{n} 0 obj\n")] == f"{n} 0 obj\n".encode()
    assert f"/Size {count}".encode() in raw[xref:]
    streams, pos = [], 0
    while (pos := raw.find(b">>\nstream\n", pos)) >= 0:
        end = raw.index(b"\nendstream", pos)
        head = raw[raw.rindex(b"<<", 0, pos):pos]
        assert f"/Length {end - pos - 10} ".encode() in head
        streams.append(zlib.decompress(raw[pos + 10:end]).decode("ascii"))
        pos = end
    assert raw.count(b"/Type /Page ") == len(streams)
    assert f"/Count {len(streams)}".encode() in raw
    return streams


def paint(stream, ppm=8.0):
    """The filled rectangles of one page, painted the way a PDF viewer would —
    origin at the bottom-left, y up. A sheet drawn with y the wrong way round
    is a sheet of mirrored markers, which decode as nothing."""
    page = np.full((round(297 * ppm), round(210 * ppm)), 255, np.uint8)
    for line in stream.splitlines():
        if not line.endswith(" re f"):
            continue
        x, y, w, h = (float(v) * 25.4 / 72.0 * ppm for v in line.split()[:4])
        top = page.shape[0] - (y + h)
        page[round(top):round(top + h), round(x):round(x + w)] = 0
    return page


def clip_boxes(stream):
    """(x, y, w, h) in mm of every clip box on a page."""
    return [tuple(float(v) * 25.4 / 72.0 for v in line.split()[1:5])
            for line in stream.splitlines() if " re W n" in line]


def test_sheet_defaults_and_layout():
    args = cli.build_parser().parse_args(["sheet", "--out", "x.pdf"])
    assert (args.group, args.dict, args.ids, args.side, args.quiet) == (None,) * 5
    # Bare 60 mm tags: six to a page.
    pages = cli.sheet_layout(30, 60.0)
    assert sum(len(p) for p in pages) == 30 and len(pages) == 5
    for page in pages:
        for _, x, y in page:                       # every tag wholly on the page
            assert 10 <= x and x + 60 <= 200 and 10 <= y and y + 60 <= 287
    # 72 mm platform tiles, 5 mm round each: six to a page too; 135 mm room
    # tiles: one.
    assert [len(p) for p in cli.sheet_layout(7, 72.0, 5.0)] == [6, 1]
    assert [len(p) for p in cli.sheet_layout(8, 135.0, 5.0)] == [1] * 8
    with pytest.raises(cli.Refused):
        cli.sheet_layout(1, 250.0)


def test_sheet_of_bare_tags_png_is_true_scale_and_reads_back(tmp_path):
    code, text = run_cli("sheet", "--out", tmp_path / "tags.png", "--ids", "70-75",
                         "--dpi", "150")
    assert code == 0 and "page 1 of 1" in text and "6 tags" in text
    path = tmp_path / "tags.png"
    raw = path.read_bytes()
    at = raw.index(b"pHYs")
    ppm = int.from_bytes(raw[at + 4:at + 8], "big")
    assert ppm == round(150 / 0.0254)             # the file states its resolution
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (round(297 * 150 / 25.4), round(210 * 150 / 25.4))
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    corners, ids, _ = det.detectMarkers(img)
    assert sorted(ids.ravel().tolist()) == [70, 71, 72, 73, 74, 75]
    for quad in corners:
        q = quad.reshape(4, 2)
        side_mm = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1) * 25.4 / 150
        assert np.abs(side_mm - 60.0).max() < 0.4  # one pixel at 150 dpi is 0.17 mm
    # The scale bar is 100 mm long.
    bx, by = cli._bar_geometry(cli.A4_MM, 10.0)
    row = img[round(by * 150 / 25.4)]
    dark = np.flatnonzero(row < 100)
    assert abs((dark.max() - dark.min()) * 25.4 / 150 - 100.0) < 0.5


def test_sheet_of_bare_tags_pdf_draws_each_tag_at_exactly_the_stated_size(tmp_path):
    path = tmp_path / "tags.pdf"
    code, text = run_cli("sheet", "--out", path, "--ids", "70-99")
    assert code == 0 and "30 tags" in text and "5 A4 page(s)" in text
    streams = pdf_streams(path)
    assert len(streams) == 5
    boxes = [b for s in streams for b in clip_boxes(s)]
    assert len(boxes) == 30
    for _, _, w, h in boxes:
        assert w == pytest.approx(60.0, abs=1e-3) and h == pytest.approx(60.0, abs=1e-3)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    quads, found, _ = det.detectMarkers(paint(streams[0], 4.0))
    assert sorted(found.ravel().tolist()) == [70, 71, 72, 73, 74, 75]
    for quad in quads:
        q = quad.reshape(4, 2)
        assert np.abs(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1) / 4.0 - 60.0).max() < 0.5
    joined = "\n".join(streams)
    assert all(f"(id {i}    DICT_5X5_100    60 mm)" in joined for i in range(70, 100))
    assert "100 mm" in joined
    # The bar itself: 100 mm between the ends of its line.
    bar = next(line for line in streams[0].splitlines() if line.endswith(" l S"))
    x0, _, x1, _ = (float(v) for v in bar.split()[:2] + bar.split()[3:5])
    assert x1 - x0 == pytest.approx(100.0 * 72.0 / 25.4, abs=1e-3)


@pytest.mark.parametrize("spec,key", [(DESIGN, "P1"), (DESIGN, "P7"), (ROOM, "C4")])
def test_a_drawn_tile_is_the_tile_opencv_would_have_drawn(spec, key):
    """The sheet draws a tile from rectangles; OpenCV draws it from its board
    object. Painted at the same scale the two pictures must be the same
    picture — the owner's platform tiles came out of `generateImage`, so a
    tile printed from here has to be interchangeable with those."""
    ppm = 20
    (w, h), shapes, caption = cli.landmark_art(spec, key)
    n = round(w * ppm)
    mine = np.full((n, n), 255, np.uint8)
    for _, rects in shapes:
        for x, y, rw, rh in rects:
            mine[round(y * ppm):round((y + rh) * ppm), round(x * ppm):round((x + rw) * ppm)] = 0
    board = cv2.aruco.CharucoBoard((3, 3), spec.square_mm, spec.marker_mm,
                                   cv2.aruco.getPredefinedDictionary(
                                       getattr(cv2.aruco, spec.dictionary)),
                                   np.array(spec.marker_ids(key), np.int32))
    theirs = board.generateImage((n, n), marginSize=0, borderBits=1)
    differ = (mine < 128) != (theirs < 128)
    assert differ.mean() < 0.004                   # edges landing one pixel apart, no more
    # No disagreement survives a 3x3 erosion: it is all one-pixel edge lines,
    # never a cell of the wrong colour.
    assert not cv2.erode(differ.astype(np.uint8), np.ones((3, 3), np.uint8)).any()
    ids = spec.marker_ids(key)
    assert caption == (f"{key}  {spec.dictionary} ids {ids[0]}-{ids[-1]}  ChArUco 3x3, "
                       f"squares {spec.square_mm:g} mm, board {w:g} mm")
    # Five black squares in their own clip boxes, then four markers in theirs.
    sizes = [round(c[2], 3) for c, _ in shapes]
    assert sizes == [spec.square_mm] * 5 + [round(spec.marker_mm, 3)] * 4


def test_sheet_of_platform_tiles_pdf_reads_back_as_tiles_of_the_stated_size(tmp_path):
    path = tmp_path / "platform.pdf"
    code, text = run_cli("sheet", "--out", path)                # the default: platform
    assert code == 0 and "2 A4 page(s)" in text
    assert ("7 tiles P1..P7: DICT_5X5_100 ids 70-97, squares 22.56 mm, marker 16.694 mm, "
            "tile 67.68 mm") in text
    streams = pdf_streams(path)
    assert len(streams) == 2
    boxes = clip_boxes(streams[0])
    assert sorted({round(b[2], 3) for b in boxes}) == [16.694, 22.56]
    assert len(boxes) == 6 * 9                     # six tiles: five squares and four markers
    joined = "\n".join(streams)
    for n in range(1, 8):
        first = 70 + 4 * (n - 1)
        assert (f"(P{n}  DICT_5X5_100 ids {first}-{first + 3}  ChArUco 3x3, squares 22.56 mm, "
                f"board 67.68 mm)") in joined
    ppm = 12.0
    page = paint(streams[0], ppm)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    quads, found, _ = cv2.aruco.ArucoDetector(d).detectMarkers(page)
    assert sorted(found.ravel().tolist()) == list(range(70, 94))
    for quad in quads:
        q = quad.reshape(4, 2)
        assert np.abs(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1) / ppm - 16.694).max() < 0.2
    # Each tile reads back as the board it claims to be, chessboard corners
    # 22.56 mm apart.
    for n in range(1, 7):
        board = cv2.aruco.CharucoBoard((3, 3), 22.56, 16.694, d,
                                       np.array(PLATFORM.marker_ids(f"P{n}"), np.int32))
        cc, cids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(page)
        assert cids is not None and cids.ravel().tolist() == [0, 1, 2, 3]
        c = cc.reshape(4, 2) / ppm
        assert np.linalg.norm(c[1] - c[0]) == pytest.approx(22.56, abs=0.1)
        assert np.linalg.norm(c[2] - c[0]) == pytest.approx(22.56, abs=0.1)
        assert c[1][0] > c[0][0] and c[2][1] > c[0][1]      # not mirrored, not upside down


def test_sheet_of_tiles_at_another_size_and_as_png(tmp_path):
    """Smaller tiles for the platform, by spelling the group out; and the
    room's tiles as a raster."""
    path = tmp_path / "small.pdf"
    code, text = run_cli("sheet", "--out", path, "--group", "mini:tile:DICT_5X5_100:70-97:18")
    assert code == 0 and "squares 18 mm, marker 13.32 mm, tile 54 mm" in text
    streams = pdf_streams(path)
    assert sorted({round(b[2], 3) for b in clip_boxes(streams[0])}) == [13.32, 18.0]
    assert "(M1  DICT_5X5_100 ids 70-73  ChArUco 3x3, squares 18 mm, board 54 mm)" in streams[0]
    # A sheet that came out at 94 %: the same group, as it is on the paper.
    code, text = run_cli("sheet", "--out", tmp_path / "s.pdf", "--group", "room@0.94")
    assert code == 0 and "squares 42.3 mm, marker 31.302 mm, tile 126.9 mm" in text
    assert run_cli("sheet", "--out", tmp_path / "s.pdf", "--group", "room@big")[0] == 2
    # Two groups in one file, each starting on its own page.
    both = tmp_path / "both.pdf"
    code, text = run_cli("sheet", "--out", both, "--group", "room", "--group", "platform")
    assert code == 0 and "10 A4 page(s)" in text
    streams = pdf_streams(both)
    assert "(C1  DICT_4X4_50 ids 0-3  ChArUco 3x3, squares 45 mm, board 135 mm)" in streams[0]
    assert "(P1  DICT_5X5_100" in streams[8] and "(C" not in streams[8]

    code, text = run_cli("sheet", "--out", tmp_path / "room.png", "--group", "room",
                         "--dpi", "100")
    assert code == 0 and "page 8 of 8" in text
    img = cv2.imread(str(tmp_path / "room_p4.png"), cv2.IMREAD_GRAYSCALE)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    quads, found, _ = cv2.aruco.ArucoDetector(d).detectMarkers(img)
    assert sorted(found.ravel().tolist()) == [12, 13, 14, 15]          # page 4 is tile C4
    for quad in quads:
        q = quad.reshape(4, 2)
        side = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1) * 25.4 / 100
        assert np.abs(side - 33.3).max() < 0.6     # one pixel at 100 dpi is 0.25 mm
    board = cv2.aruco.CharucoBoard((3, 3), 45.0, 33.3, d, np.array([12, 13, 14, 15], np.int32))
    cc, cids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img)
    c = cc.reshape(4, 2) * 25.4 / 100
    assert cids.ravel().tolist() == [0, 1, 2, 3]
    assert np.linalg.norm(c[1] - c[0]) == pytest.approx(45.0, abs=0.3)


def test_tag_bits_match_opencv_and_reject_ids_the_dictionary_lacks():
    bits = cli.tag_bits("DICT_5X5_100", 70)
    assert bits.shape == (7, 7) and bits[0].all() and bits[:, 0].all() and bits[-1].all()
    big = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100), 70, 70)
    assert np.array_equal(big[5::10, 5::10] < 128, bits)
    assert cli.tag_bits("DICT_4X4_50", 12).shape == (6, 6)
    with pytest.raises(cli.Refused):
        cli.tag_bits("DICT_5X5_100", 100)


def test_the_console_script_is_declared():
    scripts = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml")
                            .read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["orbiter-markermap"] == "orbiter_native.markermapcli:main"


# ── chessboard corners: the window, and whether a saddle is there ─────────

def one_tile_view(spec, key, spin_deg, tilt_deg, dist=520.0, intr=RIG_INTR, size=RIG_SIZE):
    """One tile at the origin, turned `spin_deg` in its own plane, seen by a
    camera tilted `tilt_deg` off its normal: (image, layout, R, t)."""
    pose = (mm._exp(np.array([0.0, 0.0, math.radians(spin_deg)])), np.zeros(3))
    a = math.radians(tilt_deg)
    R, t = look_at(np.array([0.0, -dist * math.sin(a), dist * math.cos(a)]), np.zeros(3),
                   up=(0, 1, 0) if tilt_deg < 5 else (0, 0, 1))
    layout = [(spec, {key: pose})]
    return render(layout, R, t, intr, size), layout, R, t


@pytest.mark.parametrize("spec,key", [(ROOM, "C1"), (PLATFORM, "P1")])
def test_chessboard_corners_stay_true_on_slanted_tiles(spec, key):
    """Found in review: with the tile turned 45 degrees in its plane and seen
    at a slant, the refinement window — square to the IMAGE — reached into
    the markers although it fitted between them along the board's axes, and
    the corners came back 1.5 to 2.8 px off at weight six. The window is now
    checked on the board. Measured when written: 0.15 px worst over these
    views for the room tile, 0.26 px for the smaller platform tile; past the
    viewing-angle gate there is no sighting at all."""
    cfg = mm.MapConfig(groups=(spec,))
    worst, seen = 0.0, 0
    for spin in (0.0, 30.0, 45.0):
        for tilt in (20.0, 45.0, 58.0, 63.0):
            img, layout, R, t = one_tile_view(spec, key, spin, tilt)
            frame = mm.detect_frame(img, RIG_INTR, cfg)
            if not frame.tags:
                continue
            o = frame.tags[0]
            Rl, tl = layout[0][1][key]
            err = np.linalg.norm(o.uv - mm.project(RIG_INTR.K, R, t, o.local @ Rl.T + tl), axis=1)
            chess = err[4 * o.n_markers:]
            assert o.view_angle_deg < cfg.max_view_angle_deg
            if len(chess):
                seen += len(chess)
                worst = max(worst, float(chess.max()))
    assert seen >= 24 and worst < 0.35
    # Beyond the gate the tile is turned away whole, not half-trusted.
    img, *_ = one_tile_view(spec, key, 45.0, 69.5)
    assert mm.detect_frame(img, RIG_INTR, cfg).tags == []


def test_a_covered_chessboard_corner_is_not_invented():
    """Both markers next to a corner are in view, so the corner is looked for
    — and something lies across it. Left alone the refiner settles on the
    thing's edge: measured before these checks, a 5 px strip 3 px off the
    corner gave 2.2 px of error, a cable 1.5 px, both at weight six. A corner
    is now kept only where the tile's markers say it should be and where the
    patch round it looks like a saddle."""
    cfg = mm.MapConfig(groups=(ROOM,))
    img, layout, R, t = one_tile_view(ROOM, "C1", 10.0, 25.0)
    clean = mm.detect_frame(img, RIG_INTR, cfg).tags[0]
    assert clean.n_markers == 4 and clean.n_chess == 4
    Rl, tl = layout[0][1]["C1"]
    corner = ROOM.geometry("C1").chess[0]
    at = mm._raw_pixels(mm.project(RIG_INTR.K, R, t, (corner @ Rl.T + tl)[None]), RIG_INTR)[0]
    x, y = int(round(at[0])), int(round(at[1]))

    def corner0(paint):
        """(is corner 0 reported, its error in px, the worst other corner's)."""
        im = img.copy()
        paint(im)
        o = mm.detect_frame(im, RIG_INTR, cfg).tags[0]
        assert o.n_markers == 4                               # the markers are untouched
        err = np.linalg.norm(o.uv - mm.project(RIG_INTR.K, R, t, o.local @ Rl.T + tl), axis=1)
        mine = [np.allclose(k, corner) for k in o.local[16:]]
        others = [e for e, m in zip(err[16:], mine) if not m]
        return any(mine), (float(err[16:][mine.index(True)]) if any(mine) else None), max(others)

    def box(x0, x1, y0, y1, value):
        def paint(im):
            im[y + y0:y + y1, x + x0:x + x1] = value
        return paint

    covered = {
        "a fingertip": box(-15, 16, -15, 16, 128),
        "a white label": box(-10, 11, -10, 11, 235),
        "a strip off centre": box(-14, 15, 1, 6, 128),
        "a wider strip off centre": box(-14, 15, 1, 8, 128),
        "a light strip": box(-14, 15, 2, 6, 200),
        "a thin dark line": box(-14, 15, 3, 5, 60),
    }
    for what, paint in covered.items():
        kept, err, others = corner0(paint)
        assert not kept, f"{what}: the corner was reported, {err:.2f} px off"
        assert others < 0.3                                   # and its neighbours are untouched
    # Whatever does get through is within the shift the check allows — an
    # error the robust loss then holds to nothing, not pixels at full weight.
    kept, err, _ = corner0(lambda im: cv2.line(im, (x - 20, y - 6), (x + 20, y + 8), 30, 4))
    assert not kept or err < 1.6
    # A strip exactly across the middle leaves the saddle a saddle, and the
    # corner where it was.
    kept, err, _ = corner0(box(-14, 15, -2, 3, 128))
    assert kept and err < 0.3


# ── a camera nobody calibrated ────────────────────────────────────────────

PHONE = mm.Intrinsics(1500.0, 1500.0, 990.0, 520.0, (-0.08, 0.03, 0.0, 0.0, 0.0))
PHONE_PINHOLE = mm.Intrinsics(PHONE.fx, PHONE.fy, PHONE.cx, PHONE.cy)


def phone_frames(rng, layout, n, noise_px, cfg, guess, warp=None, camera=None):
    """Frames as an uncalibrated, distorting camera records them: the scene
    through PHONE's pinhole, then its distortion, then noise — and read under
    `guess`, which is what the operator had."""
    camera = camera or PHONE
    pinhole = mm.Intrinsics(camera.fx, camera.fy, camera.cx, camera.cy)
    frames = []
    for k in range(n):
        R, t = random_camera(rng, aim_spread=120.0, dist=(550, 900), elev=(28, 65),
                             azimuth=(-70.0, 70.0))
        markers, chess = seen_points(R, t, layout, intr=pinhole)
        A = np.eye(2) if warp is None else warp(rng)
        mid = np.array([SIZE[0] / 2.0, SIZE[1] / 2.0])

        def sensor(q, sigma):
            raw = mm._raw_pixels(np.atleast_2d(q), camera)
            return (raw - mid) @ A.T + mid + rng.normal(scale=sigma, size=raw.shape)

        # … and then undistorted with what the operator believes the camera
        # to be, as detection would: `frame_from_markers` takes ideal pixels.
        def seen(q, sigma):
            return mm._ideal_pixels(sensor(q, sigma), guess)

        markers = {d: {i: seen(q, noise_px) for i, q in v.items()} for d, v in markers.items()}
        chess = {key: {i: seen(q, noise_px / cfg.chess_weight)[0] for i, q in v.items()}
                 for key, v in chess.items()}
        frames.append(mm.frame_from_markers(f"f{k:03d}", SIZE, markers, guess, cfg, chess))
    return frames


def test_a_focal_length_can_be_read_off_tilted_tiles():
    rng = np.random.default_rng(80)
    cfg = mm.MapConfig(groups=(ROOM,))
    rough = mm.Intrinsics(0.8 * 1920, 0.8 * 1920, 960.0, 540.0)
    frames = phone_frames(rng, [(ROOM, room_tiles(rng))], 30, 0.3, cfg, rough)
    f0 = mm.guess_focal(frames)
    assert abs(f0 - 1500.0) < 75.0                # within 5 %, distortion and all (measured 3.2 %)
    assert mm.guess_focal([mm.FrameObs("empty", SIZE)]) is None


def test_camera_and_marker_size_are_estimated_together_with_the_map():
    """An uncalibrated, distorting camera and tiles whose marker side is only
    assumed (33.3 mm; the print's is 34.5). Starting from a focal length read
    off the tiles, the principal point at the image centre and no distortion.
    Measured when written, 0.3 px noise, 60 frames: f 1499.99 from a start of
    1527, principal point within 0.02 px, k1 -0.07999, k2 0.02997, marker
    34.497 mm, tile centres 0.04 mm worst."""
    rng = np.random.default_rng(81)
    room = room_tiles(rng)
    printed = mm.GroupSpec(name="room", kind="tile", dictionary="DICT_4X4_50", id_first=0,
                           id_last=31, marker_mm=34.5, square_mm=45.0, prefix="C")
    cfg = mm.MapConfig(groups=(ROOM,))
    rough = mm.Intrinsics(0.8 * 1920, 0.8 * 1920, 960.0, 540.0)
    frames = phone_frames(rng, [(printed, room)], 60, 0.3, cfg, rough)
    f0 = mm.guess_focal(frames)
    guess = mm.Intrinsics(f0, f0, 960.0, 540.0)
    frames = mm.reproject_frames(frames, rough, guess, cfg)
    res, intr, frames2, cfg2, fit = mm.solve_group(frames, guess, cfg, estimate=("f", "c", "k"))
    sg = fit.sigma
    assert fit.estimated == ("f", "c", "k") and set(sg) == {"fx", "fy", "cx", "cy", "k1", "k2"}
    assert abs(intr.fx - 1500.0) < 1.5 and abs(intr.fx - 1500.0) < 5 * sg["fx"]
    assert abs(intr.cx - 990.0) < 1.0 and abs(intr.cy - 520.0) < 1.5
    assert abs(intr.cx - 990.0) < 5 * sg["cx"] and abs(intr.cy - 520.0) < 5 * sg["cy"]
    assert abs(intr.dist[0] + 0.08) < 0.003 and abs(intr.dist[1] - 0.03) < 0.006
    assert intr.fy == pytest.approx(intr.fx)                    # one focal length
    assert fit.marker_mm == pytest.approx(34.5, abs=0.03)
    assert abs(fit.marker_mm - 34.5) < 5 * fit.marker_sigma_mm
    assert cfg2.group("room").marker_mm == pytest.approx(fit.marker_mm)
    assert res.map.spec.marker_mm == pytest.approx(fit.marker_mm)
    assert fit.aspect == pytest.approx(1.0, abs=5e-4)           # a square print reads square
    assert 0.25 < fit.rms_px < 0.6
    # The map is the right size and shape although both were wrong going in.
    pos, ang = tag_errors(res.map, room)
    assert pos.max() < 0.3 and ang.max() < 0.1
    report = res.map.summary["camera_fit"]
    assert report["marker_mm_assumed"] == 33.3 and report["estimated"] == ["f", "c", "k"]
    assert res.map.summary["intrinsics"]["fx"] == pytest.approx(intr.fx)
    assert res.map.summary["image_size"] == list(SIZE)
    # Left uncorrected, the same data: a map built under the starting guess
    # is visibly worse — which is what the estimate bought.
    naive = mm.build_map(frames, guess, cfg).map
    assert naive.summary["rms_px"] > 2 * res.map.summary["rms_px"]


def test_pixels_that_are_not_square_are_found_when_asked_for():
    """A camera whose fy is 0.4 % more than its fx. With one focal length for
    both axes the fit has nowhere to put that; with the aspect an unknown
    ("a") it is recovered. Measured when written: fy/fx 1.00400 +- 0.00004."""
    rng = np.random.default_rng(85)
    room = room_tiles(rng)
    cfg = mm.MapConfig(groups=(ROOM,))
    oblong = mm.Intrinsics(1500.0, 1500.0 * 1.004, 990.0, 520.0, (-0.08, 0.03, 0.0, 0.0, 0.0))
    start = mm.Intrinsics(1520.0, 1520.0, 960.0, 540.0)
    frames = phone_frames(rng, [(ROOM, room)], 50, 0.3, cfg, start, camera=oblong)
    res, intr, _, _, fit = mm.solve_group(frames, start, cfg, estimate=("f", "a", "c", "k"))
    assert fit.estimated == ("f", "a", "c", "k") and "fy_over_fx" in fit.sigma
    assert intr.fy / intr.fx == pytest.approx(1.004, abs=4e-4)
    assert abs(intr.fy / intr.fx - 1.004) < 5 * fit.sigma["fy_over_fx"]
    assert intr.fx == pytest.approx(1500.0, abs=1.5)
    assert fit.sigma["fy"] >= fit.sigma["fx"]              # fy carries the aspect's doubt too
    assert tag_errors(res.map, room)[0].max() < 0.3
    assert res.map.summary["camera_fit"]["sigma"]["fy_over_fx"] > 0
    # With the aspect held at 1 the same data fits worse, and the one focal
    # length it gets is neither of the true two (measured: 1506.6 against
    # 1500 and 1506, with the principal point 12 px off to make up for it).
    square, held, _, _, _ = mm.solve_group(frames, start, cfg, estimate=("f", "c", "k"))
    assert held.fy == held.fx and abs(held.fx - 1500.0) > 3.0
    assert square.map.summary["rms_px"] > 1.1 * res.map.summary["rms_px"]   # measured 0.46 vs 0.39


def test_the_scale_of_a_tile_map_rests_on_its_squares_not_its_markers():
    """Known camera, wrong marker side (the caption did not say; 0.74 of the
    square was assumed, the print has 0.80). With the marker side fitted the
    map is the right size; with it trusted, the marker corners pull against
    the chessboard corners and the residual says so."""
    rng = np.random.default_rng(82)
    plat = platform_tiles(rng, spec=PLATFORM)
    printed = mm.GroupSpec(name="platform", kind="tile", dictionary="DICT_5X5_100",
                           id_first=70, id_last=97, marker_mm=0.80 * 22.56, square_mm=22.56,
                           prefix="P")
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames = []
    for k in range(40):
        R, t = rig_camera(rng)
        markers, chess = seen_points(R, t, [(printed, plat)])
        markers = {d: {i: q + rng.normal(scale=0.3, size=(4, 2)) for i, q in v.items()}
                   for d, v in markers.items()}
        chess = {key: {i: q + rng.normal(scale=0.05, size=2) for i, q in v.items()}
                 for key, v in chess.items()}
        frames.append(mm.frame_from_markers(f"f{k:02d}", SIZE, markers, INTR, cfg, chess))
    res, intr, _, cfg2, fit = mm.solve_group(frames, INTR, cfg)
    assert intr is INTR and fit.estimated == () and fit.sigma == {}     # the camera was given
    assert fit.marker_mm == pytest.approx(0.80 * 22.56, abs=0.02)
    assert tag_errors(res.map, plat)[0].max() < 0.15
    trusted, _, _, _, none = mm.solve_group(frames, INTR, cfg, fit_marker=False)
    assert none is None
    assert trusted.map.summary["rms_px"] > 2 * res.map.summary["rms_px"]
    # Bare tags have no squares to rest on: nothing is fitted, nothing can be.
    tags = make_scene(rng, 6)
    tag_frames, _ = shoot(rng, tags, 20, 0.3)
    r2, _, _, _, f2 = mm.solve_group(tag_frames, INTR, CFG)
    assert f2 is None and "camera_fit" not in r2.map.summary
    with pytest.raises(ValueError, match="only a tile group"):
        mm.refine_camera_model(tag_frames, r2, INTR, CFG, (), fit_marker=True)


def test_a_stretched_print_is_reported():
    """The printer scaled the page 1.2 % more along one axis than the other.
    The squares are then not square; the fit of the print's aspect says by
    how much, and says nothing when there is nothing."""
    rng = np.random.default_rng(83)
    plat = platform_tiles(rng)
    cfg = mm.MapConfig(groups=(PLATFORM,))

    def frames_of(stretch_y):
        out = []
        for k in range(40):
            R, t = rig_camera(rng)
            markers, chess = {}, {}
            for key, (Rl, tl) in plat.items():
                geo = PLATFORM.geometry(key)
                S = np.diag([1.0, stretch_y, 1.0])
                for mid, c in zip(geo.marker_ids, geo.marker_corners):
                    pts = (c @ S) @ Rl.T + tl
                    cam = pts @ R.T + t
                    uv = mm.project(INTR.K, R, t, pts)
                    if (cam[:, 2] > 50).all() and (uv > 0).all() and \
                            (uv[:, 0] < SIZE[0] - 1).all() and (uv[:, 1] < SIZE[1] - 1).all():
                        markers.setdefault("DICT_5X5_100", {})[mid] = \
                            uv + rng.normal(scale=0.3, size=(4, 2))
                if all(m in markers.get("DICT_5X5_100", {}) for m in geo.marker_ids):
                    chess[("platform", key)] = {
                        i: mm.project(INTR.K, R, t, ((q @ S) @ Rl.T + tl)[None])[0]
                        + rng.normal(scale=0.05, size=2) for i, q in enumerate(geo.chess)}
            out.append(mm.frame_from_markers(f"f{k:02d}", SIZE, markers, INTR, cfg, chess))
        return out

    _, _, _, _, bent = mm.solve_group(frames_of(1.012), INTR, cfg)
    assert bent.aspect == pytest.approx(1.012, abs=0.002)
    assert abs(bent.aspect - 1.0) > 5 * bent.aspect_sigma
    _, _, _, _, square = mm.solve_group(frames_of(1.0), INTR, cfg)
    assert abs(square.aspect - 1.0) < 0.001 and abs(square.aspect - 1.0) < 4 * square.aspect_sigma


def test_frames_with_a_warp_of_their_own_are_told_from_frames_without():
    """Electronic stabilisation, a rolling shutter, a breathing lens: each
    frame bent a little differently. One camera model cannot absorb that, and
    what is left over is smooth across each frame instead of noise."""
    rng = np.random.default_rng(84)
    room = room_tiles(rng)
    cfg = mm.MapConfig(groups=(ROOM,))
    steady = phone_frames(rng, [(ROOM, room)], 50, 0.3, cfg, PHONE)
    res, intr, fr, cfg2, _ = mm.solve_group(steady, PHONE, cfg)
    quiet = mm.frame_warps(fr, res.map, intr, cfg2)
    assert quiet["frames_tested"] >= 40
    assert quiet["excess_median"] < 1.0 and quiet["frames_over_3"] <= 2     # measured 0.07, 0
    assert quiet["verdict"].startswith("no per-frame warp")

    def bend(rng):                                   # 0.4 % of scale and of shear, per frame
        sc, sh = 1 + rng.normal(scale=0.004), rng.normal(scale=0.004)
        return np.array([[sc, sh], [0.0, sc]])

    shaken = phone_frames(rng, [(ROOM, room)], 50, 0.3, cfg, PHONE, warp=bend)
    res, intr, fr, cfg2, _ = mm.solve_group(shaken, PHONE, cfg)
    loud = mm.frame_warps(fr, res.map, intr, cfg2)
    assert loud["excess_median"] > 5.0               # measured 12
    assert loud["frames_over_3"] > 0.5 * loud["frames_tested"]       # measured 34 of 50
    assert loud["verdict"].startswith("frames carry warps")
    # The pose swallows most of a scale change before this gets a look: 4
    # parts per thousand went in, a fraction of one comes out. Hence the
    # caveat in the docstring — the test is one-sided.
    assert 0.1 < loud["scale_ppt_rms"] < 3.0
    assert mm.frame_warps(fr[:3], res.map, intr, cfg2)["verdict"].startswith("too few")


def test_blurred_frames_are_ranked_and_dropped():
    _, plat, room = rendered_rig_scene()
    R, t = look_at(np.array([120.0, -80.0, 600.0]), np.zeros(3))
    img = render([(ROOM, room), (PLATFORM, plat)], R, t, RIG_INTR, RIG_SIZE)
    sharp = mm.detect_frame(img, RIG_INTR, RIG, name="sharp")
    smeared = cv2.blur(img, (1, 9))                              # the camera moved during it
    soft = mm.detect_frame(smeared, RIG_INTR, RIG, name="soft")
    assert sharp.tags and soft.sharpness is not None
    assert soft.sharpness < 0.5 * sharp.sharpness
    assert mm.FrameObs("x", SIZE).sharpness is None
    # Dropping: relative to the set's median, and the frame stays on the books.
    frames = []
    for k, value in enumerate([1.0, 1.1, 0.9, 1.05, 0.95, 0.3, 1.0, 0.45]):
        f = mm.FrameObs(f"f{k}", SIZE, tags=list(sharp.tags), sharpness=value)
        frames.append(f)
    assert mm.drop_blurred(frames, 0.0) == 0
    assert mm.drop_blurred(frames, 0.5) == 2
    gone = [f for f in frames if not f.tags]
    assert [f.name for f in gone] == ["f5", "f7"]
    assert all(f.dropped[-1][0] == -1 and "blurred" in f.dropped[-1][1] for f in gone)
    with pytest.raises(ValueError):
        mm.build_map(gone, RIG_INTR, mm.MapConfig(groups=(ROOM,)))


def test_cli_builds_from_an_uncalibrated_camera_and_later_commands_use_what_it_found(
        rendered_rig, tmp_path):
    """No intrinsics at all. `build --estimate-intrinsics` reads a focal length
    off the tiles, solves the camera with the maps, writes the map, the
    camera, a report and a plot; `localize` and `axis` then run without being
    told the camera. Measured when written on these 14 rendered frames:
    f 1150.5 from a start of 1203 (true 1150), principal point within 1.5 px,
    k1 -0.098 (-0.10), k2 0.037 (0.04)."""
    root, plat, room, cam_pose = rendered_rig
    out = {k: tmp_path / k for k in ("map.json", "cam.json", "report.json", "map.png")}
    code, text = run_cli("build", root / "pass", "--estimate-intrinsics",
                         "--out", out["map.json"], "--intrinsics-out", out["cam.json"],
                         "--report", out["report.json"], "--plot", out["map.png"])
    assert code == 0, text
    assert "no intrinsics given: starting from f =" in text
    assert "camera, estimated with the map" in text and "marker side fitted" in text
    assert "distances between centres, mm" in text and "per-frame warp check" in text
    cam = json.loads(out["cam.json"].read_text())
    assert (cam["width"], cam["height"]) == RIG_SIZE
    assert abs(cam["fx"] - RIG_INTR.fx) < 0.01 * RIG_INTR.fx
    assert abs(cam["cx"] - RIG_INTR.cx) < 8 and abs(cam["cy"] - RIG_INTR.cy) < 8
    assert abs(cam["dist"][0] - RIG_INTR.dist[0]) < 0.02
    report = json.loads(out["report.json"].read_text())
    assert set(report["groups"]) == {"room", "platform"} and "camera" in report
    assert set(report["camera"]["sigma"]) == {"fx", "fy", "cx", "cy", "k1", "k2"}
    for name, truth in (("room", room), ("platform", plat)):
        g = report["groups"][name]
        assert "frame_warps" in g and g["summary"]["camera_fit"]["marker_mm"] > 0
        # The distances a tape measure would check.
        keys = sorted(truth)
        want = np.linalg.norm(truth[keys[0]][1] - truth[keys[1]][1])
        assert g["distances_mm"][f"{keys[0]}-{keys[1]}"] == pytest.approx(want, abs=1.0)
    for name in ("room", "platform"):
        png = cv2.imread(str(tmp_path / f"map_{name}.png"), cv2.IMREAD_GRAYSCALE)
        assert png is not None and png.shape[1] == 1400 and (png < 128).mean() > 0.002
    maps = mm.load_maps(out["map.json"])
    assert tag_errors(maps["platform"], plat)[0].max() < 0.6
    assert tag_errors(maps["room"], room)[0].max() < 1.5
    # No --intrinsics: the map remembers the camera it was built with.
    code, text = run_cli("localize", out["map.json"], root / "turn" / "t00.png", "--json")
    assert code == 0, text
    locs = json.loads(text)
    Rr, tr = room[maps["room"].reference]
    eye = -cam_pose[0].T @ cam_pose[1]
    assert np.linalg.norm(np.array(locs["room"]["camera_centre_mm"]) - Rr.T @ (eye - tr)) < 5.0
    code, text = run_cli("axis", out["map.json"], root / "turn", "--step-deg", 36,
                         "--out", tmp_path / "axis.json")
    assert code == 0 and "the fixed camera" in text
    fit = json.loads((tmp_path / "axis.json").read_text())
    d, a = axis_truth(plat, maps["platform"].reference)
    assert angle_between(np.array(fit["direction"]), d) < 0.4
    assert line_distance(np.array(fit["origin_mm"]), d, a) < 0.6
    # A wrong-size image is still refused: the map remembers that too.
    small = cv2.resize(cv2.imread(str(root / "turn" / "t00.png")), (800, 600))
    cv2.imwrite(str(tmp_path / "small.png"), small)
    assert run_cli("localize", out["map.json"], tmp_path / "small.png")[0] == 2


# ── the rig: the pose from two encoder angles ─────────────────────────────

_LOOKING_IN, IDENT = synth.LOOKING_IN, synth.IDENT
rig_truth, rig_world, rig_camera_at = synth.rig_truth, synth.rig_world, synth.rig_camera_at


def rig_photos(truth, world, azs, els, noise_px, cfg, seed=0):
    rng = np.random.default_rng(seed)
    frames, angles = [], {}
    for el in els:
        for az in azs:
            name = f"v{len(frames):03d}"
            frames.append(observe(name, *rig_camera_at(truth, az, el), [(PLATFORM, world)],
                                  noise_px, rng, cfg))
            angles[name] = (float(az), float(el))
    return frames, angles


def test_the_rig_model_is_the_servers_frame_graph():
    """`T_world<-camera = Az_C(az').D(el).T_rocker.El(el').X`, checked against the
    server's own `geom.rig.build_rig_graph` and its angle corrections — the
    point of using its parametrisation is that it can take the result as is."""
    pytest.importorskip("orbiter_server")
    from geom.pose import GeomParams, _calibrated_angles
    from geom.rig import FRAME_CAMERA, ArmCorrection, MountTransform, build_rig_graph

    table = {"el_deg": [20.0, 50.0], "rot_deg": [[0.5, -0.2, 0.3], [-0.7, 0.1, 0.4]],
             "shift_mm": [[0.3, -1.1, 0.2], [0.0, 0.8, -0.5]]}
    truth = rig_truth(arm=lambda el: [np.interp(el, table["el_deg"], column) for column in np.hstack(
        [np.radians(table["rot_deg"]), table["shift_mm"]]).T])
    model = mm.RigModel(
        calib_extrinsic={"rvec": list(truth["X_r"]), "t": list(truth["X_t"])},
        calib_map_world={"rvec": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        turntable_axis=(truth["cx"], 0.0),
        rocker_correction={"rvec": [truth["rx"], 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        az_encoder_correction=list(truth["harm"]), el_encoder_scale=truth["k"],
        arm_correction=table)
    mount = MountTransform.from_dict(model.calib_extrinsic)
    rocker = MountTransform.from_dict(model.rocker_correction)
    beside = ArmCorrection.from_dict(model.arm_correction)
    geom = GeomParams(extrinsic=mount, arm_radius=0.0, camera_offset=0.0,
                      turntable_axis=model.turntable_axis, rocker=rocker,
                      az_harm=tuple(truth["harm"]), el_scale=truth["k"],
                      arm_correction=beside)
    for az, el in ((0.0, 0.0), (37.0, 22.0), (190.0, 61.0), (-80.0, 45.0), (359.0, 5.0)):
        az_c, el_c = _calibrated_angles(az, el, geom)
        theirs = build_rig_graph(az_c, el_c, mount, model.turntable_axis,
                                 rocker=rocker, correction=beside.at(el)).matrix(FRAME_CAMERA)
        assert np.allclose(model.world_from_camera(az, el), theirs, atol=1e-9)
        # (What the synthetic rig photographs is the same machine.)
        assert np.allclose(rig_camera_at(truth, az, el)[1], model.camera_from_map(az, el)[1])
        # And the house pose is its inverse when the map IS the world.
        R, t = model.camera_from_map(az, el)
        assert np.allclose(R, theirs[:3, :3].T, atol=1e-9)
        assert np.allclose(t, -theirs[:3, :3].T @ theirs[:3, 3], atol=1e-7)
    # A map placed elsewhere in the world: the pose composes with the placement.
    placed = mm.RigModel(**{**model.__dict__,
                            "calib_map_world": {"rvec": [0.1, -0.2, 0.3], "t": [5.0, -7.0, 30.0]}})
    Rz, tz = mm._exp(np.array([0.1, -0.2, 0.3])), np.array([5.0, -7.0, 30.0])
    R0, t0 = model.camera_from_map(40.0, 30.0)
    R1, t1 = placed.camera_from_map(40.0, 30.0)
    assert np.allclose(R1, R0 @ Rz) and np.allclose(t1, R0 @ tz + t0)
    assert np.allclose(placed.world_from_camera(40.0, 30.0), model.world_from_camera(40.0, 30.0),
                       atol=1e-9)                    # the camera's place in the world is the same
    # As JSON. A model with a table goes under a schema of its own: the code
    # from before the table reads "orbiter.rigmodel" and would drop it unsaid.
    hinge = dataclasses.replace(placed, arm_correction=None)
    for rig, schema in ((placed, "orbiter.rigmodel.v2"), (hinge, "orbiter.rigmodel")):
        saved = json.loads(json.dumps(rig.to_json()))
        assert saved["schema"] == schema and mm.RigModel.from_json(saved) == rig
    for schema in ("orbiter.markermap", "orbiter.rigmodel.v3"):
        with pytest.raises(ValueError, match="not a rig model this code reads"):
            mm.RigModel.from_json({**placed.to_json(), "schema": schema})


@pytest.mark.parametrize("change", [
    {"el_deg": [50.0, 20.0]}, {"el_deg": [20.0, 20.0]}, {"el_deg": [20.0, math.nan]},
    {"shift_mm": [[0.3, -1.1, 0.2]]}, {"rot_deg": [0.5, -0.7]}, {"rot_deg": None},
    {"el_deg": [], "rot_deg": [], "shift_mm": []}])
def test_a_table_of_corrections_that_cannot_be_used_is_refused(change, tmp_path, capsys):
    """By the solver's model, by a file of it and by the server's frame graph
    alike. Left out, it would give poses that are wrong and look right."""
    pytest.importorskip("orbiter_server")
    from geom.rig import ArmCorrection

    table = {"el_deg": [20.0, 50.0], "rot_deg": [[0.5, -0.2, 0.3], [-0.7, 0.1, 0.4]],
             "shift_mm": [[0.3, -1.1, 0.2], [0.0, 0.8, -0.5]]}
    mount = {"rvec": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]}
    sound = mm.RigModel(calib_extrinsic=mount, calib_map_world=mount, arm_correction=table)
    with pytest.raises(ValueError, match="the arm's correction"):
        dataclasses.replace(sound, arm_correction={**table, **change})
    with pytest.raises(ValueError, match="the arm's correction"):
        ArmCorrection.from_dict({**table, **change})
    saved = {**sound.to_json(), "arm_correction": {**table, **change}}
    (tmp_path / "rig.json").write_text(json.dumps(saved))
    code, _ = run_cli("predict", tmp_path / "rig.json", "--az", 10, "--el", 30)
    assert code == 2 and "the arm's correction" in capsys.readouterr().err
    # No table at all, however it is written, is an arm that is one hinge.
    assert dataclasses.replace(sound, arm_correction={}).arm_correction is None
    assert ArmCorrection.from_dict({}) is None


def test_the_rig_is_recovered_and_predicts_views_it_never_saw():
    """Five platform tiles, the arm at three elevations, the table at nine
    azimuths: 27 photographs with the angles the (imperfect) encoders reported,
    0.3 px of corner noise. One solve for the tile map, the mount, the two
    axes and the encoder terms."""
    truth = rig_truth()
    world = rig_world(np.random.default_rng(90))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 40), (30, 47, 63), 0.3, cfg)
    cal = mm.calibrate_rig(frames, angles, INTR, cfg)
    m = cal.model
    assert cal.frames == 27
    assert cal.terms == ("axis", "rocker", "el_scale", "az_harmonics")
    assert m.arm_correction is None               # this arm is one hinge, and comes out so
    assert m.turntable_axis == pytest.approx((3.0, 0.0), abs=0.1)
    assert math.degrees(m.rocker_correction["rvec"][0]) == pytest.approx(0.5, abs=0.02)
    assert m.rocker_correction["t"] == [0.0, 0.0, 0.0]
    assert m.el_encoder_scale == pytest.approx(1.012, abs=5e-4)
    assert np.allclose(m.az_encoder_correction, truth["harm"], atol=0.02)
    assert np.allclose(m.calib_extrinsic["t"], truth["X_t"], atol=0.5)
    assert (m.camera_fx, m.camera_cx, m.group) == (INTR.fx, INTR.cx, "platform")
    # The machine explains the photographs as well as a free pose each does.
    assert cal.rms_model_px < 1.15 * cal.rms_free_px + 0.02 and not cal.warnings
    # Formal sigmas of the machine terms cover their errors.
    assert abs(m.turntable_axis[0] - 3.0) < 5 * cal.sigma["turntable_cx_mm"]
    assert abs(m.el_encoder_scale - 1.012) < 5 * cal.sigma["el_encoder_scale"]

    # Held out of the fit: per ring and overall.
    o = cal.holdout["overall"]
    assert o["n"] == 6 and set(cal.holdout["rings"]) == {"30", "47", "63"}
    assert all(r["n"] == 2 for r in cal.holdout["rings"].values())      # every ring is tested
    assert o["pos_rms_mm"] < 0.3 and o["rot_rms_deg"] < 0.03
    assert o["reproj_px"] < 1.3 * cal.rms_free_px + 0.05
    for ring in cal.holdout["rings"].values():
        assert ring["pos_max_mm"] < 0.5 and ring["rot_max_deg"] < 0.06
    # What each term buys: the ladder goes down, and the last rung — the
    # harmonics, the largest error put into this machine — is the big one.
    ladder = cal.ladder
    assert [r["terms"] for r in ladder] == [[], ["axis"], ["axis", "rocker"],
                                           ["axis", "rocker", "el_scale"],
                                           ["axis", "rocker", "el_scale", "az_harmonics"],
                                           ["axis", "rocker", "el_scale", "arm_correction"],
                                           ["axis", "rocker", "el_scale", "az_harmonics",
                                            "arm_correction"]]
    ladder = ladder[:5]                                   # the machine's own rungs
    assert all(b["reproj_px"] <= a["reproj_px"] * 1.02 for a, b in zip(ladder, ladder[1:]))
    assert ladder[0]["pos_rms_mm"] > 1.0
    assert ladder[-1]["pos_rms_mm"] < 0.1 * ladder[0]["pos_rms_mm"]

    # The use it is for: a pose at angles that were never photographed, with
    # the tiles hidden — against the true machine.
    Rg, tg = world[cal.map.reference]
    for az, el in ((17.0, 38.0), (200.0, 52.0), (311.0, 70.0), (95.0, 20.0)):
        Rt, tt = rig_camera_at(truth, az, el)
        Rt, tt = Rt @ Rg, Rt @ tg + tt                  # truth, from the gauge tile's frame
        Rp, tp = m.camera_from_map(az, el)
        assert np.linalg.norm(Rp.T @ tp - Rt.T @ tt) < 0.4
        assert mm._angle_deg(Rp, Rt) < 0.04
    # The map that came with it is the platform's.
    pos, ang = tag_errors(cal.map, world)
    assert pos.max() < 0.2 and ang.max() < 0.1
    report = cal.to_json()
    assert report["model"]["turntable_axis"] == [m.turntable_axis[0], 0.0]
    assert set(report) >= {"model", "holdout", "ladder", "sigma", "terms", "warnings"}


def test_the_rig_with_the_camera_given_and_with_the_camera_solved():
    """A machine with no harmonic error. With the right camera given, the
    harmonics are tried and not kept (they buy nothing on held-out views).
    With a camera that is 1.5 % off in focal length and 8 px off in principal
    point: held fixed, the photographs fit worse; solved along with the rig,
    the camera comes back and so does the fit."""
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(91))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    azs, els = np.arange(0, 360, 45), (30, 47, 63)
    frames, angles = rig_photos(truth, world, azs, els, 0.3, cfg)
    given = mm.calibrate_rig(frames, angles, INTR, cfg)
    assert given.terms == ("axis", "rocker", "el_scale")
    assert given.model.az_encoder_correction is None and given.camera_fit is not None
    assert given.camera_fit.estimated == ()               # only the marker side was fitted
    assert given.ladder[4]["terms"][-1] == "az_harmonics"                   # tried, though
    assert given.model.el_encoder_scale == pytest.approx(1.012, abs=5e-4)
    assert given.holdout["overall"]["pos_rms_mm"] < 0.3

    wrong = mm.Intrinsics(1.015 * INTR.fx, 1.015 * INTR.fy, INTR.cx + 8.0, INTR.cy - 8.0)
    # The same photographs as an operator with the wrong camera would hold them.
    seen = mm.reproject_frames(frames, INTR, wrong, cfg)
    fixed = mm.calibrate_rig(seen, angles, wrong, cfg, az_harmonics=False)
    assert not any("az_harmonics" in r["terms"] for r in fixed.ladder)
    solved = mm.calibrate_rig(seen, angles, wrong, cfg, az_harmonics=False,
                              estimate=("f", "c", "k"))
    assert fixed.model.camera_fx == wrong.fx
    assert solved.model.camera_fx == pytest.approx(INTR.fx, rel=2e-3)
    assert solved.model.camera_cx == pytest.approx(INTR.cx, abs=1.5)
    assert solved.model.camera_cy == pytest.approx(INTR.cy, abs=1.5)
    assert solved.camera_fit.estimated == ("f", "c", "k")
    # The rig's structure against a free pose per photograph: the same camera,
    # the same photographs — a ring's photographs share one camera mount up to
    # the table's turn instead of having six free numbers each. ("rig" is the
    # ring stage, where the camera is solved: the table is trusted there, the
    # arm's hinge is not.)
    cond = solved.conditioning
    assert set(cond) == {"free_poses", "rig"} and set(cond["rig"]) >= {"fx", "cx", "cy", "k1"}
    # Measured, and not what was hoped: with one focal length for both image
    # axes the rig's structure buys nothing — the free-pose solve already
    # pins this camera, and the two formal sigmas agree to a few per cent.
    for key in ("fx", "cx", "cy", "k1"):
        assert 0.7 < cond["rig"][key] / cond["free_poses"][key] < 1.3
    assert given.conditioning is None                     # nothing of the camera was solved
    # It buys something where the free-pose solve is weak: with fx and fy
    # separate unknowns, the focal length, cy and the aspect come out a
    # quarter tighter (measured on these 24 photographs: ratios 0.80, 0.78,
    # 0.78), and cx and the distortion no tighter at all. While the camera
    # was an unknown of the whole machine's fit the same three came out 2.3x
    # to 3.0x tighter — one hinge ties more than a mount per ring does — and
    # that was the tie a real arm, which is not one hinge, pulled the camera
    # out of the image by.
    both = mm.calibrate_rig(seen, angles, wrong, cfg, az_harmonics=False,
                            estimate=("f", "a", "c", "k"))
    cond = both.conditioning
    assert cond["rig"]["fx"] < 0.9 * cond["free_poses"]["fx"]
    assert cond["rig"]["cy"] < 0.9 * cond["free_poses"]["cy"]
    assert cond["rig"]["fy_over_fx"] < 0.9 * cond["free_poses"]["fy_over_fx"]
    assert 0.7 < cond["rig"]["cx"] / cond["free_poses"]["cx"] < 1.3
    assert both.model.camera_fy / both.model.camera_fx == pytest.approx(1.0, abs=5e-4)
    # And the per-frame warp check rides along in the report: clean here.
    for cal in (given, solved):
        assert cal.frame_warps["frames_tested"] >= 20
        assert cal.frame_warps["excess_median"] < 1.0 and "per_frame" not in cal.frame_warps
    assert set(solved.to_json()) >= {"conditioning", "frame_warps"}
    # Measured when written: 0.47 px with the wrong camera held, 0.38 px with
    # it solved. The gap is modest because the mount and the map soak up most
    # of a wrong focal length — which is exactly why it has to be solved, not
    # left to hide there.
    assert solved.rms_model_px < 0.9 * fixed.rms_model_px
    assert solved.holdout["overall"]["reproj_px"] < fixed.holdout["overall"]["reproj_px"]
    assert solved.model.el_encoder_scale == pytest.approx(1.012, abs=1e-3)


def bent_arm(el):
    """An arm that is not one hinge: it leans and sags by a few tenths of a
    degree and a millimetre, differently at every elevation."""
    s, c = math.sin(math.radians(2.0 * el)), math.cos(math.radians(el))
    return np.array([math.radians(0.35 * c), math.radians(0.1 * s), math.radians(-0.25 * s),
                     0.3 * s, 1.2 * c, -0.6 * s])


def pose_errors(model, cal, world, truth, els):
    """rms error of the tiles in front of the camera, mm, over a turn at the
    elevations `els`, against where the true machine has them. At the tiles,
    because a phone that turned in its holder has not moved at the camera."""
    Rg, tg = world[cal.map.reference]
    centres = np.array([(t - tg) @ Rg for _, t in world.values()])      # on the map
    out = []
    for az in (20.0, 140.0, 260.0):
        for el in els:
            Rt, tt = rig_camera_at(truth, az, el)
            Rp, tp = model.camera_from_map(az, el)
            out.append(np.linalg.norm(centres @ Rp.T + tp
                                      - (centres @ (Rt @ Rg).T + Rt @ tg + tt), axis=1))
    return float(np.sqrt(np.mean(np.square(out))))


def test_an_arm_that_is_not_one_hinge_is_corrected_by_elevation():
    """The table of corrections: an entry at every ring, straight lines between
    them, the end ones held beyond - and the gate's figures are the machine's
    without it."""
    truth = rig_truth(harmonics=False, arm=bent_arm)
    world = rig_world(np.random.default_rng(90))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    rings = (25, 33, 41, 49, 57, 65)
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 60), rings, 0.3, cfg)
    cal = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False)
    hinge = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False,
                             terms=("axis", "rocker", "el_scale"))
    assert cal.accepted and cal.terms == ("axis", "rocker", "el_scale", "arm_correction")
    assert hinge.terms == cal.terms[:-1] and hinge.model.arm_correction is None
    table = cal.model.arm_correction
    assert table["el_deg"] == pytest.approx(rings, abs=1e-9)
    assert np.shape(table["rot_deg"]) == np.shape(table["shift_mm"]) == (6, 3)
    between = (29.0, 37.0, 45.0, 53.0, 61.0)
    with_it, without = (pose_errors(c.model, c, world, truth, between) for c in (cal, hinge))
    assert with_it < 0.15 and with_it < 0.5 * without, (with_it, without)
    # The machine under the table is the machine there is without it, and that
    # is what the gate judges.
    assert cal.model.turntable_axis == hinge.model.turntable_axis
    assert cal.model.rocker_correction == hinge.model.rocker_correction
    assert cal.acceptance == hinge.acceptance
    assert cal.rms_model_px < hinge.rms_model_px == pytest.approx(
        cal.acceptance["measured"]["model_px"], abs=1e-3)
    # What the arm does at an elevation, as the two models differ there.
    bare = mm.RigModel(**{**cal.model.__dict__, "arm_correction": None})

    def turn_of(el):
        return cal.model.world_from_camera(0.0, el) @ np.linalg.inv(bare.world_from_camera(0.0, el))

    for el, at in ((0.0, 25.0), (80.0, 65.0)):            # held beyond the ends
        assert np.allclose(turn_of(el), turn_of(at), atol=1e-9)
    assert not np.allclose(turn_of(25.0), turn_of(65.0), atol=1e-2)
    # With nothing held out nobody tested the table, and it is not carried.
    blind = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False, holdout_every=0)
    assert blind.terms == hinge.terms and blind.model.arm_correction is None
    assert not blind.accepted


def slipped_sweep(slip_deg, after, play_deg=0.0, arm=bent_arm, gate=mm.RigGate()):
    """The server's `full` sweep - six rings, then one repeat on each - with
    the camera turned `slip_deg` in its holder after the first `after` rings,
    and up to `play_deg` off in each repeat. Returns the solve, the tiles where
    they are, and the rig as it stands after the slip."""
    truth, rng = rig_truth(arm=arm), np.random.default_rng(3)

    def turned(rig, rvec_deg):
        return {**rig, "X_r": mm._log(mm._exp(np.asarray(rig["X_r"]))
                                      @ mm._exp(np.radians(rvec_deg)))}

    now = turned(truth, [0.0, slip_deg, 0.0])
    world = rig_world(np.random.default_rng(90), n=7)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    azs, els = np.arange(0, 360, 60), (25, 33, 41, 49, 57, 65)
    parts = [(truth if k < after else now, azs, (el,)) for k, el in enumerate(els)]
    parts += [(turned(now, rng.uniform(-play_deg, play_deg, 3)), azs[1:2], (el,)) for el in els]
    frames, angles = [], {}
    for seed, (rig, part, rings) in enumerate(parts):
        more, theirs = rig_photos(rig, world, part, rings, 0.3, cfg, seed=seed)
        for f in more:
            name = f"{len(frames):03d}"
            angles[name] = theirs[f.name]
            frames.append(dataclasses.replace(f, name=name))
    return mm.calibrate_rig(frames, angles, INTR, cfg, gate=gate), world, now


@pytest.mark.parametrize("slip_deg, arm", [(0.2, None), (2.0, None), (2.0, bent_arm)])
def test_a_ring_from_before_a_slip_is_not_taken_for_the_arms_shape(slip_deg, arm):
    """The camera slips in its holder after the first ring; the other five and
    all the repeats show it where it is now. Six photographs against one say
    otherwise at that ring, and an entry of the table of its own would hold the
    camera where it no longer is. (Found in review: 1.8 mm at 2 degrees, with
    the held-out photographs predicted to a pixel. The half degree the AZ
    encoder is off hid that one hinge explains the repeat far better.) The
    smaller slip is under what counts as a ring that moved."""
    cal, world, now = slipped_sweep(slip_deg, after=1, arm=arm)
    at_25 = cal.repeatability["rings"]["25"]
    assert (at_25["object_rms_mm"] > mm.RigGate().repeat_mm) == (slip_deg > 1.0)
    assert at_25["moved"] and cal.repeatability["kept"] == {"25": "repeat"}
    assert cal.rings["25"]["used"] == 1 and len(cal.excluded) == 6
    assert any("25 degrees does not repeat" in w for w in cal.warnings)
    assert cal.accepted and pose_errors(cal.model, cal, world, now, (25.0, 29.0, 45.0)) < 0.15


def test_the_correction_has_the_arm_where_it_was_last_seen():
    """The camera slips after five of the six rings. What came after leaves the
    hinge no second full ring, so the machine is fitted as the sweep was; but
    the table's entry at a ring is that ring's own, and the repeats have them
    all in the new place. (Found in review: the whole slip at every one of the
    five, with the calibration accepted.)"""
    cal, world, now = slipped_sweep(0.5, after=5)
    assert cal.repeatability["kept"] == dict.fromkeys(("25", "33", "41", "49", "57"), "first")
    assert cal.accepted and cal.terms[-1] == "arm_correction"
    assert [r["used"] for r in cal.rings.values()] == [1, 1, 1, 1, 1, 7]
    assert pose_errors(cal.model, cal, world, now, (25.0, 41.0, 53.0, 65.0)) < 0.2
    bare = dataclasses.replace(cal.model, arm_correction=None)
    assert pose_errors(bare, cal, world, now, (25.0, 41.0, 53.0, 65.0)) > 1.0
    assert any("25 degrees does not repeat" in w and "correction there is fitted on them" in w
               for w in cal.warnings)
    # One photograph to an entry, and nothing held out against it: said.
    assert any("correction at 25 degrees rests on 1 photograph(s)" in w for w in cal.warnings)


def test_a_slip_at_the_limit_is_put_right_at_all_its_rings():
    """The camera slips after two rings, by what the limit for a repeat is: one
    ring lands just over it and the other just under. The factor of two is out
    of reach here (play can do that), so only the limit tells that there was a
    slip - and it was in both. (Found in review: the ring under the limit kept
    its old entry, 0.96 mm, and no warning named it.)"""
    cal, _, _ = slipped_sweep(0.27, after=2, play_deg=0.02)
    over, under = (cal.repeatability["rings"][k]["object_rms_mm"] for k in ("25", "33"))
    assert over > under > 1.5
    between = mm.RigGate(repeat_mm=(over + under) / 2.0, seating_gain=0.1)
    cal, world, now = slipped_sweep(0.27, after=2, play_deg=0.02, gate=between)
    assert cal.repeatability["kept"] == {"25": "first", "33": "first"}
    assert [r["used"] for r in cal.rings.values()] == [1, 1, 7, 7, 7, 7]
    for ring in ("25", "33"):
        assert any(f"{ring} degrees does not repeat" in w for w in cal.warnings)
        assert pose_errors(cal.model, cal, world, now, (float(ring),)) < 0.3


def test_a_slip_does_not_cost_the_other_rings_their_photographs():
    """The camera slips after the first ring, and every repeat has some play of
    its own. One photograph is easier for a hinge to fit than six, so a search
    over the rings one by one put sound ones on their single repeat too, play
    and all. (Found in review: 0.7 mm here at two rings that had not moved.)"""
    cal, world, now = slipped_sweep(2.0, after=1, play_deg=0.12)
    rings = cal.repeatability["rings"]
    assert sum(r["object_rms_mm"] > 0.25 * mm.RigGate().repeat_mm for r in rings.values()) >= 4
    assert cal.repeatability["kept"] == {"25": "repeat"}
    assert [r["used"] for r in cal.rings.values()] == [1, 7, 7, 7, 7, 7]
    assert sum("does not repeat" in w for w in cal.warnings) == 1
    assert cal.accepted and pose_errors(cal.model, cal, world, now, (33.0, 41.0, 65.0)) < 0.5


def test_a_photographs_own_pose_does_not_stall_on_the_way_from_the_given_camera():
    """A focal length given 5 % short leaves every photograph's starting pose
    pixels away from the one under the focal length found. Some stayed there:
    with a pose each, the photographs fitted four times worse than with one
    mount for a whole ring, which cannot be - and the repeats, the machine and
    the held-out photographs are all measured against those poses."""
    world = rig_world(np.random.default_rng(90))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, angles = rig_photos(rig_truth(harmonics=False), world, np.arange(0, 360, 60),
                                (25, 45, 65), 0.3, cfg, seed=1)
    short = mm.Intrinsics(0.95 * INTR.fx, 0.95 * INTR.fy, INTR.cx, INTR.cy)
    cal = mm.calibrate_rig(frames, angles, short, cfg, az_harmonics=False, estimate=("f",))
    assert cal.rms_free_px < cal.rms_rings_px < 0.5


def test_a_correction_does_not_make_a_slipped_camera_a_machine():
    """The camera turned 4 degrees in its holder half way through the rings. A
    table with an entry at every ring fits that as well as it fits a bending
    arm; the gate sees the machine without it, and refuses."""
    truth = rig_truth(harmonics=False)
    slipped = {**truth, "X_r": mm._log(mm._exp(np.asarray(truth["X_r"]))
                                       @ mm._exp(np.radians([0.0, 4.0, 0.0])))}
    world = rig_world(np.random.default_rng(90))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    azs = np.arange(0, 360, 60)
    frames, angles = rig_photos(truth, world, azs, (25, 33, 41), 0.3, cfg)
    late, theirs = rig_photos(slipped, world, azs, (49, 57, 65), 0.3, cfg, seed=1)
    for f in late:
        new = f"late{f.name}"
        angles[new] = theirs[f.name]
        frames.append(dataclasses.replace(f, name=new))
    cal = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False)
    assert "arm_correction" in cal.terms and cal.rms_model_px < 2.0      # it does fit
    assert not cal.accepted, cal.acceptance["measured"]


def test_photographs_that_cannot_determine_the_rig_are_refused_with_the_reason():
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(92))
    cfg = mm.MapConfig(groups=(PLATFORM,))
    # One elevation ring: the arm's axis and the camera's mount are one thing.
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 30), (45,), 0.3, cfg)
    with pytest.raises(ValueError, match="one elevation .45 degrees."):
        mm.calibrate_rig(frames, angles, INTR, cfg)
    # 44 and 46 degrees are still one ring.
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 60), (44, 46), 0.3, cfg)
    with pytest.raises(ValueError, match="one elevation"):
        mm.calibrate_rig(frames, angles, INTR, cfg)
    # 47 and 48 degrees too, though they round to different 5-degree bins
    # (found in review: they passed as two rings 5 degrees apart, and the
    # table axis came back 0.6 mm off with nothing said).
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 60), (47, 48), 0.3, cfg)
    with pytest.raises(ValueError, match="one elevation"):
        mm.calibrate_rig(frames, angles, INTR, cfg)
    # Ten photographs at one elevation and a single one at another: one ring
    # and a stray (found in review: it passed, the stray was the held-out
    # photograph, and every rung of the ladder was trained on one ring).
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 36), (30,), 0.3, cfg)
    more, extra = rig_photos(truth, world, (100.0,), (60,), 0.3, cfg, seed=1)
    more[0].name = "stray"
    with pytest.raises(ValueError, match="too few to count at: 60 deg .1."):
        mm.calibrate_rig(frames + more, {**angles, "stray": extra["v000"]}, INTR, cfg)
    # A narrow fan of azimuths: the table's axis is not there to be found.
    frames, angles = rig_photos(truth, world, (0.0, 6.0, 12.0), (25, 45, 65), 0.3, cfg)
    with pytest.raises(ValueError, match="12 degrees of azimuth"):
        mm.calibrate_rig(frames, angles, INTR, cfg)
    # Harmonics demanded from three azimuths: four numbers fitted to three
    # points of the circle would fit anything.
    frames, angles = rig_photos(truth, world, (0.0, 90.0, 180.0), (30, 47, 63), 0.3, cfg)
    with pytest.raises(ValueError, match="harmonics were asked for"):
        mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=True)
    with pytest.raises(ValueError, match="not a number"):
        mm.calibrate_rig(frames, {**angles, "v000": (float("nan"), 30.0)}, INTR, cfg)
    # Too few photographs, and photographs nobody wrote angles down for.
    frames, angles = rig_photos(truth, world, (0.0, 120.0, 240.0), (30, 60), 0.3, cfg)
    with pytest.raises(ValueError, match="at least eight"):
        mm.calibrate_rig(frames, angles, INTR, cfg)
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 45), (30, 60), 0.3, cfg)
    with pytest.raises(ValueError, match="at least eight"):
        mm.calibrate_rig(frames, {k: v for k, v in list(angles.items())[:5]}, INTR, cfg)
    # A third of a turn at two elevations is enough to solve — and is said to
    # be thin: the answer comes with warnings, not silently.
    frames, angles = rig_photos(truth, world, np.arange(0, 121, 20), (30, 60), 0.3, cfg)
    thin = mm.calibrate_rig(frames, angles, INTR, cfg)
    assert any("not a full turn" in w for w in thin.warnings)
    assert not any("rings span only" in w for w in thin.warnings)         # 30 degrees is a lever
    # Rings 8 degrees apart are two rings — and the report says how little
    # that lever is, and what the held-out check then cannot see.
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 45), (40, 48), 0.3, cfg)
    close = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False)
    assert any("rings span only 8 degrees" in w and "outside it" in w for w in close.warnings)
    assert set(close.holdout["rings"]) == {"40", "48"}
    assert "az_harmonics" not in thin.terms and thin.model.az_encoder_correction is None
    assert not any("az_harmonics" in r["terms"] for r in thin.ladder)      # not even tried


def test_cli_rig_and_predict(rendered_rig, tmp_path):
    """`rig` refuses the turntable pass (one elevation) with the reason, and
    `predict` turns a saved model and two angles into a pose."""
    root, plat, room, cam_pose = rendered_rig
    angles = tmp_path / "poses.csv"
    angles.write_text("image,az,el\n" + "".join(f"t{k:02d}.png,{36.0 * k},45\n"
                                                 for k in range(10)))
    assert cli.read_pose_angles(angles)["t03.png"] == (108.0, 45.0)
    bad = {"list.json": "[[0, 30]]", "nan.csv": "a.png,nan,30", "empty.csv": "image,az",
           "twice.csv": "x/a.png,0,30" + chr(10) + "y/a.png,10,30", "short.json": '{"a.png": [1]}'}
    for name, content in bad.items():
        (tmp_path / name).write_text(content)
        with pytest.raises(cli.Refused):
            cli.read_pose_angles(tmp_path / name)
    (tmp_path / "ok.json").write_text('{"sub/a.png": [10, 30.5]}')
    assert cli.read_pose_angles(tmp_path / "ok.json") == {"a.png": (10.0, 30.5)}
    code, text = run_cli("rig", root / "turn", "--angles", angles,
                         "--intrinsics", root / "camera.json", "--out", tmp_path / "rig.json")
    assert code == 1 and "no rig: the photographs are at one elevation (45 degrees)" in text
    assert not (tmp_path / "rig.json").exists()
    assert run_cli("rig", root / "turn", "--angles", tmp_path / "none.csv",
                   "--intrinsics", root / "camera.json")[0] == 2
    assert run_cli("rig", root / "turn", "--angles", angles)[0] == 2        # no camera at all

    truth = rig_truth()
    model = mm.RigModel(
        calib_extrinsic={"rvec": list(truth["X_r"]), "t": list(truth["X_t"])},
        calib_map_world={"rvec": [0.0, 0.0, 0.3], "t": [1.0, 2.0, -20.0]},
        turntable_axis=(3.0, 0.0), el_encoder_scale=1.012, camera_fx=1400.0, camera_fy=1400.0,
        camera_cx=960.0, camera_cy=540.0)
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"model": model.to_json(), "frames": 0}))
    code, text = run_cli("predict", path, "--az", 120, "--el", 45, "--json")
    got = json.loads(text)
    R, t = model.camera_from_map(120.0, 45.0)
    assert code == 0 and np.allclose(got["R_map_to_camera"], R, atol=1e-7)
    assert np.allclose(got["t_map_to_camera_mm"], t, atol=1e-3)
    assert np.allclose(got["T_world_from_camera"], model.world_from_camera(120.0, 45.0),
                       atol=1e-7)
    code, text = run_cli("predict", path, "--az", 120, "--el", 45)
    assert code == 0 and "from the angles alone" in text
    assert run_cli("predict", tmp_path / "nothing.json", "--az", 0, "--el", 0)[0] == 2


def test_cli_rig_end_to_end_on_rendered_photographs(tmp_path):
    """The whole `rig` command on pixels: sixteen rendered photographs of the
    empty platform from a true machine (two elevations, eight azimuths), the
    angles its encoders would have reported in a CSV, a camera file. Then
    `predict` on what it wrote."""
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(93), n=5)
    photos = tmp_path / "empty"
    photos.mkdir()
    lines = ["image,az,el"]
    for i, (el, az) in enumerate((e, a) for e in (32.0, 58.0) for a in np.arange(0, 360, 45.0)):
        R, t = rig_camera_at(truth, az, el)
        cv2.imwrite(str(photos / f"v{i:02d}.png"),
                    render([(PLATFORM, world)], R, t, RIG_INTR, RIG_SIZE, seed=i))
        lines.append(f"v{i:02d}.png,{az},{el}")
    (tmp_path / "poses.csv").write_text(chr(10).join(lines) + chr(10))
    camera_json(tmp_path / "camera.json", RIG_INTR, RIG_SIZE)
    rig_json, map_json = tmp_path / "rig.json", tmp_path / "map.json"
    kept = tmp_path / "detections.json"
    code, text = run_cli("rig", photos, "--angles", tmp_path / "poses.csv",
                         "--intrinsics", tmp_path / "camera.json", "--out", rig_json,
                         "--map-out", map_json, "--save-detections", kept)
    assert code == 0, text
    assert "ACCEPTED: the result passes the gate" in text
    assert "16 of 16 images have encoder angles" in text
    assert "rig solved from 16 images" in text and "what each term buys" in text
    assert "elevation  32 deg" in text and "elevation  58 deg" in text
    report = json.loads(rig_json.read_text())
    model = report["model"]
    assert model["schema"] == "orbiter.rigmodel" and model["group"] == "platform"
    assert report["terms"] == ["axis", "rocker", "el_scale"]
    assert model["turntable_axis"][0] == pytest.approx(3.0, abs=1.0)
    assert model["el_encoder_scale"] == pytest.approx(1.012, abs=3e-3)
    assert math.degrees(model["rocker_correction"]["rvec"][0]) == pytest.approx(0.5, abs=0.2)
    assert model["az_encoder_correction"] is None
    assert report["holdout"]["overall"]["n"] == 4
    assert set(report["holdout"]["rings"]) == {"32", "58"}
    assert report["holdout"]["overall"]["pos_rms_mm"] < 1.0
    assert report["holdout"]["overall"]["rot_rms_deg"] < 0.1
    assert report["rms_model_px"] < 1.0
    # The map written with it is the platform's, and reads back.
    m = mm.MarkerMap.load(map_json)
    assert m.name == "platform" and len(m.poses) == 5 and "rig_rms_px" in m.summary
    assert tag_errors(m, world)[0].max() < 1.0
    # A pose at angles nobody photographed, from the file, against the true machine.
    code, text = run_cli("predict", rig_json, "--az", 100, "--el", 45, "--json")
    got = json.loads(text)
    Rt, tt = rig_camera_at(truth, 100.0, 45.0)
    Rg, tg = world[m.reference]
    Rt, tt = Rt @ Rg, Rt @ tg + tt
    assert code == 0
    assert np.linalg.norm(np.array(got["camera_centre_mm"]) + Rt.T @ tt) < 1.5
    assert mm._angle_deg(np.array(got["R_map_to_camera"]), Rt) < 0.15

    # The run again without its images: the detections file carries what they
    # showed and the angles, and gives the same machine.
    assert kept.stat().st_size < 100_000                 # 16 photographs' worth
    code, text = run_cli("rig", kept, "--intrinsics", tmp_path / "camera.json",
                         "--out", tmp_path / "again.json")
    assert code == 0 and "16 images, as detected earlier" in text, text
    again = json.loads((tmp_path / "again.json").read_text())
    assert again["accepted"] is True and again["terms"] == report["terms"]
    assert again["model"]["turntable_axis"][0] == pytest.approx(model["turntable_axis"][0],
                                                                 abs=0.05)
    assert again["model"]["el_encoder_scale"] == pytest.approx(model["el_encoder_scale"],
                                                               abs=2e-4)
    assert np.allclose(again["model"]["calib_extrinsic"]["t"], model["calib_extrinsic"]["t"],
                       atol=0.1)
    (tmp_path / "bare.json").write_text('{"schema": "orbiter.markermap"}')
    assert run_cli("rig", tmp_path / "bare.json", "--intrinsics", tmp_path / "camera.json")[0] == 2
    # A model the solve did not accept gives no poses.
    report["accepted"] = False
    report["acceptance"] = {"ok": False, "reasons": ["the EL encoder scale came out 0.450"]}
    (tmp_path / "refused.json").write_text(json.dumps(report))
    assert run_cli("predict", tmp_path / "refused.json", "--az", 100, "--el", 45)[0] == 2
    (tmp_path / "list.json").write_text("[1, 2]")
    assert run_cli("predict", tmp_path / "list.json", "--az", 100, "--el", 45)[0] == 2
    with pytest.raises(cli.Refused, match="did not accept.*0.450"):
        cli._load_rig(tmp_path / "refused.json")


# ── detections without the images, the camera's bounds, the gate ──────────

def test_detections_are_kept_without_the_images():
    """`frames_to_json` keeps what the images showed where the sensor recorded
    it; `frames_from_json` gives the frames back under any camera."""
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(93), n=5)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, _ = rig_photos(truth, world, np.arange(0, 360, 90), (35, 60), 0.2, cfg)
    doc = json.loads(json.dumps(mm.frames_to_json(frames, INTR)))
    assert doc["schema"] == "orbiter.detections" and len(doc["frames"]) == 8
    back = mm.frames_from_json(doc, INTR, cfg)
    for a, b in zip(frames, back):
        assert (a.name, a.size, a.ids()) == (b.name, b.size, b.ids())
        for x, y in zip(a.tags, b.tags):
            assert np.abs(x.uv - y.uv).max() < 0.006           # kept to a hundredth of a pixel
            assert np.abs(x.local - y.local).max() < 1e-4
            assert np.array_equal(x.weights, y.weights) and len(y.cands) == 2
            assert (x.n_markers, x.n_chess) == (y.n_markers, y.n_chess)
    # Under another camera they are what `reproject_frames` makes of the frames.
    other = mm.Intrinsics(1300.0, 1310.0, 950.0, 545.0, (-0.05, 0.02, 0.0, 0.0, 0.0))
    for a, b in zip(mm.frames_from_json(doc, other, cfg),
                    mm.reproject_frames(frames, INTR, other, cfg)):
        assert a.ids() == b.ids()
        for x, y in zip(a.tags, b.tags):
            assert np.abs(x.uv - y.uv).max() < 0.01
    # A group the config does not have is left out; another file is refused.
    assert all(not f.tags for f in mm.frames_from_json(doc, INTR, mm.MapConfig(groups=(ROOM,))))
    with pytest.raises(ValueError, match="not a detections file"):
        mm.frames_from_json({"schema": "orbiter.markermap"}, INTR, cfg)


def test_an_estimated_camera_stays_a_camera(monkeypatch):
    """Every estimated camera number has a box (`_camera_bounds`). A number
    the data pushes onto its box is reported, and a rig solved with such a
    camera is refused — whatever the photographs then fit to."""
    box = mm._camera_bounds((4080, 3060), 2711.0, 1.0, 2039.5, 1529.5, 0.0, 0.0)
    assert box["cx"] == pytest.approx((1428.0, 2652.0))      # the centre +- 15 % of the width
    assert box["cy"] == pytest.approx((1071.0, 1989.0))
    assert box["f"] == pytest.approx((1355.5, 5422.0)) and box["r"] == pytest.approx((0.95, 1.05))
    # A start outside its box widens the box just enough to hold it.
    assert mm._camera_bounds((4080, 3060), 2711.0, 1.0, 3000.0, 1529.5, 0.0, 0.0)["cx"] \
        == pytest.approx((1428.0, 3001.0))

    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(93), n=5)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 45), (32, 58), 0.2, cfg)
    short = mm.Intrinsics(1330.0, 1330.0, 960.0, 540.0)       # the true lens is 1400
    seen = mm.reproject_frames(frames, INTR, short, cfg)
    free = mm.calibrate_rig(seen, angles, short, cfg, az_harmonics=False, estimate=("f",))
    assert free.accepted and free.camera_fit.at_bound == ()
    assert free.model.camera_fx == pytest.approx(1400.0, rel=0.003)
    assert free.acceptance["measured"]["camera_at_bound"] == []

    monkeypatch.setattr(mm, "_CAM_FOCAL_BOUND", 1.02)        # a box the true lens is outside
    held = mm.calibrate_rig(seen, angles, short, cfg, az_harmonics=False, estimate=("f",))
    assert held.model.camera_fx == pytest.approx(1330.0 * 1.02, rel=1e-3)
    assert held.camera_fit.at_bound == ("fx",)
    assert not held.accepted
    assert "limit of what a camera can be" in " ".join(held.acceptance["reasons"])
    assert any("ended on the limit" in w for w in held.warnings)
    # The free-pose refinement obeys the same box — drawn round the camera it
    # was given, not round wherever its last round ended — and says so.
    _res, intr, _frames, _cfg, fit = mm.solve_group(seen, short, cfg, group="platform",
                                                    estimate=("f", "c", "k"))
    assert intr.fx <= 1330.0 * 1.02 + 1e-6 and "fx" in fit.at_bound
    assert json.loads(json.dumps(fit.to_json()))["at_bound"] == list(fit.at_bound)


def test_a_far_focal_length_starts_from_what_the_tiles_show():
    """A focal length to be estimated that is a quarter off: the solve starts
    from the one the tilted tiles show instead, says so, and finds the lens."""
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(93), n=5)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 45), (32, 58), 0.2, cfg)
    far = mm.Intrinsics(1750.0, 1750.0, 960.0, 540.0)
    seen = mm.reproject_frames(frames, INTR, far, cfg)
    cal = mm.calibrate_rig(seen, angles, far, cfg, az_harmonics=False, estimate=("f", "c", "k"))
    assert cal.accepted and cal.model.camera_fx == pytest.approx(1400.0, rel=0.005)
    assert any("far from what the tilted tiles themselves show" in w for w in cal.warnings)
    # Given, not estimated, it is taken as it is — right or wrong.
    given = mm.calibrate_rig(seen, angles, far, cfg, az_harmonics=False)
    assert given.model.camera_fx == 1750.0
    assert not any("tilted tiles" in w for w in given.warnings)


def test_a_rig_nobody_tested_is_not_accepted():
    """With nothing held out the fit agrees with the photographs it was made
    from and with nothing else: the machine comes back, and the gate still
    says no."""
    truth = rig_truth(harmonics=False)
    world = rig_world(np.random.default_rng(93), n=5)
    cfg = mm.MapConfig(groups=(PLATFORM,))
    frames, angles = rig_photos(truth, world, np.arange(0, 360, 45), (32, 58), 0.2, cfg)
    cal = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False, holdout_every=0)
    assert cal.holdout == {} and cal.ladder == []
    assert cal.model.el_encoder_scale == pytest.approx(1.012, abs=1e-3)
    assert not cal.accepted and len(cal.acceptance["reasons"]) == 1
    assert "no photograph was held out" in cal.acceptance["reasons"][0]
    assert cal.acceptance["measured"]["holdout_px"] is None
    assert all(math.isfinite(v) for v in cal.sigma.values()) and cal.sigma
    json.dumps(cal.to_json(), allow_nan=False)             # nothing infinite in the report
    tested = mm.calibrate_rig(frames, angles, INTR, cfg, az_harmonics=False)
    assert tested.accepted and tested.holdout["overall"]["n"] == 4


# ── the first real run, kept as detections ────────────────────────────────
#
# 2026-11-15, the rig's first calibration run: 40 photographs (4080x3060, a
# phone's main camera, focus and exposure locked) of the empty platform with
# its seven tiles — rings of twelve stops at 25, 45 and 65 degrees, then four
# stops again (036 = 000, 037 = 015, 038 = 030, 039 = 009). The photographs are
# 190 MB; what they showed is 170 kB (`frames_to_json`), with the encoder
# angles of every photograph.
#
# What the run holds, and what these tests pin down:
#
#   * the table and the camera are sound — with a camera mount of its own per
#     ring, every ring fits to 1.5 px and its stops agree to 0.2 mm;
#   * the arm did not come back: both repeats at 25 degrees landed 24 mm at
#     the platform (4.1 degrees) from their first visits — a turn ACROSS the
#     elevation axis, which the elevation encoder cannot see. The 45-degree
#     repeat is 3.7 mm off, the 65-degree one 0.5 mm;
#   * one hinge through all three rings as first photographed fits to 75 px
#     and predicts held-out photographs 20 mm and 4 degrees wrong — refused;
#   * with the 25-degree ring taken from its two repeats, one hinge fits to
#     14 px and predicts held-out photographs to 1.5 mm and 0.40 degrees;
#   * with the arm corrected by elevation on top of that, 1.7 px, and 0.7 mm
#     and 0.16 degrees.

REAL_RUN = Path(mm.__file__).parent / "testdata" / "rig_20261115_detections.json"


def real_run(focal: float = 2711.0):
    """The run's frames, angles, starting camera (the focal length its EXIF
    states, the image centre) and config."""
    doc = json.loads(REAL_RUN.read_text(encoding="utf-8"))
    cfg = mm.MapConfig(groups=(mm.PLATFORM,))
    start = mm.Intrinsics(focal, focal, 2039.5, 1529.5)
    angles = {name: (float(az), float(el)) for name, (az, el) in doc["angles"].items()}
    return mm.frames_from_json(doc, start, cfg), angles, start, cfg


@pytest.fixture(scope="module")
def first_real_run():
    frames, angles, start, cfg = real_run()
    return mm.calibrate_rig(frames, angles, start, cfg, estimate=("f", "c", "k"))


def test_the_first_real_run_finds_the_camera_and_a_table_that_is_sound(first_real_run):
    cal = first_real_run
    m = cal.model
    # The lens: 2773 px (its EXIF says 2711), the principal point 18 px right
    # of and 12 px above the image centre, a little pincushion.
    assert m.camera_fx == pytest.approx(2773.0, rel=0.005) and m.camera_fy == m.camera_fx
    assert m.camera_cx == pytest.approx(2057.5, abs=8.0)
    assert m.camera_cy == pytest.approx(1517.7, abs=8.0)
    assert m.camera_distortion[0] == pytest.approx(0.071, abs=0.01)
    assert m.camera_distortion[1] == pytest.approx(-0.106, abs=0.03)
    fit = cal.camera_fit
    assert fit.estimated == ("f", "c", "k") and fit.at_bound == ()
    assert fit.sigma["fx"] < 2.0 and fit.sigma["cx"] < 2.0 and fit.sigma["cy"] < 1.0
    assert cal.conditioning["free_poses"]["fx"] < 2.0        # free poses pin it as well
    # Seven tiles, every ring to a pixel and a half with a mount of its own.
    assert cal.map.ids() == [f"P{k}" for k in range(1, 8)]
    assert cal.rms_free_px < 1.3 and cal.rms_rings_px < 1.8
    assert set(cal.rings) == {"25", "45", "65"}
    for ring in cal.rings.values():
        assert ring["ring_px"] < 1.8 and ring["scatter_mm"] < 0.35
    assert [cal.rings[k]["photos"] for k in ("25", "45", "65")] == [14, 13, 13]
    json.dumps(cal.to_json(), allow_nan=False)               # the report is plain JSON


def test_the_first_real_run_says_the_arm_did_not_come_back(first_real_run):
    again = first_real_run.repeatability
    assert [(s["image"], s["first"]) for s in again["stops"]] == [
        ("036.jpg", "000.jpg"), ("037.jpg", "015.jpg"), ("038.jpg", "030.jpg"),
        ("039.jpg", "009.jpg")]
    low, mid, high = (again["rings"][k] for k in ("25", "45", "65"))
    # 25 degrees: 24.5 mm at the platform, the camera 14.7 mm and 4.1 degrees —
    # across the elevation axis (4.06 degrees) far more than about it (0.54).
    assert low["n"] == 2 and low["moved"]
    assert low["object_rms_mm"] == pytest.approx(24.5, abs=1.5)
    assert low["pos_rms_mm"] == pytest.approx(14.7, abs=1.5)
    assert low["rot_rms_deg"] == pytest.approx(4.09, abs=0.25)
    assert low["across_deg"] > 5.0 * low["about_elevation_axis_deg"]
    # ...and the two repeats agree with each other: a seating, not noise.
    a, b = (s for s in again["stops"] if s["ring"] == 25)
    assert np.linalg.norm(np.subtract(a["turn_deg"], b["turn_deg"])) < 0.3
    assert np.linalg.norm(np.subtract(a["shift_mm"], b["shift_mm"])) < 2.0
    assert abs(a["turn_deg"][2]) > 3.5                       # about the table's axis: sideways
    # 45 degrees: 3.7 mm, also over what stops of a ring differ by; 65: at rest.
    assert mid["moved"] and mid["object_rms_mm"] == pytest.approx(3.7, abs=0.8)
    assert not high["moved"] and high["object_rms_mm"] < 1.0
    # Where the arm had been before each visit: 000 opened the run, 036 came
    # from the 65-degree ring.
    first = again["stops"][0]["came_from_el"]
    assert first[0] is None and first[1] == pytest.approx(65.0, abs=0.5)
    # One hinge was tried on each seating; the repeats' is the one it explains.
    tried = {tuple(sorted(s["fitted_on"].items())): s["reproj_px"] for s in again["seatings"]}
    as_swept = tried[(("25", "first"), ("45", "first"))]
    on_repeats = tried[(("25", "repeat"), ("45", "first"))]
    assert as_swept > 60.0 and on_repeats < 20.0
    assert again["kept"] == {"25": "repeat", "45": "first"}
    cal = first_real_run
    assert set(cal.excluded) == {f"{k:03d}.jpg" for k in range(12)} | {"037.jpg"}
    assert cal.rings["25"]["used"] == 2 and cal.rings["25"]["excluded_px"] > 100.0
    assert any("25 degrees does not repeat" in w and "across the elevation axis" in w
               for w in cal.warnings)


def test_the_first_real_run_gives_a_machine_the_gate_accepts(first_real_run):
    cal = first_real_run
    m = cal.model
    assert cal.accepted and cal.acceptance["reasons"] == []
    assert cal.frames == 27
    assert cal.terms == ("axis", "rocker", "el_scale", "az_harmonics", "arm_correction")
    # The machine: the table axis in the arm's plane, the elevation axis 1.1
    # degrees out of level, the EL encoder 1.5 % long, the camera 402 mm out.
    assert m.turntable_axis[0] == pytest.approx(-0.4, abs=2.0)
    assert math.degrees(m.rocker_correction["rvec"][0]) == pytest.approx(-1.06, abs=0.6)
    assert m.el_encoder_scale == pytest.approx(1.0146, abs=0.006)
    assert np.allclose(m.calib_extrinsic["t"], [402.5, 15.3, 16.7], atol=4.0)
    # Formal: +-0.05 degrees and +-0.0018. They know the corner noise only.
    assert cal.sigma["rocker_tilt_deg"] < 0.15 and cal.sigma["el_encoder_scale"] < 0.005
    # The machine alone, one hinge: 14.0 px against 1.5 px with a mount per
    # ring, and held out 1.5 mm and 0.40 degrees.
    got, limits = cal.acceptance["measured"], cal.acceptance["limits"]
    assert got["model_px"] == pytest.approx(14.0, abs=2.5)
    assert got["holdout_px"] == pytest.approx(14.2, abs=3.0)
    assert got["holdout_pos_mm"] == pytest.approx(1.5, abs=1.0)
    assert got["holdout_rot_deg"] == pytest.approx(0.40, abs=0.25)
    # With the arm corrected at every ring: 1.9 px, 0.69 mm, 0.16 degrees. The
    # 25-degree ring has its two repeats only, and an entry all the same: under
    # the one at 45 they were 15 px off, which the bare machine has at 3. The
    # ring at 45 had moved too, by 3.7 mm: the machine is fitted on its first
    # visits, the entry on the repeat, which shows the arm as it was last.
    assert m.arm_correction["el_deg"] == pytest.approx([24.9, 44.9, 65.0], abs=0.1)
    o = cal.holdout["overall"]
    assert o["n"] == 6 and set(cal.holdout["rings"]) == {"45", "65"}
    assert o["reproj_px"] < 3.5 and o["pos_rms_mm"] < 1.2 and o["rot_rms_deg"] < 0.3
    assert all(cal.rings[k]["model_px"] < 2.5 for k in ("25", "45", "65"))
    assert cal.rings["45"]["used"] == 1 and 10.0 < cal.rings["45"]["excluded_px"] < 30.0
    # The gate's own account: well inside every limit.
    assert got["model_deg"] < 0.4 < limits["predict_deg"] == 0.6
    assert got["holdout_rot_deg"] < limits["holdout_rot_deg"] == 1.5
    assert got["holdout_pos_mm"] < 0.5 * limits["holdout_pos_mm"]
    assert limits["holdout_pos_mm"] == pytest.approx(0.025 * got["camera_distance_mm"], abs=0.01)
    # The AZ encoder's first harmonic, half a degree. On the bare machine it is
    # worth 4 % of the held-out error, with the arm corrected more than half.
    assert math.hypot(*m.az_encoder_correction[:2]) == pytest.approx(0.48, abs=0.1)
    px = {tuple(r["terms"]): r["reproj_px"] for r in cal.ladder}
    hinge = ("axis", "rocker", "el_scale")
    assert px[(*hinge, "az_harmonics")] > 0.95 * px[hinge]
    assert px[(*hinge, "az_harmonics", "arm_correction")] < 0.5 * px[(*hinge, "arm_correction")]


def test_the_first_real_run_as_first_solved_is_refused():
    """What the first solve had: the sweep, every photograph in one fit.
    Without the repeats nothing can say the first ring sat differently; the
    gate still refuses the result, on the held-out photographs."""
    frames, angles, start, cfg = real_run()
    cal = mm.calibrate_rig(frames[:36], angles, start, cfg, estimate=("f", "c", "k"))
    assert cal.repeatability is None and cal.excluded == {} and cal.frames == 36
    assert not cal.accepted
    reasons = " ".join(cal.acceptance["reasons"])
    assert "does not describe how this rig moves" in reasons and "held out" in reasons
    got = cal.acceptance["measured"]
    assert got["model_px"] > 50.0 and got["holdout_px"] > 50.0
    assert got["holdout_pos_mm"] > 10.0 and got["holdout_rot_deg"] > 2.5
    # A table of corrections fits the slip well, which is why the gate does not
    # look at it.
    assert "arm_correction" in cal.terms and cal.rms_model_px < 5.0
    # The camera is none the worse for it: it comes from the rings, not the hinge.
    assert cal.model.camera_fx == pytest.approx(2773.0, rel=0.005)
    assert cal.camera_fit.at_bound == () and cal.rms_rings_px < 1.8
