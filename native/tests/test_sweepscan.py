"""A scan with sweeps: the stops' pose correction (`sweepstops`), the merge
with COLMAP (`sweepmerge`) and `orbiter-sweep` on a server scan directory."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from orbiter_native import sweep as sw
from orbiter_native import sweepmerge as smg
from orbiter_native import sweepstops as sst
from markermap import core as mm

from test_sweep import CAM, _model, _rig_log, _true_plane


# ── the correction ──────────────────────────────────────────────────────────

def _true_offset(az):
    """A smooth machine error along a ring: what the tiles see that the model does not."""
    a = math.radians(az)
    return (np.array([0.002 * math.sin(a), 0.0015 * math.cos(a), 0.001 * math.sin(2 * a)]),
            np.array([0.6 * math.cos(a), 0.4 * math.sin(a), 0.2 + 0.1 * math.cos(2 * a)]))


def _truth(model, az, el):
    R_m, t_m = model.camera_from_map(az, el)
    rv, tc = _true_offset(az)
    Rc = mm._exp(rv)
    return Rc @ R_m, Rc @ t_m + tc, R_m, t_m


def _stops(model, el=35.0, step=22.5, start=0.0):
    out = []
    for k in range(int(round(360 / step))):
        az = start + k * step
        R_t, t_t, R_m, t_m = _truth(model, az, el + 0.05)
        out.append(sst.Stop(f"c{k}", el, az, el + 0.05, R_t, t_t, R_m, t_m, 1.0, 5))
    return out


def test_correction_between_stops_recovers_the_machine_error():
    model = _model()
    stops = _stops(model) + _stops(model, el=45.0, step=30.0, start=12.0)
    pc = sst.PoseCorrection.fit(stops)
    az = np.linspace(0, 720, 97)                                # twice round: the ring closes
    for el in (35.0, 45.0):
        R_m, t_m = model.cameras_from_map(az, np.full(az.size, el))
        R, t, ok = pc.apply(az, np.full(az.size, el), R_m, t_m)
        assert ok.all()
        for i, a in enumerate(az):
            Rt, tt, _, _ = _truth(model, a, el)
            # centre error: linear interpolation of a smooth error, a few hundredths of a mm
            assert np.linalg.norm(-Rt.T @ tt - (-R[i].T @ t[i])) < 0.05
            assert math.degrees(np.linalg.norm(mm._log(Rt @ R[i].T))) < 0.01


def test_correction_leaves_other_rings_alone():
    model = _model()
    pc = sst.PoseCorrection.fit(_stops(model))
    R_m, t_m = model.cameras_from_map([10.0], [55.0])
    R, t, ok = pc.apply(np.array([10.0]), np.array([55.0]), R_m, t_m)
    assert not ok[0] and np.allclose(R, R_m) and np.allclose(t, t_m)


def test_holdout_reports_model_and_corrected_error():
    model = _model()
    rep = sst.PoseCorrection.fit(_stops(model)).holdout(_stops(model))
    assert rep["stops"] == 16 and rep["rings"] == {"35.0": 16}
    assert rep["corrected_mm"]["max"] < rep["model_mm"]["median"]


def test_a_ring_with_too_few_stops_is_not_corrected():
    model = _model()
    pc = sst.PoseCorrection.fit(_stops(model, step=180.0))      # two stops
    assert pc.rings == {}


# ── the merge ───────────────────────────────────────────────────────────────

def test_merge_keeps_laser_and_fills_in_with_colmap(tmp_path):
    rng = np.random.default_rng(0)
    # laser: a plane z = 0, seen from above, many times over
    lx = np.column_stack([rng.uniform(0, 20, 40000), rng.uniform(0, 20, 40000), rng.normal(0, 0.05, 40000)])
    lc = np.tile([10.0, 10.0, 300.0], (len(lx), 1))
    # COLMAP: half on the laser's plane (to be dropped), half on a wall the laser never lit
    on = np.column_stack([rng.uniform(0, 20, 500), rng.uniform(0, 20, 500), np.zeros(500)])
    wall = np.column_stack([np.full(500, 30.0), rng.uniform(0, 20, 500), rng.uniform(0, 20, 500)])
    cx = np.vstack([on, wall]).astype(np.float32)
    col = {"x": cx[:, 0], "y": cx[:, 1], "z": cx[:, 2],
           "nx": np.r_[np.zeros(500), np.ones(500)], "ny": np.zeros(1000), "nz": np.r_[np.ones(500), np.zeros(500)],
           "red": np.full(1000, 10, np.uint8), "green": np.full(1000, 20, np.uint8), "blue": np.full(1000, 30, np.uint8)}
    m = smg.merge(lx, lc, col, voxel=0.25, near=1.0)
    assert m["laser_voxels"] < m["laser_in"]                    # averaged into voxels
    assert m["colmap_kept"] == 500                              # only the wall survives
    laser_n = m["nrm"][: m["laser_voxels"]]
    assert np.median(laser_n[:, 2]) > 0.99                      # normals face the camera above
    p = tmp_path / "m.ply"
    smg.write_ply(p, m["xyz"], m["nrm"], m["rgb"])
    back = smg.read_ply(p)
    assert len(back["x"]) == len(m["xyz"]) and set(back) >= {"nx", "ny", "nz", "red", "green", "blue"}
    assert np.allclose(back["z"], m["xyz"][:, 2])


# ── the command on a server scan directory ──────────────────────────────────

def _scan(tmp_path, model):
    """{storage}/scans/<id> with a sweep of one chunk, and {storage}/captures."""
    W, H, fps, n = 408, 306, 30, 30
    storage = tmp_path / "storage"
    scan = storage / "scans" / "2026-11-18T10-00-00_abc123"
    (scan / "sweep").mkdir(parents=True)
    (storage / "captures").mkdir(parents=True)
    ts0 = 218_388_468_934_294
    vw = cv2.VideoWriter(str(scan / "sweep" / "video_0001.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    frames = []
    for k in range(n):
        img = np.full((H, W, 3), 8, np.uint8)
        cv2.line(img, (0, 150 + k % 3), (W - 1, 160), (160, 20, 230), 3)   # pink, as filmed
        vw.write(img)
        frames.append({"ts_ns": ts0 + int(k * 1e9 / fps), "frame_number": k, "exposure_ns": 4_000_000,
                       "iso": 200, "skew_ns": 18_000_000, "duration_ns": int(1e9 / fps), "physical_id": "5"})
    vw.release()
    (scan / "sweep" / "video_0001.json").write_text(json.dumps({"chunk": 1, "size": [W, H], "frames": frames}))
    recs = _rig_log(np.random.default_rng(3), ts0, 1.5, 10.0, 3.0, lambda t: np.full(np.shape(t), 35.0))
    (scan / "sweep" / "rig_0001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    caps = [{"action": "photo_neutral", "capture_id": f"cap{k}", "planned_el_deg": 35.0,
             "planned_az_deg": 22.5 * k} for k in range(16)]
    caps.append({"action": "photo", "capture_id": "by-hand", "planned_el_deg": None, "planned_az_deg": None})
    (scan / "manifest.json").write_text(json.dumps({
        "scan_id": scan.name, "captures": caps,
        "sweep": {"plan": {"speed_deg_s": 3.0, "light": "off"}, "camera": {"video_size": [W, H]},
                  "segments": [], "files": []}}))
    cal = tmp_path / "cal"
    cal.mkdir()
    (cal / "report.json").write_text(json.dumps({"camera": CAM, "rig": {"model": model.to_json()}}))
    plane = _true_plane(model, sw.Camera.scaled(CAM, (W, H)))
    pl = tmp_path / "plane.json"
    pl.write_text(json.dumps({"normal": plane.n.tolist(), "d_mm": plane.d}))
    return scan, cal, pl


def test_command_runs_on_a_scan_directory(tmp_path):
    model = _model()
    scan, cal, pl = _scan(tmp_path, model)
    sweep = sw.load(scan)
    assert sweep.is_scan and sweep.rings == [35.0]
    assert sweep.captures_dir == scan.parent.parent / "captures"
    out = tmp_path / "out"
    code = sw.main([str(scan), "--calibration", str(cal), "--out", str(out), "--plane", str(pl),
                    "--cpu", "--no-stop-correction"])
    assert code == 0
    rep = json.loads((out / "sweep_report.json").read_text())
    assert rep["points"] > 0 and list(rep["points_per_ring"]) == ["35"] and rep["stops"] is None
    oriented = smg.read_ply(out / "sweep_oriented_map_mm.ply")
    assert len(oriented["x"]) == rep["voxels"] > 0
    assert "cam" in np.load(out / "sweep_points.npz")


def test_stop_correction_needs_the_tile_map(tmp_path, capsys):
    model = _model()
    scan, cal, pl = _scan(tmp_path, model)
    code = sw.main([str(scan), "--calibration", str(cal), "--out", str(tmp_path / "o"), "--plane", str(pl), "--cpu"])
    assert code == 2 and "tile map" in capsys.readouterr().err


def test_command_merges_with_a_colmap_cloud(tmp_path):
    model = _model()
    scan, cal, pl = _scan(tmp_path, model)
    col = tmp_path / "colmap.ply"
    pts = np.array([[500.0, 500.0, 500.0], [501.0, 500.0, 500.0]], np.float32)
    smg.write_ply(col, pts, np.tile([0, 0, 1.0], (2, 1)).astype(np.float32), np.full((2, 3), 99, np.uint8))
    out = tmp_path / "out"
    assert sw.main([str(scan), "--calibration", str(cal), "--out", str(out), "--plane", str(pl), "--cpu",
                    "--no-stop-correction", "--colmap", str(col)]) == 0
    rep = json.loads((out / "sweep_report.json").read_text())
    assert rep["merged"]["colmap_in"] == 2 and rep["merged"]["colmap_kept"] == 2
    merged = smg.read_ply(out / "merged_map_mm.ply")
    assert len(merged["x"]) == rep["voxels"] + 2


# ── on the 2026-11-16 data, when this machine has it ────────────────────────

DATA = Path(__file__).resolve().parents[2] / "server" / "data"
SCAN, RUN = "2026-11-16T03-28-54_0fc2bd", "20261116-025420"


@pytest.mark.skipif(not (DATA / "scans" / SCAN / "manifest.json").is_file()
                    or not (DATA / "calibrations" / RUN / "map.json").is_file(),
                    reason="the 2026-11-16 shell_inside scan is not on this machine")
def test_stops_of_a_real_scan_correct_the_model():
    run = DATA / "calibrations" / RUN
    rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
    model = mm.RigModel.from_json(rep["rig"]["model"])
    man = json.loads((DATA / "scans" / SCAN / "manifest.json").read_text(encoding="utf-8"))
    stops = sst.stop_poses(man["captures"], DATA / "captures", run, model, log=lambda *_: None)
    assert len(stops) >= 50
    h = sst.PoseCorrection.fit(stops).holdout(stops)
    # measured 2026-11-18: 1.79 mm -> 0.80 mm (median), even with every held-out stop's gap doubled
    assert h["corrected_mm"]["median"] < 0.6 * h["model_mm"]["median"]
    assert h["corrected_deg"]["median"] < 0.6 * h["model_deg"]["median"]


def test_footprint_keeps_the_object_and_drops_the_table():
    rng = np.random.default_rng(1)
    axis_p, axis_u = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    # tiles flat round the axis, one of them 3 mm higher than the rest
    tile_t = np.array([[60.0, 0, 0], [0, 80.0, 0], [-60.0, 0, 0], [0, -80.0, 0], [0, 0, 0], [45.0, 45.0, 3.0]])
    tile_n = np.tile([0.0, 0.0, -1.0], (len(tile_t), 1))       # a normal pointing down is turned up
    # the object: a box 40 x 40 x 30 mm on the table (COLMAP's object cloud: a wall and the top)
    ref = np.vstack([np.column_stack([rng.uniform(-20, 20, 2000), np.full(2000, 20.0), rng.uniform(2, 30, 2000)]),
                     np.column_stack([rng.uniform(-20, 20, 2000), rng.uniform(-20, 20, 2000), np.full(2000, 30.0)]),
                     np.column_stack([rng.uniform(25, 45, 500), rng.uniform(25, 45, 500), rng.uniform(5, 20, 500)])])
    inside_top = np.array([[0.0, 0.0, 30.2], [10.0, -10.0, 29.8]])     # a hole in COLMAP's top, laser fills it
    table = np.array([[60.0, 0.0, 0.3], [0.0, 80.0, 0.5], [5.0, 5.0, 0.4]])   # tiles and table, even under the box
    raised = np.array([[42.0, 42.0, 3.4]])                              # the high tile, inside the outline
    stray = np.array([[0.0, 0.0, 70.0]])                                 # a reflection above it
    keep = smg.footprint_mask(np.vstack([inside_top, table, raised, stray]), ref, axis_p, axis_u, tile_t, tile_n)
    assert keep.tolist() == [True, True, False, False, False, False, False]


def test_normals_are_the_surface_not_the_noise():
    """0.5 mm of noise, 0.25 mm voxels: the plane of 16 voxel neighbours is the noise; the
    coarse neighbourhood finds the surface."""
    rng = np.random.default_rng(2)
    n = 200_000
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 40, n)
    r = 30.0 + rng.normal(0, 0.5, n)
    P = np.column_stack([r * np.cos(a), r * np.sin(a), z])
    cams = np.column_stack([400 * np.cos(a), 400 * np.sin(a), z])     # each point seen from outside
    vx, vc, _ = smg.voxel_mean(P, cams, 0.25)
    nrm = smg.normals_toward(vx, vc)
    radial = np.column_stack([vx[:, 0], vx[:, 1], np.zeros(len(vx))])
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    err = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", nrm, radial), -1, 1)))
    assert np.median(err) < 5 and np.percentile(err, 90) < 10         # measured 2.6 / 4.8 deg
    assert np.mean(err > 90) < 0.01


def test_voxel_keys_survive_a_stray_far_away():
    P = np.array([[0.1, 0.1, 0.1], [0.12, 0.1, 0.1], [9e6, -9e6, 9e6]], np.float32)
    v, _, cnt = smg.voxel_mean(P, np.zeros_like(P), 0.25)
    assert sorted(cnt.tolist()) == [1, 2]


def test_read_ply_skips_elements_before_vertex(tmp_path):
    p = tmp_path / "a.ply"
    head = "\n".join(["ply", "format binary_little_endian 1.0",
                      "element camera 2", "property double f", "property uint8 k",
                      "element vertex 2", "property float x", "property float y", "property float z",
                      "property int16 q", "end_header", ""]).encode()
    cam = np.zeros(2, dtype=[("f", "<f8"), ("k", "u1")])
    v = np.array([(1, 2, 3, -4), (5, 6, 7, 8)], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("q", "<i2")])
    p.write_bytes(head + cam.tobytes() + v.tobytes())
    got = smg.read_ply(p)
    assert got["x"].tolist() == [1, 5] and got["q"].tolist() == [-4, 8]


def test_stops_need_their_photographs(tmp_path):
    with pytest.raises(ValueError, match="no photographs"):
        sst.stop_poses([], tmp_path / "nope", tmp_path, None)
