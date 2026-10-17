"""`sfm_priors_to_colmap.py --rig` on a synthetic COLMAP 4 database.

Checks the database and the text model agree on the turntable rig: one camera
per elevation ring, ring 0 the reference sensor, the other rings'
`sensor_from_rig` (relative to ring 0) as blobs in COLMAP's
(qw qx qy qz tx ty tz) order, every frame bound to its ring camera, and every
image posed exactly as `ring_from_base ∘ base_from_world` from the priors;
that a rerun reproduces the same layout; and that the plain mode refuses a
rig-shaped database.

    python -m pytest colmap/tests
"""
from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path

import pytest

# The converter is a script, not a package module: load it by path. It must be
# in sys.modules before it runs, or its dataclasses cannot resolve their module.
_SPEC = importlib.util.spec_from_file_location(
    "sfm_priors_to_colmap", Path(__file__).resolve().parents[1] / "sfm_priors_to_colmap.py")
conv = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = conv
_SPEC.loader.exec_module(conv)

# The COLMAP 4.2 schema of the tables the converter touches.
_SCHEMA = """
CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, model INTEGER NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, params BLOB, prior_focal_length INTEGER NOT NULL);
CREATE TABLE rigs (rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, ref_sensor_id INTEGER NOT NULL,
    ref_sensor_type INTEGER NOT NULL);
CREATE TABLE rig_sensors (rig_id INTEGER NOT NULL, sensor_id INTEGER NOT NULL,
    sensor_type INTEGER NOT NULL, sensor_from_rig BLOB);
CREATE TABLE frames (frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, rig_id INTEGER NOT NULL);
CREATE TABLE frame_data (frame_id INTEGER NOT NULL, data_id INTEGER NOT NULL,
    sensor_id INTEGER NOT NULL, sensor_type INTEGER NOT NULL);
CREATE TABLE images (image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, name TEXT NOT NULL UNIQUE,
    camera_id INTEGER NOT NULL);
CREATE TABLE pose_priors (pose_prior_id INTEGER PRIMARY KEY NOT NULL, corr_data_id INTEGER NOT NULL,
    corr_sensor_id INTEGER NOT NULL, corr_sensor_type INTEGER NOT NULL, position BLOB,
    position_covariance BLOB, gravity BLOB, coordinate_system INTEGER NOT NULL);
"""

_NAMES = ["000_az000_el+00.jpg", "001_az090_el+00.jpg", "002_az000_el+45.jpg", "003_az180_el+45.jpg"]


def _q_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return (math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s)


def _pose(q, t):
    return dict(zip(("qw", "qx", "qy", "qz", "tx", "ty", "tz"), (*q, *t)))


def _make_db(path: Path) -> None:
    """What `feature_extractor --ImageReader.single_camera 1` leaves: one camera,
    one single-sensor rig, one frame per image."""
    db = sqlite3.connect(path)
    db.executescript(_SCHEMA)
    db.execute("INSERT INTO cameras VALUES (1, 4, 4080, 3060, ?, 1)", (struct.pack("<8d", *range(8)),))
    db.execute("INSERT INTO rigs VALUES (1, 1, 0)")
    for i, name in enumerate(_NAMES, start=1):
        db.execute("INSERT INTO images VALUES (?, ?, 1)", (i, name))
        db.execute("INSERT INTO frames VALUES (?, 1)", (i,))
        db.execute("INSERT INTO frame_data VALUES (?, ?, 1, 0)", (i, i))
        db.execute("INSERT INTO pose_priors VALUES (?, ?, 1, 0, NULL, NULL, NULL, 0)", (i, i))
    db.commit()
    db.close()


def _priors() -> dict:
    sensors = [
        {"ring": 0, "el_deg": 0.0, "images": 2, **_pose(_q_axis((0, 1, 0), 90), (10.0, 30.0, 210.0))},
        {"ring": 1, "el_deg": 45.0, "images": 2, **_pose(_q_axis((1, 0, 0), 30), (10.0, 30.0, 210.0))},
    ]
    images = []
    for name, ring, az in zip(_NAMES, (0, 0, 1, 1), (0.0, 90.0, 0.0, 180.0)):
        rfw = _pose(_q_axis((0, 0, 1), -az), (1.0, -2.0, 0.0))
        images.append({"file": f"photos/{name}", "ring": ring, "rig_from_world": rfw,
                       **_pose((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))})
    return {
        "schema": "orbiter.sfm_priors.v1",
        "camera_intrinsics": {"model": "OPENCV", "width": 4080, "height": 3060, "fx": 2700.0,
                              "fy": 2700.0, "cx": 2040.0, "cy": 1530.0, "k1": 0.0, "k2": 0.0,
                              "p1": 0.0, "p2": 0.0},
        "images": images,
        "rig": {"frame": "base", "sensors": sensors},
    }


@pytest.fixture()
def scene(tmp_path):
    db = tmp_path / "database.db"
    _make_db(db)
    priors = tmp_path / "sfm_priors.json"
    priors.write_text(json.dumps(_priors()), encoding="utf-8")
    return tmp_path, db, priors


def _rotate(q, v):
    return conv._rotate(q, v)


def _matrix_compose(a, b):
    """Reference composition through explicit rotation of basis vectors."""
    out_t = tuple(x + y for x, y in zip(_rotate(a[:4], b[4:7]), a[4:7]))
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    ab = [_rotate(a[:4], _rotate(b[:4], e)) for e in basis]
    return ab, out_t


def test_compose_matches_rotating_by_each_factor():
    a = conv._normalize_quat(*_q_axis((0.3, 0.5, 0.8), 37)) + (1.0, 2.0, 3.0)
    b = conv._normalize_quat(*_q_axis((0.9, -0.1, 0.2), -71)) + (-4.0, 0.5, 6.0)
    c = conv._compose(a, b)
    ab, t = _matrix_compose(a, b)
    for e, col in zip([(1, 0, 0), (0, 1, 0), (0, 0, 1)], ab):
        assert _rotate(c[:4], e) == pytest.approx(col, abs=1e-12)
    assert c[4:7] == pytest.approx(t, abs=1e-12)


def _db_layout(db: Path):
    conn = sqlite3.connect(db)
    try:
        return {
            "cameras": [r[0] for r in conn.execute("SELECT camera_id FROM cameras ORDER BY camera_id")],
            "images": dict(conn.execute("SELECT image_id, camera_id FROM images")),
            "rigs": conn.execute("SELECT rig_id, ref_sensor_id, ref_sensor_type FROM rigs").fetchall(),
            "sensors": {r[0]: struct.unpack("<7d", r[1]) for r in
                        conn.execute("SELECT sensor_id, sensor_from_rig FROM rig_sensors")},
            "frame_data": dict(conn.execute("SELECT data_id, sensor_id FROM frame_data")),
            "frames": set(r[0] for r in conn.execute("SELECT rig_id FROM frames")),
            "priors": dict(conn.execute("SELECT corr_data_id, corr_sensor_id FROM pose_priors")),
        }
    finally:
        conn.close()


def _same_pose(a, b, tol=1e-9):
    """Poses equal up to the quaternion sign."""
    sign = 1.0 if sum(x * y for x, y in zip(a[:4], b[:4])) >= 0 else -1.0
    return (all(abs(x - sign * y) < tol for x, y in zip(a[:4], b[:4]))
            and all(abs(x - y) < tol for x, y in zip(a[4:7], b[4:7])))


def test_inverse_undoes_a_pose():
    a = conv._normalize_quat(*_q_axis((0.3, 0.5, 0.8), 37)) + (1.0, 2.0, 3.0)
    assert _same_pose(conv._compose(a, conv._inverse(a)), (1, 0, 0, 0, 0, 0, 0))


def test_rig_shapes_database_and_text_model_alike(scene):
    tmp, db, priors = scene
    out = tmp / "sparse_priors"
    conv.convert(priors, out, db, rig=True, ref_ring=0)
    data = _priors()
    ring_from_base = [conv._read_pose(s) for s in data["rig"]["sensors"]]

    layout = _db_layout(db)
    assert layout["cameras"] == [1, 2]                       # one per ring
    assert layout["images"] == {1: 1, 2: 1, 3: 2, 4: 2}
    assert layout["rigs"] == [(1, 1, 0)]                     # ring 0 is the reference
    want = conv._compose(ring_from_base[1], conv._inverse(ring_from_base[0]))
    assert list(layout["sensors"]) == [2]
    assert _same_pose(layout["sensors"][2], want)
    assert layout["frame_data"] == {1: 1, 2: 1, 3: 2, 4: 2}
    assert layout["frames"] == {1}
    assert layout["priors"] == {1: 1, 2: 1, 3: 2, 4: 2}

    rigs_line = [l for l in (out / "rigs.txt").read_text().splitlines() if not l.startswith("#")]
    assert rigs_line[0].split()[:7] == ["1", "2", "CAMERA", "1", "CAMERA", "2", "1"]
    assert _same_pose([float(v) for v in rigs_line[0].split()[7:14]], want, 1e-6)
    cameras = [l for l in (out / "cameras.txt").read_text().splitlines() if not l.startswith("#")]
    assert [c.split()[0] for c in cameras] == ["1", "2"]

    frames = [l.split() for l in (out / "frames.txt").read_text().splitlines() if not l.startswith("#")]
    assert [(f[0], f[-2], f[-1]) for f in frames] == [("1", "1", "1"), ("2", "1", "2"),
                                                      ("3", "2", "3"), ("4", "2", "4")]
    for f, img in zip(frames, data["images"]):
        # the frame is the ring-0 camera at this azimuth
        rfw = conv._compose(ring_from_base[0], conv._read_pose(img["rig_from_world"]))
        assert _same_pose([float(v) for v in f[2:9]], rfw, 1e-6)

    # Each image keeps its physical pose: ring_from_base ∘ base_from_world.
    img_lines = [l.split() for l in (out / "images.txt").read_text().splitlines()
                 if l and not l.startswith("#")]
    for line, img in zip(img_lines, data["images"]):
        want_img = conv._compose(ring_from_base[img["ring"]], conv._read_pose(img["rig_from_world"]))
        assert _same_pose([float(v) for v in line[1:8]], want_img, 1e-6)
        assert int(line[8]) == 1 + img["ring"]


def test_rig_rerun_is_idempotent(scene):
    tmp, db, priors = scene
    conv.convert(priors, tmp / "a", db, rig=True, ref_ring=0)
    first = _db_layout(db)
    conv.convert(priors, tmp / "b", db, rig=True, ref_ring=0)
    assert _db_layout(db) == first
    for name in ("cameras.txt", "rigs.txt", "frames.txt", "images.txt"):
        assert (tmp / "a" / name).read_text() == (tmp / "b" / name).read_text()


def test_plain_mode_puts_a_rig_database_back_on_one_camera(scene):
    tmp, db, priors = scene
    conv.convert(priors, tmp / "a", db, rig=True, ref_ring=0)
    conv.convert(priors, tmp / "b", db, rig=False)
    layout = _db_layout(db)
    assert layout["cameras"] == [1]
    assert set(layout["images"].values()) == {1}
    assert layout["rigs"] == [(1, 1, 0)]
    assert layout["sensors"] == {}
    assert set(layout["frame_data"].values()) == {1}
    assert set(layout["priors"].values()) == {1}
    rigs = [l for l in (tmp / "b" / "rigs.txt").read_text().splitlines() if not l.startswith("#")]
    assert rigs == ["1 1 CAMERA 1"]


def test_intrinsics_from_a_model_reach_the_text_model_and_every_db_camera(scene):
    tmp, db, priors = scene
    refined = tmp / "refined"
    refined.mkdir()
    new = [2690.5, 2731.25, 2045.5, 1333.9, 0.034, -0.012, -0.011, -0.0014]
    (refined / "cameras.txt").write_text(
        "# Camera list\n1 OPENCV 4080 3060 " + " ".join(str(v) for v in new) + "\n",
        encoding="utf-8")
    conv.convert(priors, tmp / "a", db, rig=True, intrinsics_from=refined, ref_ring=0)

    cams = [l.split() for l in (tmp / "a" / "cameras.txt").read_text().splitlines()
            if not l.startswith("#")]
    assert len(cams) == 2
    for c in cams:
        assert [float(v) for v in c[4:]] == pytest.approx(new)
    conn = sqlite3.connect(db)
    try:
        for (blob,) in conn.execute("SELECT params FROM cameras"):
            assert struct.unpack("<8d", blob) == pytest.approx(new)
    finally:
        conn.close()


def test_intrinsics_from_must_match_the_camera_model(scene):
    tmp, db, priors = scene
    refined = tmp / "refined"
    refined.mkdir()
    (refined / "cameras.txt").write_text("1 PINHOLE 4080 3060 1 2 3 4\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        conv.convert(priors, tmp / "a", db, rig=True, intrinsics_from=refined, ref_ring=0)


def test_rig_needs_the_rig_block(scene):
    tmp, db, priors = scene
    data = _priors()
    del data["rig"]
    priors.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit):
        conv.convert(priors, tmp / "a", db, rig=True, ref_ring=0)


def test_rig_report_recovers_a_known_arm_shift(tmp_path):
    """A refined model whose ring 1 sits 1/-2/3 mm off its prior (camera frame)
    reports exactly that centre shift in the base frame, and ring 0 as the
    unmoved reference."""
    spec = importlib.util.spec_from_file_location(
        "rig_report", Path(__file__).resolve().parents[1] / "rig_report.py")
    rig_report = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rig_report
    spec.loader.exec_module(rig_report)

    sensors = _priors()["rig"]["sensors"]
    r0, r1 = (conv._read_pose(s) for s in sensors)
    r1_true = r1[:4] + (r1[4] + 1.0, r1[5] - 2.0, r1[6] + 3.0)
    (tmp_path / "p.json").write_text(json.dumps(_priors()), encoding="utf-8")
    refined = conv._compose(r1_true, conv._inverse(r0))
    (tmp_path / "rigs.txt").write_text(
        "1 2 CAMERA 1 CAMERA 2 1 " + " ".join(f"{v:.15g}" for v in refined) + "\n",
        encoding="utf-8")

    rings = rig_report.report(tmp_path / "p.json", tmp_path)["rings"]
    assert rings[0]["reference"] and rings[0]["centre_shift_norm_mm"] == 0.0
    c_prior = rig_report._centre(rig_report._matrix(list(r1)))
    c_true = rig_report._centre(rig_report._matrix(list(r1_true)))
    assert rings[1]["centre_shift_mm"] == pytest.approx(
        [c_true[k] - c_prior[k] for k in range(3)], abs=1e-9)
    assert rings[1]["rotation_change_deg"] == pytest.approx(0.0, abs=1e-6)


def test_default_reference_is_the_middle_ring(scene):
    """With two rings the middle one is ring 1: it becomes the reference, ring 0
    the posed sensor, and every image keeps its physical pose."""
    tmp, db, priors = scene
    conv.convert(priors, tmp / "a", db, rig=True)
    data = _priors()
    ring_from_base = [conv._read_pose(s) for s in data["rig"]["sensors"]]
    layout = _db_layout(db)
    assert layout["rigs"] == [(1, 2, 0)]
    assert list(layout["sensors"]) == [1]
    assert _same_pose(layout["sensors"][1],
                      conv._compose(ring_from_base[0], conv._inverse(ring_from_base[1])))
    img_lines = [l.split() for l in (tmp / "a" / "images.txt").read_text().splitlines()
                 if l and not l.startswith("#")]
    for line, img in zip(img_lines, data["images"]):
        want = conv._compose(ring_from_base[img["ring"]], conv._read_pose(img["rig_from_world"]))
        assert _same_pose([float(v) for v in line[1:8]], want, 1e-6)


def test_ref_ring_out_of_range_is_refused(scene):
    tmp, db, priors = scene
    with pytest.raises(SystemExit):
        conv.convert(priors, tmp / "a", db, rig=True, ref_ring=5)
