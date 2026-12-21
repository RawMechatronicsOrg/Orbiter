"""EasyScanner's scan session (`easyscanner.scan.v1`, its docs/SCAN_SESSION.md)
read through `views.load_session`.

The fixture `fixtures/easyscanner_scan_v1/20261221-130500/` is a session
written to that document: four photographs of the point P = (0, 0, 60) mm,
60 mm above the board's centre, from 300 mm away at azimuths 0, 90, 180 and
270 degrees and 40 degrees up, each camera looking straight at P. Its clouds,
`frames.jsonl`, `imu.bin` and `exported.json` are there as the app writes
them and are not read here. What comes out must be those four cameras: their
centres where they stood, P on each image's centre, and a selection that
takes all four — a pose read in another convention would put P behind the
camera or off the frame.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from orbiter_native.importers import easyscanner
from orbiter_native.photos import POSE_CONVENTION
from orbiter_native.views import SelectParams, load_session, select

FIXTURE = Path(__file__).parent / "fixtures" / "easyscanner_scan_v1" / "20261221-130500"
P = np.array([0.0, 0.0, 60.0])
AZ_DEG = (0.0, 90.0, 180.0, 270.0)
EL_DEG, DIST_MM = 40.0, 300.0


def _centre(az_deg: float) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(EL_DEG)
    return P + DIST_MM * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _sphere(n: int = 600, radius: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Points on a sphere round P, with their outward normals."""
    rng = np.random.default_rng(7)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return P + radius * d, d


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """A copy of the fixture to change."""
    dest = tmp_path / FIXTURE.name
    shutil.copytree(FIXTURE, dest)
    return dest


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in
            (path / "photos.jsonl").read_text(encoding="utf-8").splitlines() if line]


def _write_rows(path: Path, rows: list[dict]) -> None:
    (path / "photos.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                       encoding="utf-8")


def _edit_session(path: Path, **changes) -> None:
    raw = json.loads((path / "session.json").read_text(encoding="utf-8"))
    raw.update(changes)
    (path / "session.json").write_text(json.dumps(raw), encoding="utf-8")


# ── the session, read ────────────────────────────────────────────────────


def test_the_session_reads_into_one_camera_and_its_board() -> None:
    info, photos = load_session(FIXTURE)
    assert (info.session_id, info.started_utc, info.path) == (
        "20261221-130500", "2026-12-21T12:05:00Z", FIXTURE)
    eye = info.eye("left")
    assert (eye.camera_id, eye.wh) == ("0", (64, 48))
    assert (eye.fx, eye.fy, eye.cx, eye.cy, eye.rms_px) == (60.0, 60.0, 31.5, 23.5, 0.31)
    assert eye.dist == (0.012, -0.034, 0.0002, -0.0001, 0.005)
    assert info.eye("right") is None and info.extrinsics is None
    assert (info.board.squares_x, info.board.square_mm, info.board.dictionary) == (
        8, 36.0, "DICT_5X5_100")
    assert (info.volume.height_mm, info.volume.radius_mm, info.volume.floor_mm) == (
        288.0, 164.0, 5.0)
    assert info.params["source"] == "easyscanner"
    # One camera: COLMAP gets one, at the photographs' size.
    (camera,) = info.cameras()
    assert (camera.camera_id, camera.width, camera.height) == (1, 64, 48)
    assert camera.dist == (0.012, -0.034, 0.0002, -0.0001, 0.005)
    assert len(photos) == 4


def test_the_rows_read_into_photographs_of_one_camera() -> None:
    _, photos = load_session(FIXTURE)
    assert [p.name for p in photos] == [f"left_{n:04d}.jpg" for n in range(1, 5)]
    assert all((FIXTURE / p.file).is_file() for p in photos)
    assert all(p.side == "left" and p.colmap_camera_id == 1 and not p.pose_composed
               for p in photos)
    first, second, third, fourth = photos
    assert first.capture_mono == pytest.approx(218388.412345678)
    assert first.pair_capture_mono == first.capture_mono
    assert first.pose_source == "easyscanner:frame"
    assert third.pose_source == "easyscanner:interpolated"
    assert np.isnan(second.sharpness) and first.sharpness == 812.4
    assert np.isnan(first.pose_gap_deg) and np.isnan(first.pose_gap_mm)
    assert (fourth.laser_on, fourth.stripe_pixels, fourth.kept_points) == (False, 0, 0)
    assert (first.pose_corners, first.pass_id, first.pose_rms_px) == (49, 0, 0.25)


def test_each_pose_puts_its_camera_where_it_stood_looking_at_p() -> None:
    info, photos = load_session(FIXTURE)
    eye = info.eye("left")
    for photo, az in zip(photos, AZ_DEG):
        assert np.allclose(photo.centre_mm, _centre(az), atol=1e-3)
        assert np.allclose(photo.direction, (P - _centre(az)) / DIST_MM, atol=1e-6)
        x, y, z = photo.R @ P + photo.t_mm             # X_cam = R·X_board + t
        assert z == pytest.approx(DIST_MM, abs=1e-3)
        assert (eye.fx * x / z + eye.cx, eye.fy * y / z + eye.cy) == pytest.approx(
            (31.5, 23.5), abs=1e-3)
        # The board's +z (out of the printed face, towards the camera) is up
        # in the image: an upright view of the object, not a mirror or a flip.
        up = photo.R @ (P + [0.0, 0.0, 10.0]) + photo.t_mm
        assert up[1] / up[2] < y / z


def test_the_views_take_every_photograph_of_the_object() -> None:
    info, photos = load_session(FIXTURE)
    xyz, normals = _sphere()
    sel = select(info, photos, xyz, normals,
                 SelectParams(min_visible=50, min_covered=0.01, depth_mm=(150.0, 500.0)))
    assert sorted(v.photo.n for v in sel.accepted) == [1, 2, 3, 4]
    assert all(v.n_visible > 200 for v in sel.accepted)


def test_the_old_schema_name_still_reads_with_the_workbench_reader(session: Path) -> None:
    """Sessions the app wrote before version 1 carry the workbench's schema
    name and the same files: they keep reading as they always did."""
    _edit_session(session, schema="orbiter.native.photo_session.v1")
    info, photos = load_session(session)
    _, imported = load_session(FIXTURE)
    assert info.eye("left") == load_session(FIXTURE)[0].eye("left")
    for a, b in zip(photos, imported):
        assert np.allclose(a.R, b.R) and np.allclose(a.t_mm, b.t_mm) and a.name == b.name


def test_the_compat_keys_may_be_absent(session: Path) -> None:
    rows = _rows(session)
    for row in rows:
        for key in ("side", "stripe", "capture_mono", "pair_capture_mono", "pose_frame",
                    "pose_composed", "pose_gap_deg", "pose_gap_mm", "pose_smooth_mm",
                    "stripe_shifted"):
            row.pop(key)
    _write_rows(session, rows)
    _, photos = load_session(session)
    _, full = load_session(FIXTURE)
    for a, b in zip(photos, full):
        assert (a.side, a.capture_mono, a.pose_smooth_mm) == ("left", b.capture_mono, 0.0)
        assert np.allclose(a.R, b.R) and np.allclose(a.t_mm, b.t_mm)


# ── refused by name ──────────────────────────────────────────────────────


def _row_change(session: Path, **changes) -> None:
    rows = _rows(session)
    rows[1].update(changes)
    _write_rows(session, rows)


@pytest.mark.parametrize(("changes", "said"), [
    ({"pose": {"q_wxyz": [1, 0, 0, 0], "t_mm": [0, 0, 300], "convention": "camera->board"}},
     "camera->board"),
    ({"pose": {"q_wxyz": [1, 0, 0], "t_mm": [0, 0, 300], "convention": POSE_CONVENTION}},
     "q_wxyz"),
    ({"side": "right"}, "side is 'right'"),
    ({"pose_frame": "right"}, "pose_frame"),
    ({"pose_composed": True}, "pose_composed"),
    ({"file": "../../outside.jpg"}, "photos/<name>.jpg"),
    ({"file": "photos/sub/left_0002.jpg"}, "photos/<name>.jpg"),
])
def test_a_row_that_cannot_be_mapped_is_refused(session: Path, changes: dict,
                                                said: str) -> None:
    _row_change(session, **changes)
    with pytest.raises(ValueError, match="photos.jsonl line 2") as refused:
        load_session(session)
    assert said in str(refused.value)


def test_a_session_that_cannot_be_mapped_is_refused(session: Path) -> None:
    raw = json.loads((session / "session.json").read_text(encoding="utf-8"))
    eye = raw["eyes"]["left"]
    for changes, said in (
        ({"eyes": {"left": eye, "right": eye}}, "one camera"),
        ({"extrinsics": {"R": np.eye(3).tolist(), "T_mm": [0, 0, 0]}}, "extrinsics"),
        ({"eyes": {"left": {**eye, "intrinsics": {**eye["intrinsics"],
                                                  "dist": [0.1, 0.2, 0.3, 0.4]}}}},
         "OpenCV's five"),
        ({"eyes": {"left": {**eye, "intrinsics": {"fx": 60.0}}}}, "intrinsics"),
        ({"volume": None}, "volume"),
    ):
        _edit_session(session, **{**raw, **changes})
        with pytest.raises(ValueError, match="session.json") as refused:
            load_session(session)
        assert said in str(refused.value)


def test_an_unknown_schema_names_both_it_reads(session: Path) -> None:
    _edit_session(session, schema="easyscanner.scan.v2")
    with pytest.raises(ValueError, match="easyscanner.scan.v2") as refused:
        load_session(session)
    assert "orbiter.native.photo_session.v1" in str(refused.value)
    assert easyscanner.SCHEMA in str(refused.value)
