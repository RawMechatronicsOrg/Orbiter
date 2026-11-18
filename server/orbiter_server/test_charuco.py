"""The corner convention, whichever OpenCV runs.

OpenCV 4.x's `CharucoDetector` reports every chessboard corner half a pixel
down and to the right of where it is; 5.0 does not. The marker-map module
settles it in one place (`markermap.core.charuco_corner_offset`), and the one
detection path that still uses that detector — `charuco.detect_board`, kept
for the native workbench — hands out corners where they are under both. This
file passes on OpenCV 4.13 (the server's interpreter) and on 5.0 (the native
venv); run it on both."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import charuco
from markermap import core as mm
from markermap import synth

MAJOR = int(cv2.__version__.split(".")[0])


def drawn_board(squares: tuple[int, int], cell: int, margin: int, blur: float = 0.0):
    """A ChArUco board drawn by OpenCV, and where its chessboard corners are
    — pixel centres on the integers, so a corner on the boundary between two
    pixels is at a half."""
    spec = charuco.BoardSpec(squares[0], squares[1], 30.0, 22.2, cv2.aruco.DICT_5X5_100)
    board = charuco.build_board(spec)
    image = board.generateImage((squares[0] * cell + 2 * margin, squares[1] * cell + 2 * margin),
                                marginSize=margin, borderBits=1)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), blur)
    true = np.asarray(board.getChessboardCorners())[:, :2] / 0.030 * cell + margin - 0.5
    return board, image, true


def test_the_offset_is_what_this_opencv_does() -> None:
    dx, dy = mm.charuco_corner_offset()
    board, image, true = drawn_board((6, 8), 60, 30, blur=0.8)
    corners, ids, _mc, _mi = cv2.aruco.CharucoDetector(board).detectBoard(image)
    raw = np.median(corners.reshape(-1, 2) - true[ids.ravel()], axis=0)
    # Measured, not looked up: whatever the detector adds, the function says.
    assert abs(raw[0] - dx) < 0.05 and abs(raw[1] - dy) < 0.05
    # …and what it is known to be under the two versions in use here.
    assert (dx, dy) == ((0.5, 0.5) if MAJOR == 4 else (0.0, 0.0))
    assert mm.charuco_corner_offset() is mm.charuco_corner_offset()      # once per process


@pytest.mark.parametrize(("squares", "cell", "margin", "blur"), [
    ((5, 7), 80, 40, 0.0), ((5, 7), 80, 40, 1.2), ((8, 8), 60, 30, 0.8), ((6, 8), 50, 25, 0.6)])
def test_detect_board_puts_corners_where_they_are(
    squares: tuple[int, int], cell: int, margin: int, blur: float,
) -> None:
    board, image, true = drawn_board(squares, cell, margin, blur)
    corners, ids = charuco.detect_board(image, board)
    assert corners is not None and len(corners) == (squares[0] - 1) * (squares[1] - 1)
    error = corners.reshape(-1, 2) - true[ids.ravel()]
    assert np.abs(np.median(error, axis=0)).max() < 0.05      # no half-pixel shift
    assert np.abs(error).max() < 0.3
    # Same type as OpenCV hands them ((N, 1, 2) under 4.x, (N, 2) under 5.0).
    assert corners.dtype == np.float32 and corners.reshape(-1, 2).shape == (len(ids), 2)


def test_a_pose_from_detected_corners_has_no_half_pixel_in_it() -> None:
    """Half a pixel on every corner is a principal point half a pixel out: a
    board seen straight on comes back shifted sideways by t_z / f / 2."""
    board, image, _true = drawn_board((6, 8), 60, 30, blur=0.8)
    h, w = image.shape[:2]
    f = 1500.0
    intr = charuco.Intrinsics(f, f, (w - 1) / 2.0, (h - 1) / 2.0, (0.0,) * 5)
    corners, ids = charuco.detect_board(image, board)
    R, t = charuco.estimate_board_pose(corners, ids, board, intr)
    # The drawing is the board seen face-on at the distance where one square
    # (30 mm) covers 60 px: z = f * 30 / 60, centred on the image centre.
    assert np.allclose(R, np.eye(3), atol=2e-3)
    assert t[2] == pytest.approx(f * 30.0 / 60.0, rel=2e-3)
    centre = R @ np.array([6 * 30.0 / 2, 8 * 30.0 / 2, 0.0]) + t
    assert abs(centre[0]) < 0.05 and abs(centre[1]) < 0.05       # mm; a half-pixel would be 0.25
    flipped = charuco.estimate_board_pose_disambiguated(corners, ids, board, intr, np.eye(3))
    assert flipped is not None and np.allclose(flipped[0], R, atol=1e-2)


def test_the_marker_maps_own_corners_need_no_correction() -> None:
    """The tile detection does not go through `CharucoDetector`: a rendered
    tile's chessboard corners come back where they were drawn — no common
    shift, a quarter of a pixel at worst — under this OpenCV."""
    spec = mm.PLATFORM
    intr = mm.Intrinsics(1150.0, 1150.0, 800.0, 600.0)
    size = (1600, 1200)
    pose = (np.eye(3), np.zeros(3))                       # the tile at the world's origin
    tilt = mm._exp(np.array([math_pi_deg(35.0), 0.0, 0.0]))
    R = np.diag([1.0, -1.0, -1.0]) @ tilt                 # looking down at it, slanted
    t = np.array([0.0, 0.0, 300.0])
    image = synth.render([(spec, {"P1": pose})], R, t, intr, size)
    frame = mm.detect_frame(image, intr, mm.MapConfig(groups=(spec,)))
    assert frame.ids() == ["P1"]
    seen = frame.tags[0]
    assert seen.n_chess == 4
    predicted = mm.project(intr.K, R, t, seen.local)
    chess = seen.weights > 1.0
    error = seen.uv[chess] - predicted[chess]
    assert np.abs(error.mean(axis=0)).max() < 0.1 and np.abs(error).max() < 0.3


def math_pi_deg(deg: float) -> float:
    return float(np.radians(deg))
