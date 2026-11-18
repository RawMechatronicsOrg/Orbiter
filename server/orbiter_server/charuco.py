"""A single flat ChArUco board: detection and the board's pose in the camera.

What is left of the server's old single-board geometry calibration. The
server itself no longer uses any of it — the rig is calibrated on the marker
map of tiles (calibration.py, markermap/) — but the native stereo workbench
does: its pair calibration, its laser-plane fit and its scanner all take the
pose of one calibration board, through `orbiter_native/cvcore.py`. The
functions are pure (a board and intrinsics in, corners and a pose out) and
read nothing of the server's state.

Kept here, and why:

  * `BoardSpec`, `build_board`      the board the workbench is configured with;
  * `detect_board`                  ChArUco corners of that board in one image;
  * `estimate_board_pose`           board -> camera by plain PnP;
  * `estimate_board_pose_disambiguated`
                                    the same with the flat board's mirror
                                    pose resolved against a prediction — the
                                    10-30 degree flip a plain `solvePnP` makes
                                    on a slanted flat target;
  * `Intrinsics`                    the camera model, which is the marker
                                    map's own class: one definition for both.

`detect_board` is the one place the server's code still runs OpenCV's
`CharucoDetector`, whose corners are half a pixel off in OpenCV 4.x; the
correction lives with the rest of the corner conventions in
`markermap.core.charuco_corner_offset`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from geom.transforms import matrix_to_rotvec
from markermap.core import Intrinsics, charuco_corner_offset

__all__ = ["BoardSpec", "Intrinsics", "build_board", "detect_board",
           "estimate_board_pose", "estimate_board_pose_disambiguated"]


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int
    squares_y: int
    square_length_mm: float
    marker_length_mm: float
    aruco_dict_id: int   # one of cv2.aruco.DICT_* int constants


def _cv2():
    import cv2
    return cv2


def build_board(spec: BoardSpec):
    """The `cv2.aruco.CharucoBoard` for a spec."""
    cv2 = _cv2()
    aruco_dict = cv2.aruco.getPredefinedDictionary(spec.aruco_dict_id)
    # CharucoBoard expects sizes in metres; we work in mm so convert.
    return cv2.aruco.CharucoBoard(
        size=(spec.squares_x, spec.squares_y),
        squareLength=spec.square_length_mm / 1000.0,
        markerLength=spec.marker_length_mm / 1000.0,
        dictionary=aruco_dict,
    )


def detect_board(image_bgr: np.ndarray, board) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Returns (charuco_corners, charuco_ids) or (None, None) if not detected.

    The corners are where the chessboard corners ARE, pixel centres on the
    integers, whichever OpenCV runs: the detector's own half-pixel shift under
    4.x is taken off here (`markermap.core.charuco_corner_offset`)."""
    cv2 = _cv2()
    if image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
    if corners is None or len(corners) < 4:
        return None, None
    dx, dy = charuco_corner_offset()
    if dx or dy:
        corners = corners - np.array([dx, dy], dtype=corners.dtype)
    return corners, ids


def estimate_board_pose(
    charuco_corners: np.ndarray,
    charuco_ids: np.ndarray,
    board,
    intrinsics: Intrinsics,
) -> tuple[np.ndarray, np.ndarray] | None:
    """solvePnP from detected charuco corners → (R, t) board→camera, t in mm."""
    cv2 = _cv2()
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_pts is None or len(obj_pts) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, intrinsics.K, intrinsics.D)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    # solvePnP returned t in board-units (metres because we built board in m);
    # convert to mm for consistency with the rest of the model.
    return R, tvec.flatten() * 1000.0


def estimate_board_pose_disambiguated(
    charuco_corners: np.ndarray,
    charuco_ids: np.ndarray,
    board,
    intrinsics: Intrinsics,
    R_predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Board→camera pose for a NEAR-PLANAR target, with the two-fold planar
    ambiguity broken against a prediction. Returns `(R, t_mm, ambiguity_deg)`
    or None.

    A flat ChArUco board admits TWO poses that reproject almost identically
    (the classic planar PnP ambiguity); at oblique elevations a plain
    `cv2.solvePnP` flips between them, which shows up as a ~10-30° rotation
    error with only a modest translation error. `cv2.solvePnPGeneric` with
    IPPE returns BOTH; we pick the one whose rotation is closest to
    `R_predicted` (the board orientation the caller expects at this pose).
    `ambiguity_deg` is the geodesic angle between the two candidate rotations
    — large means the view was genuinely ambiguous and the tie-break did real
    work; ~0 means PnP was unambiguous anyway."""
    cv2 = _cv2()
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_pts is None or len(obj_pts) < 4:
        return None
    try:
        n, rvecs, tvecs, _err = cv2.solvePnPGeneric(
            obj_pts, img_pts, intrinsics.K, intrinsics.D,
            flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error:
        return None
    if not n:
        return None
    cands = []
    for rv, tv in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(rv)
        t = tv.flatten() * 1000.0
        # IPPE hands back NaN for a degenerate corner set - a few nearly
        # collinear corners at the edge of a partly visible board. Scoring
        # that raised inside scipy's SVD and cost the frame; it is simply not
        # a candidate.
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            continue
        try:
            score = float(np.linalg.norm(matrix_to_rotvec(R_predicted.T @ R)))
        except (np.linalg.LinAlgError, ValueError):
            continue
        cands.append((score, R, t))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    ambiguity_deg = (
        float(np.degrees(np.linalg.norm(
            matrix_to_rotvec(cands[0][1].T @ cands[1][1]))))
        if len(cands) > 1 else 0.0
    )
    return cands[0][1], cands[0][2], ambiguity_deg
