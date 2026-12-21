"""A marker map: loose ArUco landmarks, solved once, then used as rigid targets.

A ChArUco board gives the camera pose only while the board is in view, and a
flat board has a second pose that reprojects almost as well (the mirror tilt).
A big object covers the board; a tilted board flips. The way out tried here:
stick small landmarks wherever there is room — the walls, the workbench, the
turntable platform, at any height and angle — film them once so neighbouring
landmarks share frames, and solve where every one of them is. From then on the
camera pose comes from whichever landmarks are visible, and landmarks that are
not coplanar have no mirror twin.

**A landmark** is one rigid, flat, printed thing with one 6-DOF pose in its
map. Two kinds:

  * a bare ArUco **tag** — four corners;
  * a ChArUco **tile** — a small N x N ChArUco board (3 x 3 here: the four
    corner squares and the centre black, a marker in each edge-middle white
    square). It gives its markers' corners and, wherever two neighbouring
    markers are both seen, the chessboard corner between them. Those saddle
    points are located better than a marker's outer corner, so they are
    weighted higher. A tile seen in part still counts: one marker is four
    points.

**A group** is a named set of landmarks that are rigid with respect to each
other: the tiles on the room's walls are one group, the tiles on the rotating
platform another. Each group is mapped on its own, in its own frame, so a
platform that turns between frames breaks nothing. A frame that sees two
groups measures their relative pose, and a sequence of those is exactly what
the turntable axis is.

Three things are computed, by one small engine:

  * **the map** of a group from a set of photos (`build_map`, `build_maps`);
  * **the camera** from one image against a map (`localize`);
  * **the turntable axis** (`fit_axis`) — from a fixed camera watching one
    group turn, or from two groups seen together by a camera that may move.

Conventions:

  * millimetres everywhere;
  * a pose `(R, t)` named "a→b" maps a point `X_b = R @ X_a + t`. Landmark
    poses are landmark→map, frame poses are map→camera (the house
    "board→camera");
  * a landmark's own frame has its origin at its centre, x to the right and y
    up as printed, z out of the printed face toward the viewer. A marker's
    four corners come in OpenCV's order — top-left, top-right, bottom-right,
    bottom-left;
  * intrinsics are anything with `.K` (3x3) and `.D` (distortion).
    `Intrinsics` here is THE camera model of the server (`charuco.py` and the
    calibration run use this class); this module itself imports nothing of
    the server, only numpy, scipy and OpenCV;
  * a pixel's centre is on the integers. `charuco_corner_offset` is where
    OpenCV's one detector that disagrees is put right.

Points are undistorted once, at detection, into ideal pinhole pixels. Past that
point no code here knows a distortion model exists, which is what keeps the
solver portable: the whole of it is `exp`/`log` on SO(3), a pinhole projection,
its Jacobian, and a least-squares driver. OpenCV is used for four things only —
finding the markers, `cornerSubPix` on a tile's chessboard corners,
undistorting, and IPPE (the two poses of a planar point set). The port to
EasyScanner's Rust core needs those from elsewhere and the rest verbatim.

**The two-pose ambiguity** is handled in three places rather than one. A single
landmark in a single frame keeps *both* IPPE poses. The relative pose of two
landmarks is then chosen by consensus: the true one is the same in every frame
that sees the pair, a mirror twin is different in each, so the hypothesis that
reprojects best across all the pair's frames wins. The global refinement then
moves every landmark and every frame together, and a per-view twin is not a
minimum of that. Finally the localiser reports how well the *second-best* pose
fits, so a camera pose that leans on one small flat tag is called weak instead
of being handed out.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

_logger = logging.getLogger("orbiter.markermap")

__all__ = [
    "SCHEMA", "SCHEMA_VERSION", "Intrinsics", "GroupSpec", "Geometry", "MapConfig",
    "TAGS", "ROOM", "PLATFORM", "LandmarkObs", "TagObs", "FrameObs", "MarkerMap",
    "BuildResult", "Localization", "AxisFit", "MovedTag", "tag_corners_local",
    "frame_from_markers", "frame_from_corners", "detect_frame", "detect_folder",
    "build_map", "build_maps", "localize", "fit_axis", "check_moved",
    "flag_outlier_tags", "load_intrinsics", "list_images", "project", "save_maps",
    "load_maps", "config_for", "drop_blurred", "guess_focal", "reproject_frames",
    "refine_camera_model", "CameraFit", "solve_group", "solve_maps", "frame_warps",
    "centre_distances", "RigModel", "RigCalibration", "RigGate", "calibrate_rig",
    "charuco_corner_offset", "frames_to_json", "frames_from_json",
]

SCHEMA = "orbiter.markermap"
SCHEMA_VERSION = 2

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# ── configuration and data ────────────────────────────────────────────────

@dataclass(frozen=True)
class Intrinsics:
    """Pinhole + Brown distortion, the same fields as the server's class."""

    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)   # k1, k2, p1, p2, k3

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist, dtype=np.float64)


def tag_corners_local(side_mm: float) -> np.ndarray:
    """A square's four corners in its own frame, OpenCV order, z = 0."""
    h = side_mm / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


@dataclass(frozen=True)
class Geometry:
    """Every point a landmark can show, in the landmark's own frame."""

    marker_ids: tuple[int, ...]
    marker_corners: np.ndarray                    # (m, 4, 3)
    chess: np.ndarray                             # (c, 3), empty for a bare tag
    size_mm: tuple[float, float]                  # outer width, height

    def points(self) -> np.ndarray:
        """All of them: each marker's four corners in id order, then the
        chessboard corners. This order is the one `map.json` lists."""
        return np.concatenate([self.marker_corners.reshape(-1, 3), self.chess])


@lru_cache(maxsize=None)
def _charuco_board(dictionary: str, squares: tuple[int, int], square_mm: float,
                   marker_mm: float, ids: tuple[int, ...]):
    return cv2.aruco.CharucoBoard(tuple(squares), float(square_mm), float(marker_mm),
                                  _dictionary(dictionary), np.array(ids, np.int32))


@lru_cache(maxsize=None)
def _tile_geometry(dictionary: str, squares: tuple[int, int], square_mm: float,
                   marker_mm: float, ids: tuple[int, ...]) -> Geometry:
    """A tile's points, read off the very `CharucoBoard` OpenCV would print and
    detect — so the layout here cannot disagree with the sheet or the detector.

    OpenCV's board frame has its origin at the top-left corner, y running DOWN
    the printed face and z into the board. Ours is centred, y up, z out of the
    face: p' = (x − W/2, H/2 − y, 0). Top-left stays top-left.
    """
    board = _charuco_board(dictionary, squares, square_mm, marker_mm, ids)
    w, h = squares[0] * square_mm, squares[1] * square_mm

    def ours(p):
        p = np.asarray(p, float).reshape(-1, 3)
        return np.stack([p[:, 0] - w / 2.0, h / 2.0 - p[:, 1], np.zeros(len(p))], axis=1)

    corners = np.array([ours(o) for o in board.getObjPoints()])
    return Geometry(marker_ids=tuple(int(i) for i in np.asarray(board.getIds()).ravel()),
                    marker_corners=corners, chess=ours(board.getChessboardCorners()),
                    size_mm=(w, h))


@dataclass(frozen=True)
class GroupSpec:
    """A named set of landmarks that do not move relative to each other.

    `kind="tag"`: every marker id in the range is its own landmark, a square of
    side `marker_mm`, keyed by its id (an int).

    `kind="tile"`: the id range is cut into consecutive runs, one run per tile;
    tile number n (from 1) is keyed `prefix + str(n)` and is a `squares`
    ChArUco board with `square_mm` squares and `marker_mm` markers. A 3 x 3
    tile holds four markers, so tile n owns ids `id_first + 4(n−1)` onward.
    """

    name: str = "tags"
    kind: str = "tag"
    dictionary: str = "DICT_5X5_100"
    #: Inclusive.
    id_first: int = 70
    id_last: int = 99
    #: Side of the black square of one marker, edge to edge, as measured on the
    #: print — for a bare tag this is the tag side.
    marker_mm: float = 60.0
    #: Tiles only: side of one chessboard square, and the board's size in squares.
    square_mm: float = 0.0
    squares: tuple[int, int] = (3, 3)
    prefix: str = ""

    def __post_init__(self):
        if self.kind not in ("tag", "tile"):
            raise ValueError(f"group {self.name!r}: kind must be 'tag' or 'tile', "
                             f"not {self.kind!r}")
        if self.id_last < self.id_first or self.id_first < 0:
            raise ValueError(f"group {self.name!r}: bad id range "
                             f"{self.id_first}-{self.id_last}")
        if self.marker_mm <= 0:
            raise ValueError(f"group {self.name!r}: marker side must be positive")
        if self.kind == "tile":
            if not self.square_mm > self.marker_mm:
                raise ValueError(f"group {self.name!r}: a tile's square "
                                 f"({self.square_mm:g} mm) must be larger than its "
                                 f"marker ({self.marker_mm:g} mm)")
            if min(self.squares) < 2 or self.ids_per_tile < 1:
                raise ValueError(f"group {self.name!r}: a {self.squares[0]}x"
                                 f"{self.squares[1]} tile has no markers")
            if self.n_tiles < 1:
                raise ValueError(f"group {self.name!r}: ids {self.id_first}-{self.id_last} "
                                 f"do not fill one tile ({self.ids_per_tile} ids each)")

    @property
    def ids_per_tile(self) -> int:
        """Markers on one tile: the white squares of the board, which with the
        top-left square black are half of them, rounded down."""
        return (self.squares[0] * self.squares[1]) // 2 if self.kind == "tile" else 1

    @property
    def n_tiles(self) -> int:
        return (self.id_last - self.id_first + 1) // self.ids_per_tile

    def ids(self) -> range:
        """The marker ids this group owns. A tile group owns whole tiles only."""
        return range(self.id_first, self.id_first + self.n_tiles * self.ids_per_tile)

    def key_of(self, marker_id: int):
        """The landmark a marker belongs to, or None when it is not ours."""
        if marker_id not in self.ids():
            return None
        if self.kind == "tag":
            return int(marker_id)
        return f"{self.prefix}{(marker_id - self.id_first) // self.ids_per_tile + 1}"

    def keys(self) -> list:
        if self.kind == "tag":
            return list(self.ids())
        return [f"{self.prefix}{n + 1}" for n in range(self.n_tiles)]

    def marker_ids(self, key) -> tuple[int, ...]:
        if self.kind == "tag":
            return (int(key),)
        n = int(str(key)[len(self.prefix):]) - 1
        first = self.id_first + n * self.ids_per_tile
        return tuple(range(first, first + self.ids_per_tile))

    def geometry(self, key) -> Geometry:
        if self.kind == "tag":
            return Geometry((int(key),), tag_corners_local(self.marker_mm)[None],
                            np.zeros((0, 3)), (self.marker_mm, self.marker_mm))
        return _tile_geometry(self.dictionary, tuple(self.squares), float(self.square_mm),
                              float(self.marker_mm), self.marker_ids(key))

    def scaled(self, k: float) -> "GroupSpec":
        """The same landmarks printed at `k` times the size: what to use when
        the sheet's 100 mm bar measures `100 k` mm."""
        return replace(self, marker_mm=self.marker_mm * k, square_mm=self.square_mm * k)

    def describe(self) -> str:
        if self.kind == "tag":
            return (f"{self.name}: bare tags, {self.dictionary} ids {self.id_first}-"
                    f"{self.id_last}, side {self.marker_mm:g} mm")
        keys = self.keys()
        return (f"{self.name}: {len(keys)} ChArUco {self.squares[0]}x{self.squares[1]} tiles "
                f"{keys[0]}..{keys[-1]}, {self.dictionary} ids {self.ids()[0]}-"
                f"{self.ids()[-1]}, squares {self.square_mm:g} mm, marker "
                f"{self.marker_mm:g} mm, tile {self.squares[0] * self.square_mm:g} mm")

    def to_json(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "dictionary": self.dictionary,
               "id_first": self.id_first, "id_last": self.id_last,
               "marker_mm": self.marker_mm}
        if self.kind == "tile":
            out.update(square_mm=self.square_mm, squares=list(self.squares),
                       prefix=self.prefix)
        return out

    @classmethod
    def from_json(cls, d: dict) -> "GroupSpec":
        return cls(name=d["name"], kind=d.get("kind", "tag"), dictionary=d["dictionary"],
                   id_first=int(d["id_first"]), id_last=int(d["id_last"]),
                   marker_mm=float(d["marker_mm"]), square_mm=float(d.get("square_mm", 0.0)),
                   squares=tuple(int(v) for v in d.get("squares", (3, 3))),
                   prefix=d.get("prefix", ""))


#: Bare tags as first printed for this prototype. Ids 0-69 of this dictionary
#: belong to the ChArUco boards in use on the rig.
TAGS = GroupSpec()
#: The tiles on the room's walls: C1..C8, static. The marker side was not on
#: the printed caption; 0.74 of the square is OpenCV's usual ratio and is
#: ASSUMED here — measure one and correct it.
ROOM = GroupSpec(name="room", kind="tile", dictionary="DICT_4X4_50", id_first=0, id_last=31,
                 marker_mm=33.3, square_mm=45.0, prefix="C")
#: The tiles on the Orbiter's platform: P1..P7, turning with the table. They
#: were designed with 24 mm squares and 17.76 mm markers and came out of the
#: printer at 94 % (the sheet's 100 mm bar measures 94 mm), so these are the
#: sizes on the paper: sizes in a spec are always what a ruler would say.
PLATFORM = GroupSpec(name="platform", kind="tile", dictionary="DICT_5X5_100", id_first=70,
                     id_last=97, marker_mm=16.694, square_mm=22.56, prefix="P")


@dataclass(frozen=True)
class MapConfig:
    """Which landmarks exist, and what counts as a usable sighting of one."""

    #: Markers of a dictionary that no group claims are ignored, so a ChArUco
    #: calibration board lying in view does no harm.
    groups: tuple[GroupSpec, ...] = (ROOM, PLATFORM)
    #: A marker whose shortest side is under this many pixels is dropped: its
    #: corners are a large fraction of its size off, and its two IPPE poses are
    #: indistinguishable.
    min_side_px: float = 24.0
    #: Angle between the landmark's normal and the line of sight above which it
    #: is dropped. Measured on rendered tiles: up to 63 degrees marker corners
    #: stay within a fraction of a pixel; at 66-69 they are 4-7 px off — the
    #: far edge is a few pixels tall and the sub-pixel refinement latches onto
    #: the wrong gradient — and such a quad still fits a plane well enough to
    #: pass the planar gate.
    max_view_angle_deg: float = 65.0
    #: Points closer to the image border than this are not trusted.
    border_px: float = 3.0
    #: The points of a real flat landmark fit a planar pose to within the
    #: corner noise. A set that misses by more than this has a point in the
    #: wrong place — typically hidden under a neighbour or the object — and
    #: the detector closed the quad on whatever edge it found instead.
    max_planar_rms_px: float = 3.0
    #: Weight of a tile's chessboard corner relative to a marker corner (1.0):
    #: how many times better it is located. Measured on rendered frames, a
    #: marker's outer corner scatters 0.28 px and sits about 0.2 px INSIDE the
    #: true corner (the sub-pixel refiner's bias on a blurred L-corner, which
    #: makes every marker look small and the map come out large); a saddle
    #: point scatters 0.045 px with no bias. At 6 the chessboard corners carry
    #: the scale and the map's scale error on those frames drops from 0.26 %
    #: (weight 1) to 0.05 %.
    chess_weight: float = 6.0
    #: Huber scale of the reprojection loss, pixels.
    huber_px: float = 1.5
    #: A sighting whose rms after the first solve exceeds
    #: max(outlier_floor_px, outlier_ratio x median) is dropped and the map
    #: solved again.
    outlier_floor_px: float = 3.0
    outlier_ratio: float = 6.0
    #: Moved-landmark rule, see `flag_outlier_tags`.
    moved_floor_px: float = 2.0
    moved_ratio: float = 4.0
    moved_min_frac: float = 0.3

    def __post_init__(self):
        names = [g.name for g in self.groups]
        if len(set(names)) != len(names):
            raise ValueError(f"group names must be unique, got {names}")
        for i, a in enumerate(self.groups):
            for b in self.groups[i + 1:]:
                if a.dictionary == b.dictionary and set(a.ids()) & set(b.ids()):
                    raise ValueError(f"groups {a.name!r} and {b.name!r} both claim ids of "
                                     f"{a.dictionary}: one marker cannot be in two groups")

    def group(self, name: str | None = None) -> GroupSpec:
        """The named group; with no name, the only one."""
        if name is None:
            if len(self.groups) != 1:
                raise ValueError("several groups are configured "
                                 f"({[g.name for g in self.groups]}); say which one")
            return self.groups[0]
        for g in self.groups:
            if g.name == name:
                return g
        raise ValueError(f"no group {name!r}; there are {[g.name for g in self.groups]}")

    def dictionaries(self) -> list[str]:
        return sorted({g.dictionary for g in self.groups})


@dataclass
class LandmarkObs:
    """One landmark in one frame: the points of it that were seen."""

    #: The landmark's key in its group: a tag's id, or a tile's name.
    id: object
    group: str
    #: (n, 3) — where each seen point sits in the landmark's own frame.
    local: np.ndarray
    #: (n, 2) undistorted pixels — what an ideal pinhole with K would have seen.
    uv: np.ndarray
    #: (n,) — 1 for a marker corner, `chess_weight` for a chessboard corner.
    weights: np.ndarray
    #: The two planar poses landmark→camera, best first: `[(R, t, rms_px), ...]`.
    cands: list[tuple[np.ndarray, np.ndarray, float]]
    side_px: float = 0.0
    view_angle_deg: float = 0.0
    n_markers: int = 1
    n_chess: int = 0

    @property
    def corners(self) -> np.ndarray:
        """The seen points; for a bare tag, its four corners."""
        return self.uv


#: A bare tag's sighting is a landmark sighting with four points.
TagObs = LandmarkObs


@dataclass
class FrameObs:
    """Everything usable that one image showed, all groups together."""

    name: str
    size: tuple[int, int]                         # (width, height)
    tags: list[LandmarkObs] = field(default_factory=list)
    #: Sightings turned away: `(landmark key, reason)`; key −1 is the image.
    dropped: list[tuple[object, str]] = field(default_factory=list)
    #: How crisp the markers are in this image (see `_sharpness`), or None
    #: when it was not measured. Only meaningful relative to other frames of
    #: the same camera and scene.
    sharpness: float | None = None

    def of(self, group: str) -> list[LandmarkObs]:
        return [t for t in self.tags if t.group == group]

    def ids(self, group: str | None = None) -> list:
        return [t.id for t in self.tags if group is None or t.group == group]


def _order(key):
    """Sort key for landmark keys: ids numerically, tile names by their number."""
    if isinstance(key, (int, np.integer)):
        return (0, int(key), "")
    m = re.search(r"(\d+)$", str(key))
    return (1, int(m.group(1)) if m else 0, str(key))


# ── SO(3), kept plain so it ports ─────────────────────────────────────────

def _skew(v: np.ndarray) -> np.ndarray:
    """(..., 3) → (..., 3, 3) cross-product matrices."""
    v = np.asarray(v, float)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _abc(theta: np.ndarray):
    """sin(θ)/θ, (1−cos θ)/θ², (θ−sin θ)/θ³ with their series near zero."""
    small = theta < 1e-5
    th = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta ** 2 / 6.0, np.sin(th) / th)
    b = np.where(small, 0.5 - theta ** 2 / 24.0, (1.0 - np.cos(th)) / th ** 2)
    c = np.where(small, 1.0 / 6.0 - theta ** 2 / 120.0, (th - np.sin(th)) / th ** 3)
    return a, b, c


def _exp(r: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) → matrices (..., 3, 3). Rodrigues."""
    r = np.asarray(r, float)
    a, b, _ = _abc(np.linalg.norm(r, axis=-1))
    k = _skew(r)
    return np.eye(3) + a[..., None, None] * k + b[..., None, None] * (k @ k)


def _left_jac(r: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3): d(exp(r) p)/dr = −[exp(r) p]× · J_l(r)."""
    r = np.asarray(r, float)
    _, b, c = _abc(np.linalg.norm(r, axis=-1))
    k = _skew(r)
    return np.eye(3) + b[..., None, None] * k + c[..., None, None] * (k @ k)


def _log(R: np.ndarray) -> np.ndarray:
    """Rotation matrix → rotation vector, stable at 0 and at π."""
    R = np.asarray(R, float)
    cos = min(1.0, max(-1.0, (np.trace(R) - 1.0) / 2.0))
    theta = math.acos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-7:
        return v / 2.0
    if math.pi - theta < 1e-4:
        # sin θ → 0: read the axis off the symmetric part instead.
        s = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(s)))
        axis = s[:, i] / math.sqrt(max(s[i, i], 1e-12))
        if axis @ v < 0:
            axis = -axis
        return axis * theta
    return v * (theta / (2.0 * math.sin(theta)))


def _inv(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return R.T, -R.T @ t


def _mul(a, b) -> tuple[np.ndarray, np.ndarray]:
    """a∘b: apply b first, then a."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def _angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(float(np.linalg.norm(_log(Ra.T @ Rb))))


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid (R, t) with dst ≈ R·src + t."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((dst - cd).T @ (src - cs))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1.0, 1.0, d]) @ vt
    return R, cd - R @ cs


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Ideal pinhole projection of (N, 3) points under an a→camera pose."""
    x = np.asarray(pts, float) @ R.T + t
    z = np.where(np.abs(x[:, 2]) < 1e-9, 1e-9, x[:, 2])
    return np.stack([K[0, 0] * x[:, 0] / z + K[0, 2],
                     K[1, 1] * x[:, 1] / z + K[1, 2]], axis=1)


def _rms(err: np.ndarray) -> float:
    """rms point distance of an (n, 2) error array."""
    return float(np.sqrt(np.mean(np.sum(np.asarray(err) ** 2, axis=-1))))


# ── detection ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _dictionary(name: str):
    code = getattr(cv2.aruco, name, None)
    if not isinstance(code, int) or not name.startswith("DICT_"):
        raise ValueError(f"unknown ArUco dictionary {name!r}")
    return cv2.aruco.getPredefinedDictionary(code)


def _ippe(local: np.ndarray, uv: np.ndarray, K: np.ndarray):
    """Both poses of a planar point set (z = 0 in its own frame), best first:
    `[(R, t, rms_px)]`. Four points of one marker are enough."""
    obj = np.ascontiguousarray(local, np.float64).reshape(-1, 1, 3)
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj, np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2), K, None,
            flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    out = []
    for i in range(n):
        R = cv2.Rodrigues(rvecs[i])[0]
        t = np.asarray(tvecs[i], float).ravel()
        if not np.isfinite(R).all() or not np.isfinite(t).all() or t[2] <= 0:
            continue
        out.append((R, t, _rms(project(K, R, t, local) - uv)))
    out.sort(key=lambda c: c[2])
    return out


def _inside(p: np.ndarray, w: int, h: int, border: float) -> bool:
    p = np.asarray(p, float)
    return not ((p < border).any() or (p[..., 0] > w - 1 - border).any()
                or (p[..., 1] > h - 1 - border).any())


def frame_from_markers(name: str, size: tuple[int, int],
                       markers: dict[str, dict[int, np.ndarray]], intrinsics,
                       cfg: MapConfig = MapConfig(),
                       chess: dict[tuple[str, object], dict[int, np.ndarray]] | None = None,
                       check_border: bool = True) -> FrameObs:
    """A `FrameObs` from UNDISTORTED detections — the gate every sighting passes.

    `markers` is `{dictionary name: {marker id: (4, 2) corners}}`; `chess` is
    `{(group name, landmark key): {chessboard corner index: (2,) point}}`.
    `detect_frame` ends here; a caller with its own detector (or a test with
    synthetic projections) starts here. Markers no group claims are ignored.

    `check_border=False` is for a caller that has already tested the points
    against the sensor's edge where that test belongs — on the raw, distorted
    pixels. Undistortion moves points near the edge by many pixels, so the
    same test on undistorted points passes some that were cut by the sensor
    and fails some that were not.
    """
    K = np.asarray(intrinsics.K, float)
    w, h = size
    b = cfg.border_px
    frame = FrameObs(name=name, size=(int(w), int(h)))
    chess = chess or {}

    def inside(p):
        return not check_border or _inside(p, w, h, b)

    for spec in cfg.groups:
        seen = markers.get(spec.dictionary, {})
        by_key: dict[object, list[tuple[int, np.ndarray]]] = {}
        for mid in sorted(seen):
            key = spec.key_of(int(mid))
            if key is None:
                continue
            c = np.asarray(seen[mid], float).reshape(4, 2)
            if not np.isfinite(c).all():
                frame.dropped.append((key, "bad corners"))
            elif np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).min() < cfg.min_side_px:
                frame.dropped.append((key, "too small"))
            elif not inside(c):
                frame.dropped.append((key, "at the image border"))
            else:
                by_key.setdefault(key, []).append((int(mid), c))
        for key in sorted(by_key, key=_order):
            geo = spec.geometry(key)
            local, uv, wts, sides = [], [], [], []
            for mid, c in by_key[key]:
                local.append(geo.marker_corners[geo.marker_ids.index(mid)])
                uv.append(c)
                wts += [1.0] * 4
                sides.append(float(np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).min()))
            n_chess = 0
            for idx, pt in sorted(chess.get((spec.name, key), {}).items()):
                pt = np.asarray(pt, float).reshape(1, 2)
                if 0 <= idx < len(geo.chess) and np.isfinite(pt).all() and inside(pt):
                    local.append(geo.chess[idx][None])
                    uv.append(pt)
                    wts.append(cfg.chess_weight)
                    n_chess += 1
            obs = LandmarkObs(
                id=key, group=spec.name, local=np.concatenate(local), uv=np.concatenate(uv),
                weights=np.array(wts), cands=[], side_px=min(sides),
                n_markers=len(by_key[key]), n_chess=n_chess)
            why = _pose_gate(obs, K, cfg)
            if why:
                frame.dropped.append((key, why))
            else:
                frame.tags.append(obs)
    return frame


def _pose_gate(obs: LandmarkObs, K: np.ndarray, cfg: MapConfig) -> str | None:
    """Give a sighting its two planar poses and its viewing angle; the reason
    it is unusable, or None."""
    cands = _ippe(obs.local, obs.uv, K)
    if not cands:
        return "no planar pose"
    R, t, fit = cands[0]
    if fit > cfg.max_planar_rms_px:
        return "not planar"
    # The landmark's own origin may be off to one side of what was seen; the
    # line of sight is taken to the seen points' middle.
    mid_cam = R @ obs.local.mean(axis=0) + t
    cosang = abs(float(R[:, 2] @ mid_cam)) / max(float(np.linalg.norm(mid_cam)), 1e-9)
    angle = math.degrees(math.acos(min(1.0, cosang)))
    if angle > cfg.max_view_angle_deg:
        return "grazing angle"
    obs.cands, obs.view_angle_deg = cands, angle
    return None


def frame_from_corners(name: str, size: tuple[int, int], corners_by_id: dict, intrinsics,
                       cfg: MapConfig = MapConfig(), chess=None) -> FrameObs:
    """`frame_from_markers` for one dictionary: `{marker id: corners}` is taken
    to be in the first group's dictionary."""
    return frame_from_markers(name, size, {cfg.groups[0].dictionary: corners_by_id},
                              intrinsics, cfg, chess)


@lru_cache(maxsize=None)
def charuco_corner_offset() -> tuple[float, float]:
    """What THIS OpenCV's `CharucoDetector` adds to a chessboard corner, in
    pixels `(dx, dy)` — the one place the corner convention is settled.

    Everywhere in this module a pixel's CENTRE is on the integers, which is
    also where `cornerSubPix`, `projectPoints` and `undistortPoints` put it.
    OpenCV 4.x's `CharucoDetector` does not: it reports every chessboard
    corner half a pixel down and to the right of where it is — (+0.50, +0.50)
    px, measured under 4.13 on boards drawn by OpenCV itself — and 5.0 does
    not. Half a pixel on every corner is a camera matrix with its principal
    point half a pixel out and every pose tilted to match.

    This module is not affected: it does not use that detector. A tile's
    chessboard corners are found on their saddles by `_tile_chess_corners`,
    whose result is the same under both versions (its tests run on both).
    Code that does use `CharucoDetector` — the single-board detection kept
    for the native workbench, `charuco.detect_board` — subtracts this.

    Measured once per process on a board drawn by `generateImage`, not looked
    up by version number: a 4.x build that carries the fix, or a later build
    that loses it, is handled the same. `(0.0, 0.0)` when the detector is
    right, or when it finds nothing to measure on.
    """
    squares, cell, margin = (5, 7), 40, 20
    board = cv2.aruco.CharucoBoard(squares, 1.0, 0.7, _dictionary("DICT_4X4_50"))
    img = board.generateImage((squares[0] * cell + 2 * margin, squares[1] * cell + 2 * margin),
                              marginSize=margin, borderBits=1)
    try:
        corners, ids, _mc, _mi = cv2.aruco.CharucoDetector(board).detectBoard(img)
    except cv2.error:
        corners = ids = None
    if corners is None or ids is None or len(corners) < 6:
        _logger.warning("charuco_corner_offset: OpenCV %s could not read its own board; "
                     "assuming CharucoDetector corners need no correction", cv2.__version__)
        return 0.0, 0.0
    # A chessboard corner sits ON the boundary between pixels: at `cell * k +
    # margin` in pixel EDGES, half a pixel less where centres are integers.
    true = np.asarray(board.getChessboardCorners())[np.asarray(ids).ravel(), :2] * cell \
        + margin - 0.5
    dx, dy = (float(v) for v in np.median(np.asarray(corners).reshape(-1, 2) - true, axis=0))

    def convention(d: float) -> float:
        # The offset is a convention (pixel centres or pixel edges), not a
        # measurement: nothing, or half a pixel.
        for known in (0.0, 0.5, -0.5):
            if abs(d - known) <= 0.1:
                return known
        _logger.warning("charuco_corner_offset: OpenCV %s shifts chessboard corners by %.3f px, "
                     "neither 0 nor half a pixel; correcting by the measured value",
                     cv2.__version__, d)
        return round(d, 2)

    return convention(dx), convention(dy)


@lru_cache(maxsize=None)
def _marker_detector(dictionary: str):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    # The refinement window, as a fraction of one marker cell and capped in
    # pixels. OpenCV's defaults (0.3 of a cell, 5 px) leave a 30 px marker a
    # window of about one pixel, which barely moves the corner off the contour.
    # Half a cell is the most that still holds nothing but the corner's own
    # two edges: measured on rendered frames, larger windows start catching the
    # pattern's inner edges and throw corners by pixels.
    params.cornerRefinementWinSize = 9
    params.relativeCornerRefinmentWinSize = 0.5
    return cv2.aruco.ArucoDetector(_dictionary(dictionary), params)


_SADDLE_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01)
#: The refinement window never needs to be wider than this many pixels a side.
_SADDLE_MAX_HALF = 9
#: Mean difference between the patch round a corner and the same patch turned
#: half round, as a fraction of the corner's contrast, above which it is not
#: taken for a saddle. Rendered corners measure 0.01-0.03; real ones, from a
#: hand-held phone clip, 0.05 at the median and 0.18 at the 95th percentile
#: (uneven light does that and does no harm); a strip or a cable across the
#: corner 0.08-0.3. The two overlap, so this only stops the gross cases and
#: `_SADDLE_MAX_SHIFT` does the rest.
_SADDLE_ASYMMETRY = 0.20
#: How far the refined corner may sit from where the markers say it should be,
#: pixels. On the same real clip the two agree to 0.3 px at the median and
#: 1.5 px at the 99th percentile; something lying across the corner moves the
#: refiner by 1.5-2.8 px.
_SADDLE_MAX_SHIFT = 1.5


def _tile_chess_corners(gray: np.ndarray, spec: GroupSpec, key,
                        found: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """A tile's chessboard corners in the raw image: `{corner index: (2,)}`.

    The tile is flat, so one homography from its plane — fitted to the corners
    of the markers that were found — says where each chessboard corner should
    be; `cornerSubPix` then settles it on the saddle. A corner is only looked
    for between two found markers (OpenCV's own rule): that is what says the
    paper there was actually in view and not under the object.

    This is OpenCV's ChArUco interpolation done by hand, for two reasons. The
    port has to do it by hand anyway. And OpenCV's own answer depends on its
    version: measured on the same rendered frames, `CharucoDetector` 4.13
    returns every corner shifted by (+0.50, +0.50) px, 5.0 does not. Half a
    pixel is ten times these corners' scatter.
    """
    geo = spec.geometry(key)
    mids = [m for m in geo.marker_ids if m in found]
    if len(mids) < 2 or not len(geo.chess):
        return {}
    h, w = gray.shape[:2]
    plane = np.concatenate([geo.marker_corners[geo.marker_ids.index(m)][:, :2] for m in mids])
    pixels = np.concatenate([np.asarray(found[m], np.float64).reshape(4, 2) for m in mids])
    H, _ = cv2.findHomography(plane, pixels)
    if H is None:
        return {}
    centres = [geo.marker_corners[geo.marker_ids.index(m)].mean(axis=0)[:2] for m in mids]
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return {}
    # Between the corner and the nearest marker edge the paper is plain: a
    # band this wide along each board axis. A marker begins where a point is
    # further than the band from the corner along BOTH axes.
    band_mm = (spec.square_mm - spec.marker_mm) / 2.0
    edge = np.linspace(-1.0, 1.0, 9)
    ring = np.concatenate([np.column_stack([edge, np.full(9, -1.0)]),
                           np.column_stack([edge, np.full(9, 1.0)]),
                           np.column_stack([np.full(9, -1.0), edge]),
                           np.column_stack([np.full(9, 1.0), edge])])
    quadrants = 0.45 * band_mm * np.array([[1, 1], [-1, -1], [1, -1], [-1, 1.0]])
    out = {}
    for i, p in enumerate(geo.chess[:, :2]):
        if sum(np.linalg.norm(c - p) < 0.75 * spec.square_mm for c in centres) < 2:
            continue
        guess = cv2.perspectiveTransform(p.reshape(1, 1, 2), H).reshape(2)
        if not np.isfinite(guess).all():
            continue

        def clear(half):
            """Does the (image-aligned, square) window stay off the markers?
            Asked on the board, where the answer lives: seen at a slant the
            board's axes are no longer square to the image's, and a window
            that fits between the probes along the axes still pokes a corner
            into a marker (found in review: 2.7 px errors at 69 degrees)."""
            back = cv2.perspectiveTransform((guess + (half + 1.0) * ring).reshape(-1, 1, 2),
                                            Hinv).reshape(-1, 2) - p
            return bool((np.abs(back).min(axis=1) < 0.85 * band_mm).all())

        half = _SADDLE_MAX_HALF
        while half >= 2 and not clear(half):
            half -= 1
        if half < 2:
            continue                              # too small or too slanted to refine
        if not (half + 2 <= guess[0] < w - half - 2 and half + 2 <= guess[1] < h - half - 2):
            continue
        pt = guess.reshape(1, 1, 2).astype(np.float32)
        cv2.cornerSubPix(gray, pt, (half, half), (-1, -1), _SADDLE_CRITERIA)
        pt = pt.reshape(2).astype(np.float64)
        if not np.isfinite(pt).all() or np.linalg.norm(pt - guess) > _SADDLE_MAX_SHIFT:
            continue                              # not where the tile's markers put it
        # And is it a saddle? Two opposite quadrants dark, the other two
        # light. A finger, a cable or a glare across the corner leaves the
        # refiner sitting on some other gradient, which this tells apart.
        probes = cv2.perspectiveTransform((p + quadrants).reshape(-1, 1, 2), H).reshape(-1, 2)
        probes += pt - guess
        if not _inside(probes, w, h, 2.0):
            continue
        lum = [float(cv2.getRectSubPix(gray, (3, 3), (float(x), float(y))).mean())
               for x, y in probes]
        one, other = lum[:2], lum[2:]
        gap = min(max(one), max(other)) - max(min(one), min(other))   # < 0 when they separate
        contrast = abs(np.mean(one) - np.mean(other))
        if contrast < 20.0 or gap > -0.4 * contrast:
            continue
        # A saddle looks the same turned half round about its own point. A
        # thin thing lying across it off-centre keeps the four quadrants right
        # and still drags the refiner by pixels (measured: a 5 px strip 3 px
        # off centre, 2.2 px of error) — but it breaks that symmetry.
        patch = cv2.getRectSubPix(gray, (2 * half + 1, 2 * half + 1),
                                  (float(pt[0]), float(pt[1]))).astype(np.float64)
        if float(np.mean(np.abs(patch - patch[::-1, ::-1]))) > _SADDLE_ASYMMETRY * contrast:
            continue
        out[i] = pt
    return out


def _sharpness(gray: np.ndarray, quads: Sequence[np.ndarray]) -> float | None:
    """How crisp the markers are: the median, over markers, of the variance of
    the Laplacian inside the marker's box divided by the square of the box's
    contrast.

    Dividing by the contrast makes it a property of the edges rather than of
    the exposure. Motion blur and defocus both spread an edge over more
    pixels and both pull this down; it says nothing about which. It is a
    number for ranking frames of one clip against each other, nothing more.
    """
    h, w = gray.shape[:2]
    vals = []
    for q in quads:
        q = np.asarray(q, float).reshape(-1, 2)
        x0, y0 = np.floor(q.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 3
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        patch = gray[y0:y1, x0:x1]
        lo, hi = np.percentile(patch, [5, 95])
        if hi - lo < 10:
            continue
        vals.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()) / float(hi - lo) ** 2)
    return float(np.median(vals)) if vals else None


def drop_blurred(frames: Sequence[FrameObs], min_rel: float) -> int:
    """Empty the frames whose sharpness is under `min_rel` times the median
    sharpness of the set; returns how many. They stay in the list, with the
    reason, so the count of frames given and the count used still add up."""
    known = [f.sharpness for f in frames if f.sharpness is not None and f.tags]
    if min_rel <= 0 or len(known) < 5:
        return 0
    median = float(np.median(known))
    n = 0
    for f in frames:
        if f.tags and f.sharpness is not None and f.sharpness < min_rel * median:
            f.dropped.append((-1, f"blurred, sharpness {f.sharpness / median:.2f} of the "
                                  f"median"))
            f.tags = []
            n += 1
    return n


def detect_frame(image: np.ndarray, intrinsics, cfg: MapConfig = MapConfig(),
                 name: str = "") -> FrameObs:
    """Find every configured group's landmarks in one image (grey or BGR).

    One marker pass per dictionary in use, sub-pixel corners. For a tile with
    two or more of its markers found, the chessboard corners that lie between
    two found markers are located on their saddles (`_tile_chess_corners`).
    Everything is then undistorted with the given intrinsics. A marker id seen
    twice in one frame — a reflection, or the same sheet printed twice — is
    dropped both times: there is no telling which one the map means.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    K, D = np.asarray(intrinsics.K, float), np.asarray(intrinsics.D, float)

    def undistort(pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, K, D, P=K).reshape(-1, 2)

    raw: dict[str, dict[int, np.ndarray]] = {}      # as detected, distorted
    early: list[tuple[object, str]] = []            # turned away before the gate
    for dname in cfg.dictionaries():
        wanted = {i: g for g in cfg.groups if g.dictionary == dname for i in g.ids()}
        corners, ids, _rejected = _marker_detector(dname).detectMarkers(gray)
        found: dict[int, np.ndarray] = {}
        dup: set[int] = set()
        if ids is not None:
            for quad, mid in zip(corners, np.asarray(ids).ravel()):
                mid = int(mid)
                if mid not in wanted:
                    continue
                if mid in found:
                    dup.add(mid)
                else:
                    found[mid] = np.asarray(quad, np.float32).reshape(1, 4, 2)
        for mid in sorted(dup):
            found.pop(mid, None)
            early.append((wanted[mid].key_of(mid), "seen twice in one frame"))
        # The sensor's edge is a property of the raw image, so it is tested here.
        for mid in [m for m, q in found.items() if not _inside(q, w, h, cfg.border_px)]:
            found.pop(mid)
            early.append((wanted[mid].key_of(mid), "at the image border"))
        raw[dname] = found

    chess: dict[tuple[str, object], dict[int, np.ndarray]] = {}
    for spec in cfg.groups:
        if spec.kind != "tile":
            continue
        found = raw.get(spec.dictionary, {})
        for key in spec.keys():
            seen = _tile_chess_corners(gray, spec, key, found)
            seen = {i: p for i, p in seen.items() if _inside(p, w, h, cfg.border_px)}
            if seen:
                pts = undistort(np.array(list(seen.values())))
                chess[(spec.name, key)] = dict(zip(seen, pts))
    markers = {dname: {mid: undistort(q) for mid, q in found.items()}
               for dname, found in raw.items()}
    frame = frame_from_markers(name, (w, h), markers, intrinsics, cfg, chess,
                               check_border=False)
    frame.dropped.extend(early)
    frame.sharpness = _sharpness(gray, [q for found in raw.values() for q in found.values()])
    return frame


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if folder.is_file():
        return [folder]
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def detect_folder(folder: str | Path, intrinsics, cfg: MapConfig = MapConfig(),
                  expect_size: tuple[int, int] | None = None,
                  every: int = 1, on_frame=None) -> list[FrameObs]:
    """`detect_frame` over a folder of photos, in name order.

    An unreadable file, or one whose size is not the size the intrinsics were
    solved at, comes back as a frame with no landmarks and the reason in
    `dropped` under key −1 — a camera matrix applied at the wrong resolution
    gives a plausible pose that is simply wrong, so it is refused, not rescaled.
    """
    frames = []
    for path in list_images(folder)[::max(1, int(every))]:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            f = FrameObs(name=path.name, size=(0, 0), dropped=[(-1, "unreadable image")])
        elif expect_size is not None and (img.shape[1], img.shape[0]) != tuple(expect_size):
            f = FrameObs(name=path.name, size=(img.shape[1], img.shape[0]),
                         dropped=[(-1, f"image is {img.shape[1]}x{img.shape[0]}, intrinsics "
                                       f"are for {expect_size[0]}x{expect_size[1]}")])
        else:
            f = detect_frame(img, intrinsics, cfg, name=path.name)
        frames.append(f)
        if on_frame is not None:
            on_frame(f)
    return frames


DETECTIONS_SCHEMA = "orbiter.detections"


def frames_to_json(frames: Sequence[FrameObs], intrinsics) -> dict:
    """What a set of images showed, without the images: every usable sighting
    with its points where the SENSOR recorded them (raw pixels, the camera
    model the detection ran under taken out again), so the same detections can
    be solved under any camera. A few hundred bytes per sighting against
    megabytes per photograph — a run kept this way can be solved again, and
    tested, without its photographs."""
    out = []
    for f in frames:
        seen = []
        for o in f.tags:
            flat = bool(np.all(o.local[:, 2] == 0.0))
            local = o.local[:, :2] if flat else o.local
            seen.append({
                "id": o.id, "group": o.group, "markers": int(o.n_markers),
                "chess": int(o.n_chess), "side_px": round(float(o.side_px), 2),
                "local": [[round(float(v), 4) for v in p] for p in local],
                "raw": [[round(float(v), 2) for v in p] for p in _raw_pixels(o.uv, intrinsics)]})
        out.append({"name": f.name, "size": [int(f.size[0]), int(f.size[1])],
                    "sharpness": f.sharpness, "landmarks": seen,
                    "turned_away": [[k, why] for k, why in f.dropped]})
    return {"schema": DETECTIONS_SCHEMA, "version": 1, "pixels": "raw", "frames": out}


def frames_from_json(doc: dict, intrinsics, cfg: MapConfig = MapConfig()) -> list[FrameObs]:
    """The frames of `frames_to_json` under `intrinsics` and `cfg`: the points
    undistorted with this camera, the weights this config gives, and every
    sighting through the pose gate again — as `reproject_frames` does."""
    if doc.get("schema") != DETECTIONS_SCHEMA:
        raise ValueError(f"not a detections file: schema is {doc.get('schema')!r}")
    K = np.asarray(intrinsics.K, float)
    frames = []
    for item in doc["frames"]:
        f = FrameObs(name=str(item["name"]), size=(int(item["size"][0]), int(item["size"][1])),
                     dropped=[(k, why) for k, why in item.get("turned_away", [])],
                     sharpness=item.get("sharpness"))
        for s in item["landmarks"]:
            try:
                cfg.group(s["group"])
            except ValueError:
                continue                          # a group this config does not have
            local = np.asarray(s["local"], float)
            if local.shape[1] == 2:
                local = np.column_stack([local, np.zeros(len(local))])
            n_markers = int(s["markers"])
            obs = LandmarkObs(
                id=s["id"], group=s["group"], local=local,
                uv=_ideal_pixels(np.asarray(s["raw"], float), intrinsics),
                weights=np.where(np.arange(len(local)) < 4 * n_markers, 1.0, cfg.chess_weight),
                cands=[], side_px=float(s.get("side_px", 0.0)), n_markers=n_markers,
                n_chess=int(s.get("chess", 0)))
            why = _pose_gate(obs, K, cfg)
            if why:
                f.dropped.append((obs.id, why))
            else:
                f.tags.append(obs)
        frames.append(f)
    return frames


def load_intrinsics(path: str | Path) -> tuple[Intrinsics, tuple[int, int] | None]:
    """Intrinsics from JSON, and the image size they belong to when stated.

    Accepts the per-eye block the server stores (`{"width", "height", "fx",
    "fy", "cx", "cy", "dist": [...]}`), the same nested under `"intrinsics"`,
    or `{"K": [[...]], "dist": [...]}`.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data.get("intrinsics"), dict):
        data = data["intrinsics"]
    if "K" in data:
        k = np.asarray(data["K"], float).reshape(3, 3)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    else:
        fx, fy, cx, cy = (float(data[n]) for n in ("fx", "fy", "cx", "cy"))
    dist = data.get("dist", data.get("D", data.get("distortion")))
    dist = (0.0,) * 5 if dist is None else tuple(float(v) for v in np.asarray(dist).ravel())
    size = None
    if "width" in data and "height" in data:
        size = (int(data["width"]), int(data["height"]))
    return Intrinsics(float(fx), float(fy), float(cx), float(cy), dist), size


# ── the engine: reprojection over landmark poses and frame poses ──────────

class _Problem:
    """Point reprojection as a function of landmark poses and frame poses.

    Landmarks are landmark→map `(r, t)`, frames are map→camera `(r, t)`,
    rotations as rotation vectors. One row per observed POINT: which frame saw
    it, which landmark it is on, where on that landmark, where in the image,
    and its weight. Any subset of landmarks or frames may be held fixed, which
    makes this one class the map solve (one landmark fixed), the localiser (all
    landmarks fixed, one frame free) and the moved-landmark estimate (frames
    fixed, one landmark free).
    """

    def __init__(self, K, f_idx, l_idx, local, uv, w, lm_r, lm_t, frame_r, frame_t,
                 free_lm, free_frames):
        self.fx, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        self.f_idx = np.asarray(f_idx, int)
        self.l_idx = np.asarray(l_idx, int)
        self.local = np.asarray(local, float).reshape(-1, 3)
        self.uv = np.asarray(uv, float).reshape(-1, 2)
        self.w = np.asarray(w, float).reshape(-1)
        self.lm_r, self.lm_t = np.array(lm_r, float), np.array(lm_t, float)
        self.frame_r, self.frame_t = np.array(frame_r, float), np.array(frame_t, float)
        free_lm = np.asarray(free_lm, bool)
        free_frames = np.asarray(free_frames, bool)
        self.lm_slot = np.full(len(free_lm), -1)
        self.lm_slot[free_lm] = np.arange(free_lm.sum())
        self.frame_slot = np.full(len(free_frames), -1)
        self.frame_slot[free_frames] = np.arange(free_frames.sum())
        self.n_lm_par = 6 * int(free_lm.sum())
        self.n_par = self.n_lm_par + 6 * int(free_frames.sum())
        self.free_lm, self.free_frames = free_lm, free_frames
        self.n_res = self.uv.size

    def x0(self) -> np.ndarray:
        return np.concatenate([
            np.hstack([self.lm_r, self.lm_t])[self.free_lm].ravel(),
            np.hstack([self.frame_r, self.frame_t])[self.free_frames].ravel()])

    def unpack(self, x):
        lr, lt = self.lm_r.copy(), self.lm_t.copy()
        fr, ft = self.frame_r.copy(), self.frame_t.copy()
        a = x[:self.n_lm_par].reshape(-1, 6)
        b = x[self.n_lm_par:].reshape(-1, 6)
        lr[self.free_lm], lt[self.free_lm] = a[:, :3], a[:, 3:]
        fr[self.free_frames], ft[self.free_frames] = b[:, :3], b[:, 3:]
        return lr, lt, fr, ft

    def _geometry(self, x):
        lr, lt, fr, ft = self.unpack(x)
        # The point's offset from its landmark's origin, in map axes: (P, 3).
        arm = np.einsum("pij,pj->pi", _exp(lr)[self.l_idx], self.local)
        q = arm + lt[self.l_idx]
        Rf = _exp(fr)[self.f_idx]                                # (P, 3, 3)
        y = np.einsum("pij,pj->pi", Rf, q)                       # rotated, not yet shifted
        return lr, fr, arm, Rf, y, y + ft[self.f_idx]

    def errors(self, x) -> np.ndarray:
        """(P, 2) pixel errors, unweighted."""
        X = self._geometry(x)[-1]
        z = np.where(X[:, 2] < 1e-6, 1e-6, X[:, 2])
        return np.stack([self.fx * X[:, 0] / z + self.cx,
                         self.fy * X[:, 1] / z + self.cy], axis=1) - self.uv

    def residuals(self, x) -> np.ndarray:
        return (self.errors(x) * self.w[:, None]).ravel()

    def jacobian(self, x, sparse: bool = False):
        lr, fr, arm, Rf, y, X = self._geometry(x)
        P = len(self.f_idx)
        z = np.where(X[:, 2] < 1e-6, 1e-6, X[:, 2])
        # d(u, v)/dX, weighted: (P, 2, 3)
        Jp = np.zeros((P, 2, 3))
        Jp[:, 0, 0] = self.fx / z
        Jp[:, 0, 2] = -self.fx * X[:, 0] / z ** 2
        Jp[:, 1, 1] = self.fy / z
        Jp[:, 1, 2] = -self.fy * X[:, 1] / z ** 2
        Jp *= self.w[:, None, None]
        rows = np.arange(P * 2).reshape(P, 2)[..., None]         # (P, 2, 1)
        r_idx, c_idx, vals = [], [], []

        fslot = self.frame_slot[self.f_idx]
        keep = fslot >= 0
        if keep.any():
            Jl = _left_jac(fr)[self.f_idx]                       # (P, 3, 3)
            d_r = -np.einsum("pab,pbc,pcd->pad", Jp, _skew(y), Jl)
            block = np.concatenate([d_r, Jp], axis=-1)[keep]     # (p, 2, 6)
            cols = self.n_lm_par + 6 * fslot[keep][:, None, None] + np.arange(6)
            r_idx.append(np.broadcast_to(rows[keep], block.shape).ravel())
            c_idx.append(np.broadcast_to(cols, block.shape).ravel())
            vals.append(block.ravel())

        lslot = self.lm_slot[self.l_idx]
        keep = lslot >= 0
        if keep.any():
            JpR = np.einsum("pab,pbc->pac", Jp, Rf)              # d/dq, also d/dt_landmark
            Jl = _left_jac(lr)[self.l_idx]
            d_r = -np.einsum("pab,pbc,pcd->pad", JpR, _skew(arm), Jl)
            block = np.concatenate([d_r, JpR], axis=-1)[keep]
            cols = 6 * lslot[keep][:, None, None] + np.arange(6)
            r_idx.append(np.broadcast_to(rows[keep], block.shape).ravel())
            c_idx.append(np.broadcast_to(cols, block.shape).ravel())
            vals.append(block.ravel())

        r_idx, c_idx, vals = (np.concatenate(a) for a in (r_idx, c_idx, vals))
        if sparse:
            from scipy.sparse import csr_matrix
            return csr_matrix((vals, (r_idx, c_idx)), shape=(self.n_res, self.n_par))
        J = np.zeros((self.n_res, self.n_par))
        J[r_idx, c_idx] = vals
        return J

    def solve(self, huber_px: float, max_nfev: int = 100):
        """Minimise; returns (x, (P, 2) unweighted errors at x, jacobian or None).

        The Jacobian (weighted, dense) is handed back only for the small
        problems that want a covariance from it.
        """
        x0 = self.x0()
        if self.n_par == 0:
            return x0, self.errors(x0), np.zeros((self.n_res, 0))
        # Dense with an exact trust-region step while it fits in memory; a map
        # of a few dozen landmarks over a few hundred frames does. Beyond that
        # the sparse Jacobian and LSMR.
        sparse = self.n_res * self.n_par > 8_000_000
        sol = least_squares(
            self.residuals, x0, jac=lambda v: self.jacobian(v, sparse=sparse),
            method="trf", loss="huber", f_scale=huber_px, x_scale="jac",
            tr_solver="lsmr" if sparse else "exact", max_nfev=max_nfev,
            xtol=1e-10, ftol=1e-10, gtol=1e-10)
        J = self.jacobian(sol.x, sparse=False) if self.n_par <= 12 else None
        return sol.x, self.errors(sol.x), J


def _group_rms(err: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    """rms point distance per group of rows; NaN for a group with no rows."""
    d2 = np.sum(err ** 2, axis=1)
    count = np.bincount(idx, minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.bincount(idx, weights=d2, minlength=n) / count)


# ── the map ───────────────────────────────────────────────────────────────

@dataclass
class MarkerMap:
    """Where every landmark of ONE group is: a pose each, in the group's own
    frame. A landmark's points follow from its pose and its printed geometry."""

    spec: GroupSpec
    #: key → landmark→map (R, t).
    poses: dict[object, tuple[np.ndarray, np.ndarray]]
    rms_px: dict[object, float] = field(default_factory=dict)
    observations: dict[object, int] = field(default_factory=dict)
    suspect: list = field(default_factory=list)
    unconnected: list = field(default_factory=list)
    #: "tag:<id>" / "tile:<name>" — the gauge landmark's own frame — or "axis"
    #: after `fit_axis`.
    frame: str = ""
    summary: dict = field(default_factory=dict)
    axis: dict | None = None

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def dictionary(self) -> str:
        return self.spec.dictionary

    @property
    def tag_side_mm(self) -> float:
        return self.spec.marker_mm

    @property
    def reference(self):
        """The gauge landmark's key, or None once the map has left its frame."""
        kind, _, key = self.frame.partition(":")
        if kind == "tag" and key.isdigit():
            return int(key)
        return key if kind == "tile" and key in self.poses else None

    def ids(self) -> list:
        return sorted(self.poses, key=_order)

    def tag_pose(self, key) -> tuple[np.ndarray, np.ndarray]:
        """Landmark→map (R, t)."""
        return self.poses[key]

    def to_map(self, key, local: np.ndarray) -> np.ndarray:
        """Points given in a landmark's own frame, in the map frame."""
        R, t = self.poses[key]
        return np.asarray(local, float) @ R.T + t

    @property
    def corners(self) -> dict:
        """key → every point of the landmark in the map frame, mm: a bare tag's
        four corners; a tile's marker corners (four per marker, id order) then
        its chessboard corners."""
        return {k: self.to_map(k, self.spec.geometry(k).points()) for k in self.poses}

    def config(self, base: MapConfig | None = None) -> MapConfig:
        """Detection settings for this group alone."""
        return replace(base or MapConfig(), groups=(self.spec,))

    def transformed(self, R: np.ndarray, t: np.ndarray, frame: str) -> "MarkerMap":
        """The same map in another frame: X_new = R·X_old + t."""
        return replace(self, poses={k: (R @ Rk, R @ tk + t) for k, (Rk, tk) in
                                    self.poses.items()},
                       frame=frame, summary=dict(self.summary))

    def to_json(self) -> dict:
        r = lambda a, n=4: [round(float(v), n) for v in np.asarray(a).ravel()]
        landmarks = []
        for k in self.ids():
            geo = self.spec.geometry(k)
            R, t = self.poses[k]
            item = {
                "id": k if isinstance(k, str) else int(k),
                "marker_ids": list(geo.marker_ids),
                "R": [r(row, 8) for row in R], "t_mm": r(t),
                "corners_mm": [r(p) for p in self.to_map(k, geo.marker_corners.reshape(-1, 3))],
                "rms_px": round(float(self.rms_px.get(k, 0.0)), 4),
                "observations": int(self.observations.get(k, 0)),
                "suspect": k in self.suspect,
            }
            if len(geo.chess):
                item["chess_mm"] = [r(p) for p in self.to_map(k, geo.chess)]
            landmarks.append(item)
        out = dict(self.spec.to_json())
        out.update({
            "tag_side_mm": self.spec.marker_mm, "frame": self.frame,
            "corner_order": "per marker: top-left, top-right, bottom-right, bottom-left "
                            "as printed; markers in id order",
            "landmarks": landmarks,
            "unconnected": [k if isinstance(k, str) else int(k) for k in self.unconnected],
            "summary": self.summary,
        })
        if self.axis is not None:
            out["axis"] = self.axis
        return out

    @classmethod
    def from_json(cls, data: dict) -> "MarkerMap":
        spec = GroupSpec.from_json(data)
        items = data["landmarks"]
        key = (lambda v: v) if spec.kind == "tile" else int
        return cls(
            spec=spec,
            poses={key(i["id"]): (np.asarray(i["R"], float).reshape(3, 3),
                                  np.asarray(i["t_mm"], float).reshape(3)) for i in items},
            rms_px={key(i["id"]): float(i.get("rms_px", 0.0)) for i in items},
            observations={key(i["id"]): int(i.get("observations", 0)) for i in items},
            suspect=[key(i["id"]) for i in items if i.get("suspect")],
            unconnected=[key(v) for v in data.get("unconnected", [])],
            frame=data.get("frame", ""), summary=data.get("summary", {}),
            axis=data.get("axis"))

    def save(self, path: str | Path) -> None:
        save_maps(path, [self])

    @classmethod
    def load(cls, path: str | Path, group: str | None = None) -> "MarkerMap":
        """One group's map from a file; `group` is needed when it holds several."""
        maps = load_maps(path)
        if group is None:
            if len(maps) != 1:
                raise ValueError(f"{path} holds groups {sorted(maps)}; say which one")
            return next(iter(maps.values()))
        if group not in maps:
            raise ValueError(f"{path} has no group {group!r}; it holds {sorted(maps)}")
        return maps[group]


def save_maps(path: str | Path, maps: Iterable[MarkerMap]) -> None:
    """`map.json`: every group's map, each in its own frame."""
    data = {"schema": SCHEMA, "version": SCHEMA_VERSION, "units": "mm",
            "groups": [m.to_json() for m in maps]}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_maps(path: str | Path) -> dict[str, MarkerMap]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        schema = data.get("schema") if isinstance(data, dict) else None
        raise ValueError(f"not a marker map: schema is {schema!r}")
    if int(data.get("version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"marker map version {data.get('version')} is not the version "
                         f"this code reads ({SCHEMA_VERSION}); rebuild the map")
    maps = [MarkerMap.from_json(g) for g in data["groups"]]
    return {m.name: m for m in maps}


def config_for(maps: Iterable[MarkerMap], base: MapConfig | None = None) -> MapConfig:
    """Detection settings that find exactly the groups of these maps."""
    return replace(base or MapConfig(), groups=tuple(m.spec for m in maps))


@dataclass
class BuildResult:
    map: MarkerMap
    #: Frame name → map→camera (R, t) for the frames the solve used.
    frame_poses: dict[str, tuple[np.ndarray, np.ndarray]]
    #: Landmark key → rms of each of its sightings, pixels (what the flag reads).
    sighting_rms: dict[object, list[float]]


def _components(nodes: Iterable, edges: Iterable[tuple]) -> list[set]:
    adj: dict[object, set] = {n: set() for n in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen: set = set()
    out = []
    for n in adj:
        if n in seen:
            continue
        comp, stack = set(), [n]
        while stack:
            v = stack.pop()
            if v in comp:
                continue
            comp.add(v)
            stack.extend(adj[v] - comp)
        seen |= comp
        out.append(comp)
    return out


#: A pair's relative pose is proposed from at most this many of its frames …
_MAX_HYP_FRAMES = 8
#: … voted on by about this many (evenly spread; more only costs time) …
_MAX_VOTERS = 60
#: … and one frame's disagreement with a hypothesis counts for at most this.
_SCORE_CAP_PX = 20.0


def _pair_transform(K, sightings):
    """Landmark b in landmark a's frame, by consensus over the frames that see
    both.

    `sightings` is `[(LandmarkObs a, LandmarkObs b), ...]`. Every frame proposes
    up to four relative poses (two IPPE candidates each side). A proposal is
    scored in every OTHER frame: carry b's points through it from whichever of
    a's candidates fits best, and the same the other way round. The right
    relative pose is the same in all frames; a mirror twin belongs to one.

    Returns `(R, t, score_px, n_frames)`.
    """
    order = sorted(range(len(sightings)),
                   key=lambda i: -min(sightings[i][0].side_px, sightings[i][1].side_px))
    hyps = []
    for i in order[:_MAX_HYP_FRAMES]:
        a, b = sightings[i]
        for Ra, ta, ea in a.cands:
            for Rb, tb, eb in b.cands:
                R, t = _mul(_inv(Ra, ta), (Rb, tb))
                hyps.append((R, t, i, ea + eb))

    # The voters, stacked: both candidates of each side (a lone candidate is
    # repeated) and the seen points padded to a common count, so one
    # hypothesis is scored in all of them at once.
    voters = np.arange(0, len(sightings), max(1, len(sightings) // _MAX_VOTERS))

    def stack(side):
        obs = [sightings[j][side] for j in voters]
        n = max(len(o.uv) for o in obs)
        local, uv, mask = (np.zeros((len(obs), n, 3)), np.zeros((len(obs), n, 2)),
                           np.zeros((len(obs), n)))
        for v, o in enumerate(obs):
            local[v, :len(o.uv)], uv[v, :len(o.uv)], mask[v, :len(o.uv)] = o.local, o.uv, 1.0
        R = np.array([[o.cands[0][0], o.cands[-1][0]] for o in obs])       # (V, 2, 3, 3)
        t = np.array([[o.cands[0][1], o.cands[-1][1]] for o in obs])       # (V, 2, 3)
        return R, t, local, uv, mask

    def carried(R, t, pts, uv, mask):
        """rms of `pts` (V, n, 3) seen through each voter's two poses: (V, 2)."""
        x = np.einsum("vcij,vpj->vcpi", R, pts) + t[:, :, None, :]
        z = np.where(x[..., 2] < 1e-6, 1e-6, x[..., 2])
        proj = np.stack([K[0, 0] * x[..., 0] / z + K[0, 2],
                         K[1, 1] * x[..., 1] / z + K[1, 2]], axis=-1)
        d2 = np.sum((proj - uv[:, None]) ** 2, axis=-1) * mask[:, None]
        return np.sqrt(d2.sum(axis=-1) / mask.sum(axis=-1)[:, None])

    Ra, ta, La, Ua, Ma = stack(0)
    Rb, tb, Lb, Ub, Mb = stack(1)
    best = None
    for R, t, src, own in hyps:
        Rinv, tinv = _inv(R, t)
        err = np.minimum(carried(Ra, ta, Lb @ R.T + t, Ub, Mb).min(axis=1),
                         carried(Rb, tb, La @ Rinv.T + tinv, Ua, Ma).min(axis=1))
        err = np.minimum(err, _SCORE_CAP_PX)[voters != src]
        # With one frame there is nothing to vote; the proposal's own IPPE
        # residuals are all that separates the four.
        key = (float(err.mean()) if len(err) else own, own)
        if best is None or key < best[0]:
            best = (key, R, t)
    return best[1], best[2], float(best[0][0]), len(sightings)


def _best_frame_pose(K, obs: Sequence[LandmarkObs], lm_pose: dict, second: bool = False):
    """A starting map→camera pose from the per-landmark planar candidates.

    Each visible landmark's two IPPE poses, chained through that landmark's
    place in the map, are each a guess at the camera; the guess that reprojects
    ALL visible points best wins. With `second`, also the best guess whose
    rotation differs from the winner by more than 5 degrees — the twin, if
    there is one.
    """
    pts = np.concatenate([o.local @ lm_pose[o.id][0].T + lm_pose[o.id][1] for o in obs])
    uv = np.concatenate([o.uv for o in obs])
    scored = []
    for o in obs:
        inv = _inv(*lm_pose[o.id])
        for Rc, tc, _ in o.cands:
            R, tt = _mul((Rc, tc), inv)
            if ((pts @ R.T + tt)[:, 2] <= 0).any():
                continue
            scored.append((_rms(project(K, R, tt, pts) - uv), R, tt))
    if not scored:
        return (None, None) if second else None
    scored.sort(key=lambda s: s[0])
    first = scored[0]
    if not second:
        return first[1], first[2]
    twin = next((s for s in scored[1:] if _angle_deg(first[1], s[1]) > 5.0), None)
    return (first[1], first[2]), (None if twin is None else (twin[1], twin[2]))


def flag_outlier_tags(sighting_rms: dict, floor_px: float = 2.0,
                      ratio: float = 4.0, min_frac: float = 0.3,
                      min_sightings: int = 3) -> dict:
    """Landmarks whose residual is consistently far above everybody else's.

    A tag that was knocked — or peeled and re-stuck — no longer sits where the
    map says, and every frame that sees it says so. For each landmark the bar
    is `max(floor_px, ratio x the median sighting rms of all OTHERS)`; it is
    flagged when at least `min_frac` of its sightings are over the bar. A
    fraction, not a mean: one blurred frame must not flag a landmark, and one
    that moved halfway through a pass is over the bar in only part of its
    frames.

    Returns `{key: {"median_px", "frac_over", "bar_px", "sightings"}}` for the
    flagged ones.
    """
    out = {}
    for key, vals in sighting_rms.items():
        if len(vals) < min_sightings:
            continue
        others = [v for k, vs in sighting_rms.items() if k != key for v in vs]
        typical = float(np.median(others)) if others else 0.0
        bar = max(floor_px, ratio * typical)
        v = np.asarray(vals, float)
        frac = float((v > bar).mean())
        if frac >= min_frac:
            out[key] = {"median_px": round(float(np.median(v)), 3),
                        "frac_over": round(frac, 3), "bar_px": round(bar, 3),
                        "sightings": int(len(v))}
    return out


def _refine_camera(K, obs: Sequence[LandmarkObs], lm_pose: dict, start, huber_px):
    """One frame's pose against fixed landmarks. Returns
    `(R, t, per-landmark rms, jacobian, rotation vector, (P, 2) errors, weights)`."""
    sizes = [len(o.uv) for o in obs]
    l_idx = np.repeat(np.arange(len(obs)), sizes)
    w = np.concatenate([o.weights for o in obs])
    prob = _Problem(
        K, np.zeros(len(l_idx), int), l_idx,
        np.concatenate([o.local for o in obs]), np.concatenate([o.uv for o in obs]), w,
        np.array([_log(lm_pose[o.id][0]) for o in obs]),
        np.array([lm_pose[o.id][1] for o in obs]),
        np.array([_log(start[0])]), np.array([start[1]]),
        np.zeros(len(obs), bool), np.ones(1, bool))
    x, err, J = prob.solve(huber_px)
    return _exp(x[:3]), x[3:].copy(), _group_rms(err, l_idx, len(obs)), J, x[:3], err, w


def build_map(frames: Sequence[FrameObs], intrinsics, cfg: MapConfig = MapConfig(),
              reference_id=None, group: str | None = None) -> BuildResult:
    """Solve the pose of every landmark of one group, from frames that each see
    two or more of them.

    1. Covisibility graph: landmarks are nodes, a frame seeing two is an edge.
       The largest connected component is the map; the rest is reported.
    2. Each edge gets a relative pose by consensus (`_pair_transform`) and a
       cost; landmarks are placed along the cheapest paths from the gauge one.
    3. Every frame gets a starting pose, then all landmark poses but the gauge
       one's and all frame poses are refined together on point reprojection
       with a Huber loss. Frames found on the mirror side are moved across,
       wild sightings are dropped, and the solve repeated.

    The gauge landmark — the most-seen one unless `reference_id` says otherwise
    — defines the map frame: its centre is the origin, its face is z = 0. Scale
    is the printed size of the landmarks, nothing else. Only this group's
    sightings are used; whatever else the frames show is another group's
    business, and may have moved.
    """
    spec = cfg.group(group)
    K = np.asarray(intrinsics.K, float)
    seen_names: set[str] = set()
    for f in frames:
        if f.name in seen_names:
            raise ValueError(f"two frames are both called {f.name!r}; frame names key the "
                             "poses that come back and must be unique")
        seen_names.add(f.name)
    rejected: list[dict] = []
    usable: list[tuple[FrameObs, list[LandmarkObs]]] = []
    for f in frames:
        whole = [r for i, r in f.dropped if isinstance(i, int) and i < 0]
        obs = f.of(spec.name)
        if whole:
            rejected.append({"name": f.name, "reason": whole[0]})
        elif not obs:
            rejected.append({"name": f.name, "reason": "no usable tags"})
        elif len(obs) < 2:
            rejected.append({"name": f.name, "reason": "only one tag"})
        else:
            usable.append((f, obs))
    if not usable:
        raise ValueError(f"no frame shows two or more landmarks of group {spec.name!r} "
                         f"together; nothing to build a map from ({len(frames)} frames given)")

    # 1. the graph
    pairs: dict[tuple, list[tuple[LandmarkObs, LandmarkObs]]] = {}
    count: dict[object, int] = {}
    for _, obs in usable:
        obs = sorted(obs, key=lambda o: _order(o.id))
        for o in obs:
            count[o.id] = count.get(o.id, 0) + 1
        for i, a in enumerate(obs):
            for b in obs[i + 1:]:
                pairs.setdefault((a.id, b.id), []).append((a, b))
    comps = _components(count, pairs)
    if reference_id is not None and reference_id not in count:
        raise ValueError(f"group {spec.name!r}: the landmark asked for as the map's frame, "
                         f"{reference_id!r}, is in no frame together with another")
    if reference_id is not None:
        main = next(c for c in comps if reference_id in c)
    else:
        main = max(comps, key=lambda c: (len(c), sum(count[i] for i in c)))
        reference_id = min(main, key=lambda i: (-count[i], _order(i)))
    seen_anywhere = {o.id for f in frames for o in f.of(spec.name)}
    unconnected = sorted(seen_anywhere - main, key=_order)

    kept: list[tuple[FrameObs, list[LandmarkObs]]] = []
    for f, obs in usable:
        if any(o.id in main for o in obs):
            kept.append((f, obs))
        else:
            rejected.append({"name": f.name, "reason": "tags not connected to the main group"})

    # 2. the layout: cheapest paths from the gauge landmark
    edges: dict[object, list] = {i: [] for i in main}
    for (a, b), sightings in pairs.items():
        if a not in main:
            continue
        R, t, score, n = _pair_transform(K, sightings)
        # Fewer shared frames, less trust: one frame cannot outvote its twin.
        cost = (score + 0.25) * (1.0 + 3.0 / n)
        edges[a].append((b, cost, R, t))                      # b in a's frame
        Ri, ti = _inv(R, t)
        edges[b].append((a, cost, Ri, ti))
    lm_pose: dict[object, tuple[np.ndarray, np.ndarray]] = {}
    heap = [(0.0, 0, reference_id, np.eye(3), np.zeros(3))]
    pushed = 0                                    # tie-breaker: arrays do not compare
    while heap:
        so_far, _, node, R, t = heapq.heappop(heap)
        if node in lm_pose:
            continue
        lm_pose[node] = (R, t)
        for other, cost, Rr, tr in edges[node]:
            if other not in lm_pose:
                pushed += 1
                Ro, to = _mul((R, t), (Rr, tr))
                heapq.heappush(heap, (so_far + cost, pushed, other, Ro, to))

    ids = sorted(main, key=_order)
    slot = {key: i for i, key in enumerate(ids)}

    # 3. frame poses, then everything together. One row per sighting (a
    # landmark in a frame), and under it one row per point.
    s_frame, s_lm, s_obs, frame_r, frame_t, names, frame_obs = [], [], [], [], [], [], []
    for f, obs in kept:
        pose = _best_frame_pose(K, obs, lm_pose)
        if pose is None:
            rejected.append({"name": f.name, "reason": "no starting pose"})
            continue
        k = len(names)
        names.append(f.name)
        frame_obs.append(obs)
        frame_r.append(_log(pose[0]))
        frame_t.append(pose[1])
        for o in obs:
            s_frame.append(k)
            s_lm.append(slot[o.id])
            s_obs.append(o)
    if not names:
        raise ValueError(f"group {spec.name!r}: no frame could be given a starting pose")
    s_frame, s_lm = np.array(s_frame), np.array(s_lm)
    sizes = np.array([len(o.uv) for o in s_obs])
    p_sight = np.repeat(np.arange(len(s_obs)), sizes)          # point → its sighting
    local = np.concatenate([o.local for o in s_obs])
    uv = np.concatenate([o.uv for o in s_obs])
    wts = np.concatenate([o.weights for o in s_obs])
    lm_r = np.array([_log(lm_pose[i][0]) for i in ids])
    lm_t = np.array([lm_pose[i][1] for i in ids])
    free_lm = np.array([i != reference_id for i in ids])

    def run(mask):
        """Solve with the sightings in `mask`; per-sighting rms, NaN where masked."""
        pm = mask[p_sight]
        prob = _Problem(K, s_frame[p_sight][pm], s_lm[p_sight][pm], local[pm], uv[pm],
                        wts[pm], lm_r, lm_t, np.array(frame_r), np.array(frame_t),
                        free_lm, np.ones(len(names), bool))
        x, err, _ = prob.solve(cfg.huber_px)
        return prob.unpack(x), _group_rms(err, p_sight[pm], len(s_obs))

    def by_landmark(rms):
        out: dict[object, list[float]] = {}
        for li, r in zip(s_lm, rms):
            if np.isfinite(r):
                out.setdefault(ids[li], []).append(float(r))
        return out

    mask = np.ones(len(s_obs), bool)
    (lm_r, lm_t, fr, ft), rms = run(mask)
    frame_r, frame_t = list(fr), list(ft)

    # A frame can start on the mirror side of the whole set of landmarks it
    # sees — the same twin a flat board has, when they are near coplanar — and
    # no joint refinement walks it back across. With the map now roughly
    # right, each frame's twin is tried on its own; if any frame changes
    # sides, everything is solved again.
    Rl = _exp(lm_r)
    solved = {key: (Rl[slot[key]], lm_t[slot[key]]) for key in ids}
    Rf_now = _exp(np.array(frame_r))
    flipped = 0
    for k, obs in enumerate(frame_obs):
        starts = _best_frame_pose(K, obs, solved, second=True)
        if starts[1] is None:
            continue                              # no second pose to be on
        here = s_frame == k
        # Per point, like `_rms` of the refits below: a tile's twenty points
        # against a lone marker's four must weigh the same on both sides.
        now = float(np.sqrt(np.sum(rms[here] ** 2 * sizes[here]) / sizes[here].sum()))
        # Both starts, not only the twin: after the joint solve the frame may
        # itself be sitting on what now scores as "the twin".
        tries = [_refine_camera(K, obs, solved, s, cfg.huber_px) for s in starts]
        best = min(tries, key=lambda o: _rms(o[5]))
        if _rms(best[5]) < 0.8 * now and _angle_deg(best[0], Rf_now[k]) > 2.0:
            frame_r[k], frame_t[k] = best[4], best[1]
            flipped += 1
    if flipped:
        (lm_r, lm_t, fr, ft), rms = run(mask)
        frame_r, frame_t = list(fr), list(ft)

    def prune(mask):
        """Take out what a mask leaves hanging, until nothing hangs.

        A frame left with one sighting holds nothing together; a landmark left
        with no sighting has no pose — its parameters would simply keep
        whatever the last solve left in them, and go into the map as if they
        meant something; a landmark no longer joined to the gauge one through
        shared frames floats free. The gauge landmark always stays.
        """
        mask = mask.copy()
        while True:
            per_frame = np.bincount(s_frame[mask], minlength=len(names))
            lone = mask & (per_frame[s_frame] < 2)
            if lone.any():
                mask &= ~lone
                continue
            alive = set(s_lm[mask].tolist()) | {slot[reference_id]}
            links = set()
            for k in np.unique(s_frame[mask]):
                here = s_lm[mask & (s_frame == k)].tolist()
                links.update((here[0], other) for other in here[1:])
            comp = next(c for c in _components(alive, links) if slot[reference_id] in c)
            adrift = mask & ~np.isin(s_lm, list(comp))
            if not adrift.any():
                return mask, comp
            mask &= ~adrift

    bar = max(cfg.outlier_floor_px, cfg.outlier_ratio * float(np.median(rms)))
    wild = rms > bar
    # A landmark that moved is wild in a block of its frames. Dropping those
    # would hide the very thing the flag exists to show, so the flag is read
    # first and a flagged landmark keeps all its sightings.
    by_tag = by_landmark(rms)
    flagged = flag_outlier_tags(by_tag, cfg.moved_floor_px, cfg.moved_ratio,
                                cfg.moved_min_frac)
    for key in flagged:
        wild &= s_lm != slot[key]
    dropped = int(wild.sum())
    # Always, not only when something was dropped: a landmark whose every
    # frame failed to get a starting pose has no sighting either.
    mask, in_map = prune(~wild)
    if not mask.all():
        if int(mask.sum()) < 2:
            raise ValueError(f"group {spec.name!r}: nothing consistent is left after "
                             "dropping outlier sightings; the photos do not agree on "
                             "where the landmarks are")
        (lm_r, lm_t, fr, ft), rms = run(mask)
        frame_r, frame_t = list(fr), list(ft)
        by_tag = by_landmark(rms)
        flagged = flag_outlier_tags(by_tag, cfg.moved_floor_px, cfg.moved_ratio,
                                    cfg.moved_min_frac)
    lost = [key for key in ids if slot[key] not in in_map]

    Rl = _exp(lm_r)
    poses = {key: (Rl[slot[key]], lm_t[slot[key]].copy()) for key in ids
             if slot[key] in in_map}
    good = rms[mask]
    used_frames = sorted(set(s_frame[mask].tolist()))
    reasons: dict[str, int] = {}
    for r in rejected:
        key = r["reason"].split(",")[0]
        reasons[key] = reasons.get(key, 0) + 1
    mine = set(spec.keys())
    turned: dict[str, int] = {}
    for f in frames:
        for i, why in f.dropped:
            if i in mine:
                turned[why] = turned.get(why, 0) + 1
    jkey = lambda k: k if isinstance(k, str) else int(k)
    summary = {
        "rms_px": round(float(np.sqrt(np.mean(good ** 2))), 4) if len(good) else None,
        "median_px": round(float(np.median(good)), 4) if len(good) else None,
        "frames_total": len(frames),
        "frames_used": len(used_frames),
        "frames_rejected": rejected,
        "rejected_by_reason": reasons,
        "tag_sightings_used": int(mask.sum()),
        "tag_sightings_dropped_as_outliers": dropped,
        "frames_moved_off_a_mirror_pose": flipped,
        "tag_sightings_turned_away": turned,
        "points_used": int(mask[p_sight].sum()),
        "chess_corners_used": int((mask[p_sight] & (wts != 1.0)).sum()),
        "reference_tag": jkey(reference_id),
        "tags_in_map": len(poses),
        "unconnected_tags": [jkey(i) for i in unconnected],
        "tags_lost_to_outliers": [jkey(i) for i in lost],
        "suspect_tags": {str(k): v for k, v in flagged.items()},
        "huber_px": cfg.huber_px,
        "chess_weight": cfg.chess_weight,
        "intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]),
                       "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "dist": [float(v) for v in np.asarray(intrinsics.D).ravel()]},
        "image_size": next(([int(v) for v in f.size] for f in frames if f.size[0]), None),
    }
    mm = MarkerMap(
        spec=spec, poses=poses,
        rms_px={k: float(np.sqrt(np.mean(np.square(v)))) for k, v in by_tag.items()},
        observations={k: len(v) for k, v in by_tag.items()},
        suspect=sorted((k for k in flagged if k in poses), key=_order),
        unconnected=sorted(set(unconnected) | set(lost), key=_order),
        frame=f"{spec.kind}:{reference_id}", summary=summary)
    Rf = _exp(np.array(frame_r))
    frame_poses = {names[k]: (Rf[k], np.asarray(frame_t[k], float)) for k in used_frames}
    return BuildResult(map=mm, frame_poses=frame_poses, sighting_rms=by_tag)


def build_maps(frames: Sequence[FrameObs], intrinsics, cfg: MapConfig = MapConfig(),
               ) -> tuple[dict[str, BuildResult], dict[str, str]]:
    """`build_map` for every configured group, each on its own.

    Returns the maps that could be built and, for the groups that could not,
    why — a group nobody filmed is not an error of the others.
    """
    built, skipped = {}, {}
    for spec in cfg.groups:
        try:
            built[spec.name] = build_map(frames, intrinsics, cfg, group=spec.name)
        except ValueError as exc:
            skipped[spec.name] = str(exc)
    return built, skipped


# ── the camera ────────────────────────────────────────────────────────────

#: Corner noise assumed when a fit is too small to measure its own: one tag
#: gives eight residuals for six unknowns, and its rms says nothing.
_SIGMA_FLOOR_PX = 0.3


@dataclass
class Localization:
    """A camera pose against one group's map, and how far to trust it."""

    #: map→camera, mm.
    R: np.ndarray
    t: np.ndarray
    rms_px: float
    #: Landmarks used, and the points on them.
    n_tags: int
    n_points: int
    #: Fraction of the image area inside the convex hull of the points used.
    coverage: float
    #: One-sigma of the camera centre (mm, root of the covariance trace) and of
    #: its orientation (degrees), from the Jacobian at the solution.
    sigma_pos_mm: float
    sigma_rot_deg: float
    #: rms of the best *different* pose over the rms of this one (the latter
    #: floored at the assumed corner noise). Near 1: a twin fits as well. inf:
    #: every start converged here.
    ambiguity_ratio: float
    weak: bool
    reasons: list[str]
    tag_rms_px: dict
    cov: np.ndarray | None = None                 # 6x6 over (rotation, t)
    group: str = ""

    @property
    def camera_centre(self) -> np.ndarray:
        """The camera's position in the map frame, mm."""
        return -self.R.T @ self.t

    def to_json(self) -> dict:
        return {
            "group": self.group,
            "R_map_to_camera": [[round(float(v), 8) for v in r] for r in self.R],
            "t_map_to_camera_mm": [round(float(v), 4) for v in self.t],
            "camera_centre_mm": [round(float(v), 4) for v in self.camera_centre],
            "rms_px": round(self.rms_px, 4), "tags": self.n_tags, "points": self.n_points,
            "coverage": round(self.coverage, 4),
            "sigma_pos_mm": round(self.sigma_pos_mm, 4),
            "sigma_rot_deg": round(self.sigma_rot_deg, 5),
            "ambiguity_ratio": (None if math.isinf(self.ambiguity_ratio)
                                else round(self.ambiguity_ratio, 3)),
            "weak": self.weak, "reasons": self.reasons,
            "tag_rms_px": {str(k): round(v, 4) for k, v in self.tag_rms_px.items()},
        }


def _hull_fraction(uv: np.ndarray, size: tuple[int, int]) -> float:
    hull = cv2.convexHull(np.ascontiguousarray(uv, np.float32))
    return float(cv2.contourArea(hull)) / max(size[0] * size[1], 1)


def localize(frame: FrameObs, mmap: MarkerMap, intrinsics,
             cfg: MapConfig | None = None, exclude: Iterable = (),
             try_twin: bool = True) -> Localization | None:
    """The camera pose from every landmark of the map's group the frame shows,
    as one PnP.

    Returns None when the frame shows no landmark of the map. A pose is
    returned even when it is weak — `weak` and `reasons` say so — because a
    caller with a temporal prior can still use it; a caller without one should
    not.

    What "weak" looks at, none of it the rms alone: the number of landmarks,
    how much of the frame their points span, the covariance of the pose from
    the Jacobian, and whether a second, different pose fits nearly as well.
    `try_twin=False` skips that last search (half the work) for callers that
    only want the pose; `ambiguity_ratio` is then inf.
    """
    huber = (cfg or MapConfig()).huber_px
    K = np.asarray(intrinsics.K, float)
    skip = set(exclude)
    obs = [o for o in frame.of(mmap.name) if o.id in mmap.poses and o.id not in skip]
    if not obs:
        return None
    first, twin = _best_frame_pose(K, obs, mmap.poses, second=True)
    if first is None:
        return None
    sols = []
    for start in (first, twin if try_twin else None):
        if start is not None:
            sol = _refine_camera(K, obs, mmap.poses, start, huber)
            sols.append((_rms(sol[5]), sol))
    sols.sort(key=lambda s: s[0])
    total, (R, t, rms, J, rvec, err, w) = sols[0]
    ratio = math.inf
    # Two starts that end in the same place are one pose, not two.
    if len(sols) == 2 and _angle_deg(R, sols[1][1][0]) > 2.0:
        ratio = sols[1][0] / max(total, _SIGMA_FLOOR_PX)

    # Covariance: sigma² (JᵀJ)⁻¹ with J the WEIGHTED Jacobian, so sigma is the
    # noise of a weight-1 point (a marker corner) — from the fit when it has
    # the degrees of freedom to know, never below the floor.
    n_res = err.size
    sigma2 = max(float(np.sum((err * w[:, None]) ** 2)) / max(n_res - 6, 1),
                 _SIGMA_FLOOR_PX ** 2)
    try:
        cov = sigma2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.inf)
    # Camera centre C = −Rᵀt: dC = −Rᵀ[t]× J_l dr − Rᵀ dt.
    Jl = _left_jac(rvec)
    Jc = np.hstack([-R.T @ _skew(t) @ Jl, -R.T])
    with np.errstate(invalid="ignore"):
        sigma_pos = float(np.sqrt(max(np.trace(Jc @ cov @ Jc.T), 0.0)))
        sigma_rot = math.degrees(float(np.sqrt(max(np.trace(Jl @ cov[:3, :3] @ Jl.T), 0.0))))
    if not math.isfinite(sigma_pos):
        sigma_pos = sigma_rot = math.inf

    uv = np.concatenate([o.uv for o in obs])
    coverage = _hull_fraction(uv, frame.size)
    dist = float(np.linalg.norm(t))
    reasons = []
    if len(obs) == 1 and len(uv) <= 4:
        reasons.append("one tag: a single flat square has a mirror pose")
    if coverage < 0.02:
        reasons.append(f"corners span {coverage * 100:.1f}% of the frame (small cluster)")
    if ratio < 2.0:
        reasons.append(f"a different pose fits almost as well (ratio {ratio:.2f})")
    if sigma_pos > 0.01 * dist:
        reasons.append(f"position uncertain to {sigma_pos:.1f} mm at {dist:.0f} mm")
    if sigma_rot > 1.0:
        reasons.append(f"orientation uncertain to {sigma_rot:.2f} deg")
    return Localization(
        R=R, t=t, rms_px=total, n_tags=len(obs), n_points=len(uv), coverage=coverage,
        sigma_pos_mm=sigma_pos, sigma_rot_deg=sigma_rot, ambiguity_ratio=ratio,
        weak=bool(reasons), reasons=reasons,
        tag_rms_px={o.id: float(r) for o, r in zip(obs, rms)}, cov=cov, group=mmap.name)


# ── a landmark that moved ─────────────────────────────────────────────────

@dataclass
class MovedTag:
    id: object
    median_px: float
    frac_over: float
    bar_px: float
    sightings: int
    #: How far the landmark now is from where the map has it, when it could be
    #: re-solved from the frames (needs two or more of them): centre shift in
    #: mm and rotation in degrees.
    shift_mm: float | None = None
    rotation_deg: float | None = None

    def to_json(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}


def check_moved(frames: Sequence[FrameObs], mmap: MarkerMap, intrinsics,
                cfg: MapConfig | None = None) -> tuple[list[MovedTag], dict]:
    """Which landmarks of a finished map are no longer where the map says.

    For each frame with three or more of the map's landmarks, each is left out
    in turn, the camera is solved from the others, and the left-out one's
    points are predicted. Leaving it out matters: a moved landmark inside the
    solve drags the pose toward itself and spreads its error over its
    neighbours. With only two in view there is no telling which of them moved,
    so such frames say nothing.

    Returns the flagged landmarks and everyone's leave-one-out rms per frame.
    """
    cfg = cfg or MapConfig()
    K = np.asarray(intrinsics.K, float)

    def predicted_rms(loc, o):
        return _rms(project(K, loc.R, loc.t, mmap.to_map(o.id, o.local)) - o.uv)

    # One at a time. A moved landmark also spoils the poses it takes part in,
    # so in a frame with few landmarks its innocent neighbours are predicted
    # badly too. The worst offender is taken out of every solve and the rest
    # are judged again, until nobody new stands out.
    out_of_play: set = set()
    while True:
        per_tag: dict[object, list[float]] = {}
        for f in frames:
            obs = [o for o in f.of(mmap.name) if o.id in mmap.poses]
            in_play = sum(o.id not in out_of_play for o in obs)
            for o in obs:
                if in_play - (o.id not in out_of_play) < 2:
                    continue                      # too few others to predict from
                loc = localize(f, mmap, intrinsics, cfg, exclude=out_of_play | {o.id},
                               try_twin=False)
                if loc is not None:
                    per_tag.setdefault(o.id, []).append(predicted_rms(loc, o))
        flagged = flag_outlier_tags(per_tag, cfg.moved_floor_px, cfg.moved_ratio,
                                    cfg.moved_min_frac)
        new = [key for key in flagged if key not in out_of_play]
        if not new:
            break
        out_of_play.add(max(new, key=lambda i: (flagged[i]["frac_over"],
                                                flagged[i]["median_px"])))
    flagged = {key: info for key, info in flagged.items() if key in out_of_play}

    out = []
    for key, info in sorted(flagged.items(), key=lambda kv: _order(kv[0])):
        moved = MovedTag(id=key, **info)
        # Where is it now? Cameras from the unflagged landmarks, then this one alone.
        f_idx, local, uv, w, fr, ft = [], [], [], [], [], []
        for f in frames:
            o = next((o for o in f.of(mmap.name) if o.id == key), None)
            if o is None:
                continue
            loc = localize(f, mmap, intrinsics, cfg, exclude=flagged, try_twin=False)
            if loc is None or loc.n_tags < 2:
                continue
            f_idx += [len(fr)] * len(o.uv)
            local.append(o.local)
            uv.append(o.uv)
            w.append(o.weights)
            fr.append(_log(loc.R))
            ft.append(loc.t)
        if len(fr) >= 2:
            R0, t0 = mmap.poses[key]
            prob = _Problem(K, f_idx, np.zeros(len(f_idx), int), np.concatenate(local),
                            np.concatenate(uv), np.concatenate(w),
                            np.array([_log(R0)]), np.array([t0]), np.array(fr), np.array(ft),
                            np.ones(1, bool), np.zeros(len(fr), bool))
            x, _, _ = prob.solve(cfg.huber_px)
            moved.shift_mm = float(np.linalg.norm(x[3:] - t0))
            moved.rotation_deg = _angle_deg(R0, _exp(x[:3]))
        out.append(moved)
    return out, per_tag


# ── the turntable axis ────────────────────────────────────────────────────

@dataclass
class AxisFit:
    """The platform's rotation axis, in the frame of the map that turns.

    The **observer** is whatever the turning map is measured against: the fixed
    camera ("fixed-camera" mode), or the reference group's frame — the room —
    when two groups were seen together ("two-groups" mode, camera free to move).
    """

    mode: str
    #: Unit vector in the turning map's frame, oriented out of the landmarks'
    #: faces ("up").
    direction: np.ndarray
    #: The point where the axis meets the best-fit plane of the landmark centres.
    origin: np.ndarray
    #: The same axis in the observer's frame: the camera's, or the room's.
    direction_observer: np.ndarray
    origin_observer: np.ndarray
    #: Radius of the circle the observer's origin describes around the axis as
    #: seen from the turning map, and its height above `origin` along the axis,
    #: mm. With a fixed camera this is the camera's circle.
    radius_mm: float
    height_mm: float
    #: One-sigma of the direction (degrees) and of the axis position across the
    #: axis (mm), from the Jacobian of the reprojection fit.
    direction_sigma_deg: float
    point_sigma_mm: float
    #: Platform angle per image, degrees, relative to the first used image,
    #: positive right-handed about `direction`.
    angles_deg: dict[str, float]
    #: Degrees of the circle the images cover. A short arc fixes the axis poorly.
    span_deg: float
    #: Reprojection rms when every image is solved freely, and when the turning
    #: map is forced onto one axis. Close together: the motion really is a
    #: rotation about one axis.
    rms_free_px: float
    rms_axis_px: float
    #: Each image's own observer origin against the fitted circle, mm.
    radial_rms_mm: float
    radial_max_mm: float
    axial_rms_mm: float
    axial_max_mm: float
    used: list[str]
    rejected: list[dict]
    warnings: list[str]
    #: Against the table's own angles, when given: +1 if the table's positive
    #: angle is right-handed about `direction`, the residuals after removing
    #: sign and offset, and measured degrees per commanded degree.
    table: dict | None = None
    #: X_axis = R · X_map + t — the turning map's frame → the axis frame (Z the
    #: axis, origin `origin`, X along the gauge landmark's x as far as Z allows).
    R_axis: np.ndarray = field(default_factory=lambda: np.eye(3))
    t_axis: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: Axis frame → observer, for the platform at the first used image's angle.
    observer_R: np.ndarray = field(default_factory=lambda: np.eye(3))
    observer_t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_json(self) -> dict:
        r = lambda a, n=4: [round(float(v), n) for v in np.asarray(a).ravel()]
        return {
            "mode": self.mode,
            "direction": r(self.direction, 7), "origin_mm": r(self.origin),
            "direction_in_observer": r(self.direction_observer, 7),
            "origin_in_observer_mm": r(self.origin_observer),
            "radius_mm": round(self.radius_mm, 3), "height_mm": round(self.height_mm, 3),
            "direction_sigma_deg": round(self.direction_sigma_deg, 5),
            "point_sigma_mm": round(self.point_sigma_mm, 4),
            "span_deg": round(self.span_deg, 2),
            "rms_free_px": round(self.rms_free_px, 4),
            "rms_axis_px": round(self.rms_axis_px, 4),
            "radial_rms_mm": round(self.radial_rms_mm, 4),
            "radial_max_mm": round(self.radial_max_mm, 4),
            "axial_rms_mm": round(self.axial_rms_mm, 4),
            "axial_max_mm": round(self.axial_max_mm, 4),
            "images_used": len(self.used), "images_rejected": self.rejected,
            "warnings": self.warnings, "table": self.table,
            "angles_deg": {k: round(v, 4) for k, v in self.angles_deg.items()},
            "R_map_to_axis": [r(row, 8) for row in self.R_axis],
            "t_map_to_axis_mm": r(self.t_axis),
            "R_axis_to_observer": [r(row, 8) for row in self.observer_R],
            "t_axis_to_observer_mm": r(self.observer_t),
        }


def _perp_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.eye(3)[int(np.argmin(np.abs(d)))]
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def _axis_from_poses(Rs: np.ndarray, ts: np.ndarray):
    """Closed-form axis from map→observer poses of a fixed observer.

    In the map frame the observer goes round the axis: its orientation
    `W_k = R_kᵀ` obeys `W_k = A(φ_k) W_0` and its origin
    `C_k = A(φ_k)(C_0 − p) + p`, A a rotation about the axis. So every relative
    rotation `W_k W_lᵀ` has the axis as its rotation vector's direction — the
    principal direction of those vectors is `d`. With `d` known, each pair
    gives two linear equations in the axis position across the axis:
    `(I − A) p = C_k − A·C_l`, in the plane perpendicular to `d`.

    Returns `(d, p, phi)` with `phi[k]` the signed angle of image k from
    image 0 about d, radians.
    """
    n = len(Rs)
    W = np.transpose(Rs, (0, 2, 1))
    C = -np.einsum("kij,kj->ki", W, ts)
    step = max(1, n // 30)
    pairs = [(k, l) for k in range(n) for l in range(k + 1, n)
             if n <= 60 or (l - k) % step == 0]
    S = np.zeros((3, 3))
    logs = {}
    for k, l in pairs:
        w = _log(W[k] @ W[l].T)
        logs[(k, l)] = w
        S += np.outer(w, w)
    d = np.linalg.eigh(S)[1][:, -1]
    e1, e2 = _perp_basis(d)
    A_rows, b_rows = [], []
    for (k, l), w in logs.items():
        phi = float(w @ d)
        c, s = math.cos(phi), math.sin(phi)
        ck = np.array([C[k] @ e1, C[k] @ e2])
        cl = np.array([C[l] @ e1, C[l] @ e2])
        rot = np.array([[c, -s], [s, c]])
        A_rows.append(np.eye(2) - rot)
        b_rows.append(ck - rot @ cl)
    p2 = np.linalg.lstsq(np.vstack(A_rows), np.concatenate(b_rows), rcond=None)[0]
    p = p2[0] * e1 + p2[1] * e2
    phi = np.array([float(_log(W[k] @ W[0].T) @ d) for k in range(n)])
    return d, p, phi


def _arc_covered_deg(angles_deg: np.ndarray) -> float:
    """Degrees of the circle the angles span: 360 minus the largest gap."""
    a = np.sort(np.asarray(angles_deg, float) % 360.0)
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    return float(360.0 - gaps.max())


def _stack_points(mmap: MarkerMap, obs_lists):
    """Map-frame points, pixels, weights and image index for a list (one entry
    per image) of sightings of `mmap`'s landmarks."""
    pts, uv, w, img = [], [], [], []
    for k, obs in enumerate(obs_lists):
        for o in obs:
            pts.append(mmap.to_map(o.id, o.local))
            uv.append(o.uv)
            w.append(o.weights)
            img += [k] * len(o.uv)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(uv), np.concatenate(w), np.array(img)


def fit_axis(frames: Sequence[FrameObs], mmap: MarkerMap, intrinsics,
             cfg: MapConfig | None = None,
             table_angles_deg: dict[str, float] | None = None,
             min_tags: int = 2, reference: MarkerMap | None = None) -> AxisFit:
    """The turntable's axis: `mmap` is the group that turns.

    **Fixed camera** (`reference=None`): the camera does not move, the
    platform turns under it. Every image is localised against `mmap`; the
    axis is what those camera poses turn about.

    **Two groups** (`reference` = the map of a group that stays put, the room):
    every image that shows both is localised against both, which gives the
    platform's pose in the room for that image — a measurement that does not
    care where the camera was. The camera may move between images.

    Either way the axis first comes in closed form from those per-image poses
    (`_axis_from_poses`), and is then refined where the measurement actually
    lives: one axis, one platform pose at the first image, one angle per image
    — and, with two groups, one camera pose per image — minimising the
    reprojection of every point of every image at once. A pose solved per
    image has its position and orientation errors tied together, and fitting
    a circle to positions alone would read that as axis error.

    `table_angles_deg` (image name → the table's commanded angle) is never
    used to constrain the fit; it is compared with what the images say, which
    is what makes it a check on the table rather than an assumption about it.
    """
    cfg = cfg or MapConfig()
    K = np.asarray(intrinsics.K, float)
    two = reference is not None
    rejected, warnings = [], []
    items = []                                    # (frame, loc, obs, ref loc, ref obs)
    for f in frames:
        loc = localize(f, mmap, intrinsics, cfg)
        if loc is None:
            rejected.append({"name": f.name, "reason": "no map tag in view"})
            continue
        if loc.n_tags < min_tags:
            rejected.append({"name": f.name, "reason": f"only {loc.n_tags} tag(s)"})
            continue
        if loc.ambiguity_ratio < 2.0:
            rejected.append({"name": f.name, "reason": "ambiguous pose"})
            continue
        ref_loc, ref_obs = None, []
        if two:
            ref_loc = localize(f, reference, intrinsics, cfg)
            if ref_loc is None:
                rejected.append({"name": f.name,
                                 "reason": f"no '{reference.name}' landmark in view"})
                continue
            if ref_loc.ambiguity_ratio < 2.0:
                rejected.append({"name": f.name,
                                 "reason": f"ambiguous pose against '{reference.name}'"})
                continue
            ref_obs = [o for o in f.of(reference.name) if o.id in reference.poses]
        items.append((f, loc, [o for o in f.of(mmap.name) if o.id in mmap.poses],
                      ref_loc, ref_obs))
    if len(items) < 3:
        what = "that show both groups" if two else "localised"
        raise ValueError(f"the axis needs three or more images {what}, got {len(items)}")

    def relative(item):
        """Turning map → observer for one image."""
        _, loc, _, ref, _ = item
        if ref is None:
            return loc.R, loc.t
        return ref.R.T @ loc.R, ref.R.T @ (loc.t - ref.t)

    def closed_form(items):
        Rs = np.array([relative(i)[0] for i in items])
        ts = np.array([relative(i)[1] for i in items])
        d, p, phi = _axis_from_poses(Rs, ts)
        C = -np.einsum("kji,kj->ki", Rs, ts)
        rel = C - p
        h = rel @ d
        rho = np.linalg.norm(rel - np.outer(h, d), axis=1)
        return d, p, phi, C, rho - np.median(rho), h - np.median(h)

    # One pass to throw out poses that sit off the circle everybody else is on.
    d, p, phi, C, d_rad, d_ax = closed_form(items)
    dev = np.hypot(d_rad, d_ax)
    bar = max(3.0 * 1.4826 * float(np.median(dev)), 0.5)
    if (dev > bar).any() and (dev <= bar).sum() >= 3:
        for item, bad in zip(items, dev > bar):
            if bad:
                rejected.append({"name": item[0].name, "reason": "pose off the common circle"})
        items = [item for item, bad in zip(items, dev > bar) if not bad]
        d, p, phi, C, d_rad, d_ax = closed_form(items)

    # Orient the axis out of the landmarks' faces: Z of the axis frame is "up".
    up = np.array([mmap.poses[i][0][:, 2] for i in mmap.ids()]).mean(axis=0)
    if abs(up @ d) < 0.2 * np.linalg.norm(up) + 1e-9:
        # The landmarks stand on edge to the axis and their faces say nothing
        # about which way is up. The observer's side is taken instead, and
        # said out loud: it is a convention here, not a measurement.
        up = C.mean(axis=0) - p
        warnings.append("the landmarks' faces are parallel to the axis, so 'up' cannot "
                        "be read from them; the axis was pointed toward the observer's "
                        "side of the map origin")
    if up @ d < 0:
        d, phi = -d, -phi

    # Refinement on reprojection. Unknowns: the axis (two tilts of d, two
    # in-plane shifts of p), the turning map's pose in the observer at image 0,
    # an angle per image, and with two groups a camera pose per image.
    n = len(items)
    e1, e2 = _perp_basis(d)
    R0, t0 = relative(items[0])
    pts_p, uv_p, w_p, img_p = _stack_points(mmap, [i[2] for i in items])
    if two:
        pts_r, uv_r, w_r, img_r = _stack_points(reference, [i[4] for i in items])
    else:
        pts_r, uv_r, w_r, img_r = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, int)
    uv_all = np.concatenate([uv_p, uv_r])
    w_all = np.concatenate([w_p, w_r])
    n_ph = n - 1

    def unpack(x):
        dd = _exp(x[0] * e1 + x[1] * e2) @ d
        pp = p + x[2] * e1 + x[3] * e2
        ph = np.concatenate([[0.0], x[10:10 + n_ph]])
        cams = x[10 + n_ph:].reshape(-1, 6)
        return dd, pp, _exp(x[4:7]), x[7:10], ph, cams

    def errors(x):
        dd, pp, Rg, tg, ph, cams = unpack(x)
        A = _exp(ph[:, None] * dd)[img_p]                        # (P, 3, 3)
        q = np.einsum("pij,pj->pi", A, pts_p - pp) + pp
        X = q @ Rg.T + tg                                        # in the observer
        if two:
            Rc, tc = _exp(cams[:, :3]), cams[:, 3:]
            X = np.concatenate([
                np.einsum("pij,pj->pi", Rc[img_p], X) + tc[img_p],
                np.einsum("pij,pj->pi", Rc[img_r], pts_r) + tc[img_r]])
        z = np.where(X[:, 2] < 1e-6, 1e-6, X[:, 2])
        return np.stack([K[0, 0] * X[:, 0] / z + K[0, 2],
                         K[1, 1] * X[:, 1] / z + K[1, 2]], axis=1) - uv_all

    def resid(x):
        return (errors(x) * w_all[:, None]).ravel()

    # `phi` is the observer's angle in the map frame — the platform is still
    # there and the observer goes round. Seen from the observer the map turns
    # the other way, so the platform's angle is its negative.
    x0 = [np.zeros(4), _log(R0), t0, -phi[1:]]
    if two:
        x0 += [np.concatenate([_log(i[3].R), i[3].t]) for i in items]
    x0 = np.concatenate(x0)
    from scipy.sparse import lil_matrix
    P, Q = len(uv_p), len(uv_r)
    sp = lil_matrix((2 * (P + Q), len(x0)), dtype=int)
    sp[:2 * P, :10] = 1
    rows_p = np.repeat(img_p, 2)
    rows_r = np.repeat(img_r, 2)
    for k in range(n):
        mine = np.flatnonzero(rows_p == k)
        if k >= 1:
            sp[mine, 9 + k] = 1
        if two:
            c0 = 10 + n_ph + 6 * k
            both = np.concatenate([mine, 2 * P + np.flatnonzero(rows_r == k)])
            for c in range(c0, c0 + 6):
                sp[both, c] = 1
    sol = least_squares(resid, x0, jac_sparsity=sp, method="trf", loss="huber",
                        f_scale=cfg.huber_px, x_scale="jac", max_nfev=100)
    dd, pp, Rg, tg, ph, _cams = unpack(sol.x)
    rms_axis = _rms(errors(sol.x))
    free = [l.rms_px ** 2 * l.n_points for _, l, _, _, _ in items]
    npts = [l.n_points for _, l, _, _, _ in items]
    if two:
        free += [r.rms_px ** 2 * r.n_points for _, _, _, r, _ in items]
        npts += [r.n_points for _, _, _, r, _ in items]
    rms_free = float(np.sqrt(sum(free) / max(sum(npts), 1)))

    # Uncertainty of the four axis parameters from the Jacobian.
    JtJ = sol.jac.T @ sol.jac
    JtJ = JtJ.toarray() if hasattr(JtJ, "toarray") else np.asarray(JtJ)
    # The noise level robustly (the Jacobian scipy hands back is already
    # scaled by the Huber loss, so outliers must not be counted at full length
    # here either), and never below the floor.
    sigma2 = max((1.4826 * float(np.median(np.abs(sol.fun)))) ** 2, _SIGMA_FLOOR_PX ** 2)
    try:
        cov = sigma2 * np.linalg.inv(JtJ)
        dir_sigma = math.degrees(math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)))
        pt_sigma = math.sqrt(max(cov[2, 2] + cov[3, 3], 0.0))
    except np.linalg.LinAlgError:
        dir_sigma = pt_sigma = math.inf
        warnings.append("the axis fit is singular; its uncertainties are unknown")

    # Origin: where the axis meets the best-fit plane of the landmark centres.
    centres = np.array([mmap.poses[i][1] for i in mmap.ids()])
    centroid = centres.mean(axis=0)
    normal = np.linalg.svd(centres - centroid)[2][-1] if len(centres) >= 3 else dd
    if len(centres) >= 3 and abs(normal @ dd) > 0.2:
        origin = pp + dd * float(normal @ (centroid - pp)) / float(normal @ dd)
    else:
        origin = pp + dd * float(dd @ (centroid - pp))
        if len(centres) >= 3:
            warnings.append("the landmarks' plane is nearly parallel to the axis; the "
                            "origin is their centroid dropped onto the axis")

    # The axis frame: Z the axis, X the gauge landmark's x made perpendicular to Z.
    ref_key = mmap.reference if mmap.reference in mmap.poses else mmap.ids()[0]
    Rref = mmap.poses[ref_key][0]
    x_ax = Rref[:, 0] - dd * float(Rref[:, 0] @ dd)
    if np.linalg.norm(x_ax) < 0.2:
        x_ax = Rref[:, 1] - dd * float(Rref[:, 1] @ dd)
    x_ax /= np.linalg.norm(x_ax)
    R_axis = np.stack([x_ax, np.cross(dd, x_ax), dd])
    t_axis = -R_axis @ origin

    C0 = -Rg.T @ tg
    rel0 = C0 - origin
    height = float(rel0 @ dd)
    radius = float(np.linalg.norm(rel0 - height * dd))

    # Each image's own observer origin against the fitted circle.
    rel = C - origin
    h = rel @ dd
    rho = np.linalg.norm(rel - np.outer(h, dd), axis=1)
    d_rad, d_ax = rho - radius, h - height

    names = [i[0].name for i in items]
    angles = {nm: float(math.degrees(a)) for nm, a in zip(names, ph)}
    arc = _arc_covered_deg(np.degrees(ph))
    if arc < 30.0:
        warnings.append(f"the images cover only {arc:.0f} degrees of turn; the axis "
                        "position is poorly fixed by a short arc")
    if rms_axis > 2.0 * max(rms_free, _SIGMA_FLOOR_PX):
        warnings.append("forcing one axis doubles the reprojection error: the camera "
                        "moved, the platform wobbles, or a landmark shifted"
                        if not two else
                        "forcing one axis doubles the reprojection error: the platform "
                        "wobbles, or a landmark of either group shifted")

    table = None
    if table_angles_deg:
        have = [(table_angles_deg[nm], angles[nm]) for nm in names if nm in table_angles_deg]
        if len(have) >= 3:
            cmd, meas = np.array(have).T
            best = None
            for sign in (1.0, -1.0):
                diff = np.radians(meas - sign * cmd)
                off = math.degrees(math.atan2(np.sin(diff).mean(), np.cos(diff).mean()))
                r = _wrap_deg(meas - sign * cmd - off)
                rms = float(np.sqrt(np.mean(r ** 2)))
                if best is None or rms < best[0]:
                    best = (rms, sign, off, r)
            rms, sign, off, r = best
            order = np.argsort(cmd, kind="stable")
            m_un = np.degrees(np.unwrap(np.radians(sign * meas[order])))
            scale = float(np.polyfit(cmd[order], m_un, 1)[0]) if np.ptp(cmd) > 1e-6 else None
            table = {"sign": int(sign), "offset_deg": round(off, 4),
                     "rms_deg": round(rms, 4), "max_deg": round(float(np.abs(r).max()), 4),
                     "measured_per_commanded": None if scale is None else round(scale, 6),
                     "images": len(have)}
        else:
            warnings.append("table angles were given for fewer than three used images")

    return AxisFit(
        mode="two-groups" if two else "fixed-camera",
        direction=dd, origin=origin, direction_observer=Rg @ dd,
        origin_observer=Rg @ origin + tg, radius_mm=radius, height_mm=height,
        direction_sigma_deg=dir_sigma, point_sigma_mm=pt_sigma, angles_deg=angles,
        span_deg=arc, rms_free_px=rms_free, rms_axis_px=rms_axis,
        radial_rms_mm=float(np.sqrt(np.mean(d_rad ** 2))),
        radial_max_mm=float(np.abs(d_rad).max()),
        axial_rms_mm=float(np.sqrt(np.mean(d_ax ** 2))),
        axial_max_mm=float(np.abs(d_ax).max()),
        used=names, rejected=rejected, warnings=warnings, table=table,
        R_axis=R_axis, t_axis=t_axis, observer_R=Rg @ R_axis.T,
        observer_t=Rg @ origin + tg)


# ── a camera nobody calibrated, markers nobody measured ───────────────────
#
# Everything above takes the intrinsics and the printed sizes as given. A phone
# filming a room in video mode comes with neither a calibration nor a promise
# that every frame went through the same optics: the sensor may be cropped and
# warped per frame by electronic stabilisation, and it reads its rows one after
# another while the hand moves. What can be done about that is done here, in
# raw pixels, by one joint refinement that adds a few global unknowns to the
# map's: the camera's, and the shape of the print.

def _distort(xn: np.ndarray, dist) -> np.ndarray:
    """OpenCV's Brown model on normalised image coordinates (n, 2)."""
    k1, k2, p1, p2, k3 = (list(np.asarray(dist, float).ravel()) + [0.0] * 5)[:5]
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=1)


def _raw_pixels(uv: np.ndarray, intrinsics) -> np.ndarray:
    """Undistorted pixels back to where the sensor recorded them — the exact
    inverse of what detection did with these intrinsics."""
    K = np.asarray(intrinsics.K, float)
    f, c = np.array([K[0, 0], K[1, 1]]), np.array([K[0, 2], K[1, 2]])
    return _distort((np.asarray(uv, float) - c) / f, intrinsics.D) * f + c


def _ideal_pixels(raw: np.ndarray, intrinsics) -> np.ndarray:
    K = np.asarray(intrinsics.K, float)
    pts = np.ascontiguousarray(raw, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, np.asarray(intrinsics.D, float), P=K).reshape(-1, 2)


def _marker_parts(obs: LandmarkObs) -> tuple[np.ndarray, np.ndarray]:
    """Each seen point's marker centre and its offset from it, in the
    landmark's frame; zero offset for a chessboard corner. A sighting lists
    its markers' corners first, four to a marker."""
    centre = obs.local.copy()
    n = 4 * obs.n_markers
    centre[:n] = np.repeat(obs.local[:n].reshape(-1, 4, 3).mean(axis=1), 4, axis=0)
    return centre, obs.local - centre


def guess_focal(frames: Sequence[FrameObs]) -> float | None:
    """A focal length in pixels from nothing but flat landmarks seen at a tilt.

    A plane's homography H = K [r1 r2 t] has r1 ⟂ r2 and |r1| = |r2|; with
    square pixels and the principal point at the image centre those are two
    equations in f² per sighting. Each sighting of eight or more points gives
    up to two estimates; the median over all of them is the answer. A plane
    seen face-on says nothing (both equations go to 0/0) and such sightings
    drop out. Distortion is ignored, so this is a start, not a result.
    """
    est = []
    for f in frames:
        c = np.array([f.size[0] / 2.0, f.size[1] / 2.0])
        for o in f.tags:
            if len(o.uv) < 8:
                continue
            H, _ = cv2.findHomography(o.local[:, :2], o.uv - c)
            if H is None:
                continue
            H = H / np.linalg.norm(H[:, 0])
            (a, d), (b, e), (cc, g) = H[0, :2], H[1, :2], H[2, :2]
            if abs(cc * g) > 1e-9:
                est.append(-(a * d + b * e) / (cc * g))
            if abs(cc * cc - g * g) > 1e-9:
                est.append((d * d + e * e - a * a - b * b) / (cc * cc - g * g))
    est = [math.sqrt(v) for v in est if v > 0 and math.isfinite(v)]
    return float(np.median(est)) if len(est) >= 5 else None


def reproject_frames(frames: Sequence[FrameObs], old, new, cfg: MapConfig,
                     new_cfg: MapConfig | None = None) -> list[FrameObs]:
    """The same detections under other intrinsics — and, with `new_cfg`, other
    marker sizes or weights — without going back to the images.

    Each point is put back where the sensor saw it (`old` undone), undistorted
    with `new`, and every sighting passes the pose gate again.
    """
    new_cfg = new_cfg or cfg
    K = np.asarray(new.K, float)
    out = []
    for f in frames:
        g = FrameObs(name=f.name, size=f.size, dropped=list(f.dropped), sharpness=f.sharpness)
        for o in f.tags:
            try:
                was, now = cfg.group(o.group), new_cfg.group(o.group)
            except ValueError:
                continue                          # the group is gone from the config
            local, weights = o.local, o.weights
            if now.marker_mm != was.marker_mm:
                centre, off = _marker_parts(o)
                local = centre + off * (now.marker_mm / was.marker_mm)
            if new_cfg.chess_weight != cfg.chess_weight:
                weights = np.where(np.arange(len(weights)) < 4 * o.n_markers, 1.0,
                                   new_cfg.chess_weight)
            obs = replace(o, local=local, weights=weights,
                          uv=_ideal_pixels(_raw_pixels(o.uv, old), new), cands=[])
            why = _pose_gate(obs, K, new_cfg)
            if why:
                g.dropped.append((o.id, why))
            else:
                g.tags.append(obs)
        out.append(g)
    return out


#: How far an ESTIMATED camera may go from where it started. A camera that is
#: an unknown of a fit takes up whatever that fit cannot explain: on the rig's
#: first real run the arm did not move as the model's one hinge, the camera
#: was free in that fit, and the principal point went 6000 px out of a 4000 px
#: image to make up for it — a camera no lens can be, with a fit to match. So
#: each number has a box: the principal point within this fraction of the
#: image's width and height of its centre, the focal length within this
#: factor of the start, and the rest as far as any lens goes. A number that
#: ends on its box is reported (`CameraFit.at_bound`) — it was not determined,
#: only stopped.
_CAM_CENTRE_BOUND = 0.15
_CAM_FOCAL_BOUND = 2.0
_CAM_ASPECT_BOUND = 0.05
_CAM_K1_BOUND = 0.6
_CAM_K2_BOUND = 2.0


def _camera_bounds(size: tuple[int, int], f: float, ratio: float, cx: float, cy: float,
                   k1: float, k2: float, anchor_f: float | None = None
                   ) -> dict[str, tuple[float, float]]:
    """The box of each camera number, by the solvers' names ("f", "r" for
    fy/fx, "cx", "cy", "k1", "k2"), around a starting camera for an image of
    `size`. A start outside a box widens it just enough to hold the start.
    `anchor_f` is the focal length the focal box is drawn round when that is
    not the start's: a solve that refines in rounds starts each round where
    the last one ended, and a box that moved with it would be no box."""
    w, h = float(size[0]), float(size[1])
    anchor_f = f if anchor_f is None else float(anchor_f)

    def box(lo, hi, start, slack):
        return min(lo, start - slack), max(hi, start + slack)

    return {
        "f": box(anchor_f / _CAM_FOCAL_BOUND, anchor_f * _CAM_FOCAL_BOUND, f, 0.0),
        "r": box(1.0 - _CAM_ASPECT_BOUND, 1.0 + _CAM_ASPECT_BOUND, ratio, 1e-3),
        "cx": box((0.5 - _CAM_CENTRE_BOUND) * w, (0.5 + _CAM_CENTRE_BOUND) * w, cx, 1.0),
        "cy": box((0.5 - _CAM_CENTRE_BOUND) * h, (0.5 + _CAM_CENTRE_BOUND) * h, cy, 1.0),
        "k1": box(-_CAM_K1_BOUND, _CAM_K1_BOUND, k1, 1e-3),
        "k2": box(-_CAM_K2_BOUND, _CAM_K2_BOUND, k2, 1e-3),
    }


def _on_bound(value: float, lo: float, hi: float) -> bool:
    return min(value - lo, hi - value) <= 1e-3 * (hi - lo)


#: The solvers' camera names as `CameraFit` reports them.
_CAM_REPORT_NAME = {"f": "fx", "r": "fy_over_fx", "cx": "cx", "cy": "cy", "k1": "k1", "k2": "k2"}


@dataclass
class CameraFit:
    """What the joint refinement found, and how sure it is."""

    intrinsics: Intrinsics
    #: Which of "f", "a" (pixel aspect fy/fx), "c" (principal point), "k"
    #: (k1, k2) were unknowns.
    estimated: tuple[str, ...]
    #: One-sigma of each estimated number, from the Jacobian: fx, fy, cx, cy
    #: in pixels, fy_over_fx, k1, k2 as they are. FORMAL: it knows the corner noise and
    #: nothing of a camera whose model changes from frame to frame.
    sigma: dict[str, float]
    #: The marker side the data implies, mm, when the print's shape was fitted
    #: — as the detector sees it, which is a little smaller than a ruler would
    #: say (the sub-pixel refiner sets marker corners slightly inside).
    marker_mm: float | None = None
    marker_sigma_mm: float | None = None
    #: Print scale along the tile's y over that along its x, when asked for.
    aspect: float | None = None
    aspect_sigma: float | None = None
    #: Unweighted rms point distance in RAW pixels at the solution.
    rms_px: float = 0.0
    frames: int = 0
    points: int = 0
    #: Correlation of the focal length with k1 and with the marker size: near
    #: ±1 means the data cannot tell them apart and the sigmas are a floor.
    correlations: dict[str, float] = field(default_factory=dict)
    #: Estimated numbers that ended ON a bound of `_camera_bounds` ("fx",
    #: "fy_over_fx", "cx", "cy", "k1", "k2"): the data pushed them out of what
    #: a camera can be, so it does not determine them and the rest of this fit
    #: is conditional on a number that is only a limit.
    at_bound: tuple[str, ...] = ()

    def to_json(self) -> dict:
        i = self.intrinsics
        out = {
            "estimated": list(self.estimated), "at_bound": list(self.at_bound),
            "fx": round(i.fx, 3), "fy": round(i.fy, 3), "cx": round(i.cx, 3),
            "cy": round(i.cy, 3), "dist": [round(float(v), 6) for v in i.dist],
            "sigma": {k: float(f"{v:.4g}") for k, v in self.sigma.items()},
            "rms_raw_px": round(self.rms_px, 4), "frames": self.frames, "points": self.points,
            "correlations": {k: round(v, 3) for k, v in self.correlations.items()},
        }
        if self.marker_mm is not None:
            out["marker_mm"] = round(self.marker_mm, 4)
            out["marker_sigma_mm"] = round(self.marker_sigma_mm, 4)
        if self.aspect is not None:
            out["print_aspect_y_over_x"] = round(self.aspect, 6)
            out["print_aspect_sigma"] = float(f"{self.aspect_sigma:.3g}")
        return out


def refine_camera_model(frames: Sequence[FrameObs], result: "BuildResult", intrinsics,
                        cfg: MapConfig = MapConfig(), estimate: Sequence[str] = ("f", "c", "k"),
                        fit_marker: bool = False, fit_aspect: bool = False,
                        iterations: int = 60, anchor=None) -> CameraFit:
    """Refine a built map together with the camera and the print's shape.

    `result` is a `build_map` result for the same `frames` and `intrinsics`;
    it is the starting point and is not changed. The unknowns are every
    landmark pose but the gauge one's, every frame pose, and on top of them:

      * `estimate`: any of "f" (the focal length), "a" (the pixel aspect
        fy/fx; without it the ratio the intrinsics came with is kept), "c"
        (the principal point), "k" (radial distortion k1, k2);
      * `fit_marker`: one number for the group, the size of the markers
        relative to the squares. Only a tile group can have it: a bare tag's
        side is the map's only scale and cannot be an unknown;
      * `fit_aspect`: one number, the print's scale along the tile's y against
        its x — a printer that stretches the page.

    The residual is the reprojection in RAW pixels, through the distortion
    model, weighted as everywhere else. It is solved as bundle adjustments
    are: the frame poses are eliminated from each step (every frame's block
    is its own 6x6), leaving a system in the few dozen global unknowns, under
    a Levenberg-Marquardt damping and a Huber loss. The Jacobian is by
    finite differences, because this runs once per map and not once per
    frame; the port can afford to derive it.

    The camera's numbers stay inside `_camera_bounds`; one that ends on its
    bound is named in `CameraFit.at_bound`. `anchor` is the camera the focal
    length's bound is drawn round when the refinement is one round of several
    (default: `intrinsics`). With `iterations=0` nothing is
    moved: the result is the camera as given with the uncertainties this data
    would give it — what the photographs can tell about a camera, asked
    without letting them change it.
    """
    mmap = result.map
    spec = mmap.spec
    if (fit_marker or fit_aspect) and spec.kind != "tile":
        raise ValueError("only a tile group has a shape to fit: a bare tag's side is the "
                         "scale of its map")
    estimate = tuple(e for e in ("f", "a", "c", "k") if e in estimate)
    ids = mmap.ids()
    gauge = mmap.reference if mmap.reference in mmap.poses else ids[0]
    free_ids = [k for k in ids if k != gauge]
    lm_col = {k: i for i, k in enumerate(free_ids)}

    f_idx, l_key, base, B1, B2, raw, w, names = [], [], [], [], [], [], [], []
    for f in frames:
        if f.name not in result.frame_poses:
            continue
        obs = [o for o in f.of(spec.name) if o.id in mmap.poses]
        if not obs:
            continue
        k = len(names)
        names.append(f.name)
        for o in obs:
            centre, off = _marker_parts(o)
            n = len(o.uv)
            f_idx += [k] * n
            l_key += [o.id] * n
            base.append(o.local)
            B1.append(off)
            B2.append(np.column_stack([np.zeros(n), o.local[:, 1], np.zeros(n)]))
            raw.append(_raw_pixels(o.uv, intrinsics))
            w.append(o.weights)
    if not names:
        raise ValueError("no frame of the result has sightings to refine")
    f_idx = np.array(f_idx)
    base, B1, B2, raw, w = (np.concatenate(a) for a in (base, B1, B2, raw, w))
    P = len(base)
    is_gauge = np.array([k == gauge for k in l_key])
    l_idx = np.array([lm_col.get(k, 0) for k in l_key])

    K0 = np.asarray(intrinsics.K, float)
    D0 = (list(np.asarray(intrinsics.D, float).ravel()) + [0.0] * 5)[:5]
    ratio = K0[1, 1] / K0[0, 0]
    cam_names = (["f"] if "f" in estimate else []) + (["r"] if "a" in estimate else []) \
        + (["cx", "cy"] if "c" in estimate else []) \
        + (["k1", "k2"] if "k" in estimate else [])
    cam0 = {"f": K0[0, 0], "r": ratio, "cx": K0[0, 2], "cy": K0[1, 2], "k1": D0[0],
            "k2": D0[1]}
    size = next(f.size for f in frames if f.name in names)
    box = _camera_bounds(size, cam0["f"], ratio, cam0["cx"], cam0["cy"], D0[0], D0[1],
                         None if anchor is None else float(np.asarray(anchor.K, float)[0, 0]))
    cam_lo = np.array([box[n][0] for n in cam_names])
    cam_hi = np.array([box[n][1] for n in cam_names])
    shape_names = (["marker"] if fit_marker else []) + (["aspect"] if fit_aspect else [])
    n_c, n_s, n_l, n_f = len(cam_names), len(shape_names), len(free_ids), len(names)
    o_s, o_l, o_f = n_c, n_c + n_s, n_c + n_s + 6 * n_l

    Rg, tg = mmap.poses[gauge]
    n_g = o_f                                     # camera + shape + landmarks: the global part
    g0 = np.concatenate([
        [cam0[n] for n in cam_names], np.zeros(n_s),
        np.concatenate([np.concatenate([_log(mmap.poses[k][0]), mmap.poses[k][1]])
                        for k in free_ids]) if free_ids else np.zeros(0)])
    F0 = np.array([np.concatenate([_log(result.frame_poses[n][0]), result.frame_poses[n][1]])
                   for n in names])

    def unpack_cam(g):
        c = dict(cam0)
        c.update(zip(cam_names, g[:n_c]))
        return c

    def errors(g, F):
        c = unpack_cam(g)
        local = base.copy()
        for j, name in enumerate(shape_names):
            local += g[o_s + j] * (B1 if name == "marker" else B2)
        lm = g[o_l:].reshape(-1, 6)
        Rl = np.empty((P, 3, 3))
        tl = np.empty((P, 3))
        if n_l:
            Rl[:], tl[:] = _exp(lm[:, :3])[l_idx], lm[l_idx, 3:]
        Rl[is_gauge], tl[is_gauge] = Rg, tg
        q = np.einsum("pij,pj->pi", Rl, local) + tl
        X = np.einsum("pij,pj->pi", _exp(F[:, :3])[f_idx], q) + F[f_idx, 3:]
        z = np.where(X[:, 2] < 1e-6, 1e-6, X[:, 2])
        d = _distort(X[:, :2] / z[:, None], [c["k1"], c["k2"], D0[2], D0[3], D0[4]])
        return d * [c["f"], c["f"] * c["r"]] + [c["cx"], c["cy"]] - raw

    def resid(g, F):
        return (errors(g, F) * w[:, None]).ravel()

    # The Jacobian by central differences, a column at a time for the few
    # camera and shape numbers and a COLOUR at a time for the rest: degree of
    # freedom d of every landmark is stepped at once (a point belongs to one
    # landmark, so the responses do not mix), and likewise of every frame.
    step_cam = {"f": 1e-3, "r": 1e-7, "cx": 1e-3, "cy": 1e-3, "k1": 1e-7, "k2": 1e-7}
    row_lm = np.repeat(o_l + 6 * l_idx, 2)
    row_free = np.repeat(~is_gauge, 2)
    rows2 = np.arange(2 * P)

    def jacobian(g, F):
        Jg = np.zeros((2 * P, n_g))
        for j in range(o_l):
            h = step_cam[cam_names[j]] if j < n_c else 1e-7
            e = np.zeros(n_g)
            e[j] = h
            Jg[:, j] = (resid(g + e, F) - resid(g - e, F)) / (2 * h)
        for d in range(6 if n_l else 0):
            h = 1e-6 if d < 3 else 1e-4
            e = np.zeros(n_g)
            e[o_l + d::6] = h
            col = (resid(g + e, F) - resid(g - e, F)) / (2 * h)
            Jg[rows2[row_free], row_lm[row_free] + d] = col[row_free]
        Jf = np.zeros((2 * P, 6))
        for d in range(6):
            h = 1e-6 if d < 3 else 1e-4
            E = np.zeros_like(F)
            E[:, d] = h
            Jf[:, d] = (resid(g, F + E) - resid(g, F - E)) / (2 * h)
        return Jg, Jf

    # Rows of each frame are contiguous (the points were stacked frame by frame).
    starts = np.flatnonzero(np.diff(np.concatenate([[-1], f_idx]))) * 2
    bounds = list(zip(starts, list(starts[1:]) + [2 * P]))

    def reduced(Jg, Jf, r, lam):
        """Frame poses eliminated (Schur complement): the system in the global
        unknowns alone, and what is needed to get the frames' steps back."""
        A = Jg.T @ Jg
        bg = -Jg.T @ r
        A[np.diag_indices(n_g)] += lam * np.diag(A) + 1e-12
        S, rhs, back = A, bg, []
        for k0, k1 in bounds:
            jf, jg = Jf[k0:k1], Jg[k0:k1]
            C = jf.T @ jf
            C[np.diag_indices(6)] += lam * np.diag(C) + 1e-12
            Cinv = np.linalg.inv(C)
            E = jg.T @ jf
            bk = -jf.T @ r[k0:k1]
            S = S - E @ Cinv @ E.T
            rhs = rhs - E @ Cinv @ bk
            back.append((Cinv, E, bk))
        return S, rhs, back

    def solve(g, F, delta, max_iter=60):
        """Levenberg-Marquardt with a Huber loss by reweighting."""
        def weights(r):
            a = np.abs(r)
            return np.where(a <= delta, 1.0, np.sqrt(delta / np.maximum(a, 1e-12)))

        def cost(r):
            a = np.abs(r)
            return float(np.sum(np.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))))

        r = resid(g, F)
        now, lam = cost(r), 1e-3
        for _ in range(max_iter):
            Jg, Jf = jacobian(g, F)
            sw = weights(r)
            Jg, Jf, rw = Jg * sw[:, None], Jf * sw[:, None], r * sw
            improved = False
            for _try in range(10):
                S, rhs, back = reduced(Jg, Jf, rw, lam)
                try:
                    dg = np.linalg.solve(S, rhs)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                g2 = g + dg
                g2[:n_c] = np.clip(g2[:n_c], cam_lo, cam_hi)      # the camera stays a camera
                dg = g2 - g                       # ...and the frames follow the step taken
                dF = np.array([Cinv @ (bk - E.T @ dg) for Cinv, E, bk in back])
                r2 = resid(g2, F + dF)
                c2 = cost(r2)
                if np.isfinite(c2) and c2 < now:
                    gain = (now - c2) / max(now, 1e-300)
                    g, F, r, now, lam = g2, F + dF, r2, c2, max(lam / 5, 1e-10)
                    improved = True
                    break
                lam *= 5
            if not improved or gain < 1e-9:
                break
        return g, F, r

    # Twice: first with a wide loss, because a camera guessed 10 % off leaves
    # every residual several pixels long and a tight Huber would then treat
    # the whole data set as outliers; then with the usual one.
    g, F = g0, F0
    for delta in (max(8.0, 4 * cfg.huber_px), cfg.huber_px):
        g, F, r = solve(g, F, delta, iterations)

    # Covariance of the global unknowns: sigma² times the inverse of the
    # reduced system — the frames' poses marginalised out, not held fixed.
    # The noise level is read robustly off the weighted residuals: with a
    # Huber loss in play the plain variance would be the outliers'.
    sigma = 1.4826 * float(np.median(np.abs(r)))
    Jg, Jf = jacobian(g, F)
    a_r = np.abs(r)
    sw = np.where(a_r <= cfg.huber_px, 1.0, np.sqrt(cfg.huber_px / np.maximum(a_r, 1e-12)))
    S, _, _ = reduced(Jg * sw[:, None], Jf * sw[:, None], r * sw, 0.0)
    try:
        cov = sigma ** 2 * np.linalg.inv(S)
    except np.linalg.LinAlgError:
        cov = sigma ** 2 * np.linalg.pinv(S)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    x = g

    c = unpack_cam(x)
    # Nothing of the camera estimated: it is handed back as it came.
    intr = intrinsics if not estimate else Intrinsics(
        fx=float(c["f"]), fy=float(c["f"] * c["r"]), cx=float(c["cx"]), cy=float(c["cy"]),
        dist=(float(c["k1"]), float(c["k2"]), float(D0[2]), float(D0[3]), float(D0[4])))
    sig = {}
    for j, name in enumerate(cam_names):
        if name == "f":
            sig["fx"], sig["fy"] = float(sd[j]), float(sd[j] * c["r"])
        elif name == "r":
            sig["fy_over_fx"] = float(sd[j])
        else:
            sig[name] = float(sd[j])
    if "fy_over_fx" in sig and "fx" in sig:
        sig["fy"] = float(np.hypot(sig["fx"] * c["r"], c["f"] * sig["fy_over_fx"]))
    fit = CameraFit(intrinsics=intr, estimated=estimate, sigma=sig,
                    rms_px=_rms(errors(g, F)), frames=n_f, points=P,
                    at_bound=tuple(_CAM_REPORT_NAME[name] for j, name in enumerate(cam_names)
                                   if _on_bound(float(x[j]), cam_lo[j], cam_hi[j])))

    def corr(i, j):
        return float(cov[i, j] / max(sd[i] * sd[j], 1e-300))

    if "marker" in shape_names:
        j = o_s + shape_names.index("marker")
        fit.marker_mm = spec.marker_mm * (1.0 + float(x[j]))
        fit.marker_sigma_mm = spec.marker_mm * float(sd[j])
        if "f" in cam_names:
            fit.correlations["f~marker"] = corr(0, j)
    if "aspect" in shape_names:
        j = o_s + shape_names.index("aspect")
        fit.aspect, fit.aspect_sigma = 1.0 + float(x[j]), float(sd[j])
    if "f" in cam_names and "k1" in cam_names:
        fit.correlations["f~k1"] = corr(0, cam_names.index("k1"))
    if "f" in cam_names and "cy" in cam_names:
        fit.correlations["f~cx"] = corr(0, cam_names.index("cx"))
        fit.correlations["f~cy"] = corr(0, cam_names.index("cy"))
    return fit


def solve_group(frames: Sequence[FrameObs], intrinsics, cfg: MapConfig = MapConfig(),
                group: str | None = None, estimate: Sequence[str] = (),
                fit_marker: bool | None = None, reference_id=None, rounds: int = 2):
    """Build one group's map, letting the data correct what was only assumed.

    With `estimate` empty and a bare-tag group this is `build_map`. Otherwise
    the map is built, refined together with the unknowns
    (`refine_camera_model`), the detections are re-expressed under what was
    found, and the map is built again — `rounds` times, because the first map
    was laid out under the wrong camera and its frame gates and mirror
    choices deserve a second look under the right one.

    `fit_marker` defaults to True for tiles. A tile's scale then rests on its
    chessboard corners alone (the squares' size is what its caption states and
    a ruler confirms), and the marker size becomes whatever makes the marker
    corners agree with them — the detector's own view of the markers, which
    also takes its small inward bias out of the map.

    Returns `(result, intrinsics, frames, cfg, fit)`: the map, and the
    intrinsics, re-expressed frames and config (with the fitted marker size
    in the group's spec) that it belongs to; `fit` is None when nothing was
    refined. The map's summary carries the fit as `"camera_fit"`.
    """
    spec = cfg.group(group)
    if fit_marker is None:
        fit_marker = spec.kind == "tile"
    fit_marker = bool(fit_marker) and spec.kind == "tile"
    estimate = tuple(estimate)
    nominal = spec.marker_mm
    res = build_map(frames, intrinsics, cfg, reference_id=reference_id, group=spec.name)
    if not estimate and not fit_marker:
        return res, intrinsics, list(frames), cfg, None
    fit, given = None, intrinsics
    for _ in range(max(1, rounds)):
        fit = refine_camera_model(frames, res, intrinsics, cfg, estimate, fit_marker,
                                  anchor=given)
        new_cfg = cfg
        if fit_marker:
            new_cfg = replace(cfg, groups=tuple(
                replace(g, marker_mm=float(fit.marker_mm)) if g.name == spec.name else g
                for g in cfg.groups))
        frames = reproject_frames(frames, intrinsics, fit.intrinsics, cfg, new_cfg)
        intrinsics, cfg = fit.intrinsics, new_cfg
        try:
            res = build_map(frames, intrinsics, cfg, reference_id=res.map.reference,
                            group=spec.name)
        except ValueError:
            # The gauge landmark did not survive the gates under the new
            # camera; any other will do.
            res = build_map(frames, intrinsics, cfg, group=spec.name)
    report = fit.to_json()
    report["marker_mm_assumed"] = nominal
    if spec.kind == "tile":
        # Asked separately, and not carried into the map: a spec has no way to
        # say "stretched", so the map stays that of square tiles and the
        # stretch, if any, is a finding for the operator.
        try:
            shape = refine_camera_model(frames, res, intrinsics, cfg, (), False, True)
            fit.aspect, fit.aspect_sigma = shape.aspect, shape.aspect_sigma
            report["print_aspect_y_over_x"] = round(shape.aspect, 6)
            report["print_aspect_sigma"] = float(f"{shape.aspect_sigma:.3g}")
        except (ValueError, np.linalg.LinAlgError):
            pass
    res.map.summary["camera_fit"] = report
    return res, intrinsics, frames, cfg, fit


def solve_maps(frames: Sequence[FrameObs], intrinsics, cfg: MapConfig = MapConfig(),
               estimate: Sequence[str] = (), fit_marker: bool | None = None,
               calibrate_on: str | None = None):
    """`solve_group` for every configured group.

    The camera is one camera, so when its intrinsics are estimated that is
    done on ONE group — `calibrate_on`, or the group with the most points —
    and the others are then solved under the result.

    Returns `(built, skipped, intrinsics, frames, cfg, fit)`: `built` maps
    group name → BuildResult, `skipped` group name → why not.
    """
    built, skipped, fit = {}, {}, None
    order = list(cfg.groups)
    if estimate:
        points = {g.name: sum(len(o.uv) for f in frames for o in f.of(g.name)) for g in order}
        first = calibrate_on or max(points, key=points.get)
        order.sort(key=lambda g: g.name != first)
    for i, spec in enumerate(order):
        try:
            res, intrinsics, frames, cfg, got = solve_group(
                frames, intrinsics, cfg, group=spec.name,
                estimate=estimate if i == 0 else (), fit_marker=fit_marker)
            built[spec.name] = res
            fit = fit or (got if i == 0 else None)
        except ValueError as exc:
            skipped[spec.name] = str(exc)
            if estimate and i == 0:
                break                              # no camera: the rest would be guesses
    return built, skipped, intrinsics, frames, cfg, fit


def frame_warps(frames: Sequence[FrameObs], mmap: MarkerMap, intrinsics,
                cfg: MapConfig | None = None, min_points: int = 30) -> dict:
    """Does each frame fit the one camera model, or does it have a warp of its own?

    After a frame's pose is solved against the map, what is left at each point
    should be noise. A frame that was shifted, scaled or sheared by something
    the camera model does not contain — electronic stabilisation re-cropping
    and re-warping every frame, a rolling shutter read out while the camera
    moved, a lens that breathes with focus — leaves a residual FIELD instead:
    smooth across the image. An affine map is fitted to each frame's
    residuals as a function of image position (six numbers), and compared
    with what six numbers would soak up from pure noise:

      * `excess[k]` — the sum of squares the affine fit explains in frame k,
        over the expected 6 sigma². About 1 is noise; tens is a warp.
      * the affine map's parts, per frame: isotropic `scale` (parts per
        thousand: zoom, or focus breathing), `shear_x_per_row` and
        `scale_y_per_row` (what a rolling shutter makes of sideways and
        vertical motion).
      * `rolling_shutter` — those two row terms regressed on how fast the
        scene moved through the image between the neighbouring frames (pixels
        per frame step, from the solved poses). A rolling shutter gives a
        slope equal to the readout time of one row, in frame steps. This only
        works when the frames given are CONSECUTIVE frames of the video: the
        shutter answers to the camera's speed during the few milliseconds of
        readout, and from frames a fifth of a second apart that speed cannot
        be known — a hand shakes faster than that. On thinned frames a low
        correlation here says nothing either way.

    What this CANNOT see, and it matters: a stabiliser that only slides its
    crop window acts, to first order, like a small rotation of the camera,
    and the frame's own solved pose swallows it whole. The pose also takes
    part of any other warp before these six numbers get a look. So a clean
    result here means "no warp beyond what a pose can imitate", not "no
    stabilisation".
    """
    cfg = cfg or MapConfig()
    K = np.asarray(intrinsics.K, float)
    rowsets, poses, order = [], {}, []
    for f in frames:
        obs = [o for o in f.of(mmap.name) if o.id in mmap.poses]
        if not obs:
            continue
        start = _best_frame_pose(K, obs, mmap.poses)
        if start is None:
            continue
        R, t, _, _, _, err, w = _refine_camera(K, obs, mmap.poses, start, cfg.huber_px)
        poses[f.name] = (R, t)
        order.append(f.name)
        if len(err) >= min_points and len(obs) >= 2:
            uv = np.concatenate([o.uv for o in obs])
            rowsets.append((f.name, f.size, uv, err, w))
    out = {"frames_tested": len(rowsets), "frames_posed": len(order)}
    if len(rowsets) < 5:
        out["verdict"] = "too few frames with enough points to say anything"
        return out

    fits, leftover = [], []
    for name, size, uv, err, w in rowsets:
        A = np.column_stack([np.ones(len(uv)), (uv[:, 0] - size[0] / 2) / 1000.0,
                             (uv[:, 1] - size[1] / 2) / 1000.0])
        coef, *_ = np.linalg.lstsq(A * w[:, None], err * w[:, None], rcond=None)   # (3, 2)
        fitted = A @ coef
        fits.append((name, coef, float(np.sum((fitted * w[:, None]) ** 2)), len(uv)))
        leftover.append(((err - fitted) * w[:, None]).ravel())
    sigma = 1.4826 * float(np.median(np.abs(np.concatenate(leftover))))
    excess = np.array([ss / (6.0 * sigma ** 2) for _, _, ss, _ in fits])
    coefs = np.array([c for _, c, _, _ in fits])                  # (n, 3, 2): [1, x, y] → (dx, dy)
    # d(dx)/dx and d(dy)/dy per 1000 px are parts per thousand of scale; their
    # half-difference is a stretch of y against x, which no zoom makes.
    scale = (coefs[:, 1, 0] + coefs[:, 2, 1]) / 2.0
    stretch = (coefs[:, 2, 1] - coefs[:, 1, 0]) / 2.0
    out.update({
        "stretch_y_over_x_ppt_rms": round(float(np.sqrt(np.mean(stretch ** 2))), 4),
        "noise_px_weighted": round(sigma, 4),
        "excess_median": round(float(np.median(excess)), 2),
        "excess_p90": round(float(np.quantile(excess, 0.9)), 2),
        "frames_over_3": int((excess > 3).sum()),
        "scale_ppt_rms": round(float(np.sqrt(np.mean(scale ** 2))), 4),
        "scale_ppt_p90_abs": round(float(np.quantile(np.abs(scale), 0.9)), 4),
        "shear_x_per_1000_rows_rms_px": round(float(np.sqrt(np.mean(coefs[:, 2, 0] ** 2))), 4),
        "scale_y_per_1000_rows_rms_px": round(float(np.sqrt(np.mean(coefs[:, 2, 1] ** 2))), 4),
        "per_frame": {n: {"excess": round(float(e), 2), "scale_ppt": round(float(sc), 3),
                          "points": int(k)}
                      for (n, _, _, k), e, sc in zip(fits, excess, scale)},
    })

    # Rolling shutter: image motion from the neighbours' poses.
    centres = np.array([mmap.poses[k][1] for k in mmap.ids()])
    at = {n: i for i, n in enumerate(order)}
    vx, vy, sx, sy = [], [], [], []
    for (name, _, _, _), c in zip(fits, coefs):
        i = at[name]
        if i == 0 or i == len(order) - 1:
            continue
        a = project(K, *poses[order[i - 1]], centres)
        b = project(K, *poses[order[i + 1]], centres)
        here = project(K, *poses[name], centres)
        z = centres @ poses[name][0].T + poses[name][1]
        ok = (z[:, 2] > 0) & (np.abs(here - np.array([K[0, 2], K[1, 2]])) < 3000).all(axis=1)
        if ok.sum() < 2:
            continue
        flow = np.median((b - a)[ok], axis=0) / 2.0               # px per frame step
        vx.append(flow[0]); vy.append(flow[1])
        sx.append(c[2, 0] / 1000.0); sy.append(c[2, 1] / 1000.0)  # px per row
    if len(vx) >= 10:
        v = np.concatenate([vx, vy])
        sh = np.concatenate([sx, sy])
        slope = float(v @ sh / max(v @ v, 1e-12))
        r = float(np.corrcoef(v, sh)[0, 1]) if np.std(v) > 0 and np.std(sh) > 0 else 0.0
        out["rolling_shutter"] = {
            "frames": len(vx),
            "image_speed_px_per_step_rms": round(float(np.sqrt(np.mean(v ** 2))), 1),
            "row_time_in_frame_steps": float(f"{slope:.3g}"),
            "correlation": round(r, 3),
        }
    med = out["excess_median"]
    out["verdict"] = (
        "frames carry warps of their own that one camera model does not explain"
        if med > 3 else
        "some frames carry warps of their own" if out["excess_p90"] > 5 else
        "no per-frame warp beyond what a pose can imitate")
    return out


def centre_distances(mmap: MarkerMap) -> dict:
    """Distance between every two landmark centres, mm — the numbers a tape
    measure can check: `{(a, b): mm}` with a before b."""
    ids = mmap.ids()
    return {(a, b): float(np.linalg.norm(mmap.poses[a][1] - mmap.poses[b][1]))
            for i, a in enumerate(ids) for b in ids[i + 1:]}


# ── the rig: the camera's pose from two encoder angles ────────────────────
#
# During a real scan a large object stands on the platform and hides the
# tiles, so the pose cannot come from them: it has to come from the machine —
# the table's azimuth and the arm's elevation, as the encoders report them.
# What turns two angles into a pose is the machine model, and this section
# solves it from photographs of the EMPTY platform, together with the tile map
# those photographs are of.
#
# The model is the server's, parameter for parameter (`geom/rig.py`,
# `geom/pose.py`, `calibration.refine_full_model`):
#
#     T_world<-camera = Az_C(az') . D(el) . T_rocker . El(el') . X
#
#   * world is the platform's frame with Z along the turntable axis;
#   * Az_C — rotation about the vertical line through `turntable_axis`
#     C = (cx, 0): Translate(C).Rz(az').Translate(-C);
#   * T_rocker — the elevation axis's tilt out of the horizontal, a rotation
#     about X by rx (`rocker_correction`, rvec = (rx, 0, 0));
#   * El — rotation about -Y, so +el lifts the camera toward +Z;
#   * D — what the arm does beside turning about its one hinge, as measured
#     (`arm_correction`): a small turn and shift of the whole arm, a table over
#     the elevation the encoder reads, straight lines between its entries and
#     the end entries held beyond them. Sag, the twist of the arm's beam under
#     the phone, a bearing that is not round: anything that comes back the same
#     at the same elevation, whatever it is made of. It does not depend on the
#     azimuth: the first real runs had nothing left there once the harmonics
#     were in;
#   * X — the camera's mount on the arm, camera frame -> EL frame
#     (`calib_extrinsic`), the camera frame being OpenCV's;
#   * az' = az + h0 sin az + h1 cos az + h2 sin 2az + h3 cos 2az
#     (`az_encoder_correction`, degrees), el' = k.el (`el_encoder_scale`).
#
# One thing changes. The server's solve has a single flat board glued to the
# platform and carries its placement as `calib_board_world`. Here the target is
# the platform group's tile map — a rigid set with a frame of its own — and its
# placement in the world takes that field's place: `calib_map_world`, map frame
# -> world. The board's planar-pose twin, and everything the server does to
# resolve it before the hand-eye (`attach_pose_twins`,
# `disambiguate_board_poses`), has no counterpart: tiles round a rim, seen from
# several elevations, have no twin.
#
# And the solve is one solve. The server takes X and the board placement from
# a linear hand-eye at every step of an outer search over (cx, rx, k). Here
# the tile poses, the map's placement, the mount, the axis terms, the encoder
# terms and (when asked) the camera's intrinsics are all unknowns of one
# reprojection problem with NO pose per photograph: each photograph's pose is
# what the model says its two angles give.

def _rig_camera_from_map(az_deg, el_deg, X_r, X_t, Z_r, Z_t, cx, rx, k, harm,
                         correction=None):
    """Map -> camera for each (az, el): rotations (n, 3, 3) and translations
    (n, 3). Vectorised twin of the server's frame graph. `correction` is the
    arm's table: elevations as read, rising (m,), and at each a rotation vector
    in radians and a shift in mm (m, 6)."""
    az = np.asarray(az_deg, float)
    el = np.asarray(el_deg, float)
    r = np.radians(az)
    az = az + harm[0] * np.sin(r) + harm[1] * np.cos(r) + harm[2] * np.sin(2 * r) \
        + harm[3] * np.cos(2 * r)
    a, e = np.radians(az), np.radians(el * k)
    n = len(a)
    Rz = np.zeros((n, 3, 3))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = \
        np.cos(a), -np.sin(a), np.sin(a), np.cos(a), 1.0
    Ry = np.zeros((n, 3, 3))                      # about -Y by el: Ry(-el)
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 2, 0], Ry[:, 2, 2], Ry[:, 1, 1] = \
        np.cos(e), -np.sin(e), np.sin(e), np.cos(e), 1.0
    Rx = _exp(np.array([rx, 0.0, 0.0]))
    R_ae = Rx @ Ry                                # az frame <- el frame
    c = np.array([cx, 0.0, 0.0])
    t_we = c - Rz @ c
    if correction is not None:
        at, table = correction
        d = np.stack([np.interp(el, at, column) for column in np.asarray(table).T], axis=1)
        R_ae = _exp(d[:, :3]) @ R_ae
        t_we = t_we + np.einsum("nij,nj->ni", Rz, d[:, 3:])
    R_we = Rz @ R_ae                              # world <- el frame
    R_wc = R_we @ _exp(X_r)                       # world <- camera
    t_wc = R_we @ X_t + t_we
    R_cw = np.transpose(R_wc, (0, 2, 1))
    t_cw = -np.einsum("nij,nj->ni", R_cw, t_wc)
    Rzm = _exp(Z_r)
    return R_cw @ Rzm, np.einsum("nij,j->ni", R_cw, Z_t) + t_cw


def arm_correction_table(d: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """An `arm_correction` (see `RigModel`) as `_rig_camera_from_map` takes it:
    the rising elevations (m,), and at each a rotation vector in radians and a
    shift in mm (m, 6). None for an arm that is one hinge. A table that is
    there but cannot be used raises ValueError: left out, it would give poses
    that are wrong and look right."""
    if not d:
        return None
    try:
        at, rot, shift = (np.asarray(d[k], float) for k in ("el_deg", "rot_deg", "shift_mm"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"the arm's correction cannot be read: {exc!r}") from None
    if (at.ndim != 1 or not len(at) or rot.shape != (len(at), 3) or shift.shape != rot.shape
            or not all(np.isfinite(a).all() for a in (at, rot, shift))
            or (np.diff(at) <= 0).any()):
        raise ValueError("the arm's correction is not a table over rising elevations")
    return at, np.hstack([np.radians(rot), shift])


#: The JSON a `RigModel` is written as: schema and version, without an
#: `arm_correction` and with one. The schema differs, not the version alone,
#: because the code from before the correction looks at the schema only and
#: would drop the field without a word - and a pose without one of its terms is
#: a wrong pose that looks like a right one.
_RIGMODEL_JSON = {False: ("orbiter.rigmodel", 1), True: ("orbiter.rigmodel.v2", 2)}


@dataclass
class RigModel:
    """The machine: what turns (azimuth, elevation) into a camera pose.

    The field names are the server's persisted ones, so a result drops into
    `orbiter_model` without a translation layer. `calib_map_world` stands
    where `calib_board_world` stood (see the section comment).
    """

    #: Camera mount X, camera frame -> EL frame: {"rvec": [...], "t": [...]}.
    calib_extrinsic: dict
    #: Placement of the tile map in the world, map frame -> world.
    calib_map_world: dict
    #: (cx, 0.0): the turntable axis in the world's XY, mm. cy is a gauge.
    turntable_axis: tuple[float, float] = (0.0, 0.0)
    #: {"rvec": [rx, 0, 0], "t": [0, 0, 0]}, or None for an ideal EL axis.
    rocker_correction: dict | None = None
    #: [h0, h1, h2, h3] degrees, or None for an exact AZ encoder.
    az_encoder_correction: list[float] | None = None
    #: k in el_true = k.el, or None for an exact EL encoder.
    el_encoder_scale: float | None = None
    #: {"el_deg": [...], "rot_deg": [[x, y, z], ...], "shift_mm": [[x, y, z], ...]}:
    #: how the arm really stands at each elevation the encoder reads, against
    #: the one hinge above — a turn about the world's origin and a shift, in
    #: the frame the table turns in. Rising elevations; straight lines between
    #: them, the end entries held beyond. None for an arm that is one hinge.
    arm_correction: dict | None = None
    camera_fx: float = 0.0
    camera_fy: float = 0.0
    camera_cx: float = 0.0
    camera_cy: float = 0.0
    camera_distortion: list[float] = field(default_factory=lambda: [0.0] * 5)
    #: The group whose map `calib_map_world` places.
    group: str = "platform"

    @property
    def intrinsics(self) -> Intrinsics:
        return Intrinsics(self.camera_fx, self.camera_fy, self.camera_cx, self.camera_cy,
                          tuple(self.camera_distortion))

    def __post_init__(self) -> None:
        if arm_correction_table(self.arm_correction) is None:
            self.arm_correction = None             # an empty one is none

    def _args(self):
        rk = self.rocker_correction
        return (np.asarray(self.calib_extrinsic["rvec"], float),
                np.asarray(self.calib_extrinsic["t"], float),
                np.asarray(self.calib_map_world["rvec"], float),
                np.asarray(self.calib_map_world["t"], float),
                float(self.turntable_axis[0]), float(rk["rvec"][0]) if rk else 0.0,
                1.0 if self.el_encoder_scale is None else float(self.el_encoder_scale),
                (list(self.az_encoder_correction or []) + [0.0] * 4)[:4],
                arm_correction_table(self.arm_correction))

    def camera_from_map(self, az_deg: float, el_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """The pose the house uses everywhere — map -> camera `(R, t)`, mm —
        from the two encoder angles and nothing else."""
        R, t = _rig_camera_from_map([az_deg], [el_deg], *self._args())
        return R[0], t[0]

    def cameras_from_map(self, az_deg, el_deg) -> tuple[np.ndarray, np.ndarray]:
        """`camera_from_map` for many angle pairs at once: rotations (n, 3, 3)
        and translations (n, 3). A laser sweep asks for one pose per stripe
        pixel — each row of a rolling-shutter frame has its own instant."""
        return _rig_camera_from_map(np.atleast_1d(az_deg), np.atleast_1d(el_deg), *self._args())

    def axis_in_map(self) -> tuple[np.ndarray, np.ndarray]:
        """The turntable axis in the map frame: a point on it and its unit
        direction. The table turns about the world's Z through (cx, 0); the
        map sits in the world by `calib_map_world`."""
        args = self._args()
        Rz, tz = _exp(args[2]), args[3]
        point = Rz.T @ (np.array([args[4], 0.0, 0.0]) - tz)
        return point, Rz.T @ np.array([0.0, 0.0, 1.0])

    def world_from_camera(self, az_deg: float, el_deg: float) -> np.ndarray:
        """4x4 `T_world<-camera`, the server's `Az_C.D.T_rocker.El.X`."""
        R, t = self.camera_from_map(az_deg, el_deg)
        Rz, tz = _exp(self._args()[2]), self._args()[3]
        out = np.eye(4)
        # camera<-map = camera<-world . Z  =>  world<-camera = Z . (camera<-map)^-1
        out[:3, :3] = Rz @ R.T
        out[:3, 3] = Rz @ (-R.T @ t) + tz
        return out

    def seat(self, az_deg: float, el_deg: float, R: np.ndarray, t: np.ndarray
             ) -> tuple[dict, float, float]:
        """The camera's mount as ONE photograph of the tiles shows it: taken at
        these two encoder angles, with the camera found at `(R, t)`, map ->
        camera (`localize`). Returns it in the form of `calib_extrinsic`, and
        how far that camera is from where this model puts it: mm and degrees.

        The whole difference is given to the mount, so the machine with it is
        exact at this photograph. Between two days it is the mount that
        differs — the head settles on the arm, the phone in its holder — and
        what the arm and the table do comes back: on 39 scans of three
        calibrations the difference given to the mount left half the error it
        left given to the arm's frame (native/docs/MARKERMAP.md, section 9)."""
        predicted = self.world_from_camera(az_deg, el_deg)
        Rz, tz = _exp(self._args()[2]), self._args()[3]
        # predicted = A . X and seen = A . X'  =>  X' = X . predicted^-1 . seen
        Rp, tp = _inv(predicted[:3, :3], predicted[:3, 3])
        seen = _mul((Rz, tz), _inv(np.asarray(R, float), np.asarray(t, float)))
        moved = _mul((Rp, tp), seen)
        Rx, tx = _mul((_exp(self._args()[0]), self._args()[1]), moved)
        return ({"rvec": [float(v) for v in _log(Rx)], "t": [float(v) for v in tx]},
                float(np.linalg.norm(moved[1])), _angle_deg(moved[0], np.eye(3)))

    def to_json(self) -> dict:
        schema, version = _RIGMODEL_JSON[self.arm_correction is not None]
        return {"schema": schema, "version": version, "units": "mm, degrees",
                **{k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "RigModel":
        if d.get("schema") not in {schema for schema, _ in _RIGMODEL_JSON.values()}:
            raise ValueError(f"not a rig model this code reads: schema is {d.get('schema')!r}")
        keys = cls.__dataclass_fields__
        got = {k: v for k, v in d.items() if k in keys}
        got["turntable_axis"] = tuple(got.get("turntable_axis", (0.0, 0.0)))
        return cls(**got)


@dataclass
class RigCalibration:
    """A solved rig, and the evidence for how far to trust it."""

    model: RigModel
    #: The tile map as solved together with the machine.
    map: MarkerMap
    #: Reprojection rms under the final model (every pose from its two angles)
    #: over the photographs it has the arm of (`rings`, "used"), and with a
    #: free pose per photograph. The gap is what the machine does that the
    #: model does not: play, flex, an encoder that does not repeat.
    rms_model_px: float
    rms_free_px: float
    #: How many photographs the machine is fitted on.
    frames: int
    #: Which terms the final model carries: any of "axis", "rocker",
    #: "el_scale", "az_harmonics", "arm_correction".
    terms: tuple[str, ...]
    #: Prediction on photographs HELD OUT of the fit, the model fitted on the
    #: rest: the predicted camera against the camera solved from that
    #: photograph's own tiles. `{"overall": {...}, "rings": {el: {...}}}`,
    #: each with n, pos_rms_mm, pos_max_mm, rot_rms_deg, rot_max_deg, reproj_px.
    holdout: dict
    #: The same held-out figures with the terms added one at a time, in order:
    #: `[{"terms": [...], "pos_rms_mm", "rot_rms_deg", "reproj_px"}, ...]`.
    ladder: list[dict]
    #: One-sigma of the axis and encoder terms from the Jacobian (formal).
    sigma: dict[str, float]
    warnings: list[str]
    camera_fit: CameraFit | None = None
    #: When the camera was estimated: its formal one-sigmas from the free-pose
    #: solve and from the rig solve, `{"free_poses": {...}, "rig": {...}}`.
    conditioning: dict | None = None
    #: `frame_warps` on the photographs (without the per-frame table): do they
    #: fit one camera at all.
    frame_warps: dict | None = None
    #: Reprojection rms with one free camera mount per elevation ring and the
    #: table's turn shared — the table is trusted, the arm is not. Between
    #: `rms_free_px` and `rms_model_px`: what is left of the gap above it is
    #: the arm not moving as one hinge.
    rms_rings_px: float = 0.0
    #: Ring by ring, keyed by the ring's elevation in whole degrees: photos,
    #: how many of them the model has the arm of (`used`: those its correction
    #: is fitted on there, without one those the machine is), the ring's fit
    #: with a mount of its own (`ring_px`), its scatter at the platform
    #: (`scatter_mm`), the fit of the photographs used and of the others under
    #: the model (`model_px`, `excluded_px`).
    rings: dict = field(default_factory=dict)
    #: Stops photographed twice: each repeat against its first visit, and the
    #: figures per elevation. None when no stop was repeated.
    repeatability: dict | None = None
    #: Photographs kept out of the machine's fit, and why: `{name: reason}`.
    excluded: dict = field(default_factory=dict)
    #: The verdict of the gate: `{"ok", "reasons", "limits", "measured"}`. It
    #: is on the machine WITHOUT the arm's correction, and so are its figures:
    #: a table of corrections fits a camera that slipped between two rings as
    #: well as it fits an arm that bends.
    acceptance: dict = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        """May this calibration be used. False: it must not be applied, and
        `acceptance["reasons"]` says why."""
        return bool(self.acceptance.get("ok", False))

    def to_json(self) -> dict:
        return {"accepted": self.accepted, "acceptance": self.acceptance,
                "rms_rings_px": round(self.rms_rings_px, 4), "rings": self.rings,
                "repeatability": self.repeatability, "excluded": self.excluded,
                "conditioning": self.conditioning, "frame_warps": self.frame_warps,
                "model": self.model.to_json(), "rms_model_px": round(self.rms_model_px, 4),
                "rms_free_px": round(self.rms_free_px, 4), "frames": self.frames,
                "terms": list(self.terms), "holdout": self.holdout, "ladder": self.ladder,
                "sigma": {k: float(f"{v:.4g}") for k, v in self.sigma.items()},
                "warnings": self.warnings,
                "camera": None if self.camera_fit is None else self.camera_fit.to_json()}


_RIG_TERMS = ("axis", "rocker", "el_scale", "az_harmonics", "arm_correction")


#: Photographs whose elevations differ by less than this are one ring.
_RING_GAP_DEG = 5.0
#: A ring is a ring from this many photographs on.
_RING_MIN_PHOTOS = 3
#: Two photographs stand at the same stop when both encoder angles agree to
#: this; the later of the two is a REPEAT of the earlier.
_SAME_STOP_DEG = 2.0
#: A focal length to be estimated is taken as given while it is within this
#: fraction of what the tiles show (`guess_focal`); beyond, the tiles' is used.
_FOCAL_START_TOLERANCE = 0.10


@dataclass(frozen=True)
class RigGate:
    """What a solved rig has to show before it may be used.

    A solve always returns numbers; these say which numbers are a machine. The
    defaults are set from the first real run (three rings of twelve stops and
    four repeats, a phone at 2773 px focal length, 0.44 m from the platform),
    between what a sound fit of it reaches and what an unsound one does:

    ====================================  ===========  ====================
                                          sound fit    unsound fit
    ====================================  ===========  ====================
    reprojection under the model          0.29 deg     1.6 deg
    held-out reprojection                 0.29 deg     1.6 deg
    held-out camera rotation              0.40 deg     4.7 deg
    held-out camera position / distance   0.3 %        5.6 %
    elevation axis out of level           1.1 deg      (first solve: 18 deg)
    EL encoder scale off 1                1.5 %        (first solve: 55 %)
    ====================================  ===========  ====================

    (sound: the ring the arm sat differently for fitted on its repeats;
    unsound: every photograph in one fit; both without the arm's correction.)
    """

    #: Reprojection under the machine model, and of the held-out photographs,
    #: as an angle at the camera: rms pixels over the focal length...
    max_predict_deg: float = 0.6
    #: ...unless the model is within this factor of free poses: a camera that
    #: cannot see better than that is not the machine's fault.
    free_ratio: float = 3.0
    #: Held-out photographs: the predicted camera against the one their own
    #: tiles give — rotation in degrees, position as a fraction of the camera's
    #: distance from the platform.
    max_holdout_rot_deg: float = 1.5
    max_holdout_pos: float = 0.025
    #: The elevation axis out of level, degrees.
    max_rocker_deg: float = 8.0
    #: |k - 1| of the EL encoder scale.
    max_el_scale_off: float = 0.10
    #: The table axis off the arm's plane, mm.
    max_axis_mm: float = 50.0
    #: |fy/fx - 1| when the pixel aspect was estimated.
    max_aspect_off: float = 0.03
    #: A ring's repeats have MOVED when they land further from their first
    #: visits, at the platform, than this many mm and this many times the
    #: ring's own scatter (what stops of one ring differ by among themselves).
    #: A quarter of the mm is enough when one hinge tells the repeats from the
    #: first visits (`seating_gain`).
    repeat_mm: float = 2.0
    repeat_ratio: float = 4.0
    #: A moved ring is fitted on its repeats instead of its first visits when
    #: one hinge then explains the photographs this much better (ratio of the
    #: ring-averaged reprojection).
    seating_gain: float = 0.5
    #: Choices of seatings within this ratio of the best count as equal, and
    #: the one with the fewest rings on their repeats is taken.
    seating_tie: float = 1.3


def _elevation_rings(el: np.ndarray) -> list[np.ndarray]:
    """Indices grouped into elevation rings: sorted by elevation, a new ring
    wherever two neighbours are more than `_RING_GAP_DEG` apart. Grouped on the
    elevations themselves, not on rounded bins — 47 and 48 degrees are one
    ring whichever side of a bin edge they fall."""
    order = np.argsort(el, kind="stable")
    rings = [[int(order[0])]]
    for a, b in zip(order, order[1:]):
        if el[b] - el[a] > _RING_GAP_DEG:
            rings.append([])
        rings[-1].append(int(b))
    return [np.array(r) for r in rings]


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _mean_rotation(Rs) -> np.ndarray:
    """The rotation nearest a set of rotations (chordal mean)."""
    u, _, vt = np.linalg.svd(np.sum(Rs, axis=0))
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def _rms_of(values) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(values, float)))))


def calibrate_rig(frames: Sequence[FrameObs], angles: dict[str, tuple[float, float]],
                  intrinsics, cfg: MapConfig = MapConfig(), group: str | None = None,
                  terms: Sequence[str] = ("axis", "rocker", "el_scale", "arm_correction"),
                  az_harmonics: bool | str = "auto", estimate: Sequence[str] = (),
                  fit_marker: bool | None = None, holdout_every: int = 4,
                  gate: RigGate = RigGate()) -> RigCalibration:
    """Solve the machine and the tile map together, from photographs of the
    empty platform and the angles the rig reported for each.

    `angles` maps a frame's name to `(azimuth_deg, elevation_deg)` as the
    encoders gave them. Frames without angles, or without two tiles of the
    group, are not used. `frames` are taken to be in the order they were
    photographed: a photograph at the stop of an earlier one is its repeat.

    The order of work, from what is trusted most to what is trusted least:

    1. the tile map with a free pose per photograph (`solve_group`), under the
       camera as given — the starting point;
    2. the RING stage: the table's axis, one free camera mount per elevation
       ring, the tiles, and (with `estimate`) the camera's intrinsics. The
       table turning is the one motion taken on trust here; nothing is assumed
       of how the arm gets from one elevation to the next. This is where the
       camera and the map come from, and where they stay: an arm that does
       not move as one hinge cannot then bend them, as it did when the camera
       was an unknown of the machine's fit;
    3. the repeats: every stop photographed twice says how far the rig lands
       from where it was. A ring whose repeats MOVED (see `RigGate`) was
       photographed in two seatings of the arm; the machine is then fitted
       with that ring's first visits and with its repeats - a slip is in
       every ring photographed before it - and the seating that one hinge
       explains is kept: the figures are reported, and the photographs of the
       other seating are listed in `excluded`;
    4. the MACHINE stage: the mount, the map's placement, the axis and encoder
       terms, on reprojection with NO pose per photograph, the map and the
       camera held at what stage 2 found. Started from a closed form (rotations
       by Park's hand-eye on relative motions, translations by least squares).
       On top of it, the machine held, the arm's correction: a small turn and
       shift at each elevation ring, from that ring's photographs - the
       repeats, if it moved: they show the arm where it was last seen;
    5. the same fit with every `holdout_every`-th photograph of each ring left
       out, and the left-out ones predicted — per elevation ring, and once per
       correction term added, which is what says what each term buys. The
       held-out photographs sit at the same elevations as the rest, so this
       says how well the model interpolates, not how it behaves at an
       elevation nobody photographed;
    6. the gate (`RigGate`): `acceptance` says whether the result is a machine
       or only numbers. A result that is not `accepted` must not be applied —
       and one with nothing held out (`holdout_every` < 2) never is: nobody
       tested what it predicts.

    `terms` are the corrections the final model may carry: "axis" (cx),
    "rocker" (the EL axis's tilt), "el_scale" (k), and "arm_correction", the
    table of what the arm does beside that. The table is six numbers for each
    elevation ring, kept only when the held-out prediction is at least 5 %
    better with it. The AZ harmonics are another four numbers that can soak up
    anything periodic, so by default ("auto") they are kept only when the
    photographs go all the way round and the held-out prediction is again at
    least 5 % better with them - judged with the arm corrected, where a few
    tenths of a degree of encoder error are not lost under the arm's own.

    Raises ValueError, saying what is missing, when the photographs cannot
    determine the machine: a single elevation ring cannot tell the arm's axis
    from the camera's mount, and a narrow fan of azimuths cannot find the
    table's axis. A confident answer from such data would be worse than none.
    """
    spec = cfg.group(group)
    correcting = "arm_correction" in terms
    terms = tuple(t for t in _RIG_TERMS[:3] if t in terms)
    estimate = tuple(e for e in ("f", "a", "c", "k") if e in estimate)
    warnings: list[str] = []
    if "f" in estimate:
        # A focal length to be estimated still has to start near: which
        # sightings pass the gates is judged with it, and from a fifth off the
        # ring stage below crawls along a valley and stops short. The tilted
        # tiles themselves show the focal length to a few percent.
        shown = guess_focal([f for f in frames if f.name in angles])
        K = np.asarray(intrinsics.K, float)
        if shown is not None and abs(K[0, 0] / shown - 1.0) > _FOCAL_START_TOLERANCE:
            nearer = Intrinsics(shown, shown * K[1, 1] / K[0, 0], K[0, 2], K[1, 2],
                                tuple((list(np.asarray(intrinsics.D, float).ravel())
                                       + [0.0] * 5)[:5]))
            warnings.append(
                f"the focal length the solve was given ({K[0, 0]:.0f} px) is far from what "
                f"the tilted tiles themselves show ({shown:.0f} px); it started from the "
                "latter")
            frames = reproject_frames(frames, intrinsics, nearer, cfg)
            intrinsics = nearer
    usable = [f for f in frames if f.name in angles and len(f.of(spec.name)) >= 2]
    if len(usable) < 8:
        raise ValueError(f"the rig needs at least eight photographs with encoder angles and "
                         f"two or more {spec.name!r} landmarks; got {len(usable)}")
    if az_harmonics not in (True, False, "auto"):
        raise ValueError("az_harmonics is True, False or 'auto'")

    def coverage(sel):
        """What a set of photographs can determine. Raises when it cannot
        determine the machine; returns (azimuth arc, warnings). Asked of the
        photographs given, of those left after the map is built, and of those
        the machine is finally fitted on — a ring that does not survive is not
        a ring."""
        az = np.array([angles[f.name][0] for f in sel], float)
        el = np.array([angles[f.name][1] for f in sel], float)
        if not (np.isfinite(az).all() and np.isfinite(el).all()):
            raise ValueError("an encoder angle is not a number")
        groups = _elevation_rings(el)
        full = [g for g in groups if len(g) >= _RING_MIN_PHOTOS]
        if len(full) < 2:
            others = [f"{el[g].mean():.0f} deg ({len(g)})" for g in groups
                      if len(g) < _RING_MIN_PHOTOS]
            what = (f"the photographs are at one elevation ({el[full[0]].mean():.0f} degrees)"
                    if full else "no elevation has enough photographs to be a ring")
            raise ValueError(
                what + (f"; too few to count at: {', '.join(others)}" if others else "")
                + ". One ring cannot tell the arm's elevation axis from the camera's mount "
                "on it - any tilt of the one is a tilt of the other - so the model would "
                "predict nothing at another elevation. Photograph at two or more elevations, "
                f"15 degrees or more apart, {_RING_MIN_PHOTOS} or more photographs at each.")
        arc = _arc_covered_deg(az)
        distinct = len({int(round(v / 5.0)) % 72 for v in az})
        if distinct < 3 or arc < 60.0:
            raise ValueError(
                f"the photographs span {arc:.0f} degrees of azimuth at {distinct} "
                "position(s). The table's axis is found from how the platform turns; it "
                "needs three or more azimuths over 60 degrees or more, and is only good from "
                "most of a full turn.")
        if az_harmonics is True and (distinct < 6 or arc < 300.0):
            raise ValueError(
                f"encoder harmonics were asked for, but the photographs cover {arc:.0f} "
                f"degrees of azimuth at {distinct} position(s): four harmonic terms need six "
                "or more azimuths round a full turn, or they fit whatever is there.")
        notes = []
        means = sorted(float(el[g].mean()) for g in full)
        if means[-1] - means[0] < 15.0:
            notes.append(
                f"the elevation rings span only {means[-1] - means[0]:.0f} degrees; the "
                "elevation axis and the EL scale rest on that lever, and the held-out check "
                "cannot see what the model does at elevations outside it")
        if arc < 300.0:
            notes.append(f"the azimuths cover {arc:.0f} degrees, not a full turn; the table "
                         "axis is less well fixed and encoder harmonics cannot be told")
        return arc, notes

    coverage(usable)

    # 1. the map, a free pose per photograph, under the camera as given. The
    # camera is estimated in the ring stage, on the raw pixels, not here.
    res, intrinsics, frames2, cfg, cam_fit = solve_group(
        usable, intrinsics, cfg, group=spec.name, estimate=(), fit_marker=fit_marker)
    spec = cfg.group(spec.name)
    mmap = res.map
    ids = mmap.ids()
    gauge = mmap.reference if mmap.reference in mmap.poses else ids[0]
    free_ids = [k for k in ids if k != gauge]
    lm_at = {k: i for i, k in enumerate(free_ids)}
    rows = [f for f in frames2 if f.name in res.frame_poses]
    if len(rows) < 8:
        raise ValueError(f"only {len(rows)} photographs survived the map build; the rig "
                         "needs eight")
    arc_rows, _ = coverage(rows)
    n = len(rows)
    az0 = np.array([angles[f.name][0] for f in rows], float)
    el0 = np.array([angles[f.name][1] for f in rows], float)
    RB = np.array([res.frame_poses[f.name][0] for f in rows])
    tB = np.array([res.frame_poses[f.name][1] for f in rows])
    K0 = np.asarray(intrinsics.K, float)
    D0 = (list(np.asarray(intrinsics.D, float).ravel()) + [0.0] * 5)[:5]
    Rg, tg = mmap.poses[gauge]
    n_l = len(free_ids)

    # Rings, and which photographs are a second visit to a stop.
    ring_no = np.zeros(n, int)
    labels: list[int] = []
    for r, g in enumerate(_elevation_rings(el0)):
        ring_no[g] = r
        labels.append(int(round(float(el0[g].mean()))))
    first_of: dict[int, int] = {}
    for j in range(n):
        for i in range(j):
            if i not in first_of and abs(float(_wrap_deg(az0[j] - az0[i]))) <= _SAME_STOP_DEG \
                    and abs(el0[j] - el0[i]) <= _SAME_STOP_DEG:
                first_of[j] = i
                break
    firsts = [[i for i in range(n) if ring_no[i] == r and i not in first_of]
              for r in range(len(labels))]
    repeats = [[j for j in range(n) if ring_no[j] == r and j in first_of]
               for r in range(len(labels))]

    def stack(sel):
        """Point arrays for the photographs `sel` (indices into `rows`)."""
        f_i, lk, local, raw, w = [], [], [], [], []
        for i, k in enumerate(sel):
            for o in rows[k].of(spec.name):
                if o.id not in mmap.poses:
                    continue
                m = len(o.uv)
                f_i += [i] * m
                lk += [o.id] * m
                local.append(o.local)
                raw.append(_raw_pixels(o.uv, intrinsics))
                w.append(o.weights)
        sel = np.asarray(sel, int)
        return (np.array(f_i), np.array([lm_at.get(k, 0) for k in lk]),
                np.array([k == gauge for k in lk]), np.concatenate(local),
                np.concatenate(raw), np.concatenate(w), az0[sel], el0[sel])

    def tile_points(tiles, data):
        """Every point of `data` in the map frame, the tiles at `tiles`."""
        _f, l_i, is_g, local = data[:4]
        lm = tiles.reshape(-1, 6)
        P = len(local)
        Rl, tl = np.empty((P, 3, 3)), np.empty((P, 3))
        if n_l:
            Rl[:], tl[:] = _exp(lm[:, :3])[l_i], lm[l_i, 3:]
        Rl[is_g], tl[is_g] = Rg, tg
        return np.einsum("pij,pj->pi", Rl, local) + tl

    def pixel_errors(q, R, t, cam, data):
        """Raw-pixel errors of map points `q` under per-photograph poses and
        the camera `cam` = (f, cx, cy, k1, k2, fy/fx)."""
        X = np.einsum("pij,pj->pi", R[data[0]], q) + t[data[0]]
        z = np.where(X[:, 2] < 1e-6, 1e-6, X[:, 2])
        d = _distort(X[:, :2] / z[:, None], [cam[3], cam[4], D0[2], D0[3], D0[4]])
        return d * [cam[0], cam[0] * cam[5]] + [cam[1], cam[2]] - data[4]

    def robust(resid, x, x_scale, bounds=(-np.inf, np.inf)):
        """Twice, as elsewhere: a wide loss while the model is still finding
        its place, then one sized to what the machine actually repeats to."""
        sol = None
        for delta in (10.0, None):
            if delta is None:
                delta = max(cfg.huber_px, 2.5 * 1.4826 * float(np.median(np.abs(sol.fun))))
            sol = least_squares(resid, x, method="trf", loss="huber", f_scale=delta,
                                x_scale=x_scale, bounds=bounds, max_nfev=60)
            x = sol.x
        return sol

    def formal_sd(sol):
        """One-sigma of a fit's unknowns from its Jacobian, the noise level
        read robustly off the residuals. None when the fit is singular."""
        sigma_px = 1.4826 * float(np.median(np.abs(sol.fun)))
        J = np.asarray(sol.jac)
        try:
            cov = sigma_px ** 2 * np.linalg.inv(J.T @ J)
        except np.linalg.LinAlgError:
            return None
        return np.sqrt(np.clip(np.diag(cov), 0.0, None))

    # 2. the ring stage. World here is the platform with Z along the table's
    # axis and the axis through the origin; a ring's mount is camera -> the
    # frame the table turns in ("base"), so T_world<-camera = Rz(az') . mount.
    # The AZ encoder's harmonics are the table's own and are solved here when
    # the photographs go all the way round (and were not forbidden): without
    # them a table that reads a third of a degree off bends the map.
    ring_harm = az_harmonics is True or (az_harmonics == "auto" and arc_rows >= 300.0)
    states = [r for r in range(len(labels)) if len(firsts[r]) >= _RING_MIN_PHOTOS]
    if len(states) < 2:
        raise ValueError(
            "fewer than two elevation rings have three or more stops of their own (a "
            "second visit to a stop does not count): the arm's elevation axis cannot be "
            "told from the camera's mount")
    n_s = len(states)
    in_ring = [i for r in states for i in firsts[r]]
    state_of = np.array([s for s, r in enumerate(states) for _ in firsts[r]])
    ring_data = stack(in_ring)
    # Start: the table axis from the fullest ring's free poses (the observer
    # goes round it in the map frame), each mount from its ring's free poses.
    big = np.array(firsts[max(states, key=lambda r: len(firsts[r]))])
    d, p, phi = _axis_from_poses(RB[big], tB[big])
    want = np.radians(az0[big] - az0[big][0])
    if np.mean(np.cos(phi + want)) > np.mean(np.cos(phi - want)):
        d = -d                                    # so that +az turns about +Z
    e1, e2 = _perp_basis(d)
    RZ0 = np.stack([e1, e2, d])
    if np.linalg.det(RZ0) < 0:
        RZ0[0] = -RZ0[0]
    tZ0 = -RZ0 @ p

    def base_pose(i, R, t, RZ, tZ):
        """Camera -> base of photograph i from its map -> camera pose."""
        back = _rot_z(-az_t[i])
        return back @ RZ @ R.T, back @ (RZ @ (-R.T @ t) + tZ)

    az_t = az0.copy()                              # the table's angle, as far as known
    mounts0 = []
    for r in states:
        got = [base_pose(i, RB[i], tB[i], RZ0, tZ0) for i in firsts[r]]
        mounts0.append(np.concatenate([_log(_mean_rotation([g[0] for g in got])),
                                       np.mean([g[1] for g in got], axis=0)]))
    tiles0 = (np.concatenate([np.concatenate([_log(mmap.poses[k][0]), mmap.poses[k][1]])
                              for k in free_ids]) if free_ids else np.zeros(0))
    cam0 = np.array([K0[0, 0], K0[0, 2], K0[1, 2], D0[0], D0[1], K0[1, 1] / K0[0, 0]])
    cam_names = ["f", "cx", "cy", "k1", "k2", "r"]
    cam_free = np.array([("f" in estimate), ("c" in estimate), ("c" in estimate),
                         ("k" in estimate), ("k" in estimate), ("a" in estimate)])
    box = _camera_bounds(rows[0].size, cam0[0], cam0[5], cam0[1], cam0[2], cam0[3], cam0[4])
    p_Z, p_M = 6 * n_l, 6 * n_l + 6
    p_H = p_M + 6 * n_s
    p_C = p_H + 4
    v0 = np.concatenate([tiles0, _log(RZ0), tZ0, *mounts0, np.zeros(4), cam0])
    v_free = np.ones(len(v0), bool)
    # Two numbers are free choices of frame, not unknowns: the world may turn
    # about the table axis and slide along it. Held by the first mount: its
    # height, and of its x and y the one a turn moves (the smaller of the two).
    v_free[p_M + 5] = False
    v_free[p_M + (4 if abs(mounts0[0][3]) >= abs(mounts0[0][4]) else 3)] = False
    v_free[p_H:p_C] = ring_harm
    v_free[p_C:] = cam_free
    v_scale = np.concatenate([np.tile([0.01, 0.01, 0.01, 1.0, 1.0, 1.0], n_l + 1 + n_s),
                              [0.1] * 4, [1.0, 1.0, 1.0, 0.01, 0.01, 0.001]])
    v_lo, v_hi = np.full(len(v0), -np.inf), np.full(len(v0), np.inf)
    v_lo[p_C:] = [box[c][0] for c in cam_names]
    v_hi[p_C:] = [box[c][1] for c in cam_names]
    zeros4 = [0.0] * 4

    def ring_poses(v):
        R, t = np.empty((len(in_ring), 3, 3)), np.empty((len(in_ring), 3))
        for s in range(n_s):
            m = state_of == s
            o = p_M + 6 * s
            R[m], t[m] = _rig_camera_from_map(
                ring_data[6][m], np.zeros(int(m.sum())), v[o:o + 3], v[o + 3:o + 6],
                v[p_Z:p_Z + 3], v[p_Z + 3:p_Z + 6], 0.0, 0.0, 1.0, v[p_H:p_C])
        return R, t

    def ring_errors(v):
        return pixel_errors(tile_points(v[:p_Z], ring_data), *ring_poses(v), v[p_C:], ring_data)

    ring_w = np.repeat(ring_data[5], 2)

    def ring_fit(base, free_now):
        def resid(x):
            u = base.copy()
            u[free_now] = x
            return ring_errors(u).ravel() * ring_w

        sol = robust(resid, base[free_now], v_scale[free_now],
                     (v_lo[free_now], v_hi[free_now]))
        out = base.copy()
        out[free_now] = sol.x
        return out, sol

    # The camera is let go in two steps — the focal length alone, then the
    # rest. A focal length a fifth off, let go together with the principal
    # point, settles in a neighbouring minimum: a wrong lens and a principal
    # point hundreds of pixels to one side that between them fit almost as well.
    v = v0
    if "f" in estimate and len(estimate) > 1:
        focal_only = v_free.copy()
        focal_only[p_C + 1:] = False
        v, _ = ring_fit(v, focal_only)
        _logger.debug("rig: ring stage, focal alone: f %.1f -> %.1f, %.2f px", cam0[0], v[p_C],
                   _rms(ring_errors(v)))
    v, ring_sol = ring_fit(v, v_free)
    _logger.debug("rig: ring stage: camera %s, %.2f px (status %s, %d evaluations)",
               np.round(v[p_C:], 4), _rms(ring_errors(v)), ring_sol.status, ring_sol.nfev)
    tiles_v, cam_v, table_harm = v[:p_Z].copy(), v[p_C:].copy(), v[p_H:p_C].copy()
    RZr, tZr = _exp(v[p_Z:p_Z + 3]), v[p_Z + 3:p_Z + 6].copy()
    turn = np.radians(az0)
    az_t = az0 + (v[p_H] * np.sin(turn) + v[p_H + 1] * np.cos(turn)
                  + v[p_H + 2] * np.sin(2 * turn) + v[p_H + 3] * np.cos(2 * turn))
    mounts = [(_exp(v[p_M + 6 * s:p_M + 6 * s + 3]), v[p_M + 6 * s + 3:p_M + 6 * s + 6].copy())
              for s in range(n_s)]
    ring_sq = np.sum(ring_errors(v) ** 2, axis=1)
    rms_rings = float(np.sqrt(ring_sq.mean()))
    ring_px = {r: float(np.sqrt(ring_sq[np.isin(ring_data[0], np.flatnonzero(state_of == s))]
                                .mean())) for s, r in enumerate(states)}
    ring_sd = formal_sd(ring_sol)
    v_names = np.array([""] * p_C + cam_names)[v_free]
    cam_sd = {} if ring_sd is None else {c: float(s) for c, s in zip(v_names, ring_sd) if c}
    at_bound = tuple(_CAM_REPORT_NAME[c] for j, c in enumerate(cam_names)
                     if cam_free[j] and _on_bound(float(cam_v[j]), *box[c]))
    final_intr = intrinsics if not estimate else Intrinsics(
        fx=float(cam_v[0]), fy=float(cam_v[0] * cam_v[5]), cx=float(cam_v[1]),
        cy=float(cam_v[2]),
        dist=(float(cam_v[3]), float(cam_v[4]), float(D0[2]), float(D0[3]), float(D0[4])))
    K = np.asarray(final_intr.K, float)
    Rl = _exp(tiles_v.reshape(-1, 6)[:, :3]) if n_l else np.zeros((0, 3, 3))
    poses = {k: (Rl[lm_at[k]], tiles_v[6 * lm_at[k] + 3:6 * lm_at[k] + 6].copy())
             for k in free_ids}
    poses[gauge] = (Rg, tg)
    worst = max(ring_px, key=ring_px.get)
    others = [px for r, px in ring_px.items() if r != worst]
    if ring_px[worst] > 2.5 * max(float(np.median(others)), _SIGMA_FLOOR_PX):
        warnings.append(
            f"the ring at {labels[worst]} degrees fits to {ring_px[worst]:.1f} px with a camera "
            f"mount of its own, the others to {float(np.median(others)):.1f} px: the arm or "
            "the camera moved while that ring was photographed")

    # Every photograph's own pose from its tiles, under the camera and the map
    # just found: the yardstick, and what repeats and held-out photographs are
    # measured against.
    def under_final(f):
        return [replace(o, uv=_ideal_pixels(_raw_pixels(o.uv, intrinsics), final_intr))
                for o in f.of(spec.name) if o.id in poses]

    seen = [under_final(f) for f in rows]
    free_R, free_t, free_sq, free_n = np.empty((n, 3, 3)), np.empty((n, 3)), 0.0, 0
    for i in range(n):
        # From the pose under the camera as GIVEN, a focal length of 2 % away
        # and with it every residual pixels long. A Huber loss with all of its
        # residuals beyond the bend has no curvature to step by and stays where
        # it is, so plain least squares first.
        start = _refine_camera(K, seen[i], poses, (RB[i], tB[i]), 1e6)[:2]
        free_R[i], free_t[i], *_ = _refine_camera(K, seen[i], poses, start, cfg.huber_px)
        pts = np.concatenate([o.local @ poses[o.id][0].T + poses[o.id][1] for o in seen[i]])
        e = project(K, free_R[i], free_t[i], pts) - np.concatenate([o.uv for o in seen[i]])
        free_sq += float(np.sum(e ** 2))
        free_n += len(e)
    rms_free = math.sqrt(free_sq / max(free_n, 1))

    # The platform is flat, and a flat target cannot tell a camera that swung
    # a little round it from one that tilted a little: the two leave nearly
    # the same picture of the tiles, and nothing like the same picture of an
    # object standing on them. So the machine is asked to agree with each
    # photograph not only on the tiles but on the same points LIFTED off the
    # platform by its radius, as that photograph's own pose sees them — the
    # volume a scanned object fills.
    tile_centres = np.array([poses[k][1] for k in ids])
    up = RZr.T @ np.array([0.0, 0.0, 1.0])
    middle = tile_centres.mean(axis=0)
    cameras = -np.einsum("nji,nj->ni", free_R, free_t)
    if float(np.mean((cameras - middle) @ up)) < 0.0:
        up = -up                                   # towards the cameras
    reach = float(np.max(np.linalg.norm(tile_centres - middle, axis=1)))
    lift = reach * up
    distance = float(np.mean(np.linalg.norm(cameras - middle, axis=1)))

    # 3. the repeats. Compared AT THE PLATFORM: where each of two photographs
    # puts points that stand still in the base frame (the tile centres as they
    # are at azimuth 0), in its camera's frame. A flat platform lets a single
    # photograph's camera slide along a valley — a little further away and a
    # little steeper — so the camera centre alone overstates the difference;
    # at the platform it does not.
    centres_w = np.array([poses[k][1] for k in ids]) @ RZr.T + tZr

    def at_platform(i):
        """The base-fixed points in the camera frame of photograph i."""
        q = (centres_w @ _rot_z(az_t[i]).T - tZr) @ RZr
        return q @ free_R[i].T + free_t[i]

    scatter = {}
    for s, r in enumerate(states):
        Rm, tm = mounts[s]
        ring_view = (centres_w - tm) @ Rm
        scatter[r] = _rms_of([np.linalg.norm(at_platform(i) - ring_view, axis=1)
                              for i in firsts[r]])
    pairs = []
    for j, i in sorted(first_of.items()):
        (Ri, ci), (Rj, cj) = (base_pose(k, free_R[k], free_t[k], RZr, tZr) for k in (i, j))
        pairs.append({"i": i, "j": j, "ring": int(ring_no[j]),
                      "object_mm": _rms_of(np.linalg.norm(at_platform(i) - at_platform(j),
                                                          axis=1)),
                      "pos_mm": float(np.linalg.norm(cj - ci)),
                      "rot_deg": _angle_deg(Ri, Rj),
                      "turn": np.degrees(_log(Rj @ Ri.T)), "shift": cj - ci})
    apart = {r: _rms_of([pr["object_mm"] for pr in pairs if pr["ring"] == r])
             for r in sorted({pr["ring"] for pr in pairs})}

    def moved_by(at_least_mm):
        return [r for r, mm in apart.items()
                if mm > max(at_least_mm, gate.repeat_ratio * scatter.get(r, 0.0))]

    # 4. the machine. One vector: tiles | map placement Z | mount X | cx, rx,
    # k, h0..h3 | camera. Tiles and camera stay at the ring stage's values.
    o_Z, o_X, o_m = 6 * n_l, 6 * n_l + 6, 6 * n_l + 12
    o_cam = o_m + 7
    names = ([f"{k}.{c}" for k in free_ids for c in range(6)] + [f"Z{c}" for c in range(6)]
             + [f"X{c}" for c in range(6)] + ["cx", "rx", "k", "h0", "h1", "h2", "h3"]
             + ["f", "pcx", "pcy", "k1", "k2", "fyfx"])
    ident = (np.zeros(3), np.zeros(3))

    def closed_form(sel, harm=zeros4):
        """A.X.B = Z with A = Rz(az).Ry(-el) (pure rotation while cx = 0) and
        B = map -> camera as each photograph's own tiles give it. `harm` are
        the AZ encoder's harmonics to start from."""
        sel = np.asarray(sel, int)
        Rb, tb = free_R[sel], free_t[sel]
        RA = np.transpose(_rig_camera_from_map(az0[sel], el0[sel], *ident, *ident, 0.0, 0.0,
                                               1.0, harm)[0], (0, 2, 1))       # world <- el
        m = len(sel)
        step = max(1, m * (m - 1) // 2 // 4000)
        M = np.zeros((3, 3))
        count = 0
        for i in range(m):
            for j in range(i + 1, m):
                count += 1
                if count % step:
                    continue
                M += np.outer(_log(RA[j].T @ RA[i]), _log(Rb[j] @ Rb[i].T))
        u, sv, vt = np.linalg.svd(M)
        if sv[1] < 1e-6 * max(sv[0], 1e-12):
            raise ValueError("the photographs' motions are all about one axis; the camera's "
                             "mount cannot be found from them")
        RX = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
        RZ = _mean_rotation([RA[i] @ RX @ Rb[i] for i in range(m)])
        lhs = np.concatenate([np.hstack([np.eye(3), -RA[i]]) for i in range(m)])
        rhs = np.concatenate([RA[i] @ RX @ tb[i] for i in range(m)])
        sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return np.concatenate([tiles_v, _log(RZ), sol[:3], _log(RX), sol[3:],
                               [0.0, 0.0, 1.0, *harm], cam_v])

    def mask(active):
        free = np.zeros(o_cam + 6, bool)
        free[o_Z:o_m] = True
        free[o_m] = "axis" in active
        free[o_m + 1] = "rocker" in active
        free[o_m + 2] = "el_scale" in active
        free[o_m + 3:o_m + 7] = "az_harmonics" in active
        return free

    # `fix` from here on is the arm's correction, as `_rig_camera_from_map`
    # takes it; None is the machine alone.
    def machine_poses(full, az, el, fix=None):
        return _rig_camera_from_map(az, el, full[o_X:o_X + 3], full[o_X + 3:o_X + 6],
                                    full[o_Z:o_Z + 3], full[o_Z + 3:o_Z + 6], full[o_m],
                                    full[o_m + 1], full[o_m + 2], full[o_m + 3:o_m + 7], fix)

    def errors(full, data, fix=None):
        return pixel_errors(tile_points(full[:o_Z], data),
                            *machine_poses(full, data[6], data[7], fix), full[o_cam:], data)

    def lifted_errors(full, data, sel, fix=None):
        """The seen points lifted off the platform: where the model's pose puts
        them against where the photograph's own pose does, ideal pixels."""
        q = tile_points(full[:o_Z], data) + lift
        R, t = machine_poses(full, data[6], data[7], fix)
        f_i = data[0]
        Xm = np.einsum("pij,pj->pi", R[f_i], q) + t[f_i]
        own = np.asarray(sel, int)[f_i]
        Xo = np.einsum("pij,pj->pi", free_R[own], q) + free_t[own]
        zm = np.where(Xm[:, 2] < 1e-6, 1e-6, Xm[:, 2])
        zo = np.where(Xo[:, 2] < 1e-6, 1e-6, Xo[:, 2])
        return (Xm[:, :2] / zm[:, None] - Xo[:, :2] / zo[:, None]) * [K[0, 0], K[1, 1]]

    scale = np.ones(o_cam + 6)                     # typical sizes, for the solver
    scale[:o_m] = np.tile([0.01, 0.01, 0.01, 1.0, 1.0, 1.0], n_l + 2)
    scale[o_m:o_m + 7] = [1.0, 0.005, 0.005, 0.1, 0.1, 0.1, 0.1]

    def fit(sel, data, active, start):
        """Minimise over the free unknowns; returns (full vector, solution, mask)."""
        free = mask(active)
        w2 = np.repeat(data[5], 2)

        def resid(x):
            full = start.copy()
            full[free] = x
            return np.concatenate([errors(full, data).ravel() * w2,
                                   lifted_errors(full, data, sel).ravel() * w2])

        sol = robust(resid, start[free], scale[free])
        full = start.copy()
        full[free] = sol.x
        return full, sol, free

    def correction(sel, full):
        """What the arm does beside turning about its hinge: at each ring of
        the photographs `sel`, the turn and the shift that bring the machine
        `full`, held as it is, to the ring's photographs. A ring of one or two
        has an entry too: without, it would be given its neighbours', which
        its photographs may say is wrong."""
        sel = np.asarray(sel, int)
        at = np.array([el0[sel[ring_no[sel] == r]].mean() for r in np.unique(ring_no[sel])])
        data = stack(sel)
        w2 = np.repeat(data[5], 2)
        typical = np.tile([0.005, 0.005, 0.005, 1.0, 1.0, 1.0], len(at))

        def resid(x):
            fix = at, x.reshape(-1, 6)
            # A typical correction costs a pixel: nothing beside a ring's
            # tiles, enough to hold what one poor photograph leaves open.
            return np.concatenate([errors(full, data, fix).ravel() * w2,
                                   lifted_errors(full, data, sel, fix).ravel() * w2,
                                   x / typical])

        return at, robust(resid, np.zeros(len(typical)), typical).x.reshape(-1, 6)

    def per_photo(full, sel, fix=None):
        """Reprojection rms of each photograph of `sel` under the model."""
        data = stack(sel)
        sq = np.sum(errors(full, data, fix) ** 2, axis=1)
        return np.array([math.sqrt(float(sq[data[0] == i].mean())) for i in range(len(sel))])

    steps = [()]
    for t in terms:
        steps.append(steps[-1] + (t,))
    plain = list(steps)                            # the rungs without harmonics

    def machine(sel, rungs, harm=zeros4):
        """The model fitted on the photographs `sel`, rung after rung: each
        starts from the one below — the terms are added, not re-derived."""
        data, full, sol, free = stack(sel), closed_form(sel, harm), None, None
        for active in rungs:
            full, sol, free = fit(sel, data, active, full)
        return full, sol, free

    # Which photographs the machine is fitted on. All of them — unless a ring
    # was photographed in two seatings; then its first visits or its repeats.
    def selection(choice):
        sel = []
        for r in range(len(labels)):
            sel += (firsts[r] + repeats[r] if r not in choice
                    else firsts[r] if choice[r] == "first" else repeats[r])
        return sorted(sel)

    def ring_score(sel):
        """One hinge's fit to a choice of photographs: reprojection rms, every
        ring counting once however many photographs stand for it. The AZ
        encoder is read as the ring stage has it: left uncorrected, half a
        degree of it hides which of two seatings is the hinge's."""
        coverage([rows[i] for i in sel])
        full, _, _ = machine(sel, plain, table_harm)
        px = per_photo(full, sel)
        return _rms_of([_rms_of(px[[k for k, i in enumerate(sel) if ring_no[i] == r]])
                        for r in sorted({int(ring_no[i]) for i in sel})])

    # The repeats show the arm where it was last seen, and one slip is in every
    # ring photographed before it. So of the rings whose repeats stand clearly
    # apart the first so many, as photographed, are taken from their repeats.
    # Rings apart by less than `repeat_mm` are among them: that much can be play
    # - and then they keep all their photographs - or a slip, if one hinge says so.
    slipped = moved_by(gate.repeat_mm)
    doubted = sorted(moved_by(0.25 * gate.repeat_mm), key=lambda r: firsts[r][0])
    choice, likely = {}, {}
    seatings = []                                  # about a second for each
    for k in range(len(doubted) + 1 if doubted else 0):
        trial = {r: "repeat" if r in doubted[:k] else "first" for r in doubted}
        try:
            seatings.append((ring_score(selection(trial)), trial))
        except ValueError:
            if k == 0:
                raise
            continue                               # what is left is not a rig's worth
    if seatings:
        # The fewest that do: a ring's one repeat fits a hinge more easily than
        # its six first visits, and with play alone by up to a quarter.
        best = min(score for score, _ in seatings)
        likely = next(trial for score, trial in seatings if score <= gate.seating_tie * best)
        if best <= gate.seating_gain * seatings[0][0]:
            choice = likely
    # Of one slip, some rings can be over the limit and some just under it: once
    # it is known to have happened, it is in all those that fit it best.
    moved = [r for r in doubted if r in slipped or choice.get(r) == "repeat"
             or (slipped and likely[r] == "repeat")]
    choice = {r: choice.get(r, "first") for r in moved}
    use = selection(choice)
    arc, notes = coverage([rows[i] for i in use])
    warnings += notes
    excluded = {}
    for r in moved:
        kept, dropped = ((firsts[r], repeats[r]) if choice[r] == "first"
                         else (repeats[r], firsts[r]))
        for i in dropped:
            excluded[rows[i].name] = (
                f"the ring at {labels[r]} degrees was photographed in two seatings (the arm, "
                f"or the camera on it, sat differently); this photograph is of the one the "
                f"machine was not fitted on")

    # 5. hold photographs out, ring by ring. Ring by ring, so that every ring
    # is tested and none is emptied: within a ring, in azimuth order, every
    # `holdout_every`-th photograph — and nothing from a ring that would be
    # left with fewer than two to learn from.
    held: set[int] = set()
    if holdout_every >= 2:
        for r in range(len(labels)):
            ring = sorted((i for i in use if ring_no[i] == r), key=lambda i: az0[i])
            out_of_ring = ring[holdout_every // 2::holdout_every]
            if len(ring) - len(out_of_ring) >= 2:
                held.update(out_of_ring)
    train = [i for i in use if i not in held]
    test = [i for i in use if i in held]

    def predict_error(full, fix=None):
        """Held-out photographs: the camera the angles predict against the
        camera their own tiles give."""
        out = []
        for i in test:
            Rp, tp = machine_poses(full, az0[[i]], el0[[i]], fix)
            Rp, tp = Rp[0], tp[0]
            pts = np.concatenate([o.local @ poses[o.id][0].T + poses[o.id][1]
                                  for o in seen[i]])
            reproj = _rms(project(K, Rp, tp, pts) - np.concatenate([o.uv for o in seen[i]]))
            there = np.linalg.norm((tile_centres @ Rp.T + tp)
                                   - (tile_centres @ free_R[i].T + free_t[i]), axis=1)
            above = np.linalg.norm(((tile_centres + lift) @ Rp.T + tp)
                                   - ((tile_centres + lift) @ free_R[i].T + free_t[i]), axis=1)
            out.append((labels[ring_no[i]],
                        float(np.linalg.norm(Rp.T @ tp - free_R[i].T @ free_t[i])),
                        _angle_deg(Rp, free_R[i]), reproj, _rms_of(there), _rms_of(above)))
        return out

    def summarise(rows_):
        a = np.array([r[1:] for r in rows_], float)
        return {"n": len(a), "pos_rms_mm": round(_rms_of(a[:, 0]), 4),
                "pos_max_mm": round(float(a[:, 0].max()), 4),
                "rot_rms_deg": round(_rms_of(a[:, 1]), 5),
                "rot_max_deg": round(float(a[:, 1].max()), 5),
                "reproj_px": round(_rms_of(a[:, 2]), 4),
                "object_rms_mm": round(_rms_of(a[:, 3]), 4),
                "lifted_rms_mm": round(_rms_of(a[:, 4]), 4)}

    try_harm = az_harmonics is True or (az_harmonics == "auto" and arc >= 300.0)
    if try_harm:
        steps.append(steps[-1] + ("az_harmonics",))
    # The machines the choice is between: with the harmonics and without, or
    # the one there is.
    machines = steps[-2:] if try_harm and az_harmonics == "auto" else steps[-1:]
    correcting = correcting and bool(test)         # kept on evidence, as they are

    def corrected(active):
        return active + ("arm_correction",) if correcting else active

    ladder, held_by_step = [], {}

    def rung(active, full, fix=None):
        rows_ = predict_error(full, fix)
        held_by_step[active] = rows_
        sm = summarise(rows_)
        ladder.append({"terms": list(active), "pos_rms_mm": sm["pos_rms_mm"],
                       "rot_rms_deg": sm["rot_rms_deg"], "reproj_px": sm["reproj_px"],
                       "object_rms_mm": sm["object_rms_mm"],
                       "lifted_rms_mm": sm["lifted_rms_mm"]})

    if test:
        train_data, start, trained = stack(train), closed_form(train), {}
        for active in steps:
            start = trained[active] = fit(train, train_data, active, start)[0]
            rung(active, start)
        if correcting:
            for active in machines:
                rung(corrected(active), trained[active],
                     correction(train, trained[active]))

    def better(more, less):
        """Do the held-out photographs say the terms `more` earn their keep
        over `less`? With nothing held out there is no evidence, and no."""
        return bool(test) and (summarise(held_by_step[more])["reproj_px"]
                               < 0.95 * summarise(held_by_step[less])["reproj_px"])

    def machine_by(rung_of):
        """The machine whose rung predicts best; the harmonics have to earn
        their four numbers."""
        return (machines[0] if len(machines) == 2
                and not better(rung_of(machines[1]), rung_of(machines[0])) else machines[-1])

    machine_terms = machine_by(corrected)
    final_terms = corrected(machine_terms)
    if correcting and not better(final_terms, machine_terms):
        # No table, so the harmonics are judged without it too.
        machine_terms = final_terms = machine_by(lambda active: active)
    holdout = {}
    if test:
        rows_ = held_by_step[final_terms]
        holdout = {"overall": summarise(rows_), "held_out_every": holdout_every,
                   "rings": {str(ring): summarise([r for r in rows_ if r[0] == ring])
                             for ring in sorted({r[0] for r in rows_})}}

    # The final fit, on every photograph the machine is fitted on.
    full, _, free = machine(use, steps[:steps.index(machine_terms) + 1])
    # The table can have the arm where it was last seen also at a ring the
    # machine had to be fitted on the first visits of, and has to: an entry is
    # all that ring's, with no other ring to hold it.
    fix, shown = None, use
    if final_terms != machine_terms:
        shown = [i for i in use if choice.get(ring_no[i]) != "first"]
        shown = sorted(shown + [j for r in moved if choice[r] == "first" for j in repeats[r]])
        fix = correction(shown, full)
        for r in np.unique(ring_no[shown]):
            count = int(np.sum(ring_no[shown] == r))
            if count < _RING_MIN_PHOTOS:
                warnings.append(
                    f"the arm's correction at {labels[r]} degrees rests on {count} photograph(s): "
                    "what is wrong with one goes into every pose near that elevation, and none "
                    "was held out to show it")
    model_px = per_photo(full, list(range(n)), fix)    # every photograph, used or not

    # Formal uncertainty of the machine terms: from the pixels of the tiles
    # alone, with the tiles themselves free. The lifted points are not data —
    # they repeat what the same pixels said — and counting them, or holding
    # the map as if it were known, would shrink these numbers severalfold.
    use_data = stack(use)
    wide = free.copy()
    for j in sorted(set(use_data[1][~use_data[2]].tolist())):
        wide[6 * j:6 * j + 6] = True               # the tiles these photographs show
    use_w = np.repeat(use_data[5], 2)

    def tile_resid(x):
        trial = full.copy()
        trial[wide] = x
        return errors(trial, use_data).ravel() * use_w

    x_now = full[wide]
    rms_machine = _rms(errors(full, use_data))     # the machine alone: the gate's
    rms_model = _rms(errors(full, stack(shown), fix))
    J = np.empty((len(use_w), len(x_now)))
    for j, h in enumerate(1e-4 * scale[wide]):
        step = np.zeros(len(x_now))
        step[j] = h
        J[:, j] = (tile_resid(x_now + step) - tile_resid(x_now - step)) / (2 * h)
    sigma_px = 1.4826 * float(np.median(np.abs(tile_resid(x_now))))
    sd = {}
    try:
        sd_all = np.sqrt(np.clip(np.diag(sigma_px ** 2 * np.linalg.inv(J.T @ J)), 0.0, None))
        if np.isfinite(sd_all).all():
            sd = dict(zip(np.array(names)[wide].tolist(), sd_all))
    except np.linalg.LinAlgError:
        pass
    sigma = {}
    if not sd:
        # Left out rather than reported as infinite: the report is JSON.
        warnings.append("the machine fit is singular; its uncertainties are unknown")
    else:
        if "axis" in final_terms:
            sigma["turntable_cx_mm"] = float(sd["cx"])
        if "rocker" in final_terms:
            sigma["rocker_tilt_deg"] = math.degrees(float(sd["rx"]))
        if "el_scale" in final_terms:
            sigma["el_encoder_scale"] = float(sd["k"])
        if "az_harmonics" in final_terms:
            sigma["az_harmonic_deg"] = float(max(sd[f"h{i}"] for i in range(4)))
    for key, limit, what in (("turntable_cx_mm", 2.0, "the table axis position"),
                             ("rocker_tilt_deg", 0.5, "the elevation axis tilt"),
                             ("el_encoder_scale", 0.01, "the EL scale"),
                             ("az_harmonic_deg", 0.2, "the AZ encoder harmonics")):
        if sigma.get(key, 0.0) > limit:
            warnings.append(f"{what} is poorly determined by these photographs "
                            f"(+-{sigma[key]:.3g}); more elevations or a fuller turn")
    if rms_model > 3.0 * max(rms_free, _SIGMA_FLOOR_PX):
        warnings.append(
            f"under the machine model the photographs fit to {rms_model:.2f} px against "
            f"{rms_free:.2f} px with free poses and {rms_rings:.2f} px with a mount per ring: "
            "the arm does not move as the model has it - play, flex, or an encoder term "
            "the model lacks")

    out_map = replace(mmap, poses=poses, summary={
        **mmap.summary, "rings_rms_px": round(rms_rings, 4),
        "rig_rms_px": round(rms_model, 4)})
    harm = [float(x) for x in full[o_m + 3:o_m + 7]]
    rx = float(full[o_m + 1])
    model = RigModel(
        calib_extrinsic={"rvec": [float(x) for x in full[o_X:o_X + 3]],
                         "t": [float(x) for x in full[o_X + 3:o_X + 6]]},
        calib_map_world={"rvec": [float(x) for x in full[o_Z:o_Z + 3]],
                         "t": [float(x) for x in full[o_Z + 3:o_Z + 6]]},
        turntable_axis=(float(full[o_m]), 0.0),
        rocker_correction=({"rvec": [rx, 0.0, 0.0], "t": [0.0, 0.0, 0.0]}
                           if "rocker" in final_terms else None),
        az_encoder_correction=harm if "az_harmonics" in final_terms else None,
        el_encoder_scale=float(full[o_m + 2]) if "el_scale" in final_terms else None,
        arm_correction=None if fix is None else {
            "el_deg": [float(x) for x in fix[0]],
            "rot_deg": np.degrees(fix[1][:, :3]).tolist(), "shift_mm": fix[1][:, 3:].tolist()},
        camera_fx=float(final_intr.fx), camera_fy=float(final_intr.fy),
        camera_cx=float(final_intr.cx), camera_cy=float(final_intr.cy),
        camera_distortion=[float(x) for x in final_intr.dist],
        group=spec.name)

    # The repeats, told: each against its first visit, then per elevation.
    # Directions are in the machine's frame at azimuth 0 — x along the arm
    # away from the table axis, y along the elevation axis, z up the table
    # axis — so a turn about y is the elevation drive's and a turn about z is
    # the arm swinging sideways.
    to_machine = _exp(full[o_Z:o_Z + 3]) @ RZr.T          # ring-stage world -> model world
    hinge = _exp(np.array([rx, 0.0, 0.0])) @ np.array([0.0, -1.0, 0.0])    # +el turns about it
    taken = [f.name for f in frames if f.name in angles]
    order = {name: k for k, name in enumerate(taken)}

    def came_from(name):
        k = order[name]
        return None if k == 0 else round(float(angles[taken[k - 1]][1]), 2)

    repeatability = None
    if pairs:
        stops = []
        for pr in pairs:
            i, j = pr["i"], pr["j"]
            turn = to_machine @ pr["turn"]
            about_el = float(turn @ hinge)
            stops.append({
                "image": rows[j].name, "first": rows[i].name, "ring": labels[pr["ring"]],
                "az": round(float(az0[j]), 3), "el": round(float(el0[j]), 3),
                "d_az_deg": round(float(_wrap_deg(az0[j] - az0[i])), 4),
                "d_el_deg": round(float(el0[j] - el0[i]), 4),
                "object_mm": round(pr["object_mm"], 3), "pos_mm": round(pr["pos_mm"], 3),
                "rot_deg": round(pr["rot_deg"], 4),
                "about_elevation_axis_deg": round(about_el, 4),
                "across_deg": round(float(np.linalg.norm(turn - about_el * hinge)), 4),
                "turn_deg": [round(float(x), 4) for x in turn],
                "shift_mm": [round(float(x), 3) for x in to_machine @ pr["shift"]],
                # Where the arm had been before each of the two visits: the
                # elevation of the photograph taken just before, when there
                # was one — whether or not that photograph was usable.
                "came_from_el": [came_from(rows[k].name) for k in (i, j)]})
        by_ring = {}
        for r in sorted({pr["ring"] for pr in pairs}):
            mine = [s for s, pr in zip(stops, pairs) if pr["ring"] == r]
            by_ring[str(labels[r])] = {
                "n": len(mine), "object_rms_mm": round(_rms_of([s["object_mm"] for s in mine]), 3),
                "pos_rms_mm": round(_rms_of([s["pos_mm"] for s in mine]), 3),
                "rot_rms_deg": round(_rms_of([s["rot_deg"] for s in mine]), 4),
                "about_elevation_axis_deg": round(_rms_of(
                    [s["about_elevation_axis_deg"] for s in mine]), 4),
                "across_deg": round(_rms_of([s["across_deg"] for s in mine]), 4),
                "ring_scatter_mm": (round(scatter[r], 3) if r in scatter else None),
                "moved": r in moved}
        repeatability = {
            "stops": stops, "rings": by_ring,
            "object_rms_mm": round(_rms_of([s["object_mm"] for s in stops]), 3),
            "pos_rms_mm": round(_rms_of([s["pos_mm"] for s in stops]), 3),
            "rot_rms_deg": round(_rms_of([s["rot_deg"] for s in stops]), 4),
            "seatings": [{"fitted_on": {str(labels[r]): c for r, c in trial.items()},
                          "reproj_px": round(score, 3)} for score, trial in seatings],
            "kept": {str(labels[r]): c for r, c in choice.items()}}
        # Every choice of seatings is in `seatings`; said aloud are the first
        # visits and the one that counts: the likely one, or the runner-up.
        others = [s for s in seatings[1:] if s[1] == likely] \
            or sorted(seatings[1:], key=lambda s: s[0])[:1]
        tried = "; ".join(
            f"{' and '.join(f'{labels[r]} deg on its {c} visits' for r, c in trial.items())}"
            f": {score:.1f} px" for score, trial in seatings[:1] + others)
        for r in moved:
            got = by_ring[str(labels[r])]
            sideways = got["across_deg"] > 2.0 * abs(got["about_elevation_axis_deg"])
            warnings.append(
                f"the ring at {labels[r]} degrees does not repeat: its {got['n']} repeated "
                f"stop(s) landed {got['object_rms_mm']:.1f} mm from their first visits at the "
                f"platform (camera {got['pos_rms_mm']:.1f} mm, {got['rot_rms_deg']:.2f} deg; "
                f"stops of that ring agree among themselves to {scatter.get(r, 0.0):.1f} mm). "
                + ("The turn is across the elevation axis, not about it: the arm, or the "
                   "camera on it, sat differently, which no encoder sees. " if sideways else
                   "The turn is about the elevation axis: play in the elevation drive. ")
                + f"One hinge fitted with {tried}. The machine is fitted on that ring's "
                f"{choice[r]} visits; the other photographs of it are excluded"
                + ("" if choice[r] == "repeat" else
                   ". The repeats came later, so the arm's correction there is fitted on them" if fix
                   else ". The repeats came later: the machine does not have the arm where it was "
                   "last seen, so calibrate again"))

    rings = {}
    for r in range(len(labels)):
        mine = [i for i in range(n) if ring_no[i] == r]
        used = [i for i in mine if i in shown]
        out_ = [i for i in mine if i not in shown]
        rings[str(labels[r])] = {
            "elevation_deg": round(float(el0[mine].mean()), 3), "photos": len(mine),
            "repeats": len(repeats[r]), "used": len(used),
            "ring_px": round(ring_px[r], 3) if r in ring_px else None,
            "scatter_mm": round(scatter[r], 3) if r in scatter else None,
            "model_px": round(_rms_of(model_px[used]), 3) if used else None,
            "excluded_px": round(_rms_of(model_px[out_]), 3) if out_ else None}

    # The same camera, twice: its formal uncertainty when every photograph has
    # a pose of its own, and when a ring's photographs share one up to the
    # table's turn — which is what a rig that stops for each photograph gives
    # over a hand-held clip, and the reason the camera is taken from there.
    conditioning = None
    if estimate:
        if cam_fit is None:
            cam_fit = CameraFit(intrinsics=final_intr, estimated=(), sigma={})
        rig_sd = {"fx": cam_sd.get("f"), "cx": cam_sd.get("cx"), "cy": cam_sd.get("cy"),
                  "k1": cam_sd.get("k1"), "k2": cam_sd.get("k2"),
                  "fy_over_fx": cam_sd.get("r")}
        rig_sd = {k: float(v) for k, v in rig_sd.items() if v is not None}
        if "fx" in rig_sd:
            rig_sd["fy"] = float(np.hypot(rig_sd["fx"] * cam_v[5],
                                          cam_v[0] * rig_sd.get("fy_over_fx", 0.0)))
        try:
            loose = refine_camera_model(
                [replace(f, tags=seen[i]) for i, f in enumerate(rows)],
                replace(res, map=out_map, frame_poses={
                    rows[i].name: (free_R[i], free_t[i]) for i in range(n)}),
                final_intr, cfg, estimate, iterations=0).sigma
        except (ValueError, np.linalg.LinAlgError):
            loose = {}
        conditioning = {"free_poses": {k: float(f"{x:.4g}") for k, x in loose.items()},
                        "rig": {k: float(f"{x:.4g}") for k, x in rig_sd.items()}}
        cam_fit = replace(cam_fit, intrinsics=final_intr, estimated=estimate, sigma=rig_sd,
                          rms_px=rms_rings, frames=len(in_ring), points=len(ring_data[3]),
                          at_bound=at_bound)
        if at_bound:
            warnings.append(
                "the camera's " + ", ".join(at_bound) + " ended on the limit of what a camera "
                "can be: these photographs do not determine it")
    # And whether the photographs themselves fit one camera: the per-frame
    # warp check, on the final map and camera.
    warps = frame_warps(reproject_frames(rows, intrinsics, final_intr, cfg), out_map,
                        final_intr, cfg)
    warps.pop("per_frame", None)

    # 6. the gate. It judges the machine alone, without the arm's correction: a
    # table with an entry at every ring would fit a camera that slipped between
    # two of them as readily as an arm that bends.
    def per_deg(px):
        return math.degrees(math.atan(px / float(final_intr.fx)))

    limit_px = max(float(final_intr.fx) * math.tan(math.radians(gate.max_predict_deg)),
                   gate.free_ratio * rms_free)
    held_out = summarise(held_by_step[machine_terms]) if test else None
    held_px = held_out["reproj_px"] if held_out else None
    k_el = float(full[o_m + 2])
    reasons = []
    if rms_machine > limit_px:
        reasons.append(
            f"under the machine model the photographs fit to {rms_machine:.1f} px "
            f"({per_deg(rms_machine):.2f} deg at the camera) against a limit of {limit_px:.1f} px "
            f"({gate.max_predict_deg:g} deg, or {gate.free_ratio:g} times the {rms_free:.1f} px "
            "of free poses): the model does not describe how this rig moves")
    if held_px is not None and held_px > limit_px:
        reasons.append(
            f"photographs held out of the fit are predicted to {held_px:.1f} px "
            f"({per_deg(held_px):.2f} deg), over the same limit of {limit_px:.1f} px")
    limit_mm = gate.max_holdout_pos * distance
    if held_out and (held_out["rot_rms_deg"] > gate.max_holdout_rot_deg
                 or held_out["pos_rms_mm"] > limit_mm):
        reasons.append(
            f"the camera of the held-out photographs is predicted {held_out['pos_rms_mm']:.1f} mm "
            f"and {held_out['rot_rms_deg']:.2f} deg from where their own tiles put it (limits "
            f"{limit_mm:.1f} mm - {100 * gate.max_holdout_pos:g} % of the camera's "
            f"{distance:.0f} mm from the platform - and {gate.max_holdout_rot_deg:g} deg)")
    if not test:
        reasons.append("no photograph was held out of the fit, so nothing tested what the "
                       "model predicts: it agrees only with the photographs it was made from")
    if at_bound:
        reasons.append("the camera's " + ", ".join(at_bound) + " ran to the limit of what a "
                       "camera can be: the photographs do not determine the camera")
    if "a" in estimate and abs(cam_v[5] - 1.0) > gate.max_aspect_off:
        reasons.append(f"the pixel aspect fy/fx came out {cam_v[5]:.3f}: no sensor has that")
    if "rocker" in final_terms and abs(math.degrees(rx)) > gate.max_rocker_deg:
        reasons.append(f"the elevation axis came out {math.degrees(rx):.1f} deg out of level "
                       f"(limit {gate.max_rocker_deg:g})")
    if "el_scale" in final_terms and abs(k_el - 1.0) > gate.max_el_scale_off:
        reasons.append(f"the EL encoder scale came out {k_el:.3f} "
                       f"(limit 1 +- {gate.max_el_scale_off:g})")
    if "axis" in final_terms and abs(float(full[o_m])) > gate.max_axis_mm:
        reasons.append(f"the table axis came out {float(full[o_m]):.0f} mm off the arm's plane "
                       f"(limit {gate.max_axis_mm:g})")
    acceptance = {
        "ok": not reasons, "reasons": reasons,
        "limits": {"predict_deg": gate.max_predict_deg, "free_ratio": gate.free_ratio,
                   "predict_px": round(limit_px, 2),
                   "holdout_rot_deg": gate.max_holdout_rot_deg,
                   "holdout_pos_mm": round(limit_mm, 2), "rocker_deg": gate.max_rocker_deg,
                   "el_scale_off": gate.max_el_scale_off, "axis_mm": gate.max_axis_mm,
                   "aspect_off": gate.max_aspect_off, "camera_centre": _CAM_CENTRE_BOUND,
                   "camera_focal": _CAM_FOCAL_BOUND, "repeat_mm": gate.repeat_mm,
                   "repeat_ratio": gate.repeat_ratio, "seating_gain": gate.seating_gain,
                   "seating_tie": gate.seating_tie},
        "measured": {"model_px": round(rms_machine, 3),
                     "model_deg": round(per_deg(rms_machine), 4),
                     "holdout_px": held_px,
                     "holdout_deg": None if held_px is None else round(per_deg(held_px), 4),
                     "holdout_pos_mm": held_out["pos_rms_mm"] if held_out else None,
                     "holdout_rot_deg": held_out["rot_rms_deg"] if held_out else None,
                     "camera_distance_mm": round(distance, 1),
                     "free_px": round(rms_free, 3), "rings_px": round(rms_rings, 3),
                     "camera_at_bound": list(at_bound)}}
    return RigCalibration(model=model, map=out_map, rms_model_px=rms_model,
                          rms_free_px=rms_free, frames=len(use), terms=final_terms,
                          holdout=holdout, ladder=ladder, sigma=sigma, warnings=warnings,
                          camera_fit=cam_fit, conditioning=conditioning, frame_warps=warps,
                          rms_rings_px=rms_rings, rings=rings, repeatability=repeatability,
                          excluded=excluded, acceptance=acceptance)
