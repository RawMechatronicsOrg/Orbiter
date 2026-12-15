"""The live laser cloud: while a scan runs, each laser still adds the line it
shows to a point cloud on the platform in the 3D view — a sparse first look
at the object long before the photogrammetry.

A laser still is one stop's photograph with the line laser on and the rig's
lights off (the plan's `photo_laser` action). Its pixels on the line are rays
from the camera; where they meet the laser plane is the surface. The camera's
pose is the calibrated machine's for the stop's encoder angles
(`calibration.rig_model`), so the points land in the platform's own frame —
the frame the scan's camera poses are in. The view sets them on its drawing
of the platform by their height above the tiles, and they turn with it: the
drawing follows the CAD model, and its top need not be where the calibration
finds the table (56 mm higher on 2026-11-22).

The laser plane is the camera's own (the laser rides on the arm with the
phone). It is solved from the scan itself: where the line crosses a mapped
tile, the tile's known pose puts that pixel in space, on the laser plane.
Within one elevation ring the table stands still in the camera, so all of a
ring's tile crossings lie on one line; the plane comes once the line has
crossed tiles on two rings. A plane solved this way is kept
(`model.laser_plane_camera`) for the scans after it while the calibration it
was solved under is the one in use, and each scan solves it again as soon as
it can.

Stripe detection follows `native/orbiter_native/sweep.py` (`stripe_columns`,
magenta signal), on the still scaled to the sweep video's width so the same
window and spread limits hold.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from orbiter_model import model

log = logging.getLogger("orbiter.live_cloud")

#: Stripes are found on the still scaled to this width: the sweep video's,
#: which the stripe window and spread limits are tuned for.
STRIPE_WIDTH = 1440
#: A tile crossing this close to the plane counts for it (mm).
PLANE_TOL_MM = 1.0
#: The plane is solved from this many tile crossings or more, from two rings
#: or more that each have `MIN_RING_HITS` crossings with `MIN_RING_SHARE` of
#: them on the plane, and it must fit them this well. Its crossings must also
#: spread across it — one ring's crossings are a line, and a line lies in any
#: plane through it — by this much (rms off their best line), and it must not
#: lie within this angle of a ring's table, which holds every crossing of that
#: ring, stray ones too.
#: On the rig (2026-11-22, rings 30/40/50 deg) two rings spread 5.3-10.3 mm
#: and agreed with all three within 0.4 deg; one ring split in two spread
#: 0.7-1.4 mm and gave planes 3-9 deg off.
MIN_PLANE_HITS = 150
MIN_RING_HITS = 40
MIN_RING_SHARE = 0.5
MAX_PLANE_RMS_MM = 1.0
MIN_SPREAD_MM = 3.0
MIN_TABLE_ANGLE_DEG = 5.0
#: How far inside its tile's edge a crossing must be (mm): a line on the edge
#: may lie on the platform beside the tile.
TILE_MARGIN_MM = 2.0
#: What the cloud keeps: above the table (the tiles' plane) by this much, and
#: no farther from the turntable axis (the platform is 288 mm across) or
#: higher than this — the line also falls on the room behind the platform.
#: On an empty platform (2026-11-22) the table's own line lay within 2 mm of
#: the plane for 95 % of its points and within 5 mm for 99 %.
ABOVE_TABLE_MM = 4.0
MAX_RADIUS_MM = 170.0
MAX_HEIGHT_MM = 450.0
#: One point per voxel of this size — coarser for the table, which is only
#: there to show where it lies — and at most `MAX_POINTS` a layer: every
#: update sends the whole cloud to the view.
VOXEL_MM = 1.5
TABLE_VOXEL_MM = 3.0
MAX_POINTS = 60_000


# ── the stripe in a still ─────────────────────────────────────────────────


def stripe_columns(bgr: np.ndarray, thr: float = 18.0, half: int = 30,
                   max_spread: float = 12.0) -> np.ndarray:
    """Sub-pixel centre of the laser line in every column that has one:
    (N, 3) of (column, row, peak). The centroid of everything above half the
    column's peak in a +-`half` window; a blob spread wider than `max_spread`,
    or still above half the peak at an edge of the window, is not a line and
    is dropped. The same arithmetic as `orbiter_native.sweep.stripe_columns`,
    on its default signal: the smaller of red and blue over green, because the
    phone films the laser pink, and a red object is as red as the line."""
    import cv2

    b, g, r = (bgr[:, :, i].astype(np.float32) for i in range(3))
    e = cv2.GaussianBlur(np.minimum(r, b) - g, (0, 0), 1.5)
    h, w = e.shape
    row = e.argmax(axis=0)
    peak = e[row, np.arange(w)]
    ok = (peak > thr) & (row > half) & (row < h - half - 1)
    cols = np.nonzero(ok)[0]
    if cols.size == 0:
        return np.zeros((0, 3), np.float32)
    offs = np.arange(-half, half + 1)
    rows = row[cols][None, :] + offs[:, None]
    win = e[rows, cols[None, :]]
    wgt = np.clip(win - 0.5 * peak[cols][None, :], 0, None)
    s = wgt.sum(axis=0)
    centre = (wgt * rows).sum(axis=0) / s
    spread = np.sqrt((wgt * (rows - centre[None, :]) ** 2).sum(axis=0) / s)
    keep = (spread < max_spread) & (wgt[0] == 0) & (wgt[-1] == 0)
    return np.stack([cols[keep].astype(np.float32), centre[keep].astype(np.float32),
                     peak[cols][keep].astype(np.float32)], axis=1)


def stripe_pixels(bgr: np.ndarray) -> np.ndarray:
    """The laser line's points in a still, (N, 2) pixel coordinates of the full
    still: found on it scaled to `STRIPE_WIDTH` (pixel centres scale about the
    image corner)."""
    import cv2

    h, w = bgr.shape[:2]
    if w > STRIPE_WIDTH:
        small = cv2.resize(bgr, (STRIPE_WIDTH, round(h * STRIPE_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    sx, sy = w / small.shape[1], h / small.shape[0]
    found = stripe_columns(small)
    return np.stack([(found[:, 0] + 0.5) * sx - 0.5, (found[:, 1] + 0.5) * sy - 0.5], axis=1)


# ── geometry ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tile:
    """A mapped tile or bare tag: tile -> map `(R, t)`, its printed square
    `half` a side about its origin."""

    R: np.ndarray
    t: np.ndarray
    half: float


def tiles_of(calib_map: dict[str, Any]) -> list[Tile]:
    """The tiles — or bare tags — of the calibration's map (`model.calib_map`),
    without those its solve found suspect."""
    if calib_map.get("kind", "tile") == "tile":
        squares = calib_map.get("squares") or [3, 3]
        half = 0.5 * min(squares) * float(calib_map["square_mm"])
    else:
        half = 0.5 * float(calib_map.get("tag_side_mm") or calib_map["marker_mm"])
    return [Tile(np.asarray(lm["R"], float), np.asarray(lm["t_mm"], float), half)
            for lm in calib_map.get("landmarks") or [] if not lm.get("suspect")]


@dataclass(frozen=True)
class Plane:
    """The laser plane in the camera frame: n . X = d, |n| = 1, d > 0."""

    n: np.ndarray
    d: float
    inliers: int = 0
    rms_mm: float = float("nan")

    def meet(self, rays: np.ndarray) -> np.ndarray:
        """Where camera rays meet the plane; rays that meet it behind the
        camera or not at all are dropped."""
        den = rays @ self.n
        with np.errstate(divide="ignore", invalid="ignore"):
            s = self.d / den
        ok = np.isfinite(s) & (s > 0)
        return rays[ok] * s[ok, None]

    def to_json(self, calibration: str | None) -> dict[str, Any]:
        return {"normal": [float(v) for v in self.n], "d_mm": float(self.d),
                "inliers": int(self.inliers), "rms_mm": float(self.rms_mm),
                "calibration": calibration,
                "solved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    @classmethod
    def from_json(cls, doc: dict[str, Any]) -> "Plane":
        return cls(np.asarray(doc["normal"], float), float(doc["d_mm"]),
                   int(doc.get("inliers", 0)), float(doc.get("rms_mm", float("nan"))))


def tile_hits(rays: np.ndarray, R: np.ndarray, t: np.ndarray, tiles: list[Tile]) -> np.ndarray:
    """Camera-frame points where rays cross the nearest mapped tile inside its
    printed square; `(R, t)` is map -> camera."""
    best = np.full(len(rays), np.inf)
    hits = np.zeros((len(rays), 3))
    for tile in tiles:
        Rc, tc = R @ tile.R, R @ tile.t + t           # tile -> camera
        n = Rc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            s = (n @ tc) / (rays @ n)
            P = rays * s[:, None]
            local = (P - tc) @ Rc                     # back to the tile's own frame
            edge = tile.half - TILE_MARGIN_MM
            take = (np.isfinite(s) & (s > 0) & (s < best)
                    & (np.abs(local[:, 0]) <= edge) & (np.abs(local[:, 1]) <= edge))
        best[take] = s[take]
        hits[take] = P[take]
    return hits[np.isfinite(best)]


def fit_plane(points: np.ndarray, groups: np.ndarray, tol: float = PLANE_TOL_MM,
              iters: int = 300, sample: int = 2000, seed: int = 0) -> Plane | None:
    """RANSAC plane through camera-frame points that come in groups (the
    rings), refined on its inliers. Each guess takes two points of one group
    and one of another, and is scored by the smallest share of a group it
    holds: a ring's own table holds all of that ring's points, stray ones
    too, but few of another ring's."""
    rng = np.random.default_rng(seed)
    probes = []
    for g in np.unique(groups):
        p = points[groups == g]
        probes.append(p if len(p) <= sample else p[rng.choice(len(p), sample, replace=False)])
    if len(probes) < 2 or sum(len(p) >= 2 for p in probes) < 1:
        return None
    best_n, best_d, best_score = None, 0.0, -1.0
    for _ in range(iters):
        i, j = rng.choice(len(probes), 2, replace=False)
        if len(probes[i]) < 2:
            i, j = j, i
        if len(probes[i]) < 2 or len(probes[j]) < 1:
            continue
        a, b = probes[i][rng.choice(len(probes[i]), 2, replace=False)]
        c = probes[j][rng.integers(len(probes[j]))]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n /= norm
        d = float(n @ a)
        score = min(float(np.mean(np.abs(p @ n - d) < tol)) for p in probes)
        if score > best_score:
            best_n, best_d, best_score = n, d, score
    if best_n is None:
        return None
    n, d = best_n, best_d
    for _ in range(2):
        inl = points[np.abs(points @ n - d) < tol]
        if len(inl) < 3:
            return None
        centre = inl.mean(axis=0)
        n = np.linalg.svd(inl - centre)[2][2]
        d = float(n @ centre)
    if d < 0:
        n, d = -n, -d
    off = points @ n - d
    inl = np.abs(off) < tol
    return Plane(n, d, int(inl.sum()), float(np.sqrt(np.mean(off[inl] ** 2))))


def _thin(points: np.ndarray, size: float) -> np.ndarray:
    """One point per occupied voxel — the mean of the points in it — and at
    most `MAX_POINTS` of them."""
    if len(points) == 0:
        return points
    keys = np.floor(points / size).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inverse, points)
    out /= counts[:, None]
    if len(out) > MAX_POINTS:
        out = out[np.random.default_rng(0).choice(len(out), MAX_POINTS, replace=False)]
    return out


@dataclass
class _Stripe:
    #: The elevation ring the still belongs to.
    ring: float
    #: map -> camera, and camera -> platform (the scan's pose frame)
    R: np.ndarray
    t: np.ndarray
    R_pc: np.ndarray
    t_pc: np.ndarray
    rays: np.ndarray
    hits: np.ndarray


class CloudCore:
    """The cloud's arithmetic, without the event loop: stripes in, plane and
    points out. `rig` is a `markermap.core.RigModel`; the points are in its
    world frame, which is the frame of the scan's camera poses (platform-fixed,
    Z up the turntable axis)."""

    def __init__(self, rig: Any, calib_map: dict[str, Any], image_size: tuple[int, int],
                 plane: Plane | None = None) -> None:
        self.rig = rig
        self.tiles = tiles_of(calib_map)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.plane = plane
        self.stripes: dict[int, _Stripe] = {}
        # The table — the plane of the tile centres — in the platform frame,
        # normal up; the map sits in that frame by `calib_map_world`.
        import cv2

        Rz = cv2.Rodrigues(np.asarray(rig.calib_map_world["rvec"], float))[0]
        tz = np.asarray(rig.calib_map_world["t"], float)
        centres = np.array([Rz @ tile.t + tz for tile in self.tiles]).reshape(-1, 3)
        if len(centres) >= 3:
            c = centres.mean(axis=0)
            n = np.linalg.svd(centres - c)[2][2]
        else:
            c, n = (centres[0] if len(centres) else np.zeros(3)), np.array([0.0, 0.0, 1.0])
        if n[2] < 0:
            n = -n
        self.table_n, self.table_d = n, float(n @ c)
        self.axis_x = float(rig.turntable_axis[0])

    def rays(self, px: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Camera rays (x, y, 1) for pixels of a still `size` big — the size
        the calibration was solved for; another is refused, as
        `calibration.test_accuracy` refuses it."""
        import cv2

        if (int(size[0]), int(size[1])) != self.image_size:
            raise ValueError(f"the still is {size[0]}x{size[1]}, the calibration is for "
                             f"{self.image_size[0]}x{self.image_size[1]}")
        if len(px) == 0:
            return np.zeros((0, 3))
        intr = self.rig.intrinsics
        n = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), intr.K, intr.D)
        n = n.reshape(-1, 2)
        return np.concatenate([n, np.ones((len(n), 1))], axis=1)

    def add(self, index: int, az: float, el: float, px: np.ndarray,
            size: tuple[int, int], ring: float | None = None) -> int:
        """One laser still's line, `px` in pixels of a still `size` big;
        returns how many of its pixels crossed a tile. `ring` names the
        elevation ring it belongs to — the plan's elevation: the encoder's
        readings of one ring differ by fractions of a degree — and is the
        reading rounded to a degree when not given."""
        rays = self.rays(px, size)
        R, t = self.rig.camera_from_map(az, el)
        T = self.rig.world_from_camera(az, el)
        hits = tile_hits(rays, R, t, self.tiles)
        key = float(round(el)) if ring is None else float(ring)
        self.stripes[index] = _Stripe(key, R, t, T[:3, :3], T[:3, 3], rays, hits)
        return len(hits)

    def rings(self) -> dict[float, int]:
        """Tile crossings per elevation ring."""
        out: dict[float, int] = {}
        for s in self.stripes.values():
            out[s.ring] = out.get(s.ring, 0) + len(s.hits)
        return out

    def solve(self) -> Plane | None:
        """The plane from this scan's tile crossings, when they allow one: it
        replaces `plane` and is returned; None leaves `plane` as it was."""
        by_ring: dict[float, list[np.ndarray]] = {}
        for s in self.stripes.values():
            if len(s.hits):
                by_ring.setdefault(s.ring, []).append(s.hits)
        rings = [np.concatenate(h) for h in by_ring.values() if sum(map(len, h)) >= MIN_RING_HITS]
        if len(rings) < 2:
            return None
        hits = np.concatenate(rings)
        if len(hits) < MIN_PLANE_HITS:
            return None
        groups = np.concatenate([np.full(len(h), i) for i, h in enumerate(rings)])
        plane = fit_plane(hits, groups)
        if plane is None or plane.inliers < MIN_PLANE_HITS or not plane.rms_mm <= MAX_PLANE_RMS_MM:
            return None

        def on(h: np.ndarray) -> np.ndarray:
            return np.abs(h @ plane.n - plane.d) < PLANE_TOL_MM

        # Most of two rings' crossings on it, not a few of each.
        if sum(float(np.mean(on(h))) >= MIN_RING_SHARE for h in rings) < 2:
            return None
        # Its crossings span it: not one ring's line, nor rings told apart by
        # readings of one.
        inl = hits[on(hits)]
        spread = np.linalg.svd(inl - inl.mean(axis=0), compute_uv=False)[1] / math.sqrt(len(inl))
        if spread < MIN_SPREAD_MM:
            return None
        # Not a ring's table, which holds all of that ring's crossings.
        near = math.cos(math.radians(MIN_TABLE_ANGLE_DEG))
        if any(abs(float(plane.n @ (s.R_pc.T @ self.table_n))) > near for s in self.stripes.values()):
            return None
        self.plane = plane
        return plane

    def layers(self) -> tuple[np.ndarray, np.ndarray]:
        """The cloud on the table, `(object, table)`, each (N, 3) mm: every
        stripe on the plane near the axis, split at `ABOVE_TABLE_MM` over the
        table, one point per voxel. x and y are the platform frame's about the
        turntable axis, z the height above the table — what the view needs to
        set it on its own drawing of the platform, which need not be at the
        calibrated table's height. The table layer shows where the scan finds
        the table against that drawing."""
        empty = np.zeros((0, 3))
        if self.plane is None or not self.stripes:
            return empty, empty
        parts = []
        for s in self.stripes.values():
            Xc = self.plane.meet(s.rays)
            if len(Xc):
                parts.append(Xc @ s.R_pc.T + s.t_pc)
        if not parts:
            return empty, empty
        P = np.concatenate(parts)
        T = np.stack([P[:, 0] - self.axis_x, P[:, 1], P @ self.table_n - self.table_d], axis=1)
        T = T[(np.hypot(T[:, 0], T[:, 1]) < MAX_RADIUS_MM) & (T[:, 2] < MAX_HEIGHT_MM)]
        above = T[:, 2] > ABOVE_TABLE_MM
        on = np.abs(T[:, 2]) <= ABOVE_TABLE_MM
        return _thin(T[above], VOXEL_MM), _thin(T[on], TABLE_VOXEL_MM)


# ── the scan's cloud ────────────────────────────────────────────────────


def _calibration_id() -> str | None:
    """Which calibration a plane was solved under: its report's time."""
    return (model.calib_report or {}).get("when")


class LiveCloud:
    """The active scan's cloud, fed by its laser stills on the event loop.
    Each still is worked out in a thread, one at a time; a still of a scan
    that has ended since is dropped."""

    def __init__(self) -> None:
        self._core: CloudCore | None = None
        self._layers = (np.zeros((0, 3)), np.zeros((0, 3)))
        self._generation = 0
        self.rev = 0
        self._say: Callable[[str, str], None] = lambda level, msg: None
        #: The plane this scan last kept for the scans after it, if any: it is
        #: kept again when it rests on more rings or on a fifth more crossings.
        self._kept: Plane | None = None
        self._kept_rings = 0
        #: What has been reported this scan: a fault that every still has is
        #: said once.
        self._said: set[str] = set()
        self._lock: asyncio.Lock | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    def snapshot(self) -> tuple[int, np.ndarray, np.ndarray]:
        """`(rev, object, table)`: the layers of `CloudCore.layers`; rev
        changes with them."""
        return self.rev, *self._layers

    def reset(self) -> None:
        """No cloud: a new scan, or one without laser stills."""
        self._generation += 1
        self._core = None
        self._publish((np.zeros((0, 3)), np.zeros((0, 3))))

    def begin(self, rig: Any, calib_map: dict[str, Any], image_size: tuple[int, int],
              say: Callable[[str, str], None]) -> None:
        """A scan with laser stills starts: an empty cloud for its stills, the
        plane the last scan left when it was solved under this calibration."""
        self.reset()
        self._say = say
        self._kept, self._kept_rings, self._said = None, 0, set()
        stored = model.laser_plane_camera
        calibration = _calibration_id()
        plane = None
        if stored and calibration is not None and stored.get("calibration") == calibration:
            plane = Plane.from_json(stored)
        self._core = CloudCore(rig, calib_map, image_size, plane)
        if plane is not None:
            say("I", f"live cloud: the laser plane from {stored.get('solved_at')} until this "
                     "scan's own is solved")
        else:
            say("I", "live cloud: the laser plane is solved once the line has crossed tiles on "
                     "two rings; the cloud appears then")

    def offer(self, index: int, az: float, el: float, raw: bytes, ring: float | None = None) -> None:
        """A laser still of the running scan, stored at `index`, taken at the
        encoder angles `(az, el)` on the elevation ring the plan names `ring`."""
        if self._core is None:
            return
        task = asyncio.create_task(self._add(self._generation, index, az, el, raw, ring))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _add(self, generation: int, index: int, az: float, el: float, raw: bytes,
                   ring: float | None) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            core = self._core
            if core is None or generation != self._generation:
                return
            try:
                found = await asyncio.to_thread(self._work, core, index, az, el, raw, ring)
            except Exception as exc:  # noqa: BLE001 — a bad still costs its line, not the scan
                log.warning("live cloud: still %d not used: %s", index, exc)
                if str(exc) not in self._said:
                    self._said.add(str(exc))
                    self._say("W", f"live cloud: still {index} not used: {exc}")
                return
            if generation != self._generation:
                return
            solved, layers = found
            if solved is not None:
                self._keep(solved, sorted(r for r, n in core.rings().items() if n >= MIN_RING_HITS))
            self._publish(layers)

    def _keep(self, plane: Plane, rings: list[float]) -> None:
        """Keep the scan's plane for the scans after it when it rests on more
        than the one kept before; say so the first time."""
        if self._kept is None:
            self._say("I", f"live cloud: laser plane solved from {plane.inliers} tile crossings "
                           f"on rings {', '.join(f'{r:g}' for r in rings)} deg, "
                           f"{plane.rms_mm:.2f} mm rms")
        elif len(rings) <= self._kept_rings and plane.inliers < 1.2 * self._kept.inliers:
            return
        self._kept, self._kept_rings = plane, len(rings)
        model.update(laser_plane_camera=plane.to_json(_calibration_id()))

    @staticmethod
    def _work(core: CloudCore, index: int, az: float, el: float, raw: bytes,
              ring: float | None) -> tuple[Plane | None, tuple[np.ndarray, np.ndarray]]:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("the photograph could not be read")
        px = stripe_pixels(bgr)
        core.add(index, az, el, px, (bgr.shape[1], bgr.shape[0]), ring)
        return core.solve(), core.layers()

    def _publish(self, layers: tuple[np.ndarray, np.ndarray]) -> None:
        self._layers = layers
        self.rev += 1
        model.update(live_cloud_points=len(layers[0]), live_cloud_rev=self.rev)


cloud = LiveCloud()


def platform_positions(points: np.ndarray, top_z: float) -> list[float]:
    """Cloud points (a `CloudCore.layers` layer) as the flat `positions` of a point
    cloud under `platform_spin`, set on the drawn platform whose top is at
    `top_z` there: the platform frame turns into the spin frame by `Rz90`
    (the scene's math -> platform_spin re-framing, `_to_platform_local`)."""
    if len(points) == 0:
        return []
    local = np.stack([-points[:, 1], points[:, 0], points[:, 2] + top_z], axis=1)
    return np.round(local, 1).ravel().tolist()
