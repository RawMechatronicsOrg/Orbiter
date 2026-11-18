"""The stops of a scan with sweeps: their tile poses, and the correction they
give the machine model between them.

In a scan with sweeps (docs/SWEEP.md) every stop has photographs and every
move between two stops of a ring is a sweep. A sweep frame's pose can only
come from the machine model — the encoder angles through the calibrated
machine — and that model is off by a millimetre or two where the rig does
what the model does not (play, an encoder that does not repeat, a mount that
flexes with elevation). A stop's photograph shows the platform tiles, so it
has a pose of its own from them, good to well under a millimetre, at an
encoder angle the rig also logged. The difference between the two at a stop
is what the model gets wrong THERE, and it changes slowly along a ring.

**The correction.** For stop i, with the model's pose T_m and the tiles'
pose T_t (both map -> camera):

    C_i = T_t . T_m^-1          R_c = R_t R_m^T,   t_c = t_t - R_c t_m

a small rigid motion in the camera frame. Along each ring C is interpolated
linearly over azimuth, periodically (the ring closes), as a rotation vector
and a translation; a sweep frame at (az, el) takes the ring its elevation
belongs to and gets T = C(az) . T_m(az, el).

**How good.** Leave one stop out, interpolate its correction from the others
and compare with its own tile pose (`PoseCorrection.holdout`). On the
2026-11-16 shell_inside scan (62 stops, 5 rings): the model alone was 1.79 mm
/ 0.34 deg off the tiles (median, max 5.5 mm), corrected 0.80 mm / 0.15 deg
(max 1.65 mm) — and that is with the gap doubled by the stop left out; a
sweep frame is never more than half a step from a stop.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:
    # The marker map lives in the server package; importing it puts its
    # directory on sys.path, which the bare-name `markermap` import needs.
    import orbiter_server  # noqa: F401

    from markermap import core as mm  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise ImportError(f"{exc}\n\norbiter_native.sweepstops needs the sibling orbiter-server package: "
                      "pip install -e ./server -e ./native") from exc

#: The photograph a stop's pose is taken from: lit evenly, the tiles crisp.
POSE_ACTION = "photo_neutral"


@dataclass
class Stop:
    capture_id: str
    ring_el: float          # the planned elevation: the ring
    az: float               # encoder angles at the photograph
    el: float
    R_t: np.ndarray         # tiles: map -> camera
    t_t: np.ndarray
    R_m: np.ndarray         # machine model: map -> camera
    t_m: np.ndarray
    rms_px: float
    tiles: int

    @property
    def correction(self) -> tuple[np.ndarray, np.ndarray]:
        Rc = self.R_t @ self.R_m.T
        return mm._log(Rc), self.t_t - Rc @ self.t_m


def stop_poses(captures: Sequence[dict], captures_dir: Path, run_dir: Path, model,
               action: str = POSE_ACTION, log=print) -> list[Stop]:
    """Tile poses of the stops' photographs. A capture is a scan manifest's
    entry; its photograph is stored portrait and is turned back to the
    sensor's landscape, the frame the calibration and every pose are in."""
    if not Path(captures_dir).is_dir():
        raise ValueError(f"no photographs at {captures_dir} for the stops' poses")
    rep = json.loads((Path(run_dir) / "report.json").read_text(encoding="utf-8"))
    cam = rep["camera"]
    intr = mm.Intrinsics(cam["fx"], cam["fy"], cam["cx"], cam["cy"], tuple(cam["dist"]))
    tmap = mm.MarkerMap.load(Path(run_dir) / "map.json", group="platform")
    cfg = mm.config_for([tmap])
    # a plan without plain photographs still has its cross-polarised ones
    if not any(c.get("action") == action for c in captures):
        action = "photo_cross"
    W, H = cam["image_size"]
    out, weak, none, missing, odd = [], 0, 0, 0, 0
    for c in captures:
        # a shot taken by hand is in the scan too, with no planned angles: not a stop
        if c.get("action") != action or c.get("planned_el_deg") is None:
            continue
        d = Path(captures_dir) / c["capture_id"]
        img = cv2.imread(str(d / "original.jpg"), cv2.IMREAD_GRAYSCALE) if (d / "meta.json").is_file() else None
        if img is None:
            missing += 1
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        # Stored upright (portrait); the calibration is for the sensor's landscape, the
        # stored image turned back a quarter (the 2026-11-16 convention). Any other size
        # is not this camera at this resolution.
        if (img.shape[1], img.shape[0]) == (H, W):
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif (img.shape[1], img.shape[0]) != (W, H):
            odd += 1
            continue
        loc = mm.localize(mm.detect_frame(img, intr, cfg), tmap, intr, cfg, try_twin=False)
        if loc is None:
            none += 1
            continue
        if loc.weak:
            weak += 1
            continue
        R_m, t_m = model.camera_from_map(meta["az_deg"], meta["el_deg"])
        out.append(Stop(c["capture_id"], float(c.get("planned_el_deg", meta["el_deg"])),
                        float(meta["az_deg"]), float(meta["el_deg"]),
                        np.asarray(loc.R, float), np.asarray(loc.t, float), R_m, t_m,
                        float(loc.rms_px), int(loc.n_tags)))
    log(f"stops ({action}): {len(out)} with a tile pose, {weak} weak, {none} without tiles, "
        f"{missing} photographs missing, {odd} of another size")
    return out


def _periodic(az_q: np.ndarray, az: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Linear interpolation over azimuth with the ring closed: (n, k) values
    at stops `az` (degrees), evaluated at `az_q` -> (len(az_q), k)."""
    o = np.argsort(az % 360.0)
    a, v = az[o] % 360.0, vals[o]
    a = np.concatenate([a - 360.0, a, a + 360.0])
    v = np.concatenate([v, v, v])
    q = np.asarray(az_q, np.float64) % 360.0
    return np.stack([np.interp(q, a, v[:, k]) for k in range(v.shape[1])], axis=1)


@dataclass
class PoseCorrection:
    """Per ring: stop azimuths and their corrections (rotation vector, t)."""

    rings: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: A ring needs this many stops with a tile pose to be corrected at all.
    min_stops: int = 3

    @classmethod
    def fit(cls, stops: Sequence[Stop], min_stops: int = 3) -> "PoseCorrection":
        pc = cls(min_stops=min_stops)
        for r in sorted({s.ring_el for s in stops}):
            rs = [s for s in stops if s.ring_el == r]
            if len(rs) < min_stops:
                continue
            cs = [s.correction for s in rs]
            pc.rings[r] = (np.array([s.az for s in rs]), np.array([c[0] for c in cs]),
                           np.array([c[1] for c in cs]))
        return pc

    def ring_of(self, el: np.ndarray, tol: float = 1.5) -> np.ndarray:
        """Index into the sorted ring list for each elevation, -1 for none."""
        keys = np.array(sorted(self.rings), np.float64)
        if keys.size == 0:
            return np.full(np.shape(el), -1)
        d = np.abs(np.asarray(el, np.float64)[:, None] - keys[None, :])
        return np.where(d.min(axis=1) < tol, d.argmin(axis=1), -1)

    def apply(self, az: np.ndarray, el: np.ndarray, R: np.ndarray, t: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Corrected (R, t) for model poses at (az, el); the mask says which
        were corrected (an elevation outside every corrected ring is not)."""
        R, t = R.copy(), t.copy()
        ring = self.ring_of(el)
        keys = sorted(self.rings)
        for i, k in enumerate(keys):
            m = ring == i
            if not np.any(m):
                continue
            azs, rv, tc = self.rings[k]
            rvq = _periodic(az[m], azs, rv)
            tq = _periodic(az[m], azs, tc)
            Rc = _exp_batch(rvq)
            R[m] = Rc @ R[m]
            t[m] = np.einsum("nij,nj->ni", Rc, t[m]) + tq
        return R, t, ring >= 0

    def holdout(self, stops: Sequence[Stop]) -> dict:
        """Leave each stop out, predict it from the rest of its ring."""
        mm_err, deg_err, raw_mm, raw_deg = [], [], [], []
        for s in stops:
            rs = [o for o in stops if o.ring_el == s.ring_el and o is not s]
            C = lambda R, t: -R.T @ t
            raw_mm.append(np.linalg.norm(C(s.R_t, s.t_t) - C(s.R_m, s.t_m)))
            raw_deg.append(np.degrees(np.linalg.norm(mm._log(s.R_t @ s.R_m.T))))
            if len(rs) < max(self.min_stops - 1, 2):
                continue
            one = PoseCorrection.fit(rs, min_stops=1)
            R, t, ok = one.apply(np.array([s.az]), np.array([s.el]), s.R_m[None], s.t_m[None])
            if not ok[0]:
                continue
            mm_err.append(np.linalg.norm(C(s.R_t, s.t_t) - C(R[0], t[0])))
            deg_err.append(np.degrees(np.linalg.norm(mm._log(s.R_t @ R[0].T))))

        def q(x):
            return None if not x else {"median": round(float(np.median(x)), 3),
                                       "p90": round(float(np.percentile(x, 90)), 3),
                                       "max": round(float(np.max(x)), 3)}
        return {"stops": len(stops), "rings": {str(k): int(len(v[0])) for k, v in self.rings.items()},
                "model_mm": q(raw_mm), "model_deg": q(raw_deg),
                "corrected_mm": q(mm_err), "corrected_deg": q(deg_err)}


def _exp_batch(rv: np.ndarray) -> np.ndarray:
    """Rodrigues for (n, 3) rotation vectors."""
    th = np.linalg.norm(rv, axis=1)
    k = np.where(th[:, None] > 1e-12, rv / np.maximum(th, 1e-12)[:, None], 0.0)
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)
