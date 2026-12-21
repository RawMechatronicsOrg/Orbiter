"""Laser sweep: video chunks and machine samples -> point cloud.

A sweep (docs/SWEEP.md) is a phone session in which the table turned without
stopping, the laser was on and the phone filmed. Every frame holds one laser
profile; this module turns all of them into one cloud in the calibration run's
map frame, millimetres — the frame the stop-and-shoot scans and their COLMAP
clouds are in, so the two can be laid over each other.

**What makes a frame's geometry.** Nothing in the frame itself: with the
lights off the tiles are dark, and with an object on the table they are mostly
hidden anyway. A frame's pose is the machine's — the table and arm angles at
the instant each stripe pixel was exposed, through the calibrated machine
model (`markermap.core.RigModel`). So the work is mostly about time:

1. **Clocks.** Frames carry the phone camera's sensor time (ns); machine
   samples carry the ESP's time (us). Every poll of `GET /poses` was a
   four-timestamp exchange. The exchanges with the shortest round trip tell the
   truth about the offset (the rest are late by however long the network sat
   on them), so the fit is to the lower envelope: in each bin of a couple of
   seconds the fastest exchange, then a straight line through those (offset
   and drift), refitted without the ones that disagree.
2. **Angles.** The encoders are read at a fixed rate (200 Hz) with 12-bit
   resolution, 0.088 deg a count. While the table spins at 3 deg/s a count
   lasts about six samples, so the raw track is a staircase. A local straight
   line through a short window (0.15 s each side by default) follows the spin
   and averages the staircase out; it is evaluated on a fine grid once and
   interpolated per pixel.
3. **Rolling shutter.** Row `r` of `R` is exposed from
   `ts_ns + skew_ns * r / (R - 1)` for `exposure_ns`; its instant is the
   middle of that. The video frames are the sensor's own orientation (no
   rotation is applied when decoding), so the rows are sensor rows.

**The stripe.** As the 2026-11-16 scans measured it: on light plastic the line
is up to ~30 px wide (it scatters under the surface), so each column's centre
is the centroid of everything above half the column's peak in a +-30 px
window, and a blob wider than that is dropped (`stripe_columns`). The line
stands out as magenta — the smaller of red and blue over green: the phone
films the saturated laser pink, which a red surface is not, while on any
surface but a red one "red over the mean of green and blue" finds the same
line (`STRIPE_METRICS`). The laser plane is close to perpendicular to the
camera's y axis, so the line runs across the columns.

**The laser plane.** Fixed in the camera frame (the laser rides on the arm
with the phone). Either given (`--plane`, e.g. a scan's entry in
`laser_self.json`) or solved from the sweep itself: every stripe pixel that
falls on a bare platform tile is a ray meeting a known square — the tile's own
pose from the calibration's map, placed in the camera by the machine — so it
is a known point on the laser plane (`plane_from_table`). The map's z = 0 is
NOT the table: it is the reference tile's plane, and the other tiles sit up to
10 mm off it and 4.4 deg tilted (run 20261116-025420).

**Intrinsics.** The still calibration's, scaled to the video size. The video
has the sensor's aspect and the camera crops nothing else (SWEEP.md), so the
scale is exact; a size of another aspect is refused.

Run from the command line:

    python -m orbiter_native.sweep SESSION --calibration RUN_DIR --out OUT_DIR
        [--plane FILE[:TAG]] [--frame-step N] [--cpu]

`SESSION` is a session directory (the phone's or the host's copy), `RUN_DIR`
a calibration run (`report.json` with `camera` and `rig.model`, `map.json`).
Exit codes as `orbiter-recon`: 0 a cloud was written, 1 it ran and there is
nothing usable, 2 a refusal before anything ran.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

try:
    # The machine model lives in the server package; importing it puts its
    # directory on sys.path, which the bare-name `markermap` import needs.
    import orbiter_server  # noqa: F401

    from markermap import core as mm  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise ImportError(
        f"{exc}\n\norbiter_native.sweep needs the sibling orbiter-server package, where the "
        "machine model lives. Install both editable from the repo root:\n"
        "    pip install -e ./server -e ./native") from exc

#: No point of the rig's scene is farther than this from the axis, mm.
FAR_MM = 1000.0

#: Flag bits of a machine sample (SWEEP.md, `GET /poses`).
LASER, SPIN_AZ, SPIN_EL, MOTORS, MOVING = 1, 2, 4, 8, 16

_VIDEO = re.compile(r"^video_(\d{4,6})\.json$")
_RIG = re.compile(r"^rig_(\d{4,6})\.jsonl$")


# ── the session on disk ─────────────────────────────────────────────────────

@dataclass
class Chunk:
    """One video chunk: its MP4 and the records of its frames, in MP4 order."""

    n: int
    mp4: Path
    frames: list[dict]
    size: tuple[int, int]


@dataclass
class Sweep:
    dir: Path
    #: The phone session's session.json, or for a server scan its manifest.
    session: dict
    chunks: list[Chunk]
    #: Every record of every rig segment, in segment order and line order.
    records: list[dict]
    run: dict | None
    #: A server scan with sweeps between its stops: where its photographs are.
    captures_dir: Path | None = None

    @property
    def spec(self) -> dict:
        return self.session["sweep"]

    @property
    def is_scan(self) -> bool:
        return self.captures_dir is not None

    @property
    def rings(self) -> list[float]:
        """The planned ring elevations: a phone sweep's plan, or the planned
        elevations of a scan's stops."""
        if self.is_scan:
            # a shot taken by hand is in the scan too, with no planned angles
            return sorted({float(c["planned_el_deg"]) for c in self.session.get("captures", [])
                           if c.get("planned_el_deg") is not None})
        return [float(r) for r in (self.spec.get("plan", {}).get("rings_el_deg") or [])]


def load(session_dir: Path | str) -> Sweep:
    """Read a sweep: a phone session (`session.json` with a sweep block) or
    a server scan with sweeps between its stops (`manifest.json` with one,
    its photographs in the storage's `captures/`). Only files with their final
    names count — a `.part` file is a write that did not finish."""
    d = Path(session_dir).resolve()        # the scan's storage is found from its own path
    captures_dir = None
    if (d / "session.json").is_file():
        session = json.loads((d / "session.json").read_text(encoding="utf-8"))
        what = "session.json"
    elif (d / "manifest.json").is_file():
        session = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        what = "manifest.json"
        captures_dir = d.parent.parent / "captures"           # {storage}/scans/<id> -> {storage}/captures
    else:
        raise ValueError(f"{d}: neither a phone session (session.json) nor a scan (manifest.json)")
    if not isinstance(session.get("sweep"), dict):
        raise ValueError(f"{d}: {what} has no sweep block — not a sweep")
    camera = session["sweep"].get("camera") or {}
    sd = d / "sweep"
    chunks: list[Chunk] = []
    records: list[dict] = []
    if sd.is_dir():
        for p in sorted(sd.iterdir(), key=lambda p: p.name):
            m = _VIDEO.match(p.name)
            if m:
                side = json.loads(p.read_text(encoding="utf-8"))
                size = tuple(side.get("size") or camera["video_size"])
                chunks.append(Chunk(int(m.group(1)), p.with_suffix(".mp4"), side["frames"], size))
        for p in sorted(sd.iterdir(), key=lambda p: p.name):
            m = _RIG.match(p.name)
            if not m:
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    rec["_seg"] = int(m.group(1))
                    records.append(rec)
    chunks.sort(key=lambda c: c.n)
    run_p = sd / "run.json"
    run = json.loads(run_p.read_text(encoding="utf-8")) if run_p.is_file() else None
    return Sweep(d, session, chunks, records, run, captures_dir)


# ── clocks ──────────────────────────────────────────────────────────────────

@dataclass
class Clock:
    """ESP time as a straight-line function of phone time."""

    #: Phone time origin (ns) and the ESP time there (us).
    p0_ns: int
    e0_us: float
    #: ESP microseconds per phone microsecond (1 + drift).
    rate: float
    exchanges: int
    used: int
    rms_us: float
    min_delay_us: float

    def esp_us(self, phone_ns) -> np.ndarray:
        rel = (np.asarray(phone_ns, dtype=np.float64) - self.p0_ns) / 1e3
        return self.e0_us + self.rate * rel

    def phone_ns(self, esp_us) -> np.ndarray:
        rel = (np.asarray(esp_us, dtype=np.float64) - self.e0_us) / self.rate
        return self.p0_ns + rel * 1e3

    def summary(self) -> dict:
        return {"exchanges": self.exchanges, "used": self.used,
                "drift_ppm": round((self.rate - 1.0) * 1e6, 3),
                "rms_us": round(self.rms_us, 1), "min_delay_ms": round(self.min_delay_us / 1e3, 2)}


def fit_clock(exchanges: Sequence[dict], bin_s: float = 2.0) -> Clock:
    """Fit ESP time = e0 + rate * (phone - p0) to `x` records (t1/t4 phone ns,
    t2/t3 ESP us) on the lower envelope of the round trip."""
    if not exchanges:
        raise ValueError("no clock exchanges: the rig was never polled")
    t1 = np.array([int(x["t1_ns"]) for x in exchanges], dtype=np.int64)
    t4 = np.array([int(x["t4_ns"]) for x in exchanges], dtype=np.int64)
    t2 = np.array([float(x["t2_us"]) for x in exchanges])
    t3 = np.array([float(x["t3_us"]) for x in exchanges])
    p0 = int(t1.min())
    mid = ((t1 - p0) + (t4 - p0)).astype(np.float64) / 2e3      # phone us since p0
    off = (t2 + t3) / 2.0 - mid                                 # ESP us minus phone us
    delay = (t4 - t1).astype(np.float64) / 1e3 - (t3 - t2)
    ok = delay >= 0                                             # a negative trip is a broken record
    mid, off, delay = mid[ok], off[ok], delay[ok]
    if mid.size == 0:
        raise ValueError("every clock exchange has a negative round trip")

    bins = np.floor(mid / (bin_s * 1e6)).astype(np.int64)
    order = np.lexsort((delay, bins))
    first = np.ones(order.size, bool)
    first[1:] = bins[order][1:] != bins[order][:-1]
    pick = order[first]

    def line(idx):
        if np.ptp(mid[idx]) < 1e6:                              # under a second: no drift to see
            return float(np.median(off[idx])), 0.0
        A = np.stack([np.ones(idx.size), mid[idx]], axis=1)
        c, *_ = np.linalg.lstsq(A, off[idx], rcond=None)
        return float(c[0]), float(c[1])

    a, b = line(pick)
    for _ in range(3):
        res = off[pick] - (a + b * mid[pick])
        scale = max(1.4826 * np.median(np.abs(res - np.median(res))), 100.0)
        keep = pick[np.abs(res) < 3 * scale]
        if keep.size < 2 or keep.size == pick.size:
            break
        pick = keep
        a, b = line(pick)
    res = off[pick] - (a + b * mid[pick])
    return Clock(p0, a, 1.0 + b, len(exchanges), int(pick.size),
                 float(np.sqrt(np.mean(res ** 2))), float(delay.min()))


# ── angles ──────────────────────────────────────────────────────────────────

def _local_linear(t: np.ndarray, y: np.ndarray, tq: np.ndarray, half: float) -> np.ndarray:
    """A straight line fitted to the samples within `half` of each query
    time, evaluated there. Box window, running sums over sorted `t` taken from
    the first sample; the cancellation that leaves grows with the track's
    length — 1e-6 deg after 12 min, 1e-4 deg after an hour — far under an
    encoder count for any sweep."""
    lo = np.searchsorted(t, tq - half, side="left")
    hi = np.searchsorted(t, tq + half, side="right")
    tc = t - t[0]
    c0 = np.concatenate([[0.0], np.cumsum(np.ones_like(tc))])
    c1 = np.concatenate([[0.0], np.cumsum(tc)])
    c2 = np.concatenate([[0.0], np.cumsum(tc * tc)])
    cy = np.concatenate([[0.0], np.cumsum(y)])
    cty = np.concatenate([[0.0], np.cumsum(tc * y)])
    n = c0[hi] - c0[lo]
    q = tq - t[0]
    s1 = (c1[hi] - c1[lo]) - n * q                              # sums of (t - q)
    s2 = (c2[hi] - c2[lo]) - 2 * q * (c1[hi] - c1[lo]) + n * q * q
    sy = cy[hi] - cy[lo]
    sty = (cty[hi] - cty[lo]) - q * sy
    den = n * s2 - s1 * s1
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(den > 1e-12, (n * sty - s1 * sy) / den, 0.0)
        out = np.where(n > 0, (sy - slope * s1) / n, np.nan)
    return out


def _not_spikes(y: np.ndarray, k: int = 9, tol: float = 0.5) -> np.ndarray:
    """False where a sample is off the running median of `k` by more than `tol`."""
    if y.size < k:
        return np.ones(y.size, bool)
    from scipy.ndimage import median_filter
    return np.abs(y - median_filter(y, size=k, mode="nearest")) <= tol


@dataclass
class Track:
    """The machine's angles over ESP time, smoothed."""

    t_us: np.ndarray
    az: np.ndarray               # unwrapped, degrees
    el: np.ndarray
    flags: np.ndarray
    half_s: float = 0.15
    _grid: np.ndarray = field(default=None, repr=False)
    _gaz: np.ndarray = field(default=None, repr=False)
    _gel: np.ndarray = field(default=None, repr=False)

    @classmethod
    def from_samples(cls, samples: Sequence[dict], half_s: float = 0.15) -> "Track":
        if len(samples) < 3:
            raise ValueError("fewer than three machine samples")
        seq = np.array([int(s["seq"]) for s in samples], dtype=np.int64)
        order = np.argsort(seq, kind="stable")
        seq = seq[order]
        uniq = np.ones(seq.size, bool)
        uniq[1:] = seq[1:] != seq[:-1]
        idx = order[uniq]
        t = np.array([float(samples[i]["t_us"]) for i in idx])
        az = np.array([float(samples[i]["az"]) for i in idx])
        el = np.array([float(samples[i]["el"]) for i in idx])
        fl = np.array([int(samples[i].get("f", 0)) for i in idx], dtype=np.int64)
        inc = np.ones(t.size, bool)
        inc[1:] = np.diff(t) > 0
        t, az, el, fl = t[inc], az[inc], el[inc], fl[inc]
        az = np.degrees(np.unwrap(np.radians(az)))
        # The rig's pose log reads each encoder once per sample (no median on the
        # rig: it made the sampler too slow), so a single bad I2C read shows here as
        # one sample far off its neighbours; it would pull a local line by its
        # share of the window. Off the running median of 9 by more than half a
        # degree — a turn at 33 deg/s moves 1.5 deg over those 9 samples, and a
        # median follows that — it is dropped.
        good = _not_spikes(az) & _not_spikes(el)
        t, az, el, fl = t[good], az[good], el[good], fl[good]
        tr = cls(t, az, el, fl, half_s)
        # one evaluation on a 1 ms grid, then linear interpolation per pixel
        tr._grid = np.arange(t[0], t[-1] + 1.0, 1000.0)
        tr._gaz = _local_linear(t, az, tr._grid, half_s * 1e6)
        tr._gel = _local_linear(t, el, tr._grid, half_s * 1e6)
        return tr

    @property
    def span_us(self) -> tuple[float, float]:
        return float(self.t_us[0]), float(self.t_us[-1])

    def angles(self, t_us) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed (az, el) at ESP times; NaN outside the samples."""
        tq = np.asarray(t_us, dtype=np.float64)
        az = np.interp(tq, self._grid, self._gaz, left=np.nan, right=np.nan)
        el = np.interp(tq, self._grid, self._gel, left=np.nan, right=np.nan)
        return az, el

    def flags_at(self, t_us) -> np.ndarray:
        i = np.clip(np.searchsorted(self.t_us, np.asarray(t_us, np.float64)) - 1, 0, self.t_us.size - 1)
        return self.flags[i]


@dataclass
class Epoch:
    """One stretch of the rig's uptime: its clock, its samples, its events."""

    clock: Clock
    track: Track
    events: list[tuple[float, str, int]]
    gaps: int

    def covers(self, phone_ns) -> np.ndarray:
        lo, hi = self.track.span_us
        e = self.clock.esp_us(phone_ns)
        return (e >= lo) & (e <= hi)

    @property
    def laser_seen(self) -> bool:
        """Whether any sample has the laser bit — a log written without flags
        has none, and then nothing can be filtered by it."""
        return bool(np.any(self.track.flags & LASER))

    def laser_on(self, phone_ns) -> np.ndarray:
        """The laser bit of the sample at or before each instant."""
        return (self.track.flags_at(self.clock.esp_us(phone_ns)) & LASER) != 0


def epochs(records: Sequence[dict], half_s: float = 0.15) -> list[Epoch]:
    """Split the records at every rig reboot; each part gets its own clock and
    track. A part without exchanges or samples is dropped.

    A reboot shows as the phone's `reboot` line, a change of the rig's `boot`
    number, or the rig's time or sequence going backwards — whichever comes
    first, so a `reboot` line written a record late does not join two clocks."""
    parts: list[list[dict]] = [[]]
    last_t2 = last_seq = boot = None
    seen: dict[int, float] = {}         # seq -> t_us in this part: a repeated sample is not a reboot

    def split():
        nonlocal last_t2, last_seq, boot
        if parts[-1]:
            parts.append([])
        last_t2 = last_seq = boot = None
        seen.clear()

    for r in records:
        k = r.get("k")
        if k == "reboot":
            split()
            continue
        if k == "x":
            b = r.get("boot")
            if (boot is not None and b is not None and b != boot) or \
                    (last_t2 is not None and float(r["t2_us"]) < last_t2):
                split()
            last_t2 = float(r["t2_us"])
            boot = b if b is not None else boot
        elif k == "s":
            seq, t_us = int(r["seq"]), float(r["t_us"])
            if seq in seen:
                if seen[seq] != t_us:                       # the same number at another time
                    split()
            elif last_seq is not None and seq < last_seq:
                split()
            seen[seq] = t_us
            last_seq = seq if last_seq is None else max(last_seq, seq)
        parts[-1].append(r)
    out = []
    for part in parts:
        xs = [r for r in part if r.get("k") == "x"]
        ss = [r for r in part if r.get("k") == "s"]
        if not xs or len(ss) < 3:
            continue
        evs = sorted({(float(r["t_us"]), str(r["what"]), int(r["v"])) for r in part if r.get("k") == "ev"})
        out.append(Epoch(fit_clock(xs), Track.from_samples(ss, half_s), evs,
                         sum(1 for r in part if r.get("k") == "gap")))
    return out


# ── camera, plane, stripe ───────────────────────────────────────────────────

@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]

    @classmethod
    def scaled(cls, cam: dict, size: tuple[int, int]) -> "Camera":
        """The calibration (`report.json` `camera`) for a stream of another
        size with the same aspect: pixel centres scale about the image corner."""
        W0, H0 = cam["image_size"]
        W, H = size
        sx, sy = W / W0, H / H0
        if abs(sx / sy - 1.0) > 0.005:
            raise ValueError(f"video {W}x{H} has another aspect than the calibration's {W0}x{H0}: "
                             "the intrinsics do not scale to it")
        K = np.array([[cam["fx"] * sx, 0.0, (cam["cx"] + 0.5) * sx - 0.5],
                      [0.0, cam["fy"] * sy, (cam["cy"] + 0.5) * sy - 0.5],
                      [0.0, 0.0, 1.0]])
        return cls(K, np.asarray(cam.get("dist", [0.0] * 5), np.float64), (W, H))

    def rays(self, px: np.ndarray) -> np.ndarray:
        """Unit-z rays (x, y, 1) in the camera frame for pixel coordinates."""
        if len(px) == 0:
            return np.zeros((0, 3))
        n = cv2.undistortPoints(np.asarray(px, np.float64).reshape(-1, 1, 2), self.K, self.dist)
        n = n.reshape(-1, 2)
        return np.concatenate([n, np.ones((len(n), 1))], axis=1)

    def project(self, X: np.ndarray) -> np.ndarray:
        """Camera-frame points to pixels, distortion included."""
        p, _ = cv2.projectPoints(np.asarray(X, np.float64).reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                 self.K, self.dist)
        return p.reshape(-1, 2)


@dataclass
class Plane:
    """The laser plane in the camera frame: n . X = d, |n| = 1, d > 0."""

    n: np.ndarray
    d: float
    source: str = ""
    inliers: int = 0
    rms_mm: float = float("nan")

    def __post_init__(self):
        self.n = np.asarray(self.n, np.float64)
        s = np.linalg.norm(self.n)
        self.n, self.d = self.n / s, float(self.d) / float(s)
        if self.d < 0:
            self.n, self.d = -self.n, -self.d

    def meet(self, rays: np.ndarray) -> np.ndarray:
        """Where camera rays meet the plane (NaN for rays parallel to it)."""
        den = rays @ self.n
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(den) > 1e-9, self.d / den, np.nan)
        s = np.where(s > 0, s, np.nan)
        return rays * s[:, None]

    def summary(self) -> dict:
        return {"normal_camera": [round(float(v), 6) for v in self.n], "d_mm": round(self.d, 3),
                "source": self.source, "inliers": self.inliers,
                "rms_mm": None if math.isnan(self.rms_mm) else round(self.rms_mm, 3)}


def plane_from_file(spec: str) -> Plane:
    """`FILE` holding {"normal": [...], "d_mm": ...} or `FILE:TAG` for an
    entry of a `laser_self.json` (`plane_normal_camera`, `plane_d_mm`)."""
    path, tag = Path(spec), ""
    if not path.is_file() and ":" in spec:                      # FILE:TAG (a drive letter is not a tag)
        head, _, tail = spec.rpartition(":")
        if Path(head).is_file():
            path, tag = Path(head), tail
    data = json.loads(path.read_text(encoding="utf-8"))
    if tag:
        data = data[tag]
    n = data.get("normal") or data.get("plane_normal_camera")
    d = data.get("d_mm", data.get("plane_d_mm"))
    if n is None or d is None:
        raise ValueError(f"{spec}: no plane in it (want normal + d_mm, or plane_normal_camera + plane_d_mm)")
    return Plane(np.asarray(n, np.float64), float(d), source=spec)


#: What makes a pixel the laser's, per `--stripe`. "magenta", the default: the
#: smaller of red and blue over green — the phone films the saturated laser
#: pink, and on a red surface that is the only difference: the surface itself
#: is as red as the line. "red": red over the mean of green and blue, as before
#: 2026-12-15, when a red multimeter's whole body passed it, so its columns were
#: dropped as blobs wider than a line and its bright rims were kept as the line
#: (rig: 3 % of the object's laser points within 2 mm of COLMAP's, 17 % with
#: "magenta", which matched "red" on the dark 2026-11-19 sweeps).
STRIPE_METRICS = ("magenta", "red")


def stripe_signal(b, g, r, metric: str = "magenta"):
    """The per-pixel stripe signal of `metric` (numpy or torch arrays)."""
    if metric == "red":
        return r - 0.5 * (g + b)
    if metric == "magenta":
        lo = np.minimum(r, b) if isinstance(r, np.ndarray) else r.minimum(b)
        return lo - g
    raise ValueError(f"unknown stripe metric {metric!r}; one of {STRIPE_METRICS}")


def stripe_columns(bgr: np.ndarray, thr: float = 18.0, half: int = 30,
                   max_spread: float = 12.0, metric: str = "magenta") -> np.ndarray:
    """Sub-pixel centre of the laser line in every column that has one:
    (N, 3) of (column, row, peak). The centroid of everything above half the
    column's peak in a +-`half` window; a blob spread wider than `max_spread`,
    or still above half the peak at an edge of the window, is not a line and
    is dropped. `metric` is the signal the line stands out in
    (`STRIPE_METRICS`)."""
    b, g, r = (bgr[:, :, i].astype(np.float32) for i in range(3))
    e = cv2.GaussianBlur(stripe_signal(b, g, r, metric), (0, 0), 1.5)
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
    # still above half the peak at an edge of the window: the blob is wider than the window
    keep = (spread < max_spread) & (wgt[0] == 0) & (wgt[-1] == 0)
    return np.stack([cols[keep].astype(np.float32), centre[keep].astype(np.float32),
                     peak[cols][keep].astype(np.float32)], axis=1)


def _stripe_torch(thr: float = 18.0, half: int = 30, max_spread: float = 12.0,
                  metric: str = "magenta"):
    """`stripe_columns` on the GPU (torch), same arithmetic; None without a
    CUDA device. The frame goes up once, (N, 3) comes back."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda", max(range(torch.cuda.device_count()),
                                   key=lambda i: torch.cuda.get_device_properties(i).total_memory))
    sig = 1.5
    k = int(math.ceil(sig * 4)) * 2 + 1                         # OpenCV's kernel size for sigma 1.5, 8-bit-free
    x = torch.arange(k, dtype=torch.float32, device=dev) - k // 2
    g1 = torch.exp(-(x * x) / (2 * sig * sig))
    g1 = (g1 / g1.sum())
    offs = torch.arange(-half, half + 1, device=dev)

    def run(bgr: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(bgr).to(dev, non_blocking=True).float()
        e = stripe_signal(t[:, :, 0], t[:, :, 1], t[:, :, 2], metric)
        e = e[None, None]
        pad = k // 2
        e = torch.nn.functional.conv2d(torch.nn.functional.pad(e, (pad, pad, 0, 0), mode="reflect"),
                                       g1.view(1, 1, 1, k))
        e = torch.nn.functional.conv2d(torch.nn.functional.pad(e, (0, 0, pad, pad), mode="reflect"),
                                       g1.view(1, 1, k, 1))[0, 0]
        h, w = e.shape
        peak, row = e.max(dim=0)
        ok = (peak > thr) & (row > half) & (row < h - half - 1)
        cols = torch.nonzero(ok).flatten()
        if cols.numel() == 0:
            return np.zeros((0, 3), np.float32)
        rows = row[cols][None, :] + offs[:, None]
        win = e[rows, cols[None, :]]
        wgt = torch.clamp(win - 0.5 * peak[cols][None, :], min=0)
        s = wgt.sum(dim=0)
        rf = rows.float()
        centre = (wgt * rf).sum(dim=0) / s
        spread = torch.sqrt((wgt * (rf - centre[None, :]) ** 2).sum(dim=0) / s)
        keep = (spread < max_spread) & (wgt[0] == 0) & (wgt[-1] == 0)
        out = torch.stack([cols[keep].float(), centre[keep], peak[cols][keep]], dim=1)
        return out.cpu().numpy()

    return run


# ── video ───────────────────────────────────────────────────────────────────

def frames(chunk: Chunk) -> Iterator[tuple[int, np.ndarray, float]]:
    """(k, BGR frame, MP4 time ms) in presentation order, in the sensor's own
    orientation (no rotation from the container's metadata)."""
    cap = cv2.VideoCapture(str(chunk.mp4))
    if not cap.isOpened():
        raise OSError(f"{chunk.mp4}: cannot be opened")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    k = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield k, img, float(cap.get(cv2.CAP_PROP_POS_MSEC))
            k += 1
    finally:
        cap.release()


class FrameMatcher:
    """Which sidecar record a decoded frame is, from its MP4 time.

    By time, not by place in the file: a frame the decoder loses would
    otherwise hand every later frame the record before its own. The container
    rebases its time stamps, so the sidecar's are taken relative to the
    chunk's first record. Call with each decoded frame's time (ms); it returns
    the record index, or None for a frame no unused record is near (a third of
    a frame period)."""

    def __init__(self, ts_ns: Sequence[int]):
        ts = np.asarray(ts_ns, np.int64)
        self.rel = (ts - ts[0]) / 1e6
        self.tol = max(float(np.median(np.diff(self.rel))) / 3 if len(ts) > 1 else 10.0, 1.0)
        self.c0: float | None = None
        self.used: set[int] = set()

    def __call__(self, ms: float) -> int | None:
        if self.c0 is None:
            # rebased to start at 0 (the usual case, also when the first frame is
            # lost), or else the first decoded frame is taken for the first record
            self.c0 = 0.0 if np.min(np.abs(self.rel - ms)) <= self.tol else ms - self.rel[0]
        q = ms - self.c0
        k = int(np.argmin(np.abs(self.rel - q)))
        if abs(self.rel[k] - q) > self.tol or k in self.used:
            return None
        self.used.add(k)
        return k


def _prefetch(it: Iterator, depth: int = 6) -> Iterator:
    """Decode on a thread of its own while the caller works on the last frame."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    end = object()

    def pump():
        try:
            for x in it:
                q.put(x)
        except BaseException as e:  # carried over to the consumer
            q.put(e)
        q.put(end)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


# ── geometry ────────────────────────────────────────────────────────────────

def pixel_times_ns(rec: dict, rows: np.ndarray, height: int) -> np.ndarray:
    """Phone time of the middle of each row's exposure (rows are sensor rows)."""
    skew = float(rec.get("skew_ns") or 0.0)
    exp = float(rec.get("exposure_ns") or 0.0)
    frac = np.asarray(rows, np.float64) / max(height - 1, 1)
    return float(rec["ts_ns"]) + skew * frac + exp / 2.0


def to_map(Xc: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera-frame points to the map frame with per-point map->camera poses."""
    return np.einsum("nji,nj->ni", R, Xc - t)


@dataclass
class Tile:
    """A flat square known in the map frame: tile -> map pose, half side."""

    R: np.ndarray
    t: np.ndarray
    half: float


#: Half the side of a platform tile used as known surface. The tiles are
#: printed 67.68 mm (at 94 %); 32 keeps clear of their cut edges.
TILE_HALF_MM = 32.0


def tiles_from_map(path: Path, group: str = "platform", half: float = TILE_HALF_MM) -> list[Tile]:
    """The platform tiles of a calibration run's map, each with its own pose.
    Not one table plane: the tiles are neither coplanar nor parallel to the
    map's z = 0 (on 2026-11-16 up to 10 mm out and 4.4 deg tilted)."""
    tm = mm.MarkerMap.load(path, group=group)
    return [Tile(*map(np.asarray, tm.tag_pose(k)), half) for k in tm.poses]


def surface_hits(rays: np.ndarray, R: np.ndarray, t: np.ndarray, tiles: Sequence[Tile]) -> np.ndarray:
    """Where camera rays meet a tile, inside its square, in the camera frame
    (NaN for rays that meet none). The nearest tile wins."""
    out = np.full((len(rays), 3), np.nan)
    best = np.full(len(rays), np.inf)
    for tl in tiles:
        n_c = R @ tl.R[:, 2]                                    # tile normal in the camera, per pixel
        p_c = R @ tl.t + t
        num = np.einsum("ni,ni->n", n_c, p_c)
        den = np.einsum("ni,ni->n", n_c, rays)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(den) > 1e-9, num / den, np.nan)
        X = rays * s[:, None]
        local = (to_map(X, R, t) - tl.t) @ tl.R
        inside = (s > 0) & (np.abs(local[:, 0]) < tl.half) & (np.abs(local[:, 1]) < tl.half) & (s < best)
        out[inside] = X[inside]
        best[inside] = s[inside]
    return out


def ring_labels(el: np.ndarray, rings: Sequence[float]) -> np.ndarray:
    """Index of the planned ring each elevation belongs to (within 1.5 deg),
    -1 for none; without a plan, whole degrees stand for rings."""
    if len(rings):
        # ring by ring, not an (N, rings) matrix: N is tens of millions in a sweep
        el = np.asarray(el)
        best = np.full(el.shape, 1.5, np.float32)
        out = np.full(el.shape, -1, np.int8)
        for i, r in enumerate(rings):
            d = np.abs(el - np.float32(r)).astype(np.float32)
            closer = d < best
            best[closer], out[closer] = d[closer], i
        return out
    r = np.round(np.asarray(el, np.float64)).astype(np.int64)
    return r - (r.min() if r.size else 0)


def table_stripe_mask(xy: np.ndarray, ring: np.ndarray, tol: float = 0.003, iters: int = 400,
                      seed: int = 0) -> np.ndarray:
    """The stripe pixels that lie on the bare table, ring by ring.

    Within one ring only the azimuth changes, and the table turns within its
    own plane: the table, and so where the laser crosses it, stays put in the
    camera (up to the axis' small tilt). So in every frame of a ring the
    table's stripe is the same straight line in the undistorted image, while
    the object's stripe wanders with the object. That line is found by RANSAC
    over the ring's pixels; `tol` is in normalised image units (0.003 is
    about 8 px at the full 4080 px width)."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(xy), bool)
    for r in np.unique(ring[ring >= 0]):
        idx = np.nonzero(ring == r)[0]
        if idx.size < 50:
            continue
        P = xy[idx]
        S = P[rng.choice(idx.size, min(idx.size, 20_000), replace=False)]
        best, best_n = None, -1
        for _ in range(iters):
            a, b = S[rng.choice(len(S), 2, replace=False)]
            d = b - a
            nn = np.linalg.norm(d)
            if nn < 1e-9:
                continue
            nrm = np.array([-d[1], d[0]]) / nn
            cnt = int(np.count_nonzero(np.abs((S - a) @ nrm) < tol))
            if cnt > best_n:
                best, best_n = (a, nrm), cnt
        a, nrm = best
        inl = P[np.abs((P - a) @ nrm) < tol]
        c = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        nrm = vt[1]
        mask[idx] = np.abs((P - c) @ nrm) < tol
    return mask


def solve_plane(points: np.ndarray, tol_mm: float = 0.5, iters: int = 2000,
                seed: int = 0) -> Plane:
    """RANSAC plane through camera-frame points, then least squares on the
    inliers, twice."""
    pts = points[np.all(np.isfinite(points), axis=1)]
    if len(pts) < 50:
        raise ValueError(f"only {len(pts)} table points to solve the laser plane from")
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        s = np.linalg.norm(n)
        if s < 1e-6:
            continue
        n /= s
        cnt = int(np.count_nonzero(np.abs(pts @ n - n @ a) < tol_mm))
        if cnt > best_n:
            best, best_n = (n, float(n @ a)), cnt
    n, d = best
    for _ in range(2):
        inl = pts[np.abs(pts @ n - d) < tol_mm]
        c = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        n = vt[2]
        d = float(n @ c)
    res = inl @ n - d
    return Plane(n, d, source="solved from the table", inliers=int(len(inl)),
                 rms_mm=float(np.sqrt(np.mean(res ** 2))))


def plane_from_table(px: np.ndarray, az: np.ndarray, el: np.ndarray, cam: Camera, model,
                     rings: Sequence[float], tiles: Sequence[Tile],
                     tol_mm: float = 0.5, correction=None) -> Plane:
    """Solve the laser plane from the stripe on the bare platform tiles.

    A tile pixel's ray meets its tile (posed in the map by the calibration,
    placed in the camera by the machine) at a point of the laser plane. One
    ring gives only a LINE of such points — within a ring the table does not
    move in the camera — so the plane needs two rings or more.

    Two filters pick each ring's table stripe. First only the pixels whose
    ray meets a tile: the laser past the table — on a wall behind it, on the
    room — also stands still in the camera through a ring and is often the
    longest straight line in it, so the line search would take it for the
    table (rig, 2026-11-19: the wall's stripe won the 30 deg ring, which kept
    no tile pixel). Then `table_stripe_mask` among those, because the ray of
    an object pixel standing over a tile meets that tile too, and those
    points share the tile's plane, not the laser's."""
    ring = ring_labels(el, rings)
    hits = np.full((len(px), 3), np.nan)
    for s, rays, R, t in posed_batches(px, az, el, cam, model, correction=correction):
        hits[s] = surface_hits(rays, R, t, tiles)
    idx = np.nonzero(np.all(np.isfinite(hits), axis=1) & (ring >= 0))[0]
    mask = table_stripe_mask(cam.rays(px[idx])[:, :2], ring[idx])
    hits, rr = hits[idx[mask]], ring[idx[mask]]
    counts = {int(r): int(np.count_nonzero(rr == r)) for r in np.unique(rr)}
    if sum(1 for c in counts.values() if c >= 100) < 2:
        raise ValueError("the laser plane cannot be solved from one ring of tile stripe "
                         f"(tile pixels per ring: {counts}); sweep two rings or more, or give --plane")
    return solve_plane(hits, tol_mm=tol_mm)


@dataclass
class Observations:
    """Stripe pixels of every frame with their times, before any plane."""

    px: np.ndarray        # (N, 2) column, row
    peak: np.ndarray      # (N,)
    phone_ns: np.ndarray  # (N,) the pixel's own instant
    frame: np.ndarray     # (N,) running frame index
    chunk: np.ndarray     # (N,)
    #: Per frame: (chunk, k, ts_ns, columns with a line).
    per_frame: list[tuple[int, int, int, int]]


def observe(sweep: Sweep, frame_step: int = 1, gpu: bool = True,
            stripe_args: dict | None = None, log=print) -> tuple[Observations, dict]:
    """Decode every chunk and find the stripe in every frame."""
    sa = stripe_args or {}
    run_gpu = _stripe_torch(**sa) if gpu else None
    find = run_gpu or (lambda img: stripe_columns(img, **sa))
    log(f"stripe on the {'GPU' if run_gpu else 'CPU'}")
    px, pk, tn, fr, ch, per = [], [], [], [], [], []
    notes = {"chunks": len(sweep.chunks), "frames_listed": 0, "frames_decoded": 0,
             "chunks_count_mismatch": [], "chunks_missing": [], "frames_unmatched": 0,
             "physical_ids": {}, "frames_other_lens": 0}
    # The intrinsics belong to one lens: keep the frames of the lens most frames used.
    for c in sweep.chunks:
        for r in c.frames:
            pid = r.get("physical_id")
            if pid is not None:
                notes["physical_ids"][str(pid)] = notes["physical_ids"].get(str(pid), 0) + 1
    lens = max(notes["physical_ids"], key=notes["physical_ids"].get) if notes["physical_ids"] else None
    fi = 0
    t0 = time.time()
    for c in sweep.chunks:
        notes["frames_listed"] += len(c.frames)
        if not c.mp4.is_file():
            notes["chunks_missing"].append(c.n)
            continue
        got = 0
        if not c.frames:
            continue
        match = FrameMatcher([int(r["ts_ns"]) for r in c.frames])
        W, H = c.size
        for _, img, ms in _prefetch(frames(c)):
            got += 1
            if img.shape[:2] != (H, W):
                raise ValueError(f"chunk {c.n} decodes as {img.shape[1]}x{img.shape[0]}, its sidecar "
                                 f"says {W}x{H}: the decoder rotated or scaled it; rows and intrinsics "
                                 "would be wrong")
            k = match(ms)
            if k is None:
                notes["frames_unmatched"] += 1
                continue
            if k % frame_step:
                continue
            rec = c.frames[k]
            pid = rec.get("physical_id")
            if lens is not None and pid is not None and str(pid) != lens:
                notes["frames_other_lens"] += 1
                continue
            h = img.shape[0]
            s = find(img)
            per.append((c.n, k, int(rec["ts_ns"]), int(len(s))))
            if len(s):
                px.append(s[:, :2])
                pk.append(s[:, 2])
                tn.append(pixel_times_ns(rec, s[:, 1], h))
                fr.append(np.full(len(s), fi, np.int32))
                ch.append(np.full(len(s), c.n, np.int32))
            fi += 1
        notes["frames_decoded"] += got
        if got != len(c.frames) or len(match.used) != len(c.frames):
            notes["chunks_count_mismatch"].append({"chunk": c.n, "mp4": got, "matched": len(match.used),
                                                   "listed": len(c.frames)})
        log(f"chunk {c.n}: {got} frames, {time.time() - t0:.0f} s")

    def cat(xs, shape, dt):
        return np.concatenate(xs) if xs else np.zeros(shape, dt)

    obs = Observations(cat(px, (0, 2), np.float32), cat(pk, (0,), np.float32),
                       cat(tn, (0,), np.float64), cat(fr, (0,), np.int32), cat(ch, (0,), np.int32), per)
    return obs, notes


def machine_angles(phone_ns: np.ndarray, eps: Sequence[Epoch]) -> tuple[np.ndarray, np.ndarray]:
    """(az, el) at each phone instant, from the epoch whose samples cover it;
    NaN where none does (before the first sample, after the last, in a
    reboot's gap)."""
    n = len(phone_ns)
    az = np.full(n, np.nan)
    el = np.full(n, np.nan)
    for ep in eps:
        m = ep.covers(phone_ns) & np.isnan(az)
        if np.any(m):
            az[m], el[m] = ep.track.angles(ep.clock.esp_us(phone_ns[m]))
    return az, el


def posed_batches(px: np.ndarray, az: np.ndarray, el: np.ndarray, cam: Camera, model,
                  batch: int = 500_000, correction=None
                  ) -> Iterator[tuple[slice, np.ndarray, np.ndarray, np.ndarray]]:
    """(slice, rays, R, t) for consecutive slices of the pixels: a pose per
    pixel is nine floats of rotation, so a whole sweep does not fit at once.
    `correction` (a `sweepstops.PoseCorrection`) moves the machine model's
    poses onto what the scan's stops measured."""
    for i in range(0, len(px), batch):
        s = slice(i, min(i + batch, len(px)))
        R, t = model.cameras_from_map(az[s], el[s])
        if correction is not None:
            R, t, _ = correction.apply(az[s], el[s], R, t)
        yield s, cam.rays(px[s]), R, t


def laser_sync(eps: Sequence[Epoch], per_frame: Sequence[tuple[int, int, int, int]],
               min_cols: int = 50) -> list[dict]:
    """For each laser switch the rig logged, where the first frame that agrees
    with it falls: `lag_ms` = exposure start of that frame minus the switch,
    in phone time. A clock that is right gives a lag within one frame period."""
    if not per_frame:
        return []
    order = np.argsort([p[2] for p in per_frame], kind="stable")
    per_frame = [per_frame[i] for i in order]
    ts = np.array([p[2] for p in per_frame], np.float64)
    lit = np.array([p[3] >= min_cols for p in per_frame])
    out = []
    for ep in eps:
        for t_us, what, v in ep.events:
            if what != "laser":
                continue
            at = float(ep.clock.phone_ns(t_us))
            # only switches the film saw: inside it, and with the other state just before
            if not ts[0] < at < ts[-1]:
                continue
            # a frame that started up to 50 ms before the switch may already agree with it
            after = np.nonzero((ts >= at - 50e6) & (lit == bool(v)))[0]
            if after.size == 0 or after[0] == 0 or lit[after[0] - 1] == bool(v):
                continue
            i = after[0]
            out.append({"laser": v, "lag_ms": round((ts[i] - at) / 1e6, 2),
                        "frame": {"chunk": per_frame[i][0], "k": per_frame[i][1]}})
    return out


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        rec.tofile(f)


_RING_RGB = np.array([[230, 80, 60], [240, 170, 40], [90, 190, 90], [60, 150, 230],
                      [170, 100, 220], [220, 220, 220]], np.uint8)


def process(session_dir: Path, calibration_dir: Path, out_dir: Path, plane_spec: str | None = None,
            frame_step: int = 1, gpu: bool = True, half_s: float = 0.15, log=print,
            stop_correction: bool = True, colmap_ply: Path | None = None,
            voxel_mm: float = 0.25, near_mm: float = 1.0, stripe: str = "magenta") -> dict:
    """The whole chain for one sweep (phone session or scan with sweeps):
    the laser cloud, and with `colmap_ply` the cloud merged with COLMAP's for
    Poisson (`sweepmerge`). For a scan, the stops' tile poses correct the
    machine model's poses first (`sweepstops`)."""
    sweep = load(session_dir)
    report = json.loads((Path(calibration_dir) / "report.json").read_text(encoding="utf-8"))
    model = mm.RigModel.from_json(report["rig"]["model"])
    if not sweep.chunks:
        raise ValueError("the session has no video chunks")
    size = tuple(sweep.chunks[0].size)
    cam = Camera.scaled(report["camera"], size)
    eps = epochs(sweep.records, half_s)
    if not eps:
        raise ValueError("no machine samples with clock exchanges in the rig log")
    for i, ep in enumerate(eps):
        log(f"epoch {i}: clock {ep.clock.summary()}, {ep.track.t_us.size} samples, {ep.gaps} gaps")

    obs, notes = observe(sweep, frame_step, gpu, stripe_args={"metric": stripe}, log=log)
    log(f"{len(obs.px)} stripe pixels in {len(obs.per_frame)} frames")
    az_all, el_all = machine_angles(obs.phone_ns, eps)
    posed = np.isfinite(az_all) & np.isfinite(el_all)
    # A pixel exposed while the rig says the laser was off is not the laser: with a
    # light on, red surfaces pass the stripe test in the frames between rings.
    lit = np.ones(len(obs.px), bool)
    for ep in eps:
        if ep.laser_seen:
            m = ep.covers(obs.phone_ns)
            lit[m] = ep.laser_on(obs.phone_ns[m])
    keep = np.nonzero(posed & lit)[0]
    laser_off = int(np.count_nonzero(posed & ~lit))
    px, az_k, el_k = obs.px[keep], az_all[keep], el_all[keep]
    del az_all, el_all, posed, lit
    p_axis, u_axis = model.axis_in_map()

    rings = sweep.rings
    map_path = Path(calibration_dir) / "map.json"
    tiles = tiles_from_map(map_path) if map_path.is_file() else []

    correction, stops_report = None, None
    if sweep.is_scan and stop_correction:
        from orbiter_native import sweepstops
        if not map_path.is_file():
            raise ValueError(f"no tile map at {map_path} for the stops' poses; "
                             "run without the stop correction or give the run with its map")
        stops = sweepstops.stop_poses(sweep.session.get("captures", []), sweep.captures_dir,
                                      Path(calibration_dir), model, log=log)
        correction = sweepstops.PoseCorrection.fit(stops)
        stops_report = correction.holdout(stops)
        log(f"stop correction: {stops_report}")

    if plane_spec:
        plane = plane_from_file(plane_spec)
    else:
        if not tiles:
            raise ValueError(f"no tile map at {map_path} to solve the laser plane on; give --plane")
        pick = keep.size if keep.size <= 400_000 else 400_000
        sel = np.sort(np.random.default_rng(1).choice(keep.size, pick, replace=False))
        plane = plane_from_table(px[sel], az_k[sel], el_k[sel], cam, model, rings, tiles,
                                 correction=correction)
    log(f"laser plane: {plane.summary()}")

    X = np.full((keep.size, 3), np.nan, np.float32)            # mm, float32 is 1 um at 1 m
    Cc = np.full((keep.size, 3), np.nan, np.float32)           # the camera centre that saw each point
    for s, rays, R, t in posed_batches(px, az_k, el_k, cam, model, correction=correction):
        X[s] = to_map(plane.meet(rays), R, t)
        Cc[s] = np.einsum("nji,nj->ni", R, -t)
    # A pixel whose ray runs almost along the laser plane meets it metres away: no part of
    # the rig is farther than this from the axis.
    good = np.all(np.isfinite(X), axis=1)
    good[good] = np.linalg.norm(X[good] - p_axis.astype(np.float32), axis=1) < FAR_MM
    X, Cc = X[good], Cc[good]
    el = el_k[good]
    del px
    ring = ring_labels(el, rings) if rings else np.full(len(X), -1)
    uncorrected = None
    if correction is not None:
        missing = correction.ring_of(el) < 0
        uncorrected = {"points": int(missing.sum()),
                       "rings": sorted({f"{r:g}" for r in el[missing].round().tolist()})}
        if missing.any():
            log(f"not corrected by the stops (too few tile poses on their ring): {uncorrected}")
    rgb =_RING_RGB[np.where(ring >= 0, ring % (len(_RING_RGB) - 1), len(_RING_RGB) - 1)]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_ply(out / "sweep_map_mm.ply", X, rgb)
    idx = keep[good]
    from orbiter_native import sweepmerge
    colmap = sweepmerge.read_ply(Path(colmap_ply)) if colmap_ply else None
    merged = sweepmerge.merge(X, Cc, None, voxel=voxel_mm)
    sweepmerge.write_ply(out / "sweep_oriented_map_mm.ply", merged["xyz"], merged["nrm"], merged["rgb"])
    tile_t = np.array([tl.t for tl in tiles]) if tiles else None
    tile_n = np.array([tl.R[:, 2] for tl in tiles]) if tiles else None
    merge_counts = None
    if colmap is not None:
        # Only laser points over the object go to Poisson: COLMAP's object cloud was cut to the
        # object by its masks, the laser sees the tiles and the rim too.
        keep_fn = None
        if tiles:
            ref = np.stack([colmap["x"], colmap["y"], colmap["z"]], 1)
            keep_fn = lambda P: sweepmerge.footprint_mask(P, ref, p_axis, u_axis, tile_t, tile_n)  # noqa: E731
        else:
            log("no tile map: the laser goes into the merge uncropped")
        both = sweepmerge.merge(X, Cc, colmap, voxel=voxel_mm, near=near_mm, keep=keep_fn)
        sweepmerge.write_ply(out / "merged_map_mm.ply", both["xyz"], both["nrm"], both["rgb"])
        merge_counts = {k: v for k, v in both.items() if not isinstance(v, np.ndarray)}
        log(f"merged with COLMAP: {merge_counts}")
    np.savez_compressed(out / "sweep_points.npz", xyz=X, cam=Cc, ring=ring.astype(np.int8),
                        frame=obs.frame[idx], chunk=obs.chunk[idx], px=obs.px[idx],
                        peak=obs.peak[idx], az=az_k[good].astype(np.float32),
                        el=el.astype(np.float32))
    # height along the axis above the nearest tile, not the map's z
    above = sweepmerge.height_above_tiles(X, p_axis, u_axis, tile_t, tile_n) if tiles else None
    summary = {
        "schema": "orbiter.sweep.cloud.v1",
        "session": str(sweep.dir), "calibration": str(calibration_dir),
        "video_size": list(size), "frame_step": frame_step, "stripe": stripe,
        "epochs": [{"clock": ep.clock.summary(), "samples": int(ep.track.t_us.size), "gaps": ep.gaps,
                    "events": len(ep.events)} for ep in eps],
        "video": notes,
        "frames_with_line": int(sum(1 for f in obs.per_frame if f[3] >= 50)),
        "stripe_pixels": int(len(obs.px)),
        "pixels_without_pose": int(len(obs.px) - keep.size - laser_off),
        "pixels_laser_off": laser_off,
        "points": int(len(X)),
        "points_per_ring": {f"{rings[i]:g}" if i >= 0 else "none": int(np.count_nonzero(ring == i))
                            for i in sorted(set(ring.tolist()))},
        "points_above_tiles_4mm": int(np.count_nonzero(above > 4.0)) if tiles else None,
        "uncorrected": uncorrected,
        "plane": plane.summary(),
        "stops": stops_report,
        "voxels": int(len(merged["xyz"])),
        "merged": merge_counts,
        "laser_sync": laser_sync(eps, obs.per_frame),
        "axis_in_map": {"point": [round(float(v), 3) for v in p_axis],
                        "dir": [round(float(v), 5) for v in u_axis]},
    }
    (out / "sweep_report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="orbiter-sweep", description=__doc__.split("\n\n")[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--calibration", type=Path, required=True,
                    help="calibration run directory (report.json with camera and rig.model)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plane", help="FILE (normal, d_mm) or FILE:TAG of a laser_self.json; "
                                    "default: solve from the table")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--stripe", choices=STRIPE_METRICS, default="magenta",
                    help="the signal the laser line is found in: magenta (default), or red, "
                         "the signal before 2026-12-15")
    ap.add_argument("--cpu", action="store_true", help="find the stripe on the CPU")
    ap.add_argument("--colmap", type=Path,
                    help="COLMAP fused cloud (map frame, mm, with normals) to merge with for Poisson")
    ap.add_argument("--no-stop-correction", action="store_true",
                    help="a scan: keep the machine model's poses as they are")
    ap.add_argument("--voxel", type=float, default=0.25, help="mm, laser points averaged per voxel")
    a = ap.parse_args(argv)
    if not ((a.session / "session.json").is_file() or (a.session / "manifest.json").is_file()):
        print(f"refused: no session.json or manifest.json in {a.session}", file=sys.stderr)
        return 2
    if not (a.calibration / "report.json").is_file():
        print(f"refused: no calibration at {a.calibration / 'report.json'}", file=sys.stderr)
        return 2
    if a.colmap and not a.colmap.is_file():
        print(f"refused: no COLMAP cloud at {a.colmap}", file=sys.stderr)
        return 2
    try:
        s = process(a.session, a.calibration, a.out, a.plane, a.frame_step, not a.cpu,
                    stop_correction=not a.no_stop_correction, colmap_ply=a.colmap, voxel_mm=a.voxel,
                    stripe=a.stripe)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: s[k] for k in ("points", "points_per_ring", "plane", "stops", "merged",
                                        "laser_sync", "epochs")}, indent=1))
    return 0 if s["points"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
