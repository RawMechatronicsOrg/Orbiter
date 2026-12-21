"""Laser sweep processing (`orbiter_native.sweep`), without the rig.

The end-to-end test builds what a sweep would have recorded from a known
machine, a known laser plane and a known scene: the table top and a cylinder
on the axis. For every column it finds the row at which the laser sheet meets
the scene AT THAT ROW'S OWN INSTANT (rolling shutter included), with the table
turning during the frame. Then the module's own path — clock fit from noisy
exchanges, encoder samples quantised to 0.088 deg, per-pixel times, machine
model, plane — has to put every point back on the surface it came from.
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from orbiter_native import sweep as sw
from markermap import core as mm
from markermap import synth

#: The rig's calibrated camera (run 20261116-025420), at its own size.
CAM = {"fx": 2781.686, "fy": 2781.686, "cx": 2042.251, "cy": 1520.082,
       "dist": [0.0652, -0.0907, 0.0, 0.0, 0.0], "image_size": [4080, 3060]}


def _model() -> "mm.RigModel":
    tr = synth.rig_truth()
    return mm.RigModel(
        calib_extrinsic={"rvec": [float(v) for v in tr["X_r"]], "t": [float(v) for v in tr["X_t"]]},
        calib_map_world={"rvec": [0.01, -0.02, 0.4], "t": [4.0, -3.0, -25.0]},
        turntable_axis=(tr["cx"], 0.0),
        rocker_correction={"rvec": [tr["rx"], 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        az_encoder_correction=list(tr["harm"]), el_encoder_scale=tr["k"])


# ── clock ───────────────────────────────────────────────────────────────────

def _exchanges(rng, n, offset_us, drift, p0=218_000_000_000_000, every_ms=100):
    out = []
    for i in range(n):
        t1 = p0 + i * every_ms * 1_000_000 + int(rng.integers(0, 5_000_000))
        up = 1500 + rng.exponential(4000)                     # us on the way there
        back = 1500 + rng.exponential(4000)
        proc = 300.0
        esp = lambda ph_ns: offset_us + (1 + drift) * (ph_ns - p0) / 1e3
        t2 = esp(t1 + up * 1e3)
        t3 = t2 + proc
        t4 = int(t1 + (up + proc / (1 + drift) + back) * 1e3)
        out.append({"k": "x", "t1_ns": int(t1), "t2_us": int(round(t2)), "t3_us": int(round(t3)), "t4_ns": t4})
    return out, (lambda ph_ns: offset_us + (1 + drift) * (np.asarray(ph_ns, float) - p0) / 1e3)


def test_clock_fit_lower_envelope_recovers_offset_and_drift():
    rng = np.random.default_rng(3)
    xs, truth = _exchanges(rng, 1500, offset_us=-217_876_543_210.0, drift=35e-6)
    c = sw.fit_clock(xs)
    q = xs[0]["t1_ns"] + np.linspace(0, 150e9, 50)
    err = c.esp_us(q) - truth(q)
    # symmetric paths: the min-delay exchanges are unbiased to well under a millisecond
    assert np.max(np.abs(err)) < 500.0
    assert abs((c.rate - 1) * 1e6 - 35.0) < 3.0
    assert np.allclose(c.phone_ns(c.esp_us(q)), q, atol=1.0)


def test_clock_fit_single_bin_has_no_drift():
    rng = np.random.default_rng(1)
    xs, truth = _exchanges(rng, 8, offset_us=5_000.0, drift=0.0)
    c = sw.fit_clock(xs, bin_s=60.0)
    assert c.rate == 1.0
    assert abs(c.esp_us(xs[0]["t1_ns"]) - truth(xs[0]["t1_ns"])) < 3000


# ── angles ──────────────────────────────────────────────────────────────────

def test_track_smooths_the_encoder_staircase():
    rng = np.random.default_rng(5)
    t = np.arange(0, 20e6, 5000.0) + rng.normal(0, 30, 4000)     # 200 Hz, jittered stamps
    true_az = (350.0 + 3.0 * t / 1e6) % 360.0                    # wraps at 360
    lsb = 360.0 / 4096
    az = np.round((true_az + rng.normal(0, 0.02, t.size)) / lsb) * lsb % 360.0
    samples = [{"seq": i, "t_us": float(ti), "az": float(a), "el": 35.0, "f": 3}
               for i, (ti, a) in enumerate(zip(t, az))]
    rng.shuffle(samples)                                          # order comes from seq, not lines
    tr = sw.Track.from_samples(samples)
    q = np.linspace(1e6, 19e6, 500)
    got, el = tr.angles(q)
    want = 350.0 + 3.0 * q / 1e6
    assert np.max(np.abs(got - want)) < 0.02                      # a quarter of an encoder count
    assert np.allclose(el, 35.0)
    a, _ = tr.angles([-1e6, 30e6])
    assert np.all(np.isnan(a))


def test_track_drops_single_bad_reads():
    """The rig reads each encoder once per sample: a bad I2C read is one wild sample."""
    rng = np.random.default_rng(8)
    t = np.arange(0, 10e6, 5000.0)
    lsb = 360.0 / 4096
    az = np.round((20.0 + 3.0 * t / 1e6) / lsb) * lsb
    el = np.full(t.size, 35.0)
    bad = rng.choice(np.arange(50, t.size - 50), 40, replace=False)
    az[bad[:20]] += rng.choice([-1, 1], 20) * rng.uniform(5, 90, 20)
    el[bad[20:]] += rng.uniform(3, 40, 20)
    tr = sw.Track.from_samples([{"seq": i, "t_us": float(a), "az": float(b), "el": float(c), "f": 3}
                                for i, (a, b, c) in enumerate(zip(t, az, el))])
    q = np.linspace(0.5e6, 9.5e6, 300)
    got_az, got_el = tr.angles(q)
    assert np.max(np.abs(got_az - (20.0 + 3.0 * q / 1e6))) < 0.03
    assert np.max(np.abs(got_el - 35.0)) < 0.01


# ── stripe ──────────────────────────────────────────────────────────────────

def _line_image(h=300, w=400, row0=150.3, slope=0.05, sigma=6.0, amp=200.0,
                body=(10, 10, 10)):
    """A laser line as the phone films it — pink: red, and blue at 0.7 of it —
    over a flat `body` colour (BGR)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    centre = row0 + slope * (xx - w / 2)
    glow = amp * np.exp(-0.5 * ((yy - centre) / sigma) ** 2)
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 2] = np.clip(glow + body[2], 0, 255).astype(np.uint8)
    img[:, :, 1] = body[1]
    img[:, :, 0] = np.clip(0.7 * glow + body[0], 0, 255).astype(np.uint8)
    return img, centre[0]


def test_stripe_columns_subpixel_centre():
    img, centre = _line_image()
    s = sw.stripe_columns(img)
    assert len(s) > 390
    cols = s[:, 0].astype(int)
    assert np.max(np.abs(s[:, 1] - centre[cols])) < 0.15


def test_stripe_columns_drops_wide_blobs():
    img = np.full((300, 400, 3), 10, np.uint8)
    img[60:240, :, 2] = 200                                       # a lit wall, not a line
    img[60:240, :, 0] = 140
    assert len(sw.stripe_columns(img)) == 0


def test_stripe_on_a_red_surface():
    """A red object is as red as the line; the line is still pink on it (rig,
    2026-12-15: BGR about (70, 43, 180) beside the line, (156, 21, 239) on it)."""
    img, centre = _line_image(amp=80.0, body=(70, 43, 180))
    s = sw.stripe_columns(img)
    assert len(s) > 390
    assert np.max(np.abs(s[:, 1] - centre[s[:, 0].astype(int)])) < 0.3
    assert len(sw.stripe_columns(img, metric="red")) == 0     # the whole body passes as red


def test_stripe_gpu_matches_cpu():
    run = sw._stripe_torch()
    if run is None:
        pytest.skip("no CUDA torch")
    img, _ = _line_image()
    a, b = sw.stripe_columns(img), run(img)
    assert len(a) == len(b)
    assert np.max(np.abs(a[:, 1] - b[:, 1])) < 0.02


# ── end to end, synthetic ───────────────────────────────────────────────────

R_CYL, H_CYL, R_TABLE = 25.0, 40.0, 130.0
#: The synthetic table as one big tile at the map's z = 0.
TABLE = [sw.Tile(np.eye(3), np.zeros(3), 130.0)]
#: (elevation, start in seconds after the first frame, frames) per ring.
RINGS = ((25.0, 0.0, 16), (35.0, 2.0, 16), (45.0, 4.0, 16))
SPEED, AZ0 = 15.0, 10.0       # fast enough that a timing error shows on an off-axis object


def _el_at(t_s):
    t_s = np.asarray(t_s, np.float64)
    return np.where(t_s < 1.5, 25.0, np.where(t_s < 3.5, 35.0, 45.0))


def _scene(model, plane):
    """The table top (map z = 0) and an upright cylinder standing on it 50 mm
    off the axis, where the laser crosses the table at the first frame."""
    p, u = model.axis_in_map()
    p_t = p - (p[2] / u[2]) * u                                 # the axis at the table top
    R, t = model.camera_from_map(AZ0, RINGS[0][0])
    n_m, d_m = R.T @ plane.n, plane.d - plane.n @ t             # laser plane in the map
    a = n_m[:2]
    foot = p_t[:2] + (d_m - a @ p_t[:2]) / (a @ a) * a           # nearest point of its table line
    along = np.array([-a[1], a[0]]) / np.linalg.norm(a)
    off = math.sqrt(50.0 ** 2 - np.sum((foot - p_t[:2]) ** 2))
    C = -R.T @ t
    picks = [np.array([*(foot + s * off * along), 0.0]) for s in (1, -1)]
    c0 = min(picks, key=lambda c: np.linalg.norm(c - C))       # the side facing the camera
    return {"axis": p_t, "u": u, "c0": c0}


def _surface_residuals(Xm, sc):
    """Signed residuals against the table, the cylinder's side and its top
    (NaN where a surface does not apply)."""
    rel = Xm - sc["c0"]
    h = rel @ sc["u"]
    radial = np.linalg.norm(rel - np.outer(h, sc["u"]), axis=1)
    ra = Xm - sc["axis"]
    from_axis = np.linalg.norm(ra - np.outer(ra @ sc["u"], sc["u"]), axis=1)
    table = np.where((radial > R_CYL) & (from_axis < R_TABLE), Xm[:, 2], np.nan)
    side = np.where((h > 0) & (h < H_CYL), radial - R_CYL, np.nan)
    top = np.where(radial < R_CYL, h - H_CYL, np.nan)
    return table, side, top


def _nearest(X, sc):
    return np.nanmin(np.abs(np.stack(_surface_residuals(X, sc))), axis=0)


def _occluded(C, X, sc):
    """Does the segment camera -> X pass through the solid cylinder before
    reaching X? Sampled along the segment; enough for a test."""
    s = np.linspace(0.0, 0.98, 400)[None, :, None]
    P = C[:, None, :] + s * (X - C)[:, None, :]
    rel = P - sc["c0"]
    h = rel @ sc["u"]
    radial = np.linalg.norm(rel - h[..., None] * sc["u"], axis=2)
    return np.any((radial < R_CYL - 0.05) & (h > 0.05) & (h < H_CYL - 0.05), axis=1)


TS0 = 218_388_468_934_294


def _simulate(model, cam, plane, sc, skew_ns=18e6, exp_ns=4e6, fps=30.0, col_step=4):
    """Observed stripe pixels per frame, rolling shutter included: for each
    column, the row at which the laser sheet meets the scene AT THAT ROW'S
    OWN INSTANT."""
    W, H = cam.size
    us = np.arange(0, W, col_step, dtype=np.float64)
    vs = np.arange(0, H, dtype=np.float64)
    U, V = np.meshgrid(us, vs)
    Xc = plane.meet(cam.rays(np.stack([U.ravel(), V.ravel()], axis=1))).reshape(H, len(us), 3)
    out = []
    for el, start, n in RINGS:
        for k in range(n):
            ts = TS0 + int((start + k / fps) * 1e9)
            t_rows = ts + skew_ns * vs / (H - 1) + exp_ns / 2
            az = AZ0 + SPEED * (t_rows - TS0) / 1e9
            R, t = model.cameras_from_map(az, np.full(H, el))
            Xm = np.einsum("vji,vcj->vci", R, Xc - t[:, None, :])
            cols_px, rows_px = [], []
            for f in _surface_residuals(Xm.reshape(-1, 3), sc):
                f = f.reshape(H, len(us))
                a, b = f[:-1], f[1:]
                hit = np.isfinite(a) & np.isfinite(b) & (np.sign(a) != np.sign(b))
                vi, ci = np.nonzero(hit)
                cols_px.append(us[ci])
                rows_px.append(vi + a[vi, ci] / (a[vi, ci] - b[vi, ci]))
            cols_px, rows_px = np.concatenate(cols_px), np.concatenate(rows_px)
            tp = ts + skew_ns * rows_px / (H - 1) + exp_ns / 2
            Rp, tq = model.cameras_from_map(AZ0 + SPEED * (tp - TS0) / 1e9, np.full(len(tp), el))
            Xmp = sw.to_map(plane.meet(cam.rays(np.stack([cols_px, rows_px], 1))), Rp, tq)
            C = np.einsum("nji,nj->ni", Rp, -tq)
            vis = ~_occluded(C, Xmp, sc)
            out.append({"ts_ns": ts, "frame_number": len(out), "exposure_ns": int(exp_ns), "iso": 200,
                        "skew_ns": int(skew_ns), "duration_ns": int(1e9 / fps),
                        "px": np.stack([cols_px[vis], rows_px[vis]], 1)})
    return out


def _rig_log(rng, t0_ns, seconds, az0, speed, el_fn, offset_us=-218_000_000_000.0, drift=20e-6):
    """Exchanges and quantised 200 Hz encoder samples covering the sweep."""
    p0 = t0_ns - int(2e9)
    xs, truth = _exchanges(rng, int((seconds + 4) * 10), offset_us, drift, p0=p0)
    lsb = 360.0 / 4096
    esp0 = truth(p0)
    t = esp0 + np.arange(0, (seconds + 4) * 1e6, 5000.0)
    phone = p0 + (t - esp0) / (1 + drift) * 1e3
    az = az0 + speed * (phone - t0_ns) / 1e9
    azq = np.round((az + rng.normal(0, 0.01, t.size)) / lsb) * lsb % 360.0
    el = el_fn((phone - t0_ns) / 1e9)
    ss = [{"k": "s", "seq": i, "t_us": int(round(ti)), "az": round(float(a), 3), "el": float(e), "f": 11}
          for i, (ti, a, e) in enumerate(zip(t, azq, el))]
    return xs + ss


def _true_plane(model, cam, el=35.0, az=10.0):
    """A laser sheet through the image centre at the table's depth there,
    ~60 mm from the camera centre, normal mostly along camera y — the rig's."""
    R, t = model.camera_from_map(az, el)
    ray = cam.rays(np.array([[cam.size[0] / 2, cam.size[1] / 2]]))[0]
    hit = sw.surface_hits(ray[None], R[None], t[None], TABLE)[0]
    n = np.array([0.0, -1.0, 0.15])
    n /= np.linalg.norm(n)
    return sw.Plane(n, float(n @ hit))


def _deg_diff(a, b):
    return (np.asarray(a) - b + 180.0) % 360.0 - 180.0


@pytest.fixture(scope="module")
def scene():
    model = _model()
    cam = sw.Camera.scaled(CAM, (1020, 765))
    plane = _true_plane(model, cam)
    sc = _scene(model, plane)
    frames = _simulate(model, cam, plane, sc)
    rng = np.random.default_rng(11)
    records = _rig_log(rng, TS0, seconds=5.0, az0=AZ0, speed=SPEED, el_fn=_el_at)
    return model, cam, plane, sc, frames, records


def _reconstruct(scene, skew=True):
    model, cam, plane, sc, fr, records = scene
    eps = sw.epochs(records)
    px = np.concatenate([f["px"] for f in fr])
    use = fr if skew else [dict(f, skew_ns=0) for f in fr]
    ph = np.concatenate([sw.pixel_times_ns(f, f["px"][:, 1], cam.size[1]) for f in use])
    az, el = sw.machine_angles(ph, eps)
    X = np.full((len(px), 3), np.nan)
    for s, rays, R, t in sw.posed_batches(px, az, el, cam, model, batch=2000):
        X[s] = sw.to_map(plane.meet(rays), R, t)
    return px, az, el, X


def test_synthetic_scene_is_seen(scene):
    sc, frames = scene[3], scene[4]
    assert min(len(f["px"]) for f in frames) > 50
    table, side, top = _surface_residuals(_reconstruct(scene)[3], sc)
    assert np.count_nonzero(np.abs(side) < 1) > 100              # the cylinder is in the data


def test_end_to_end_points_land_on_their_surfaces(scene):
    sc, records = scene[3], scene[5]
    assert len(sw.epochs(records)) == 1
    _, az, _, X = _reconstruct(scene)
    assert np.all(np.isfinite(az))
    best = _nearest(X, sc)
    # clock, encoder staircase and rolling shutter together: well under the laser's own noise
    assert np.nanpercentile(best, 95) < 0.1, np.nanpercentile(best, [50, 95, 100])
    assert np.nanmax(best) < 0.3


def test_rolling_shutter_matters(scene):
    """Rows taken as exposed all at once put the off-axis cylinder visibly off."""
    sc = scene[3]
    good = _nearest(_reconstruct(scene)[3], sc)
    flat = _nearest(_reconstruct(scene, skew=False)[3], sc)
    assert np.nanpercentile(flat, 95) > 3 * np.nanpercentile(good, 95)


def test_plane_solved_from_the_table(scene):
    model, cam, plane = scene[:3]
    px, az, el, _ = _reconstruct(scene)
    got = sw.plane_from_table(px, az, el, cam, model, [r[0] for r in RINGS], TABLE, tol_mm=0.3)
    assert math.degrees(math.acos(min(1.0, abs(got.n @ plane.n)))) < 0.05
    assert abs(got.d - plane.d) < 0.1
    assert got.rms_mm < 0.1


def test_plane_ignores_the_stripe_past_the_table(scene):
    """The laser on a wall behind the table stands still in the camera through
    a ring, as the table's stripe does, and is longer: it must not be taken
    for the table (rig, 2026-11-19, the 30 deg ring)."""
    model, cam, plane = scene[:3]
    px, az, el, _ = _reconstruct(scene)
    W, H = cam.size
    cols = np.arange(0.0, W, 1.0)
    wall_px, wall_az, wall_el = [], [], []
    for el_r, _, _ in RINGS:
        on = np.abs(el - el_r) < 1
        a = az[on]
        # a straight image row whose rays miss the table at every pose of the ring
        for v in np.arange(2.0, H / 2, 4.0):
            row = np.stack([cols, np.full(W, v)], 1)
            k = np.linspace(0, a.size - 1, 8).astype(int)
            R, t = model.cameras_from_map(np.repeat(a[k], W), np.full(W * k.size, el_r))
            if np.all(np.isnan(sw.surface_hits(cam.rays(np.tile(row, (k.size, 1))), R, t, TABLE))):
                break
        else:
            pytest.skip("no image row misses the table")
        n = 4 * int(np.count_nonzero(on))                     # far more pixels than the ring's whole stripe
        pick = np.random.default_rng(3).choice(W, n)
        wall_px.append(row[pick])
        wall_az.append(np.random.default_rng(4).choice(a, n))
        wall_el.append(np.full(n, el_r))
    got = sw.plane_from_table(np.concatenate([px, *wall_px]), np.concatenate([az, *wall_az]),
                              np.concatenate([el, *wall_el]), cam, model, [r[0] for r in RINGS], TABLE,
                              tol_mm=0.3)
    assert math.degrees(math.acos(min(1.0, abs(got.n @ plane.n)))) < 0.05
    assert abs(got.d - plane.d) < 0.1


def test_plane_from_one_ring_is_refused(scene):
    model, cam = scene[:2]
    px, az, el, _ = _reconstruct(scene)
    one = np.abs(el - 35.0) < 1
    with pytest.raises(ValueError, match="one ring"):
        sw.plane_from_table(px[one], az[one], el[one], cam, model, [r[0] for r in RINGS], TABLE)


def test_epochs_split_at_a_reboot():
    rng = np.random.default_rng(2)
    const = lambda t: np.full(np.shape(t), 35.0)
    a = _rig_log(rng, 300_000_000_000_000, 2.0, 0.0, 3.0, const)
    b = _rig_log(rng, 300_010_000_000_000, 2.0, 90.0, 3.0, const, offset_us=-300_009_000_000.0)
    eps = sw.epochs(a + [{"k": "reboot", "t_ns": 300_009_000_000_000}] + b)
    assert len(eps) == 2
    az, _ = sw.machine_angles(np.array([300_000_500_000_000, 300_010_500_000_000], np.float64), eps)
    assert abs(_deg_diff(az[0], 1.5)) < 0.05 and abs(_deg_diff(az[1], 91.5)) < 0.05


# ── the whole command on a real MP4 ─────────────────────────────────────────

def test_command_runs_on_a_session(tmp_path):
    model = _model()
    W, H, fps, n = 408, 306, 30, 45
    sess = tmp_path / "sess"
    (sess / "sweep").mkdir(parents=True)
    ts0 = 218_388_468_934_294
    plan = {"rings_el_deg": [35], "az_speed_deg_s": 3.0, "turn_deg": 380, "laser": True, "light": "off"}
    (sess / "session.json").write_text(json.dumps({
        "schema": "orbiter.native.photo_session.v1", "session_id": "sweep-test",
        "sweep": {"version": 1, "camera": {"video_size": [W, H], "fps": fps}, "plan": plan}}))
    recs = []
    for c, ks in ((1, range(0, 30)), (2, range(30, n))):
        vw = cv2.VideoWriter(str(sess / "sweep" / f"video_{c:04d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
        assert vw.isOpened()
        frames = []
        for k in ks:
            img = np.full((H, W, 3), 8, np.uint8)
            if k >= 10:                                         # laser switched on at frame 10
                cv2.line(img, (0, 150 + k % 3), (W - 1, 160), (160, 20, 230), 3)   # pink, as filmed
            elif k < 5:                                         # a red edge under the LED, laser off
                cv2.line(img, (0, 80), (W - 1, 90), (160, 20, 230), 3)
            vw.write(img)
            frames.append({"ts_ns": ts0 + int(k * 1e9 / fps), "frame_number": k, "exposure_ns": 4_000_000,
                           "iso": 200, "skew_ns": 18_000_000, "duration_ns": int(1e9 / fps),
                           "physical_id": "3" if k == 20 else "5"})   # one frame on another lens
        vw.release()
        (sess / "sweep" / f"video_{c:04d}.json").write_text(
            json.dumps({"chunk": c, "file": f"video_{c:04d}.mp4", "size": [W, H], "frames": frames}))
    rng = np.random.default_rng(4)
    recs = _rig_log(rng, ts0, 2.0, 10.0, 3.0, lambda t: np.full(np.shape(t), 35.0))
    clock = sw.fit_clock([r for r in recs if r["k"] == "x"])
    on_us = float(clock.esp_us(ts0 + 10 * 1e9 / fps - 5e6))
    for r in recs:                                              # the laser bit from the switch on
        if r["k"] == "s":
            r["f"] = 11 if r["t_us"] >= on_us else 10
    recs.append({"k": "ev", "t_us": int(on_us), "what": "laser", "v": 1})
    half = len(recs) // 2
    (sess / "sweep" / "rig_0001.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[:half]))
    (sess / "sweep" / "rig_0002.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[half:]))
    (sess / "sweep" / ".rig_0003.jsonl.part").write_text("{not json")   # never read

    cal = tmp_path / "cal"
    cal.mkdir()
    (cal / "report.json").write_text(json.dumps({"camera": CAM, "rig": {"model": model.to_json()}}))
    pl = tmp_path / "plane.json"
    plane = _true_plane(model, sw.Camera.scaled(CAM, (W, H)))
    pl.write_text(json.dumps({"normal": plane.n.tolist(), "d_mm": plane.d}))

    out = tmp_path / "out"
    code = sw.main([str(sess), "--calibration", str(cal), "--out", str(out), "--plane", str(pl), "--cpu"])
    assert code == 0
    rep = json.loads((out / "sweep_report.json").read_text())
    assert rep["video"]["frames_decoded"] == n == rep["video"]["frames_listed"]
    assert rep["video"]["chunks_count_mismatch"] == []
    assert rep["video"]["frames_unmatched"] == 0
    assert rep["video"]["physical_ids"] == {"5": n - 1, "3": 1}
    assert rep["video"]["frames_other_lens"] == 1
    assert rep["frames_with_line"] == n - 5 - 1
    assert rep["points"] > 0 and rep["pixels_without_pose"] == 0
    assert rep["pixels_laser_off"] > 0                          # the red edge of frames 0-4
    pts = np.load(out / "sweep_points.npz")
    assert pts["frame"].min() >= 10
    assert list(rep["points_per_ring"]) == ["35"]
    sync = rep["laser_sync"]
    assert len(sync) == 1 and 0 <= sync[0]["lag_ms"] < 1e3 / fps
    head = (out / "sweep_map_mm.ply").read_bytes()[:200]
    assert head.startswith(b"ply\nformat binary_little_endian")
    assert np.load(out / "sweep_points.npz")["xyz"].shape[0] == rep["points"]


def test_command_refuses_a_missing_session(tmp_path):
    assert sw.main([str(tmp_path / "nope"), "--calibration", str(tmp_path), "--out", str(tmp_path / "o")]) == 2


def test_camera_refuses_another_aspect():
    with pytest.raises(ValueError):
        sw.Camera.scaled(CAM, (1920, 1080))


def test_plane_file_with_tag(tmp_path):
    p = tmp_path / "laser_self.json"
    p.write_text(json.dumps({"gamepad": {"plane_normal_camera": [-0.23, -0.965, 0.123], "plane_d_mm": 60.8}}))
    pl = sw.plane_from_file(f"{p}:gamepad")
    assert abs(np.linalg.norm(pl.n) - 1) < 1e-12 and pl.d > 60


def test_surface_hits_use_each_tile_pose():
    """A ray meets a tilted, raised tile on the tile, not on the map's z = 0;
    a ray that misses every square meets nothing."""
    tilt = mm._exp(np.array([math.radians(4.0), 0.0, 0.0]))
    tiles = [sw.Tile(tilt, np.array([0.0, 0.0, 9.0]), 32.0)]
    R = np.eye(3)[None]                                         # map -> camera: camera at z = -400, looking up +z
    t = np.array([[0.0, 0.0, 400.0]])
    hit = sw.surface_hits(np.array([[0.05, 0.0, 1.0]]), R, t, tiles)[0]
    on = sw.to_map(hit[None], R, t)[0]
    assert abs((on - tiles[0].t) @ tilt[:, 2]) < 1e-9 and abs(on[2] - 9.0) < 1.0
    miss = sw.surface_hits(np.array([[0.5, 0.0, 1.0]]), R, t, tiles)[0]
    assert np.all(np.isnan(miss))


def test_frame_matcher_survives_lost_frames():
    ts = [1_000_000_000 + int(k * 1e9 / 30) for k in range(10)]
    period = 1e3 / 30
    # rebased container, frame 0 and frame 4 lost by the decoder
    m = sw.FrameMatcher(ts)
    got = [m(k * period) for k in range(10) if k not in (0, 4)]
    assert got == [1, 2, 3, 5, 6, 7, 8, 9]
    # a container that was not rebased: the first decoded frame is the first record
    m = sw.FrameMatcher(ts)
    assert [m(5000.0 + k * period) for k in range(3)] == [0, 1, 2]
    # a frame decoded twice, and one far from every record, match nothing
    m = sw.FrameMatcher(ts)
    assert m(0.0) == 0 and m(0.0) is None and m(period * 2.5) is None


def test_epochs_split_without_a_reboot_line():
    """The clock going backwards, or a new boot number, splits even when the
    phone's reboot line comes late or never; a repeated sample does not."""
    rng = np.random.default_rng(6)
    const = lambda t: np.full(np.shape(t), 35.0)
    a = _rig_log(rng, 300_000_000_000_000, 2.0, 0.0, 3.0, const)
    b = _rig_log(rng, 300_010_000_000_000, 2.0, 90.0, 3.0, const, offset_us=-300_009_000_000.0)
    for r in a:
        if r["k"] == "x":
            r["boot"] = 1
    for r in b:
        if r["k"] == "x":
            r["boot"] = 2
    dup = [r for r in a if r["k"] == "s"][-5:]
    eps = sw.epochs(a + dup + b + [{"k": "reboot", "t_ns": 300_012_000_000_000}])
    assert len(eps) == 2
    az, _ = sw.machine_angles(np.array([300_000_500_000_000, 300_010_500_000_000], np.float64), eps)
    assert abs(_deg_diff(az[0], 1.5)) < 0.05 and abs(_deg_diff(az[1], 91.5)) < 0.05
    # without boot numbers: the backwards ESP time alone splits
    for r in a + b:
        r.pop("boot", None)
    assert len(sw.epochs(a + b)) == 2


def test_ring_labels():
    el = np.array([24.9, 35.2, 44.0, 50.0, 65.1])
    assert sw.ring_labels(el, [25, 35, 45, 55, 65]).tolist() == [0, 1, 2, -1, 4]
