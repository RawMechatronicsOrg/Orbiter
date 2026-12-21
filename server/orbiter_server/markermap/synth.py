"""A synthetic rig and a renderer, for tests: pictures of landmarks as a camera
would take them, from a machine whose every parameter is known.

Not used by the server at run time. It lives beside the algorithm because two
test suites need the same thing — the marker-map tests (`native/tests`) and
the server's calibration-run tests, whose fake camera returns these pictures
— and a second copy of a renderer is a second place for a half-pixel to hide.

`render` paints with OpenCV's own bitmaps of the landmarks (`generateImage` /
`generateImageMarker`), carried through each landmark's plane homography and
then through the lens model, so the pixels are what a real sensor would have
recorded up to blur and noise, and the detector reads them as it reads a
photograph.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import core as mm

__all__ = ["PPM", "LOOKING_IN", "IDENT", "landmark_bitmap", "render", "platform_tiles",
           "rig_truth", "rig_world", "rig_camera_at"]

#: Bitmap pixels per millimetre of a rendered landmark.
PPM = 8

#: The camera at el = 0 sits out along +X of the EL frame and looks back at the
#: axis: camera z = -X, camera y (down) = -Z, camera x = +Y.
LOOKING_IN = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
IDENT = (np.zeros(3), np.zeros(3))


def landmark_bitmap(spec, key):
    """OpenCV's own picture of a landmark, at `PPM` px/mm, with the white
    paper round it: `(bitmap, margin_px)`."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    w = spec.geometry(key).size_mm[0]
    n = round(w * PPM)
    if spec.kind == "tile":
        board = cv2.aruco.CharucoBoard(tuple(spec.squares), spec.square_mm, spec.marker_mm, d,
                                       np.array(spec.marker_ids(key), np.int32))
        img = board.generateImage((n, n), marginSize=0, borderBits=1)
    else:
        img = cv2.aruco.generateImageMarker(d, int(key), n)
    m = n // 8
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255), m


def render(layout, R, t, intr, size, seed=0) -> np.ndarray:
    """Paint the landmarks as the camera would see them, lens distortion
    included. `layout` is `[(spec, {key: landmark→world pose})]`, `(R, t)` is
    world→camera, `size` is `(width, height)`.

    Each bitmap is carried by the homography of its own plane into an ideal
    pinhole image (drawn at twice the size and reduced, so its edges are
    anti-aliased rather than stepped); that image is then resampled through
    the lens model into what the sensor would have recorded.
    """
    w, h = size
    up = 2
    K = intr.K
    # Pixel CENTRES are the integers: sensor pixel x covers [x - 0.5, x + 0.5],
    # which is [up*x - 0.5, up*x + up - 0.5] on the oversized canvas — hence
    # the offset. Without it every corner is rendered a quarter pixel off.
    off = (up - 1) / 2.0
    Ku = np.array([[up, 0, off], [0, up, off], [0, 0, 1.0]]) @ K
    canvas = np.full((h * up, w * up), 170, np.uint8)
    items = [(spec, key, pose) for spec, poses in layout for key, pose in poses.items()]
    items.sort(key=lambda it: -float((R @ it[2][1] + t)[2]))            # far ones first
    for spec, key, (Rl, tl) in items:
        gw, gh = spec.geometry(key).size_mm
        outline = np.array([[-gw / 2, gh / 2, 0], [gw / 2, gh / 2, 0],
                            [gw / 2, -gh / 2, 0], [-gw / 2, -gh / 2, 0]])
        pts = outline @ Rl.T + tl
        cam = pts @ R.T + t
        if (cam[:, 2] <= 50).any() or (R @ Rl[:, 2]) @ cam.mean(axis=0) >= 0:
            continue
        tile, m = landmark_bitmap(spec, key)
        n = tile.shape[0] - 2 * m
        src = np.float32([[m - 0.5, m - 0.5], [m + n - 0.5, m - 0.5],
                          [m + n - 0.5, m + n - 0.5], [m - 0.5, m + n - 0.5]])
        H = cv2.getPerspectiveTransform(src, mm.project(Ku, R, t, pts).astype(np.float32))
        warped = cv2.warpPerspective(tile, H, (w * up, h * up), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(tile, 255), H, (w * up, h * up),
                                   flags=cv2.INTER_NEAREST)
        canvas[mask > 0] = warped[mask > 0]
    ideal = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    # Sensor pixel → where that ray lands in the ideal image.
    grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float64),
                                np.arange(h, dtype=np.float64)), axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(grid, K, intr.D, P=K).reshape(h, w, 2).astype(np.float32)
    img = cv2.remap(ideal, und[..., 0], und[..., 1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=170)
    img = cv2.GaussianBlur(img, (0, 0), 0.7).astype(np.float32)
    img += np.random.default_rng(seed).normal(scale=2.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def platform_tiles(rng, n=7, radius=106.0, spec=mm.PLATFORM):
    """Tiles round the rim of the platform plate (288 mm across), flat, each
    turned roughly to face outward: tile→platform poses."""
    poses = {}
    for k, key in enumerate(spec.keys()[:n]):
        a = 2 * math.pi * k / n + rng.uniform(-0.08, 0.08)
        r = radius + rng.uniform(-4, 4)
        yaw = a + math.pi / 2 + rng.uniform(-0.15, 0.15)
        poses[key] = (mm._exp(np.array([0.0, 0.0, yaw])),
                      np.array([r * math.cos(a), r * math.sin(a), 0.0]))
    return poses


def rig_truth(harmonics=True, arm=None):
    """A machine in the server's parametrisation, with every correction term
    non-zero: the mount a little off square, the table axis 3 mm from the
    elevation axis, that axis half a degree out of level, an EL encoder that
    reads 1.2 % short and an AZ encoder with both harmonics. The arm is one
    hinge unless given `arm`: elevation as read -> what the arm does there
    beside turning about it, a rotation vector in radians and a shift in mm."""
    return dict(X_r=mm._log(mm._exp(np.array([0.02, -0.03, 0.01])) @ LOOKING_IN),
                X_t=np.array([430.0, 6.0, -4.0]), cx=3.0, rx=math.radians(0.5), k=1.012,
                harm=[0.4, -0.3, 0.2, 0.1] if harmonics else [0.0] * 4, arm=arm)


def rig_world(rng, n=5, spec=mm.PLATFORM):
    """Platform tiles in the WORLD (Z the table axis, origin at the height of
    the elevation axis): the platform frame set a little askew and below."""
    plat = platform_tiles(rng, n=n, radius=95.0, spec=spec)
    Rz, tz = mm._exp(np.array([0.01, -0.02, 0.4])), np.array([4.0, -3.0, -25.0])
    return {k: (Rz @ R, Rz @ t + tz) for k, (R, t) in plat.items()}


def rig_camera_at(truth, az, el):
    """world -> camera at the encoder READINGS (az, el), by the true machine."""
    beside = None if truth["arm"] is None else ([el], [truth["arm"](el)])
    R, t = mm._rig_camera_from_map([az], [el], truth["X_r"], truth["X_t"], *IDENT,
                                   truth["cx"], truth["rx"], truth["k"], truth["harm"], beside)
    return R[0], t[0]
