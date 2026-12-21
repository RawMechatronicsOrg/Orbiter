"""`orbiter-markermap`: print the landmarks, build the maps, use them.

    orbiter-markermap sheet    --out platform.pdf --group platform
    orbiter-markermap build    photos/ --intrinsics camera.json --out map.json
    orbiter-markermap localize map.json photo.jpg --intrinsics camera.json
    orbiter-markermap axis     map.json turn/ --intrinsics camera.json --step-deg 10
    orbiter-markermap check    map.json photos/ --intrinsics camera.json
    orbiter-markermap rig      empty/ --angles poses.csv --intrinsics camera.json --out rig.json
    orbiter-markermap predict  rig.json --az 120 --el 45

The numerics are all in the server package's `markermap.core`
(`server/orbiter_server/markermap/`); this module owns the argument names, the
printed report, the exit code and the printable sheet. Exit codes, as
`orbiter-recon` uses them: 0 it worked, 1 it ran and the answer is not usable
(no pose, no map), 2 a refusal the operator can act on before anything runs —
a missing file, intrinsics for another resolution, an unknown dictionary.

**Groups.** A group is a named set of landmarks that are rigid with respect to
each other; each is mapped on its own. Two are built in — `room` (the ChArUco
tiles on the walls) and `platform` (the tiles on the turntable) — and `build`
uses both unless told otherwise. `--group` names a built-in one or spells one
out:

    --group room
    --group bench:tile:DICT_4X4_50:0-31:45:33.3:C     name:tile:dict:ids:square[:marker[:prefix]]
    --group tags:tag:DICT_5X5_100:70-99:60            name:tag:dict:ids:side
    --group bench:tile:DICT_4X4_50:0-31:45@0.94       any of them, printed at 94 %

Sizes are what a ruler says on the paper. `@k` multiplies them: print a sheet,
measure its 100 mm bar, and if it reads 94 mm write `@0.94` instead of
reprinting. Once a map exists the groups are read from it, and `--group` only
picks one.

**The Orbiter.** The device stands on its own: `axis` takes the platform group
and a camera that does not move while the table turns, and nothing else. A
second group that stays put (`--reference`) is an extra for a bench that has
one, never a requirement.

The sheet is written as a vector PDF by hand — rectangles and a base-14 font,
no image, no dependency. A landmark drawn as rectangles is the stated size at
any printer resolution; a raster one is the stated size only at the resolution
it was rendered for, and only if the printer driver believes the file's DPI.
The PNG output exists for when a PDF cannot be printed, and carries its DPI in
a `pHYs` chunk for the same reason.
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import sys
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:
    # The numerics live in the server package (`server/orbiter_server/markermap/`):
    # `native` depends on the server and not the other way round. Importing the
    # package is what puts its directory on sys.path — its modules use
    # bare-name imports — so this import is load-bearing, not decorative.
    import orbiter_server  # noqa: F401

    from markermap import core as mm  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise ImportError(
        f"{exc}\n\norbiter-markermap needs the sibling orbiter-server package, where the "
        "marker-map algorithm lives. Install both editable from the repo root:\n"
        "    pip install -e ./server -e ./native") from exc

A4_MM = (210.0, 297.0)
_PT = 72.0 / 25.4                                  # points per millimetre

PRESETS = {"room": mm.ROOM, "platform": mm.PLATFORM, "tags": mm.TAGS}
#: OpenCV's usual marker-to-square ratio, used when a tile's marker side is
#: not given.
MARKER_RATIO = 0.74


class Refused(Exception):
    """Something the operator can fix before anything is computed."""


# ── the sheet ─────────────────────────────────────────────────────────────

def tag_bits(dictionary: str, tag_id: int) -> np.ndarray:
    """One marker as a boolean grid, True = black, border included."""
    d = mm._dictionary(dictionary)
    if not 0 <= tag_id < len(d.bytesList):
        raise Refused(f"{dictionary} has no tag {tag_id} (it has 0..{len(d.bytesList) - 1})")
    n = int(d.markerSize) + 2
    return cv2.aruco.generateImageMarker(d, int(tag_id), n) < 128


def landmark_art(spec: mm.GroupSpec, key):
    """How to draw one landmark: `(size_mm, shapes, caption)`.

    Coordinates are millimetres from the landmark's top-left corner, y DOWN —
    paper coordinates. `shapes` is a list of `(clip, rects)`: `rects` are the
    black rectangles `(x, y, w, h)` of one solid piece (a chessboard square, or
    one marker's cells merged into runs), `clip` the box that piece must not
    leave.

    The layout is read from `spec.geometry`, which is read from OpenCV's own
    `CharucoBoard` — the same object the detector interpolates corners with —
    so what is printed is what is looked for.
    """
    geo = spec.geometry(key)
    w, h = geo.size_mm
    shapes = []
    if spec.kind == "tile":
        sx, sy = spec.squares
        for j in range(sy):
            for i in range(sx):
                if (i + j) % 2 == 0:               # top-left square black
                    box = (i * spec.square_mm, j * spec.square_mm,
                           spec.square_mm, spec.square_mm)
                    shapes.append((box, [box]))
    for mid, corners in zip(geo.marker_ids, geo.marker_corners):
        # Landmark frame (centred, y up) → paper (top-left, y down).
        x0, y0 = float(corners[0][0]) + w / 2.0, h / 2.0 - float(corners[0][1])
        side = float(corners[1][0] - corners[0][0])
        bits = tag_bits(spec.dictionary, mid)
        cell = side / bits.shape[0]
        rects = []
        for r, row in enumerate(bits):
            c = 0
            while c < len(row):
                if not row[c]:
                    c += 1
                    continue
                start = c
                while c < len(row) and row[c]:
                    c += 1
                rects.append((x0 + start * cell, y0 + r * cell, (c - start) * cell, cell))
        shapes.append(((x0, y0, side, side), rects))
    ids = geo.marker_ids
    if spec.kind == "tile":
        caption = (f"{key}  {spec.dictionary} ids {ids[0]}-{ids[-1]}  ChArUco "
                   f"{spec.squares[0]}x{spec.squares[1]}, squares {spec.square_mm:g} mm, "
                   f"board {w:g} mm")
    else:
        caption = f"id {key}    {spec.dictionary}    {spec.marker_mm:g} mm"
    return (w, h), shapes, caption


def sheet_layout(n_items: int, side_mm: float, quiet_mm: float = 10.0,
                 page_mm: tuple[float, float] = A4_MM, margin_mm: float = 10.0):
    """Where each landmark goes: `[[(index, x_mm, y_mm), ...] per page]`, x/y
    its top-left corner measured from the page's top-left corner.

    A cell is the landmark and a white margin all round it; the caption sits
    at the outer edge of that margin, inside the cut line, so a landmark that
    has been cut out still says which one it is. The bottom strip of every
    page is kept for the scale bar.
    """
    bar_mm = 16.0
    cell = side_mm + 2 * quiet_mm
    cols = int((page_mm[0] - 2 * margin_mm) // cell)
    rows = int((page_mm[1] - 2 * margin_mm - bar_mm) // cell)
    if cols < 1 or rows < 1:
        raise Refused(f"a {side_mm:g} mm landmark with a {quiet_mm:g} mm margin does not "
                      f"fit a {page_mm[0]:g}x{page_mm[1]:g} mm page")
    x0 = (page_mm[0] - cols * cell) / 2.0
    pages, per_page = [], cols * rows
    for i in range(n_items):
        if i % per_page == 0:
            pages.append([])
        k = i % per_page
        pages[-1].append((i, x0 + (k % cols) * cell + quiet_mm,
                          margin_mm + (k // cols) * cell + quiet_mm))
    return pages


def default_quiet(spec: mm.GroupSpec) -> float:
    """A bare tag needs white round it to be found at all; a tile's markers
    sit inside white squares already, so its margin is only room to cut."""
    return 10.0 if spec.kind == "tag" else 5.0


def sheet_pages(jobs, page_mm=A4_MM, margin_mm: float = 10.0):
    """Lay several groups out, each starting on a new page.

    `jobs` is `[(spec, keys, quiet_mm)]`. Returns `[[(spec, key, x, y, quiet)]]`.
    """
    pages = []
    for spec, keys, quiet in jobs:
        side = max(spec.geometry(keys[0]).size_mm)
        for page in sheet_layout(len(keys), side, quiet, page_mm, margin_mm):
            pages.append([(spec, keys[i], x, y, quiet) for i, x, y in page])
    return pages


def _bar_geometry(page_mm, margin_mm):
    """The 100 mm scale bar: (x_start_mm, y_mm from the top)."""
    return (page_mm[0] - 100.0) / 2.0, page_mm[1] - margin_mm - 9.0


_BAR_NOTE = "100 mm  -  print at 100% (actual size), then measure this bar and a marker side"


def write_sheet_pdf(path: str | Path, jobs, page_mm=A4_MM, margin_mm: float = 10.0) -> int:
    """A printable sheet as a vector PDF. Returns the number of pages."""
    pages = sheet_pages(jobs, page_mm, margin_mm)
    H = page_mm[1]

    def rect(x, y, w, h):                          # mm from the top-left → PDF points
        return f"{x * _PT:.4f} {(H - y - h) * _PT:.4f} {w * _PT:.4f} {h * _PT:.4f} re"

    def text(x, y, size, s):
        s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        return f"BT /F1 {size} Tf {x * _PT:.3f} {(H - y) * _PT:.3f} Td ({s}) Tj ET"

    streams = []
    for n, page in enumerate(pages, 1):
        out = []
        for spec, key, x, y, quiet in page:
            (w, h), shapes, caption = landmark_art(spec, key)
            # Cut guide, clear of the landmark.
            out.append("q 0.75 G 0.3 w " + rect(x - quiet + 1, y - quiet + 1,
                                                w + 2 * quiet - 2, h + 2 * quiet - 2) + " S Q")
            # Each solid piece inside its own clip box, its rectangles grown by
            # a hair so neighbours overlap instead of leaving a white seam —
            # and the clip keeps that growth from widening the piece itself.
            eps = 0.02
            for (cx, cy, cw, ch), rects in shapes:
                out.append("q " + rect(x + cx, y + cy, cw, ch) + " W n 0 g")
                out += [rect(x + rx - eps, y + ry - eps, rw + 2 * eps, rh + 2 * eps) + " f"
                        for rx, ry, rw, rh in rects]
                out.append("Q")
            out.append("0.35 g " + text(x - quiet + 2.5, y + h + quiet - 2.0,
                                        7 if spec.kind == "tag" else 6, caption))
        bx, by = _bar_geometry(page_mm, margin_mm)
        out.append("0 g 0 G 0.35 w")
        out.append(f"{bx * _PT:.4f} {(H - by) * _PT:.4f} m {(bx + 100) * _PT:.4f} "
                   f"{(H - by) * _PT:.4f} l S")
        for k in range(11):
            tick = 3.0 if k % 5 == 0 else 1.5
            xx = (bx + 10 * k) * _PT
            out.append(f"{xx:.4f} {(H - by) * _PT:.4f} m {xx:.4f} {(H - by + tick) * _PT:.4f} l S")
        out.append(text(bx, by + 5.0, 8, _BAR_NOTE))
        out.append("0.4 g " + text(page_mm[0] - margin_mm - 22, by + 5.0, 7,
                                   f"page {n} of {len(pages)}"))
        streams.append("\n".join(out).encode("ascii"))

    objs: list[bytes] = []                         # 1-based object bodies
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(streams)))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(streams)} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    box = f"[0 0 {page_mm[0] * _PT:.3f} {page_mm[1] * _PT:.3f}]"
    for i, data in enumerate(streams):
        comp = zlib.compress(data)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox {box} "
                    f"/Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode()
                    + comp + b"\nendstream")
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objs, 1):
        offsets.append(len(buf))
        buf += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(buf)
    buf += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        buf += f"{off:010d} 00000 n \n".encode()
    buf += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            .encode())
    Path(path).write_bytes(bytes(buf))
    return len(streams)


def render_sheet_pages(jobs, dpi: int = 300, page_mm=A4_MM,
                       margin_mm: float = 10.0) -> list[np.ndarray]:
    """The same sheet as grey images, one per page, at `dpi`."""
    ppm = dpi / 25.4
    px = lambda v: int(round(v * ppm))
    pages = []
    for page in sheet_pages(jobs, page_mm, margin_mm):
        img = np.full((px(page_mm[1]), px(page_mm[0])), 255, np.uint8)
        for spec, key, x, y, quiet in page:
            (w, h), shapes, caption = landmark_art(spec, key)
            # Every edge is rounded from its own absolute position, so pieces
            # that touch on paper touch in pixels and the outline is true to
            # within one pixel over the whole landmark.
            for _, rects in shapes:
                for rx, ry, rw, rh in rects:
                    img[px(y + ry):px(y + ry + rh), px(x + rx):px(x + rx + rw)] = 0
            cv2.rectangle(img, (px(x - quiet + 1), px(y - quiet + 1)),
                          (px(x + w + quiet - 1), px(y + h + quiet - 1)), 190, 1)
            cv2.putText(img, caption, (px(x - quiet + 2.5), px(y + h + quiet - 2.0)),
                        cv2.FONT_HERSHEY_SIMPLEX, dpi / (420.0 if spec.kind == "tag" else 520.0),
                        90, max(1, dpi // 150), cv2.LINE_AA)
        bx, by = _bar_geometry(page_mm, margin_mm)
        cv2.line(img, (px(bx), px(by)), (px(bx + 100), px(by)), 0, max(1, dpi // 150))
        for k in range(11):
            tick = 3.0 if k % 5 == 0 else 1.5
            cv2.line(img, (px(bx + 10 * k), px(by)), (px(bx + 10 * k), px(by - tick)), 0,
                     max(1, dpi // 150))
        cv2.putText(img, _BAR_NOTE, (px(bx - 20), px(by + 5.5)), cv2.FONT_HERSHEY_SIMPLEX,
                    dpi / 400.0, 0, max(1, dpi // 200), cv2.LINE_AA)
        pages.append(img)
    return pages


def write_png(path: str | Path, gray: np.ndarray, dpi: int) -> None:
    """An 8-bit grey PNG that states its resolution (`cv2.imwrite` cannot)."""
    h, w = gray.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    ppm = int(round(dpi / 0.0254))
    raw = np.hstack([np.zeros((h, 1), np.uint8), gray]).tobytes()      # filter 0 per row
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b""))


def plot_map(path: str | Path, m: mm.MarkerMap, width: int = 1400) -> None:
    """Two flat views of a map as one PNG: looking along the direction the
    landmarks spread least in ("from above", for landmarks on a floor or a
    platform) and edge-on to it.

    The views are along the principal axes of the landmark centres, because
    a map's own frame is one landmark's and points nowhere in particular.
    Both are at the same scale, in millimetres.
    """
    centres = np.array([m.poses[k][1] for k in m.ids()])
    mid = centres.mean(axis=0)
    axes = np.linalg.svd(centres - mid)[2] if len(centres) >= 3 else np.eye(3)
    outlines = {}
    for k in m.ids():
        w, h = m.spec.geometry(k).size_mm
        box = np.array([[-w / 2, h / 2, 0], [w / 2, h / 2, 0], [w / 2, -h / 2, 0],
                        [-w / 2, -h / 2, 0]])
        outlines[k] = (m.to_map(k, box) - mid) @ axes.T
    pts = np.concatenate(list(outlines.values()))
    span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), np.ptp(pts[:, 2]), 1.0)
    pad = 90
    scale = (width - 2 * pad) / span
    panel = int(span * scale) + 2 * pad
    img = np.full((2 * panel, width), 255, np.uint8)
    for row, (ax, label) in enumerate(((1, "view along the least-spread axis (from above)"),
                                       (2, "edge-on view"))):
        oy = row * panel
        lo = np.array([pts[:, 0].min(), pts[:, ax].min()])
        ext = np.array([np.ptp(pts[:, 0]), np.ptp(pts[:, ax])])
        off = np.array([pad, pad]) + ((width - 2 * pad, panel - 2 * pad) - ext * scale) / 2
        for k, box in outlines.items():
            xy = (box[:, [0, ax]] - lo) * scale + off
            xy[:, 1] = panel - xy[:, 1]              # y up on the page
            xy[:, 1] += oy
            cv2.polylines(img, [np.round(xy).astype(np.int32)], True, 0, 2, cv2.LINE_AA)
            cx, cy = xy.mean(axis=0)
            cv2.putText(img, str(k), (int(cx) + 8, int(cy) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, 0, 2, cv2.LINE_AA)
        cv2.putText(img, f"{m.name}: {label}", (pad // 2, oy + 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, 0, 2, cv2.LINE_AA)
        bar = 10 ** int(np.floor(np.log10(max(span / 3, 1.0))))
        bar = bar * (5 if span / bar > 15 else 2 if span / bar > 6 else 1)
        x0, y0 = pad // 2, oy + panel - 30
        cv2.line(img, (x0, y0), (x0 + int(bar * scale), y0), 0, 3)
        cv2.putText(img, f"{bar:g} mm", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2,
                    cv2.LINE_AA)
    cv2.line(img, (0, panel), (width, panel), 160, 1)
    cv2.imwrite(str(path), img)


# ── arguments ─────────────────────────────────────────────────────────────

def parse_ids(text: str) -> list[int]:
    """`70-99`, `70,71,80-85` → a sorted list."""
    out: set[int] = set()
    try:
        for part in text.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                out.update(range(int(a), int(b) + 1))
            else:
                out.add(int(part))
    except ValueError:
        raise Refused(f"cannot read tag ids from {text!r}; use e.g. 70-99") from None
    if not out:
        raise Refused(f"no tag ids in {text!r}")
    return sorted(out)


def _id_range(text: str) -> tuple[int, int]:
    """Ids that must be one unbroken run, because a group owns a range."""
    ids = parse_ids(text)
    if ids != list(range(ids[0], ids[-1] + 1)):
        raise Refused(f"a group's ids must be one unbroken range, and {text!r} has gaps; "
                      f"give each run its own --group")
    return ids[0], ids[-1]


def parse_group(text: str) -> mm.GroupSpec:
    """A built-in group's name, or `name:tag:dict:ids:side` /
    `name:tile:dict:ids:square[:marker[:prefix]]`."""
    text, _, scale = text.partition("@")
    if scale:
        try:
            k = float(scale)
            if not 0.2 <= k <= 5.0:
                raise ValueError
        except ValueError:
            raise Refused(f"the print scale after '@' must be a number like 0.94 (the "
                          f"sheet's 100 mm bar measured 94 mm), not {scale!r}") from None
        return parse_group(text).scaled(k)
    if text in PRESETS:
        return PRESETS[text]
    parts = text.split(":")
    try:
        if len(parts) < 5:
            raise ValueError("too few fields")
        name, kind, dictionary = parts[0], parts[1], parts[2]
        first, last = _id_range(parts[3])
        size = float(parts[4])
        mm._dictionary(dictionary)
        if kind == "tag":
            if len(parts) != 5:
                raise ValueError("a tag group is name:tag:dict:ids:side")
            return mm.GroupSpec(name=name, kind="tag", dictionary=dictionary,
                                id_first=first, id_last=last, marker_mm=size)
        if kind == "tile":
            if len(parts) > 7:
                raise ValueError("a tile group is name:tile:dict:ids:square[:marker[:prefix]]")
            marker = float(parts[5]) if len(parts) > 5 and parts[5] else MARKER_RATIO * size
            prefix = parts[6] if len(parts) > 6 else name[:1].upper()
            return mm.GroupSpec(name=name, kind="tile", dictionary=dictionary,
                                id_first=first, id_last=last, marker_mm=marker,
                                square_mm=size, prefix=prefix)
        raise ValueError(f"kind must be 'tag' or 'tile', not {kind!r}")
    except Refused:
        raise
    except ValueError as exc:
        raise Refused(
            f"cannot read a group from {text!r} ({exc}). Use a built-in name "
            f"({', '.join(PRESETS)}) or name:tag:dict:ids:side or "
            f"name:tile:dict:ids:square[:marker[:prefix]]") from None


def _legacy_tags(args) -> mm.GroupSpec | None:
    """The bare-tag group that `--dict/--ids/--side` describe, if any was given."""
    given = [getattr(args, n, None) for n in ("dict", "ids", "side")]
    if all(v is None for v in given):
        return None
    d = mm.TAGS
    first, last = _id_range(args.ids) if args.ids else (d.id_first, d.id_last)
    try:
        mm._dictionary(args.dict or d.dictionary)
        return mm.GroupSpec(name="tags", kind="tag", dictionary=args.dict or d.dictionary,
                            id_first=first, id_last=last,
                            marker_mm=float(args.side) if args.side else d.marker_mm)
    except ValueError as exc:
        raise Refused(str(exc)) from None


def _thresholds(args, cfg: mm.MapConfig) -> mm.MapConfig:
    if getattr(args, "min_side_px", None) is not None:
        cfg = replace(cfg, min_side_px=float(args.min_side_px))
    if getattr(args, "max_angle", None) is not None:
        cfg = replace(cfg, max_view_angle_deg=float(args.max_angle))
    return cfg


def _build_config(args) -> mm.MapConfig:
    groups = [parse_group(g) for g in (args.group or [])]
    tags = _legacy_tags(args)
    if tags is not None:
        groups.append(tags)
    if not groups:
        groups = [mm.ROOM, mm.PLATFORM]
    try:
        return _thresholds(args, mm.MapConfig(groups=tuple(groups)))
    except ValueError as exc:
        raise Refused(str(exc)) from None


def _intrinsics(args, maps=None, optional: bool = False):
    """The camera for this run: `--camera`, else `--intrinsics`, else — for a
    command that reads a map — the intrinsics the map was built with, which is
    what makes a map from `--estimate-intrinsics` usable without a file."""
    if args.camera:
        try:
            v = [float(x) for x in args.camera.split(",")]
        except ValueError:
            raise Refused(f"--camera wants numbers, got {args.camera!r}") from None
        if len(v) not in (4, 9):
            raise Refused("--camera is fx,fy,cx,cy or fx,fy,cx,cy,k1,k2,p1,p2,k3")
        return mm.Intrinsics(v[0], v[1], v[2], v[3], tuple(v[4:]) or (0.0,) * 5), None
    if not args.intrinsics:
        for m in (maps or {}).values():
            k = m.summary.get("intrinsics")
            if k:
                size = m.summary.get("image_size")
                return (mm.Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"], tuple(k["dist"])),
                        tuple(size) if size else None)
        if optional:
            return None, None
        raise Refused("the camera's intrinsics are required: --intrinsics FILE.json or "
                      "--camera fx,fy,cx,cy,k1,k2,p1,p2,k3 (or, for build, "
                      "--estimate-intrinsics)")
    path = Path(args.intrinsics)
    if not path.is_file():
        raise Refused(f"no intrinsics file at {path}")
    try:
        return mm.load_intrinsics(path)
    except (KeyError, ValueError, TypeError) as exc:
        raise Refused(f"{path} is not an intrinsics file: {exc}") from None


def _detections(path) -> dict | None:
    """A detections file (`rig --save-detections`): what a set of images
    showed, kept without the images. None when `path` is not one."""
    path = Path(path)
    if not (path.is_file() and path.suffix.lower() == ".json"):
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"{path}: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != mm.DETECTIONS_SCHEMA:
        raise Refused(f"{path} is not a detections file")
    return doc


def _detect(folder, intr, size, cfg, every, out) -> list[mm.FrameObs]:
    folder = Path(folder)
    if not folder.exists():
        raise Refused(f"nothing at {folder}")
    doc = _detections(folder)
    if doc is not None:
        frames = mm.frames_from_json(doc, intr, cfg)[::max(1, int(every))]
        out(f"{len(frames)} images, as detected earlier ({folder.name})")
        for g in cfg.groups:
            n = [len(f.of(g.name)) for f in frames]
            out(f"  {g.name}: {sum(n)} usable sightings, {sum(v >= 2 for v in n)} images with "
                f"two or more landmarks, {sum(v >= 1 for v in n)} with any")
        return frames
    if not mm.list_images(folder):
        raise Refused(f"no images in {folder}")
    frames = mm.detect_folder(folder, intr, cfg, expect_size=size, every=every)
    wrong = [f for f in frames if any(i == -1 and "intrinsics" in why for i, why in f.dropped)]
    if wrong and len(wrong) == len(frames):
        raise Refused(f"every image is the wrong size for these intrinsics: "
                      f"{wrong[0].dropped[0][1]}")
    out(f"{len(frames)} images")
    for g in cfg.groups:
        n = [len(f.of(g.name)) for f in frames]
        out(f"  {g.name}: {sum(n)} usable sightings, {sum(v >= 2 for v in n)} images with "
            f"two or more landmarks, {sum(v >= 1 for v in n)} with any")
    return frames


def _load_maps(path, group: str | None = None) -> dict[str, mm.MarkerMap]:
    """The maps in a file — all of them, or the one named."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no map at {path}")
    try:
        maps = mm.load_maps(path)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise Refused(f"{path}: {exc}") from None
    if group is not None:
        if group not in maps:
            raise Refused(f"{path} has no group {group!r}; it holds {sorted(maps)}")
        return {group: maps[group]}
    return maps


def read_angles(path: str | Path) -> dict[str, float]:
    """Image name → table angle in degrees, from JSON `{name: deg}` or CSV
    `name,deg` lines (a header line is skipped)."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no angles file at {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return {Path(k).name: float(v) for k, v in json.loads(text).items()}
    out = {}
    for row in csv.reader(text.splitlines()):
        if len(row) < 2:
            continue
        try:
            out[Path(row[0].strip()).name] = float(row[1])
        except ValueError:
            continue
    return out


def read_pose_angles(path: str | Path) -> dict[str, tuple[float, float]]:
    """Image name -> (azimuth, elevation) in degrees as the rig's encoders
    reported them: JSON `{name: [az, el]}` or CSV `name,az,el` lines (a header
    line is skipped). Names are matched by file name alone, so two entries
    with the same file name in different folders are refused, not merged."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no angles file at {path}")
    text = path.read_text(encoding="utf-8")
    pairs: list[tuple[str, float, float]] = []
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                raise TypeError("the top level is not an object")
            pairs = [(Path(k).name, float(v[0]), float(v[1])) for k, v in data.items()]
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise Refused(f"{path}: expected {{name: [az, el]}} ({exc})") from None
    else:
        for row in csv.reader(text.splitlines()):
            if len(row) < 3:
                continue
            try:
                pairs.append((Path(row[0].strip()).name, float(row[1]), float(row[2])))
            except ValueError:
                continue                           # the header, or a line of something else
    if not pairs:
        raise Refused(f"{path}: no 'name,az,el' entries")
    out: dict[str, tuple[float, float]] = {}
    for name, az, el in pairs:
        if not (np.isfinite(az) and np.isfinite(el)):
            raise Refused(f"{path}: the angles for {name} are not numbers")
        if name in out:
            raise Refused(f"{path}: {name} is listed twice")
        out[name] = (az, el)
    return out


# ── commands ──────────────────────────────────────────────────────────────

def cmd_sheet(args, out) -> int:
    target = Path(args.out)
    kind = target.suffix.lower()
    if kind not in (".pdf", ".png"):
        raise Refused(f"--out must end in .pdf or .png, not {kind!r}")

    def quiet(spec):
        return args.quiet if args.quiet is not None else default_quiet(spec)

    jobs = []
    for text in args.group or []:
        spec = parse_group(text)
        jobs.append((spec, spec.keys(), quiet(spec)))
    if any(getattr(args, n) is not None for n in ("dict", "ids", "side")):
        # Bare tags, and here the ids may be any list: a sheet is not a group.
        ids = parse_ids(args.ids) if args.ids else list(mm.TAGS.ids())
        try:
            mm._dictionary(args.dict or mm.TAGS.dictionary)
            spec = mm.GroupSpec(name="tags", kind="tag",
                                dictionary=args.dict or mm.TAGS.dictionary,
                                id_first=ids[0], id_last=ids[-1],
                                marker_mm=float(args.side) if args.side else mm.TAGS.marker_mm)
        except ValueError as exc:
            raise Refused(str(exc)) from None
        jobs.append((spec, ids, quiet(spec)))
    if not jobs:
        jobs.append((mm.PLATFORM, mm.PLATFORM.keys(), quiet(mm.PLATFORM)))
    for spec, keys, _ in jobs:                      # every id must exist before a page is drawn
        for key in keys:
            for mid in spec.marker_ids(key):
                tag_bits(spec.dictionary, mid)
    if kind == ".pdf":
        n = write_sheet_pdf(target, jobs)
        out(f"{target}: {n} A4 page(s)")
    else:
        pages = render_sheet_pages(jobs, args.dpi)
        for i, page in enumerate(pages, 1):
            name = target if len(pages) == 1 else target.with_name(
                f"{target.stem}_p{i}{target.suffix}")
            write_png(name, page, args.dpi)
            out(f"{name}: page {i} of {len(pages)} at {args.dpi} dpi")
    for spec, keys, _ in jobs:
        if spec.kind == "tile":
            out(f"  {len(keys)} tiles {keys[0]}..{keys[-1]}: {spec.dictionary} ids "
                f"{spec.ids()[0]}-{spec.ids()[-1]}, squares {spec.square_mm:g} mm, marker "
                f"{spec.marker_mm:g} mm, tile {spec.squares[0] * spec.square_mm:g} mm")
        else:
            out(f"  {len(keys)} tags: {spec.dictionary} ids {keys[0]}-{keys[-1]}, "
                f"{spec.marker_mm:g} mm")
    out("Print at 100% / actual size. Measure the 100 mm bar and one marker side with a "
        "ruler; if they are not the stated size, give build the sizes you measured.")
    return 0


def _print_map(m: mm.MarkerMap, out) -> None:
    s = m.summary
    out(f"[{m.name}] map of {len(m.poses)} {'tiles' if m.spec.kind == 'tile' else 'tags'}, "
        f"frame = {m.frame}")
    out("     id  sightings  rms px   centre x        y        z  mm")
    for key in m.ids():
        c = m.poses[key][1]
        flag = "   SUSPECT: may have moved" if key in m.suspect else ""
        out(f"  {str(key):>5}  {m.observations.get(key, 0):9d}  {m.rms_px.get(key, 0.0):6.3f}  "
            f"{c[0]:9.2f} {c[1]:8.2f} {c[2]:8.2f}{flag}")
    out(f"  overall rms {s['rms_px']} px (median sighting {s['median_px']} px), "
        f"{s['frames_used']} of {s['frames_total']} images used, {s['points_used']} points "
        f"({s['chess_corners_used']} chessboard corners), "
        f"{s['tag_sightings_dropped_as_outliers']} sightings dropped as outliers")
    for why, n in s["rejected_by_reason"].items():
        out(f"  {n} image(s) not used: {why}")
    for why, n in s["tag_sightings_turned_away"].items():
        out(f"  {n} marker sighting(s) turned away: {why}")
    if s.get("tags_lost_to_outliers"):
        out(f"  NOT IN THE MAP (every sighting disagreed with the rest): "
            f"{s['tags_lost_to_outliers']}")
    if s.get("unconnected_tags"):
        out(f"  NOT IN THE MAP (never seen together with the main set): "
            f"{s['unconnected_tags']} - film a few frames that show them next to a mapped one")
    if m.suspect:
        out(f"  SUSPECT {m.suspect}: their residual is far above the others'. One may have "
            f"moved during the pass; re-stick and film again.")


def _print_camera(fit: mm.CameraFit, assumed_marker: float | None, out) -> None:
    i, sg = fit.intrinsics, fit.sigma
    if fit.estimated:
        out(f"camera, estimated with the map from {fit.frames} images, {fit.points} points "
            f"(rms {fit.rms_px:.3f} px in raw pixels):")
        if "fx" in sg:
            out(f"  focal length  {i.fx:10.2f} px   +-{sg['fx']:.2f}")
        if "fy_over_fx" in sg:
            out(f"  fy / fx       {i.fy / i.fx:10.5f}      +-{sg['fy_over_fx']:.5f}")
        if "cx" in sg:
            out(f"  principal pt  {i.cx:10.2f} {i.cy:10.2f} px   +-{sg['cx']:.2f} "
                f"+-{sg['cy']:.2f}")
        if "k1" in sg:
            out(f"  distortion    k1 {i.dist[0]:+.5f}  k2 {i.dist[1]:+.5f}   "
                f"+-{sg['k1']:.5f} +-{sg['k2']:.5f}")
        out("  (the +- are formal: corner noise only. They know nothing of a camera whose "
            "model changes from frame to frame.)")
    if fit.marker_mm is not None:
        out(f"marker side the data implies: {fit.marker_mm:.3f} mm +-{fit.marker_sigma_mm:.3f}"
            + (f" (assumed {assumed_marker:g})" if assumed_marker else "")
            + " - as the detector sees it, a little under a ruler's")
    if fit.aspect is not None:
        off = abs(fit.aspect - 1.0)
        verdict = ("stretched" if off > 3 * fit.aspect_sigma and off > 0.002
                   else "no stretch seen")
        out(f"tiles' y scale over x, as seen: {fit.aspect:.5f} "
            f"+-{fit.aspect_sigma:.5f} - {verdict}")


def _estimate(args) -> tuple[str, ...]:
    """What of the camera is unknown: nothing, or f, principal point, k1, k2 —
    and the pixel aspect too when asked."""
    if not args.estimate_intrinsics:
        if args.free_aspect:
            raise Refused("--free-aspect goes with --estimate-intrinsics")
        return ()
    return ("f", "a", "c", "k") if args.free_aspect else ("f", "c", "k")


def cmd_build(args, out) -> int:
    estimate = _estimate(args)
    intr, size = _intrinsics(args, optional=bool(estimate))
    cfg = _build_config(args)
    if args.reference is not None and len(cfg.groups) != 1:
        raise Refused("--reference picks one group's gauge landmark; with several groups "
                      "build them one at a time (--group NAME --reference KEY)")
    for g in cfg.groups:
        out("group " + g.describe())
    if intr is None:
        # No camera at all: detect under a stand-in, read a focal length off
        # the tilted landmarks, and start from that with the principal point
        # at the centre and no distortion.
        images = mm.list_images(args.photos) if Path(args.photos).exists() else []
        first = next((im for im in (cv2.imread(str(q), cv2.IMREAD_GRAYSCALE)
                                    for q in images[:5]) if im is not None), None)
        if first is None:
            raise Refused(f"no readable images in {args.photos}")
        h, w = first.shape[:2]
        rough = mm.Intrinsics(0.8 * max(w, h), 0.8 * max(w, h), w / 2.0, h / 2.0)
        frames = _detect(args.photos, rough, (w, h), cfg, args.every, out)
        f0 = args.guess_f or mm.guess_focal(frames)
        if f0 is None:
            raise Refused("could not read a focal length off the images (too few landmarks "
                          "seen at a tilt); give a starting value with --guess-f PIXELS")
        intr = mm.Intrinsics(f0, f0, w / 2.0, h / 2.0)
        out(f"no intrinsics given: starting from f = {f0:.0f} px"
            + ("" if args.guess_f else " (read off the tilted landmarks)")
            + f", principal point at the centre of {w}x{h}, no distortion")
        frames = mm.reproject_frames(frames, rough, intr, cfg)
    else:
        frames = _detect(args.photos, intr, size, cfg, args.every, out)
    blurred = mm.drop_blurred(frames, args.min_sharpness)
    if args.min_sharpness > 0:
        out(f"{blurred} image(s) dropped as blurred (sharpness under "
            f"{args.min_sharpness:g} of the median)")
    fit_marker = False if args.no_fit_marker else None
    fit = None
    assumed = {g.name: g.marker_mm for g in cfg.groups}
    if args.reference is not None:
        spec = cfg.groups[0]
        ref = int(args.reference) if spec.kind == "tag" and args.reference.isdigit() \
            else args.reference
        try:
            res, intr, frames, cfg, fit = mm.solve_group(frames, intr, cfg, estimate=estimate,
                                                         fit_marker=fit_marker, reference_id=ref)
            built, skipped = {spec.name: res}, {}
        except ValueError as exc:
            built, skipped = {}, {spec.name: str(exc)}
    else:
        built, skipped, intr, frames, cfg, fit = mm.solve_maps(
            frames, intr, cfg, estimate=estimate, fit_marker=fit_marker,
            calibrate_on=args.calibrate_on)
    for name, why in skipped.items():
        out(f"[{name}] no map: {why}")
    if not built:
        return 1
    report = {"groups": {}, "images": len(frames), "images_dropped_as_blurred": blurred}
    for name, res in built.items():
        m = res.map
        _print_map(m, out)
        got = m.summary.get("camera_fit")
        if got and got.get("marker_mm") is not None:
            out(f"  marker side fitted: {got['marker_mm']:.3f} mm +-{got['marker_sigma_mm']:.3f}"
                f" (assumed {assumed[name]:g}); a tile's scale rests on its "
                f"{m.spec.square_mm:g} mm squares")
        if got and got.get("print_aspect_y_over_x") is not None:
            a, sa = got["print_aspect_y_over_x"], got["print_aspect_sigma"]
            stretched = abs(a - 1) > 3 * sa and abs(a - 1) > 0.002
            out(f"  tiles' y scale over x, as seen: {a:.5f} +-{sa:.5f} - "
                + ("STRETCHED. A print stretched along one axis does this; so do "
                   "non-square pixels or a rolling shutter when every tile hangs the same "
                   "way up in the frame. Measure a tile both ways to tell."
                   if stretched else "no stretch seen"))
        dist = mm.centre_distances(m)
        if 1 < len(m.poses) <= 12:
            out("  distances between centres, mm:")
            ids = m.ids()
            out("        " + "".join(f"{str(k):>9}" for k in ids[1:]))
            for i, a_ in enumerate(ids[:-1]):
                out(f"  {str(a_):>6}" + " " * 9 * i
                    + "".join(f"{dist[(a_, b_)]:9.1f}" for b_ in ids[i + 1:]))
        entry = {"summary": m.summary,
                 "distances_mm": {f"{a_}-{b_}": round(v, 2) for (a_, b_), v in dist.items()}}
        if estimate or args.report:
            warps = mm.frame_warps(frames, m, intr, cfg)
            entry["frame_warps"] = warps
            out(f"  per-frame warp check ({warps['frames_tested']} images): "
                f"{warps['verdict']}"
                + (f" (excess median {warps['excess_median']}, 90% {warps['excess_p90']}; "
                   f"1 is noise)" if "excess_median" in warps else ""))
        report["groups"][name] = entry
    if fit is not None and fit.estimated:
        _print_camera(replace(fit, marker_mm=None, aspect=None), None, out)
        report["camera"] = fit.to_json()
    mm.save_maps(args.out, [res.map for res in built.values()])
    out(f"wrote {args.out} ({', '.join(built)})")
    if args.intrinsics_out:
        w, h = next((f.size for f in frames if f.size[0]), (0, 0))
        Path(args.intrinsics_out).write_text(json.dumps({
            "width": w, "height": h, "fx": intr.fx, "fy": intr.fy, "cx": intr.cx,
            "cy": intr.cy, "dist": [float(v) for v in intr.dist]}, indent=2), encoding="utf-8")
        out(f"wrote {args.intrinsics_out}")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        out(f"wrote {args.report}")
    if args.plot:
        target = Path(args.plot)
        for name, res in built.items():
            file = target if len(built) == 1 else target.with_name(
                f"{target.stem}_{name}{target.suffix}")
            plot_map(file, res.map)
            out(f"wrote {file}")
    return 0


def _read_image(path, size):
    path = Path(path)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
    if img is None:
        raise Refused(f"cannot read an image at {path}")
    if size is not None and (img.shape[1], img.shape[0]) != tuple(size):
        raise Refused(f"{path.name} is {img.shape[1]}x{img.shape[0]}, the intrinsics are "
                      f"for {size[0]}x{size[1]}")
    return path, img


def cmd_localize(args, out) -> int:
    maps = _load_maps(args.map, args.group)
    intr, size = _intrinsics(args, maps)
    cfg = _thresholds(args, mm.config_for(maps.values()))
    path, img = _read_image(args.image, size)
    frame = mm.detect_frame(img, intr, cfg, name=path.name)
    locs = {name: mm.localize(frame, m, intr, cfg) for name, m in maps.items()}
    found = any(loc is not None for loc in locs.values())
    if args.json:
        out(json.dumps({n: (None if loc is None else loc.to_json())
                        for n, loc in locs.items()}, indent=2))
        return 0 if found else 1
    for name, loc in locs.items():
        if loc is None:
            out(f"[{name}] no pose: none of this group's landmarks is usable in {path.name}")
            continue
        c = loc.camera_centre
        out(f"[{name}] {path.name}: {loc.n_tags} landmark(s), {loc.n_points} points, "
            f"rms {loc.rms_px:.3f} px")
        out(f"  camera centre in the map  {c[0]:9.2f} {c[1]:9.2f} {c[2]:9.2f} mm")
        out(f"  t (map->camera)           {loc.t[0]:9.2f} {loc.t[1]:9.2f} {loc.t[2]:9.2f} mm")
        for row in loc.R:
            out(f"  R (map->camera)           {row[0]:9.6f} {row[1]:9.6f} {row[2]:9.6f}")
        ratio = "none found" if np.isinf(loc.ambiguity_ratio) else f"{loc.ambiguity_ratio:.2f}"
        out(f"  quality: points span {loc.coverage * 100:.1f}% of the frame, position "
            f"+-{loc.sigma_pos_mm:.2f} mm, orientation +-{loc.sigma_rot_deg:.3f} deg, "
            f"second-pose ratio {ratio}")
        if loc.weak:
            out("  WEAK: " + "; ".join(loc.reasons))
    if frame.dropped:
        out(f"turned away: {frame.dropped}")
    return 0 if found else 1


def cmd_axis(args, out) -> int:
    maps = _load_maps(args.map)
    intr, size = _intrinsics(args, maps)
    # Which group turns, and what it turns against.
    turning = args.group or ("platform" if "platform" in maps else
                             next(iter(maps)) if len(maps) == 1 else None)
    if turning is None:
        raise Refused(f"say which group turns: --group, one of {sorted(maps)}")
    if turning not in maps:
        raise Refused(f"{args.map} has no group {turning!r}; it holds {sorted(maps)}")
    # The device stands on its own: a fixed camera and the turning group are
    # all the axis needs. A second, static group is used only when asked for.
    ref_name = args.reference or "none"
    reference = None
    if ref_name != "none":
        if ref_name not in maps or ref_name == turning:
            raise Refused(f"--reference must be another group of the map "
                          f"({sorted(set(maps) - {turning})}) or 'none'")
        reference = maps[ref_name]
    m = maps[turning]
    used = [m] + ([reference] if reference is not None else [])
    cfg = _thresholds(args, mm.config_for(used))
    out(f"turning group: {turning}; measured against: "
        f"{'the fixed camera' if reference is None else 'group ' + ref_name}")
    frames = _detect(args.photos, intr, size, cfg, args.every, out)
    angles = None
    if args.angles:
        angles = read_angles(args.angles)
    elif args.step_deg is not None:
        # The table turned by the step between consecutive PHOTOS, so every
        # Nth photo is N steps apart.
        angles = {f.name: i * args.step_deg * max(1, args.every) for i, f in enumerate(frames)}
    try:
        fit = mm.fit_axis(frames, m, intr, cfg, table_angles_deg=angles,
                          min_tags=args.min_landmarks, reference=reference)
    except ValueError as exc:
        out(f"no axis: {exc}")
        return 1
    d, o = fit.direction, fit.origin
    observer = "camera" if reference is None else ref_name
    out(f"axis from {len(fit.used)} images over {fit.span_deg:.0f} deg of turn "
        f"({len(fit.rejected)} rejected), mode {fit.mode}")
    out(f"  direction ({turning} frame)  {d[0]:9.6f} {d[1]:9.6f} {d[2]:9.6f}   "
        f"+-{fit.direction_sigma_deg:.4f} deg")
    out(f"  meets the landmark plane at {o[0]:9.3f} {o[1]:9.3f} {o[2]:9.3f} mm   "
        f"+-{fit.point_sigma_mm:.3f} mm across the axis")
    do, oo = fit.direction_observer, fit.origin_observer
    out(f"  in the {observer} frame: direction {do[0]:9.6f} {do[1]:9.6f} {do[2]:9.6f}, "
        f"through {oo[0]:9.3f} {oo[1]:9.3f} {oo[2]:9.3f} mm")
    out(f"  {observer} origin's circle round the axis: radius {fit.radius_mm:.2f} mm, "
        f"{fit.height_mm:.2f} mm above the landmark plane")
    out(f"  reprojection: {fit.rms_free_px:.3f} px solved freely per image, "
        f"{fit.rms_axis_px:.3f} px forced onto one axis")
    out(f"  per-image poses against the circle: radial rms {fit.radial_rms_mm:.3f} "
        f"(max {fit.radial_max_mm:.3f}) mm, along the axis rms {fit.axial_rms_mm:.3f} "
        f"(max {fit.axial_max_mm:.3f}) mm")
    if fit.table:
        t = fit.table
        out(f"  against the table's angles ({t['images']} images): sign {t['sign']:+d}, "
            f"rms {t['rms_deg']:.4f} deg, max {t['max_deg']:.4f} deg, "
            f"{t['measured_per_commanded']} measured deg per commanded deg")
    for w in fit.warnings:
        out(f"  WARNING: {w}")
    for r in fit.rejected:
        out(f"  rejected {r['name']}: {r['reason']}")
    if args.out:
        Path(args.out).write_text(json.dumps(fit.to_json(), indent=2), encoding="utf-8")
        out(f"wrote {args.out}")
    if args.map_out:
        moved = m.transformed(fit.R_axis, fit.t_axis, "axis")
        moved.axis = {k: v for k, v in fit.to_json().items()
                      if k not in ("angles_deg", "images_rejected")}
        # The other groups go along untouched, so the file is still the whole map.
        mm.save_maps(args.map_out, [moved if n == turning else other
                                    for n, other in maps.items()])
        out(f"wrote {args.map_out} (group {turning} with Z along the axis, origin where "
            f"the axis meets the landmark plane)")
    return 0


def cmd_check(args, out) -> int:
    maps = _load_maps(args.map, args.group)
    intr, size = _intrinsics(args, maps)
    cfg = _thresholds(args, mm.config_for(maps.values()))
    frames = _detect(args.photos, intr, size, cfg, args.every, out)
    checked, any_moved = 0, False
    for name, m in maps.items():
        moved, per_tag = mm.check_moved(frames, m, intr, cfg)
        if not per_tag:
            out(f"[{name}] nothing to check: no image shows three or more of its landmarks")
            continue
        checked += 1
        out(f"[{name}]    id  images  median px (predicted from the others)")
        for key in sorted(per_tag, key=mm._order):
            v = per_tag[key]
            out(f"  {str(key):>10}  {len(v):6d}  {float(np.median(v)):8.3f}")
        if not moved:
            out(f"[{name}] nothing stands out: the map still matches these images")
        for t in moved:
            any_moved = True
            where = ""
            if t.shift_mm is not None:
                where = (f"; it is now {t.shift_mm:.1f} mm and {t.rotation_deg:.1f} deg "
                         f"from the map")
            out(f"[{name}] MOVED: {t.id} - median {t.median_px:.1f} px against a bar of "
                f"{t.bar_px:.1f} px in {t.frac_over * 100:.0f}% of {t.sightings} images{where}")
    if any_moved:
        out("Rebuild the map, or take the landmark away, before trusting poses that use it.")
    return 1 if any_moved or not checked else 0


def cmd_rig(args, out) -> int:
    estimate = _estimate(args)
    intr, size = _intrinsics(args, optional=bool(estimate))
    if intr is None:
        raise Refused("the rig is not solved from a guessed camera: give --intrinsics or "
                      "--camera as the starting point (--estimate-intrinsics then refines it)")
    spec = parse_group(args.group)
    cfg = _thresholds(args, mm.MapConfig(groups=(spec,)))
    kept = _detections(args.photos) if Path(args.photos).is_file() else None
    if args.angles:
        angles, where = read_pose_angles(args.angles), args.angles
    elif kept is not None and isinstance(kept.get("angles"), dict):
        # A detections file of a run carries the run's angles.
        angles = {str(k): (float(v[0]), float(v[1])) for k, v in kept["angles"].items()}
        where = args.photos
    else:
        raise Refused("give --angles: the encoder angles of every image")
    out("group " + spec.describe())
    frames = _detect(args.photos, intr, size, cfg, args.every, out)
    known = sum(f.name in angles for f in frames)
    out(f"{known} of {len(frames)} images have encoder angles in {where}")
    if args.save_detections:
        doc = mm.frames_to_json(frames, intr)
        doc["angles"] = {f.name: list(angles[f.name]) for f in frames if f.name in angles}
        Path(args.save_detections).write_text(json.dumps(doc, separators=(",", ":")),
                                              encoding="utf-8")
        out(f"wrote {args.save_detections}")
    harmonics = True if args.harmonics else False if args.no_harmonics else "auto"
    try:
        cal = mm.calibrate_rig(frames, angles, intr, cfg, az_harmonics=harmonics,
                               estimate=estimate, holdout_every=args.holdout_every,
                               fit_marker=False if args.no_fit_marker else None)
    except ValueError as exc:
        out(f"no rig: {exc}")
        return 1
    m = cal.model
    out(f"rig solved from {cal.frames} images: {cal.rms_model_px:.3f} px with every pose "
        f"taken from its two angles, {cal.rms_rings_px:.3f} px with a camera mount per "
        f"elevation ring, {cal.rms_free_px:.3f} px with a free pose per image")
    out("  ring   images  fitted on   own mount   scatter at platform   under the model"
        "   (left out)")
    for ring, r in cal.rings.items():
        def px(v):
            return "      -" if v is None else f"{v:7.2f}"
        scatter = "     -" if r["scatter_mm"] is None else f"{r['scatter_mm']:6.2f}"
        out(f"  {ring:>4}  {r['photos']:7d}  {r['used']:9d}  {px(r['ring_px'])} px  "
            f"{scatter} mm            {px(r['model_px'])} px  {px(r['excluded_px'])} px")
    c = cal.camera_fit
    if c is not None and c.estimated:
        out(f"  camera                 fx {m.camera_fx:.1f} fy {m.camera_fy:.1f} "
            f"c ({m.camera_cx:.1f}, {m.camera_cy:.1f}) k1 {m.camera_distortion[0]:+.4f} "
            f"k2 {m.camera_distortion[1]:+.4f}"
            + (f"   ON ITS LIMIT: {', '.join(c.at_bound)}" if c.at_bound else ""))
    sg = cal.sigma
    out(f"  turntable axis cx      {m.turntable_axis[0]:9.3f} mm"
        + (f"   +-{sg['turntable_cx_mm']:.3f}" if "turntable_cx_mm" in sg else "   (not fitted)"))
    tilt = np.degrees(m.rocker_correction["rvec"][0]) if m.rocker_correction else 0.0
    out(f"  elevation axis tilt    {tilt:9.4f} deg"
        + (f"  +-{sg['rocker_tilt_deg']:.4f}" if "rocker_tilt_deg" in sg else "  (not fitted)"))
    out(f"  EL encoder scale       {m.el_encoder_scale or 1.0:9.5f}"
        + (f"      +-{sg['el_encoder_scale']:.5f}" if "el_encoder_scale" in sg
           else "      (not fitted)"))
    if m.az_encoder_correction:
        h = m.az_encoder_correction
        out(f"  AZ encoder harmonics   1st {np.hypot(h[0], h[1]):.3f} deg, 2nd "
            f"{np.hypot(h[2], h[3]):.3f} deg")
    else:
        out("  AZ encoder harmonics   none carried")
    if m.arm_correction:
        out("  the arm beside its hinge, by elevation: turn deg / shift mm (x out along the "
            "arm, y along the elevation axis, z up)")
        for el, rot, shift in zip(*(m.arm_correction[k] for k in ("el_deg", "rot_deg",
                                                                  "shift_mm"))):
            out(f"    {el:6.2f}    " + " ".join(f"{v:+7.3f}" for v in rot) + "  / "
                + " ".join(f"{v:+7.3f}" for v in shift))
    else:
        out("  arm correction         none carried: the arm moves as one hinge")
    x = m.calib_extrinsic["t"]
    out(f"  camera on the arm (X)  t = {x[0]:.2f} {x[1]:.2f} {x[2]:.2f} mm")
    if cal.holdout:
        o = cal.holdout["overall"]
        out(f"prediction on {o['n']} images held out of the fit (every "
            f"{cal.holdout['held_out_every']}th): position {o['pos_rms_mm']:.3f} mm rms "
            f"({o['pos_max_mm']:.3f} max), orientation {o['rot_rms_deg']:.4f} deg rms "
            f"({o['rot_max_deg']:.4f} max), reprojection {o['reproj_px']:.3f} px; at the "
            f"platform {o['object_rms_mm']:.3f} mm, one platform radius above it "
            f"{o['lifted_rms_mm']:.3f} mm")
        for ring, r in cal.holdout["rings"].items():
            out(f"  elevation {ring:>3} deg: {r['n']} images, {r['pos_rms_mm']:.3f} mm, "
                f"{r['rot_rms_deg']:.4f} deg, {r['reproj_px']:.3f} px")
        out("what each term buys (held-out prediction as terms are added):")
        labels = [" + ".join(row["terms"]) or "mount and map placement only" for row in cal.ladder]
        width = max(map(len, labels))
        for label, row in zip(labels, cal.ladder):
            out(f"  {label:<{width}} {row['pos_rms_mm']:8.3f} mm  {row['rot_rms_deg']:8.4f} deg  "
                f"{row['reproj_px']:7.3f} px")
    if cal.conditioning:
        free, rig = cal.conditioning["free_poses"], cal.conditioning["rig"]
        out("camera, formal +- with a free pose per image / with a camera mount per ring "
            "(where it was solved):")
        for key, unit in (("fx", "px"), ("cx", "px"), ("cy", "px"), ("fy_over_fx", ""),
                          ("k1", ""), ("k2", "")):
            if key in free and key in rig:
                out(f"  {key:<11} {free[key]:.4g} / {rig[key]:.4g} {unit}"
                    + (f"   (ratio {rig[key] / free[key]:.2f})" if free[key] > 0 else ""))
    if cal.frame_warps and "excess_median" in cal.frame_warps:
        w = cal.frame_warps
        out(f"per-frame warp check ({w['frames_tested']} images): {w['verdict']} "
            f"(excess median {w['excess_median']}, 90% {w['excess_p90']}; 1 is noise)")
    again = cal.repeatability
    if again:
        out(f"{len(again['stops'])} stops photographed twice - each repeat against its first "
            "visit (at the platform; camera position, rotation; of it about the elevation "
            "axis / across it):")
        for s in again["stops"]:
            out(f"  {s['image']} after {s['first']} (elevation {s['ring']}): "
                f"{s['object_mm']:.2f} mm; {s['pos_mm']:.2f} mm, {s['rot_deg']:.3f} deg; "
                f"{s['about_elevation_axis_deg']:+.3f} / {s['across_deg']:.3f} deg")
        for ring, r in again["rings"].items():
            out(f"  elevation {ring:>3} deg: {r['object_rms_mm']:.2f} mm at the platform over "
                f"{r['n']} repeat(s), against {r['ring_scatter_mm']} mm between stops of the "
                "ring" + ("  - DOES NOT REPEAT" if r["moved"] else ""))
    for w in cal.warnings:
        out(f"  WARNING: {w}")
    if cal.accepted:
        out("ACCEPTED: the result passes the gate")
    else:
        out("NOT ACCEPTED - do not use this model:")
        for why in cal.acceptance["reasons"]:
            out(f"  {why}")
    Path(args.out).write_text(json.dumps(cal.to_json(), indent=2), encoding="utf-8")
    out(f"wrote {args.out}")
    if args.map_out:
        mm.save_maps(args.map_out, [cal.map])
        out(f"wrote {args.map_out}")
    return 0 if cal.accepted else 1


def _load_rig(path) -> mm.RigModel:
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no rig model at {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a rig model")
        model = mm.RigModel.from_json(data.get("model", data))
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(f"{path}: {exc}") from None
    if data.get("accepted") is False:
        why = "; ".join((data.get("acceptance") or {}).get("reasons", [])) or "no reason kept"
        raise Refused(f"{path} holds a rig the solve did not accept ({why}); its poses "
                      "would be wrong")
    return model


def cmd_predict(args, out) -> int:
    m = _load_rig(args.rig)
    R, t = m.camera_from_map(args.az, args.el)
    c = -R.T @ t
    if args.json:
        out(json.dumps({"az_deg": args.az, "el_deg": args.el, "group": m.group,
                        "R_map_to_camera": [[round(float(v), 8) for v in r] for r in R],
                        "t_map_to_camera_mm": [round(float(v), 4) for v in t],
                        "camera_centre_mm": [round(float(v), 4) for v in c],
                        "T_world_from_camera": [[round(float(v), 8) for v in r]
                                                for r in m.world_from_camera(args.az, args.el)]},
                       indent=2))
        return 0
    out(f"az {args.az:g}, el {args.el:g}: camera pose in the {m.group} map, from the angles "
        f"alone")
    out(f"  camera centre in the map  {c[0]:9.2f} {c[1]:9.2f} {c[2]:9.2f} mm")
    out(f"  t (map->camera)           {t[0]:9.2f} {t[1]:9.2f} {t[2]:9.2f} mm")
    for row in R:
        out(f"  R (map->camera)           {row[0]:9.6f} {row[1]:9.6f} {row[2]:9.6f}")
    return 0


# ── entry point ───────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orbiter-markermap",
        description="Maps of loose ArUco landmarks (bare tags or ChArUco tiles) in rigid "
                    "groups: print, build, localise, find the turntable axis.")
    sub = p.add_subparsers(dest="command", required=True)
    d = mm.MapConfig()
    t = mm.TAGS
    group_help = ("a group: a built-in name (" + ", ".join(PRESETS) + "), or "
                  "name:tile:dict:ids:square[:marker[:prefix]], or name:tag:dict:ids:side; "
                  "repeatable")

    def bare_tags(sp):
        sp.add_argument("--dict", default=None,
                        help=f"bare tags: ArUco dictionary (default {t.dictionary})")
        sp.add_argument("--ids", default=None,
                        help=f"bare tags: ids, e.g. 70-99 (default {t.id_first}-{t.id_last})")
        sp.add_argument("--side", type=float, default=None,
                        help=f"bare tags: side in mm as measured on the print "
                             f"(default {t.marker_mm:g})")

    def camera(sp):
        sp.add_argument("--intrinsics", help="JSON with fx, fy, cx, cy, dist "
                                             "(and width, height)")
        sp.add_argument("--camera", help="fx,fy,cx,cy[,k1,k2,p1,p2,k3] instead of a file")
        sp.add_argument("--min-side-px", type=float, default=None,
                        help=f"drop markers smaller than this (default {d.min_side_px:g})")
        sp.add_argument("--max-angle", type=float, default=None,
                        help=f"drop landmarks seen flatter than this many degrees off "
                             f"their normal (default {d.max_view_angle_deg:g})")
        sp.add_argument("--every", type=int, default=1, help="use every Nth image")

    sp = sub.add_parser("sheet", help="write a printable A4 sheet of landmarks")
    sp.add_argument("--group", action="append",
                    help=group_help + " (default: platform)")
    bare_tags(sp)
    sp.add_argument("--out", required=True, help="x.pdf (vector, preferred) or x.png")
    sp.add_argument("--dpi", type=int, default=300, help="PNG only (default 300)")
    sp.add_argument("--quiet", type=float, default=None,
                    help="white margin kept round each landmark, mm (default 10 for bare "
                         "tags, 5 for tiles)")
    sp.set_defaults(func=cmd_sheet)

    sp = sub.add_parser("build", help="solve every group's map from a folder of photos")
    sp.add_argument("photos", help="folder of images that show landmarks together")
    sp.add_argument("--group", action="append",
                    help=group_help + " (default: room and platform)")
    bare_tags(sp)
    camera(sp)
    sp.add_argument("--out", default="map.json")
    sp.add_argument("--reference", default=None,
                    help="landmark whose frame becomes the map frame, when one group is "
                         "built (default: the most seen)")
    sp.add_argument("--estimate-intrinsics", action="store_true",
                    help="the camera is not calibrated: estimate focal length, principal "
                         "point and k1, k2 together with the map, starting from "
                         "--intrinsics/--camera if given, else from the images")
    sp.add_argument("--free-aspect", action="store_true",
                    help="with --estimate-intrinsics: fy/fx is an unknown too (separate "
                         "focal lengths for the two image axes)")
    sp.add_argument("--guess-f", type=float, default=None,
                    help="with --estimate-intrinsics and no intrinsics: the focal length "
                         "to start from, pixels (default: read off the tilted landmarks)")
    sp.add_argument("--calibrate-on", default=None,
                    help="with --estimate-intrinsics: the group to estimate the camera on "
                         "(default: the one with the most points)")
    sp.add_argument("--no-fit-marker", action="store_true",
                    help="tiles: trust the stated marker side instead of fitting it to "
                         "the chessboard corners")
    sp.add_argument("--min-sharpness", type=float, default=0.0,
                    help="drop images whose marker sharpness is under this fraction of "
                         "the median image's, e.g. 0.5 (default 0: keep all)")
    sp.add_argument("--intrinsics-out", help="write the intrinsics the map ended up with")
    sp.add_argument("--report", help="write a JSON report: summaries, distances, warp check")
    sp.add_argument("--plot", help="write a PNG with two flat views of each map")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("localize", help="camera pose of one image against the map")
    sp.add_argument("map")
    sp.add_argument("image")
    sp.add_argument("--group", default=None, help="only this group of the map")
    camera(sp)
    sp.add_argument("--json", action="store_true", help="print the result as JSON")
    sp.set_defaults(func=cmd_localize)

    sp = sub.add_parser("axis", help="turntable axis from a group that turns")
    sp.add_argument("map")
    sp.add_argument("photos", help="images taken while the platform turned, in name order")
    sp.add_argument("--group", default=None,
                    help="the group that turns (default: platform, or the map's only group)")
    sp.add_argument("--reference", default=None,
                    help="optional: a group that stays put and is seen in the same images, "
                         "for a camera that moved during the turn. Default: none - the "
                         "camera is taken to stand still, which is all the Orbiter needs")
    camera(sp)
    sp.add_argument("--angles", help="table angle per image: JSON {name: deg} or CSV name,deg")
    sp.add_argument("--step-deg", type=float, default=None,
                    help="instead of --angles: the table turned this much between photos")
    sp.add_argument("--min-landmarks", type=int, default=2,
                    help="landmarks of the turning group an image must show (default 2)")
    sp.add_argument("--out", help="write the fit as JSON")
    sp.add_argument("--map-out", help="write the map with the turning group in the axis frame")
    sp.set_defaults(func=cmd_axis)

    sp = sub.add_parser("rig", help="solve the machine (axes, mount, encoder terms) with "
                                    "the tile map, from photos with encoder angles")
    sp.add_argument("photos", help="images of the EMPTY platform from many arm/table poses, "
                                   "or a detections file written by --save-detections")
    sp.add_argument("--angles",
                    help="encoder angles per image: CSV name,az,el or JSON {name: [az, el]} "
                         "(a detections file of a run carries its own)")
    sp.add_argument("--save-detections",
                    help="keep what the images showed (and the angles) in this file: the "
                         "run can then be solved again without its images")
    sp.add_argument("--group", default="platform", help="the group on the platform")
    camera(sp)
    sp.add_argument("--estimate-intrinsics", action="store_true",
                    help="refine f, principal point, k1, k2 in the same solve")
    sp.add_argument("--free-aspect", action="store_true",
                    help="with --estimate-intrinsics: fy/fx is an unknown too")
    sp.add_argument("--harmonics", action="store_true",
                    help="carry the AZ encoder harmonics whatever the held-out views say")
    sp.add_argument("--no-harmonics", action="store_true", help="never carry them")
    sp.add_argument("--no-fit-marker", action="store_true",
                    help="trust the stated marker side instead of fitting it")
    sp.add_argument("--holdout-every", type=int, default=4,
                    help="hold every Nth image out to test the prediction (default 4)")
    sp.add_argument("--out", default="rig.json", help="the machine model and its report")
    sp.add_argument("--map-out", help="the tile map as solved together with the machine")
    sp.set_defaults(func=cmd_rig)

    sp = sub.add_parser("predict", help="camera pose from the two encoder angles alone")
    sp.add_argument("rig", help="rig.json from the rig command")
    sp.add_argument("--az", type=float, required=True, help="table azimuth, degrees")
    sp.add_argument("--el", type=float, required=True, help="arm elevation, degrees")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("check", help="has a landmark moved since the map was built?")
    sp.add_argument("map")
    sp.add_argument("photos")
    sp.add_argument("--group", default=None, help="only this group of the map")
    camera(sp)
    sp.set_defaults(func=cmd_check)
    return p


def main(argv: Sequence[str] | None = None, out=None) -> int:
    out = out or (lambda line: print(line, flush=True))
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args, out))
    except Refused as exc:
        print(f"orbiter-markermap: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
