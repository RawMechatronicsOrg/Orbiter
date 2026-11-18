"""Laser cloud + COLMAP cloud -> one oriented cloud for Poisson.

The two clouds of a scan with sweeps see different things well. The laser
measures smooth matte panels where PatchMatch finds no texture (the
2026-11-16 shells and the telephone chassis came out as holes there), with
about 0.5-1 mm of noise and no colour. COLMAP measures texture and edges and
reaches what the laser line never lit — the laser returned almost nothing
from black lacquer and glass. Both are in the calibration run's map frame.

So the merge keeps the laser points over the object and only the COLMAP
points that have no laser point near them (`near`, 1 mm): where both
measured, the laser wins; where only one did, it fills in. Poisson then sees
one surface instead of two slightly offset sheets.

**Thinning.** A sweep measures the same patch many times over (3600 profiles
a ring, five rings); the cloud is first averaged into voxels (0.25 mm),
which also averages the laser's noise down.

**Normals.** Poisson needs them oriented. COLMAP's fused cloud carries its
own. A laser point's normal is the plane of its neighbourhood, and that
neighbourhood has to be several times wider than the noise, or the plane is
the noise: 16 neighbours among 0.25 mm voxels span 0.4 mm, under the laser's
0.5 mm, and gave a median error of 52 deg on a test cylinder. So the normals
are fitted on a coarser copy of the cloud (1.5 mm voxels, 48 neighbours,
about a centimetre across: on the test cylinder with 0.5 mm of noise, median
2.6 deg, none flipped), each fine point takes the normal of the coarse point
nearest to it, and is turned to face the camera that saw it — the one
direction known to be outside the surface. That smooths sharp edges; the
mesh stage fits its own normals at 1.5 mm and takes only their side from
these.

**Over the object.** The laser sees everything the line crosses — tiles, the
rim, a stray reflection — while COLMAP's object cloud was cut to the object
by its masks. `footprint_mask` keeps the laser points above the tiles inside
the object's outline.

Output: a binary PLY with x, y, z, nx, ny, nz, red, green, blue — the layout
of COLMAP's fused cloud, so the mesh stage reads it as it reads that one.
Laser points take the colour `LASER_RGB` until the texture is baked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LASER_RGB = (200, 60, 60)


def voxel_mean(xyz: np.ndarray, cams: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average points (and their camera centres) per voxel; also the count.
    The voxel index triplets are compared as rows, not packed into one
    integer, so a stray point kilometres away cannot overflow a key."""
    xyz = np.asarray(xyz, np.float32)
    cams = np.asarray(cams, np.float32)
    if voxel <= 0 or len(xyz) == 0:
        return xyz, cams, np.ones(len(xyz), np.int32)
    q = np.floor(xyz / voxel).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    out = np.zeros((len(cnt), 3))
    oc = np.zeros((len(cnt), 3))
    np.add.at(out, inv, xyz)
    np.add.at(oc, inv, cams)
    return (out / cnt[:, None]).astype(np.float32), (oc / cnt[:, None]).astype(np.float32), cnt.astype(np.int32)


def _pca_normals(P: np.ndarray, k: int, chunk: int = 400_000) -> np.ndarray:
    tree = cKDTree(P)
    k = min(k, len(P))
    out = np.zeros((len(P), 3))
    for i in range(0, len(P), chunk):
        _, idx = tree.query(P[i:i + chunk], k=k, workers=-1)
        nb = P[idx]
        nb = nb - nb.mean(axis=1, keepdims=True)
        _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
        out[i:i + chunk] = vec[:, :, 0]
    return out


def normals_toward(xyz: np.ndarray, cams: np.ndarray, coarse: float = 1.5, k: int = 48) -> np.ndarray:
    """Normals from the plane of a neighbourhood several times wider than the
    laser's noise (see the module notes), each turned towards its camera."""
    xyz = np.asarray(xyz, np.float64)
    if len(xyz) < 3:
        return np.zeros((len(xyz), 3), np.float32)
    cx, _, _ = voxel_mean(xyz, np.zeros_like(xyz), coarse)
    cx = cx.astype(np.float64)
    if len(cx) < 3:
        cx = xyz
    cn = _pca_normals(cx, k)
    _, nearest = cKDTree(cx).query(xyz, k=1, workers=-1)
    n = cn[nearest]
    flip = np.einsum("ni,ni->n", n, np.asarray(cams, np.float64) - xyz) < 0
    n[flip] = -n[flip]
    return n.astype(np.float32)


def _axis_frame(axis_dir):
    u = np.asarray(axis_dir, np.float64)
    u = u / np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return u, e1, np.cross(u, e1)


def height_above_tiles(xyz: np.ndarray, axis_point, axis_dir, tile_t: np.ndarray, tile_n: np.ndarray) -> np.ndarray:
    """Height of each point along the turntable axis above the plane of the
    tile nearest to it (seen along the axis). Not one table height: the tiles
    sit several millimetres apart in height and up to 4.4 deg tilted (run
    20261116-025420)."""
    u, e1, e2 = _axis_frame(axis_dir)
    P = np.asarray(xyz, np.float64)
    tc = np.asarray(tile_t, np.float64)
    tn = np.asarray(tile_n, np.float64)
    tn = tn * np.sign(tn @ u)[:, None]                           # every tile normal up the axis
    rel_t = tc - axis_point
    t2 = np.column_stack([rel_t @ e1, rel_t @ e2])
    rel = P - axis_point
    _, which = cKDTree(t2).query(np.column_stack([rel @ e1, rel @ e2]), k=1, workers=-1)
    n, c = tn[which], tc[which]
    return np.einsum("ni,ni->n", n, P - c) / (n @ u)


def footprint_mask(xyz: np.ndarray, ref_xyz: np.ndarray, axis_point, axis_dir,
                   tile_t: np.ndarray, tile_n: np.ndarray, pad: float = 3.0, min_h: float = 1.5,
                   cell: float = 1.0) -> np.ndarray:
    """Which of `xyz` lie over the object: above their nearest tile by
    `min_h`, inside the object's outline seen along the turntable axis (from
    `ref_xyz`, the COLMAP cloud fused with the object masks), grown by `pad`,
    holes filled, and no higher than the object plus `pad`.

    Poisson fed the tiles and the rim builds them too: on 2026-11-16
    shell_inside the area went from 78 000 to 118 000 mm2 without this."""
    from scipy import ndimage

    u, e1, e2 = _axis_frame(axis_dir)
    ap = np.asarray(axis_point, np.float64)

    def plane2(P):
        rel = np.asarray(P, np.float64) - ap
        return rel @ e1, rel @ e2

    rh = height_above_tiles(ref_xyz, ap, u, tile_t, tile_n)
    body = rh > min_h
    if not np.any(body):
        return np.zeros(len(xyz), bool)
    ra, rb = plane2(np.asarray(ref_xyz)[body])
    a0, b0 = ra.min() - 2 * pad, rb.min() - 2 * pad
    na = int(np.ceil((ra.max() + 2 * pad - a0) / cell)) + 1
    nb = int(np.ceil((rb.max() + 2 * pad - b0) / cell)) + 1
    grid = np.zeros((na, nb), bool)
    grid[((ra - a0) / cell).astype(int), ((rb - b0) / cell).astype(int)] = True
    r = max(1, int(round(pad / cell)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    grid = ndimage.binary_fill_holes(ndimage.binary_dilation(grid, structure=(xx * xx + yy * yy) <= r * r))
    a, b = plane2(xyz)
    h = height_above_tiles(xyz, ap, u, tile_t, tile_n)
    with np.errstate(invalid="ignore"):
        ia, ib = np.floor((a - a0) / cell), np.floor((b - b0) / cell)
    inside = np.isfinite(ia) & np.isfinite(ib) & (ia >= 0) & (ia < na) & (ib >= 0) & (ib < nb)
    out = np.zeros(len(xyz), bool)
    out[inside] = grid[ia[inside].astype(np.int64), ib[inside].astype(np.int64)]
    return out & (h > min_h) & (h < rh[body].max() + pad)


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
              "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
              "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


def read_ply(path: Path) -> dict[str, np.ndarray]:
    """A binary little-endian PLY's vertex properties by name. Elements
    before `vertex` are skipped when their records have a fixed size; a list
    property before or in `vertex` cannot be skipped and is refused."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header")
            head += line
        lines = head.decode("ascii", "replace").splitlines()
        if "format binary_little_endian 1.0" not in lines:
            raise ValueError(f"{path}: only binary little-endian PLY is read")
        elements: list[tuple[str, int, list]] = []
        for l in lines:
            parts = l.split()
            if parts[:1] == ["element"]:
                elements.append((parts[1], int(parts[2]), []))
            elif parts[:1] == ["property"]:
                if not elements:
                    raise ValueError(f"{path}: a property before any element")
                if parts[1] == "list":
                    elements[-1][2].append(None)
                    continue
                if parts[1] not in _PLY_TYPES:
                    raise ValueError(f"{path}: property type {parts[1]!r} is not read")
                elements[-1][2].append((parts[2], _PLY_TYPES[parts[1]]))
        for name, count, props in elements:
            if any(p is None for p in props):
                raise ValueError(f"{path}: element {name!r} has a list property; cannot read past it")
            dt = np.dtype(props)
            if name == "vertex":
                rec = np.fromfile(f, dtype=dt, count=count)
                return {n: rec[n] for n, _ in props}
            f.seek(dt.itemsize * count, 1)
    raise ValueError(f"{path}: no vertex element")


def write_ply(path: Path, xyz: np.ndarray, nrm: np.ndarray, rgb: np.ndarray) -> None:
    rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = np.asarray(xyz).T
    rec["nx"], rec["ny"], rec["nz"] = np.asarray(nrm).T
    rec["red"], rec["green"], rec["blue"] = np.asarray(rgb).T
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        rec.tofile(f)


def merge(laser_xyz: np.ndarray, laser_cams: np.ndarray, colmap: dict[str, np.ndarray] | None,
          voxel: float = 0.25, near: float = 1.0, keep=None) -> dict:
    """The merged cloud and its counts. `keep`, if given, is called with the
    laser voxels and returns which of them go in (`footprint_mask`) — on the
    voxels, not the raw points, so it runs on a fraction of them."""
    lx, lc, _ = voxel_mean(laser_xyz, laser_cams, voxel)
    out = {"laser_in": int(len(laser_xyz)), "laser_voxels": int(len(lx)), "colmap_in": 0, "colmap_kept": 0}
    if keep is not None and len(lx):
        m = keep(lx)
        lx, lc = lx[m], lc[m]
        out["laser_over_object"] = int(len(lx))
    ln = normals_toward(lx, lc)
    lrgb = np.tile(np.array(LASER_RGB, np.uint8), (len(lx), 1))
    xyz, nrm, rgb = [lx], [ln], [lrgb]
    if colmap is not None and len(colmap["x"]):
        cx = np.stack([colmap["x"], colmap["y"], colmap["z"]], 1).astype(np.float32)
        cn = np.stack([colmap["nx"], colmap["ny"], colmap["nz"]], 1).astype(np.float32)
        cr = np.stack([colmap["red"], colmap["green"], colmap["blue"]], 1).astype(np.uint8)
        out["colmap_in"] = int(len(cx))
        if len(lx):
            d, _ = cKDTree(lx).query(cx, k=1, workers=-1)
            ok = d > near
        else:
            ok = np.ones(len(cx), bool)
        out["colmap_kept"] = int(ok.sum())
        xyz.append(cx[ok]); nrm.append(cn[ok]); rgb.append(cr[ok])
    out["xyz"], out["nrm"], out["rgb"] = np.concatenate(xyz), np.concatenate(nrm), np.concatenate(rgb)
    return out
