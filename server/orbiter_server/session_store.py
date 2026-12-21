"""Phone sessions on disk — the storage half of the host API (routes/host.py).

A phone scans on its own, keeps the session on its own storage, and uploads
it here in the background, one photograph at a time. What lands is a session
directory in the format the native reader already loads
(`orbiter.native.photo_session.v1`, see native/orbiter_native/photos.py and
views.py::load_session):

    {storage_dir}/sessions/<session_id>/
        session.json            the phone's own bytes
        photos.jsonl            one row per photograph, appended as it arrives
        photos/<side>_<NNNN>.jpg
        laser.ply, scan.ply     point-cloud snapshots, replaced whole
        sweep/                  a laser sweep's video chunks and rig logs
                                (docs/SWEEP.md), the phone's own bytes
        finished.json           written by `finish`; its presence seals the session

This is NOT the server's own scan format (storage.py: scans/<id>/manifest.json
plus the captures/ pool) and shares nothing with it but the atomic rename.

Three rules shape everything here.

**Every call can be repeated.** The phone uploads over a link that drops, so
it re-sends whatever it did not get an answer for. Sending the same thing
twice is a success that changes nothing; sending something different under a
name already taken is a `Conflict`, never an overwrite.

**A photograph is written before its row.** The JPEG goes to a temp file and
is renamed into `photos/`; only then is the row appended. A crash can leave a
file the manifest does not mention — which a reconstruction ignores, and the
re-send repairs — and never a row whose file is missing.

**Nothing from the network names a path.** A session id, a photo name and a
sweep file name are matched whole against a strict pattern and a cloud name
against a whitelist, so no request can reach outside `{storage_dir}/sessions/`.

Rows are stored as the phone wrote them: every key and value is kept, in
order, and unknown fields are not read, not validated and not dropped. Only
the formatting is normalised, to the one compact ASCII line per row the
native writer itself produces.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import logging
import math
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import storage
from config import settings

log = logging.getLogger("orbiter.host")

#: The only `session.json` schema taken in. Mirrors
#: native/orbiter_native/photos.py::SCHEMA — the server does not import native.
SCHEMA = "orbiter.native.photo_session.v1"
FINISHED_SCHEMA = "orbiter.host.finished.v1"

SESSION_JSON = "session.json"
MANIFEST = "photos.jsonl"
PHOTOS_DIR = "photos"
FINISHED_JSON = "finished.json"
#: The point clouds a session may carry. Snapshots: each upload replaces the last.
CLOUDS = ("laser.ply", "scan.ply")
SWEEP_DIR = "sweep"

#: Lowercase letters, digits, `_` and `-`. No dot and no separator, so an id
#: can only ever name a direct child of the sessions directory; no uppercase,
#: so two ids are never one directory on a filesystem that ignores case.
_SESSION_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
#: `photos/left_0001.jpg` — photos.py::photo_name, the one shape a row's
#: `file` may take.
_PHOTO_FILE = re.compile(r"photos/((left|right)_([0-9]{4,6})\.jpg)")
#: The files of a sweep (docs/SWEEP.md): `video_0001.mp4` and its frame
#: sidecar `video_0001.json`, the rig log segment `rig_0001.jsonl`, and
#: `run.json`. The number is written the one way `f"{n:04d}"` writes it, at
#: most six digits, so one chunk has exactly one name.
_SWEEP_NUMBER = r"(?:[0-9]{4}|[1-9][0-9]{4,5})"
_SWEEP_FILE = re.compile(
    rf"video_{_SWEEP_NUMBER}\.(?:mp4|json)|rig_{_SWEEP_NUMBER}\.jsonl|run\.json")
#: The files a capture node's recording may list (docs/SWEEP.md, "Capture
#: node: recording"): those of a sweep, the clock log of a node that leaves
#: the rig's samples to the server (`clock_0001.jsonl`), and the inertial
#: samples a node records when asked (`imu_0001.bin`) — every one is fetched
#: and freed on the node, none left behind.
_NODE_FILE = re.compile(
    rf"{_SWEEP_FILE.pattern}|clock_{_SWEEP_NUMBER}\.jsonl|imu_{_SWEEP_NUMBER}\.bin")
#: Names Windows resolves to a device instead of a directory.
_RESERVED = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{port}{i}" for port in ("COM", "LPT") for i in range(1, 10)])

_JPEG_MAGIC = b"\xff\xd8\xff"
_PLY_MAGIC = (b"ply\n", b"ply\r\n")
#: An MP4 opens with its `ftyp` box: four bytes of size, then the type.
_MP4_MAGIC = b"ftyp"

#: Uploads in flight live in the session directory under this prefix, where no
#: reader looks, and are renamed into place when whole.
_TEMP_PREFIX = ".upload-"
#: `finish` clears away only uploads untouched for this long. An upload in
#: flight writes its temp file with every piece of body; Linux, unlike
#: Windows, lets a file that is open be deleted, so a fresh one is left alone.
_STALE_UPLOAD_S = 600

#: One mutation at a time. Requests for one session overlap whenever the phone
#: retries a call the host is still finishing, and check-then-write on
#: `photos.jsonl` must not interleave. One lock for all sessions: the work
#: under it is a rename and a short append.
_lock = threading.Lock()


class Refused(ValueError):
    """The request is not something this store takes (HTTP 400)."""


class NotFound(LookupError):
    """No such session, or no such photograph in it (HTTP 404)."""


class Conflict(Exception):
    """The request disagrees with what is already stored (HTTP 409)."""


# ── names ────────────────────────────────────────────────────────────────


def _session_dir(session_id: Any) -> Path:
    if (not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id)
            or session_id.upper() in _RESERVED):
        raise Refused(
            f"invalid session id {session_id!r}: 1-64 of a-z 0-9 _ -, "
            "starting with a letter or digit")
    return settings.sessions_dir / session_id


def _existing(session_id: str) -> Path:
    sdir = _session_dir(session_id)
    if not (sdir / SESSION_JSON).is_file():
        raise NotFound(f"session {session_id} not found")
    return sdir


def _photo_name(row: dict[str, Any]) -> str:
    """The basename a row's photograph is stored under, taken from the row's
    own `file` — and refused unless `side` and `n` say the same thing, so one
    photograph has exactly one name."""
    file = row.get("file")
    match = _PHOTO_FILE.fullmatch(file) if isinstance(file, str) else None
    if match is None:
        raise Refused(f"row.file is {file!r}, expected photos/<left|right>_<NNNN>.jpg")
    name, side, _digits = match.groups()
    n = row.get("n")
    if (row.get("side") != side or type(n) is not int
            or name != f"{side}_{n:04d}.jpg"):
        raise Refused(
            f"row.file {file!r} does not match side={row.get('side')!r} n={n!r}")
    return name


def _sweep_name(name: Any) -> str:
    if not isinstance(name, str) or not _SWEEP_FILE.fullmatch(name):
        raise Refused(
            f"invalid sweep file name {name!r}, expected video_<NNNN>.mp4, "
            "video_<NNNN>.json, rig_<NNNN>.jsonl or run.json")
    return name


# ── bytes in and out ─────────────────────────────────────────────────────


def parse_object(raw: bytes | str, what: str) -> dict[str, Any]:
    """`raw` as a JSON object, or `Refused` saying what it was meant to be.

    UTF-8 without a byte-order mark and nothing else: `json.loads` would
    happily take a UTF-16 body, the bytes would be stored as they came, and
    the native reader — which opens the file as UTF-8 — could not read what
    this host accepted.
    """
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if text.startswith("\ufeff"):
            raise ValueError("it starts with a byte-order mark")
        doc = json.loads(text)
    except (ValueError, RecursionError) as exc:   # UnicodeDecodeError is a ValueError
        raise Refused(f"{what} is not UTF-8 JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise Refused(f"{what} must be a JSON object")
    return doc


def _same(a: Any, b: Any) -> bool:
    """Whether two JSON values say the same thing, whatever their key order
    and whitespace. Compared as text because a session.json may carry NaN
    (an unsolved rms), and NaN is not equal to itself."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _temp(sdir: Path) -> Path:
    return sdir / f"{_TEMP_PREFIX}{secrets.token_hex(8)}.part"


def _write_atomic(sdir: Path, path: Path, data: bytes) -> None:
    """`data` at `path`, whole or not at all: written and flushed to a temp
    file in the session directory, then renamed over the target."""
    tmp = _temp(sdir)
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        storage.replace_atomic(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_manifest(sdir: Path) -> tuple[list[dict[str, Any]], int]:
    """The rows of `photos.jsonl`, and the byte length they occupy.

    The manifest is good up to the first line that is not a whole JSON
    object. A tail with no newline is an append the host died inside; a line
    of garbage is what a power cut can leave of one. Either way the phone
    never got an answer for what follows, `status` does not list it, and the
    phone sends it again — so nothing after that point is a row, and
    `_cut_manifest` writes over it. One unreadable line must not be able to
    turn every later call on the session into an error.
    """
    path = sdir / MANIFEST
    if not path.is_file():
        return [], 0
    rows: list[dict[str, Any]] = []
    good = 0
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        if line.strip():
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                break
            if not isinstance(row, dict):
                break
            rows.append(row)
        good += len(line)
    return rows, good


def _cut_manifest(sdir: Path, at: int, line: bytes = b"") -> None:
    """Cut `photos.jsonl` back to its `at` good bytes (`_load_manifest`) and
    append `line` there, flushed to disk before returning."""
    path = sdir / MANIFEST
    size = path.stat().st_size if path.exists() else 0
    if size == at and not line:
        return
    if size > at:
        log.warning("%s: dropping %d unreadable bytes after the last whole row",
                    path, size - at)
    with path.open("r+b" if path.exists() else "wb") as f:
        f.seek(at)
        f.truncate()
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _marker(sdir: Path) -> dict[str, Any] | None:
    path = sdir / FINISHED_JSON
    return json.loads(path.read_bytes()) if path.is_file() else None


# ── the calls ────────────────────────────────────────────────────────────


def create(body: bytes) -> tuple[str, bool]:
    """Open a session from its `session.json`, stored byte for byte.

    Returns `(session_id, created)`; `created` is False when the session was
    already there with the same content. `Conflict` when it was there with
    different content.
    """
    doc = parse_object(body, SESSION_JSON)
    if doc.get("schema") != SCHEMA:
        raise Refused(f"schema is {doc.get('schema')!r}, not {SCHEMA!r}")
    session_id = doc.get("session_id")
    sdir = _session_dir(session_id)
    path = sdir / SESSION_JSON
    with _lock:
        if path.is_file():
            if _same(json.loads(path.read_bytes()), doc):
                return session_id, False
            raise Conflict(
                f"session {session_id} already exists with a different session.json")
        (sdir / PHOTOS_DIR).mkdir(parents=True, exist_ok=True)
        _write_atomic(sdir, path, body)
    return session_id, True


def add_photo(session_id: str, row_text: str | bytes,
              jpeg: bytes) -> tuple[dict[str, Any], bool]:
    """Store one photograph and its `photos.jsonl` row.

    `row_text` is the JSON object the phone wrote to its own manifest; it is
    appended with every field it came with, as one compact ASCII line.
    Returns `({"file", "size"}, stored)`; `stored` is False when both the
    file and the row were already here and equal. `Conflict` when the name is
    taken by different bytes or a different row, or when the session is
    finished and this would add to it.
    """
    row = parse_object(row_text, "row")
    name = _photo_name(row)
    if not jpeg.startswith(_JPEG_MAGIC):
        raise Refused("the file is not a JPEG")
    result = {"file": row["file"], "size": len(jpeg)}
    with _lock:
        sdir = _existing(session_id)
        dest = sdir / PHOTOS_DIR / name
        rows, manifest_len = _load_manifest(sdir)
        listed = next((r for r in rows if r.get("file") == row["file"]), None)
        have_file = dest.is_file()
        if have_file and (dest.stat().st_size != len(jpeg) or dest.read_bytes() != jpeg):
            raise Conflict(f"{row['file']} is already stored with different content")
        if listed is not None and not _same(listed, row):
            raise Conflict(f"{row['file']} is already listed with a different row")
        if have_file and listed is not None:
            return result, False
        if (sdir / FINISHED_JSON).is_file():
            raise Conflict(f"session {session_id} is finished")
        if not have_file:
            (sdir / PHOTOS_DIR).mkdir(exist_ok=True)
            _write_atomic(sdir, dest, jpeg)
        if listed is None:
            # Re-serialised rather than copied: ASCII on one line is the only
            # form no reader can split in the wrong place (a raw U+2028 inside
            # a string is legal JSON and a line break to `str.splitlines`).
            line = json.dumps(row, separators=(",", ":"))
            _cut_manifest(sdir, manifest_len, line.encode("ascii") + b"\n")
    return result, True


def upload_path(session_id: str, name: str) -> Path:
    """Where the caller streams a cloud before handing it to `put_cloud`.
    The caller owns the file and removes it if the upload does not finish."""
    if name not in CLOUDS:
        raise Refused(f"{name!r} is not one of {', '.join(CLOUDS)}")
    sdir = _existing(session_id)
    if (sdir / FINISHED_JSON).is_file():
        raise Conflict(f"session {session_id} is finished")
    return _temp(sdir)


def put_cloud(session_id: str, name: str, tmp: Path) -> int:
    """Move a streamed cloud (a path from `upload_path`) into place, replacing
    the previous snapshot. Returns its size."""
    if name not in CLOUDS:
        raise Refused(f"{name!r} is not one of {', '.join(CLOUDS)}")
    try:
        with tmp.open("r+b") as f:   # writable: Windows will not fsync a read-only handle
            head = f.read(5)
            os.fsync(f.fileno())
    except FileNotFoundError:   # only `finish` clears uploads out of a session
        raise Conflict(f"session {session_id} was finished during the upload") from None
    if not head.startswith(_PLY_MAGIC):
        raise Refused(f"{name} is not a PLY file")
    size = tmp.stat().st_size
    with _lock:
        sdir = _existing(session_id)
        if (sdir / FINISHED_JSON).is_file():
            raise Conflict(f"session {session_id} is finished")
        storage.replace_atomic(tmp, sdir / name)
    return size


def sweep_upload_path(session_id: str, name: str) -> Path:
    """Where the caller streams a sweep file before handing it to
    `put_sweep`. Refused before any byte is read when the name is not a sweep
    file's, or the session is finished without this file — then there is
    nothing a re-send could be equal to. The caller owns the file and removes
    it if the upload does not finish."""
    _sweep_name(name)
    sdir = _existing(session_id)
    if (sdir / FINISHED_JSON).is_file() and not (sdir / SWEEP_DIR / name).is_file():
        raise Conflict(f"session {session_id} is finished and has no {SWEEP_DIR}/{name}")
    return _temp(sdir)


def _fsync_dir(path: Path) -> None:
    """Flush a directory's entries, so a file just renamed into it is there
    after a power cut. POSIX only: Windows cannot open a directory to flush
    it, and NTFS journals the rename itself."""
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put_sweep(session_id: str, name: str, tmp: Path, size: int,
              sha256: bytes) -> tuple[dict[str, Any], bool]:
    """Move a streamed sweep file (a path from `sweep_upload_path`, `size`
    bytes with this SHA-256) into `sweep/`, once its bytes are what its name
    says: an MP4 with its `ftyp` box, a `.json` holding one JSON object, a
    `.jsonl` of JSON-object lines ending in a line break. All UTF-8 without a
    byte-order mark.

    Returns `({"file", "size"}, stored)`; `stored` is False when the same
    bytes were already stored under the name. `Conflict` when the name holds
    different bytes, or the session is finished and does not hold this file.
    Like a photograph, a sweep file is never replaced.
    """
    _sweep_name(name)
    file = f"{SWEEP_DIR}/{name}"
    result = {"file": file, "size": size}
    sdir = _existing(session_id)
    dest = sdir / SWEEP_DIR / name
    if not dest.is_file():
        try:
            with tmp.open("r+b") as f:   # writable: Windows will not fsync a read-only handle
                os.fsync(f.fileno())
                if name.endswith(".mp4"):
                    if f.read(8)[4:8] != _MP4_MAGIC:
                        raise Refused(f"{file} is not an MP4: no ftyp box at its start")
                elif name.endswith(".jsonl"):
                    # No line at all is an empty log, not a torn one.
                    for k, line in enumerate(f, start=1):
                        if not line.endswith(b"\n"):
                            raise Refused(f"{file} does not end with a line break")
                        if line.strip():
                            parse_object(line, f"line {k} of {file}")
                else:
                    parse_object(f.read(), file)
        except FileNotFoundError:
            # Cleared away under the upload (`finish` takes stale ones). Not
            # stored either way: below, a finished session refuses it, a twin
            # upload stored meanwhile is compared, and otherwise the rename
            # fails — a fault on the host, which the phone retries.
            pass
        with _lock:
            if not dest.is_file():
                if (sdir / FINISHED_JSON).is_file():
                    raise Conflict(f"session {session_id} is finished and has no {file}")
                created = not dest.parent.is_dir()
                dest.parent.mkdir(exist_ok=True)
                storage.replace_atomic(tmp, dest)
                _fsync_dir(dest.parent)
                if created:
                    _fsync_dir(sdir)
                return result, True
    # Held already: compared with what was received, not with the temp file,
    # which nothing here needs any more. A stored sweep file never changes,
    # so the read — a whole video chunk — does not hold up other sessions.
    with dest.open("rb") as f:
        same = (os.fstat(f.fileno()).st_size == size
                and hashlib.file_digest(f, "sha256").digest() == sha256)
    if not same:
        raise Conflict(f"{file} is already stored with different content")
    return result, False


def _sweep_files(sdir: Path) -> dict[str, int]:
    """The sweep files present, name → size in bytes, sorted by name: the
    host API's own rule (`_SWEEP_FILE`, the names `_sweep_name` accepts), not
    a capture node's (`_NODE_FILE`)."""
    sweep = sdir / SWEEP_DIR
    if not sweep.is_dir():
        return {}
    return dict(sorted((e.name, e.stat().st_size) for e in os.scandir(sweep)
                       if e.is_file() and _SWEEP_FILE.fullmatch(e.name)))


def _inventory(sdir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What has arrived: every row with its file's size, the clouds and the
    sweep files."""
    photos_dir = sdir / PHOTOS_DIR
    on_disk = ({e.name: e.stat().st_size for e in os.scandir(photos_dir) if e.is_file()}
               if photos_dir.is_dir() else {})
    photos = [{"file": r.get("file"), "side": r.get("side"), "n": r.get("n"),
               "size": on_disk.get(str(r.get("file", "")).rpartition("/")[2])}
              for r in rows]
    listed = {p["file"] for p in photos}
    return {
        "photos": photos,
        # Rows whose file is gone: cannot come from an upload, only from
        # someone deleting under the store. `finish` refuses on these.
        "missing": [p["file"] for p in photos if p["size"] is None],
        # Files no row mentions: an upload that died between the rename and
        # the append. Harmless — the reader ignores them, a re-send lists them.
        "unlisted": sorted(f"{PHOTOS_DIR}/{name}" for name in on_disk
                           if _PHOTO_FILE.fullmatch(f"{PHOTOS_DIR}/{name}")
                           and f"{PHOTOS_DIR}/{name}" not in listed),
        "clouds": {name: (sdir / name).stat().st_size
                   for name in CLOUDS if (sdir / name).is_file()},
        "sweep": _sweep_files(sdir),
    }


def status(session_id: str) -> dict[str, Any]:
    """Everything the phone needs to resume: which photographs and sweep
    files are here, the clouds and their sizes, and whether the session is
    finished."""
    with _lock:
        sdir = _existing(session_id)
        marker = _marker(sdir)
        rows, _ = _load_manifest(sdir)
        return {"session_id": session_id, "finished": marker is not None,
                "finish": marker, **_inventory(sdir, rows)}


def finish(session_id: str, expected_photos: int | None = None,
           expected_sweep: int | None = None) -> dict[str, Any]:
    """Seal the session and return the marker written as `finished.json`.

    Refused with `Conflict` while any row lacks its file, or when the phone
    says how many photographs (`expected_photos`) or sweep files
    (`expected_sweep`) it holds and the host holds a different number — a
    session sealed short could not be completed. Finishing a finished session
    returns the marker it already has.
    """
    with _lock:
        sdir = _existing(session_id)
        marker = _marker(sdir)
        sealed = marker is not None
        if marker is None:
            rows, manifest_len = _load_manifest(sdir)
            inv = _inventory(sdir, rows)
            if inv["missing"]:
                raise Conflict(
                    f"{len(inv['missing'])} rows have no file: "
                    + ", ".join(inv["missing"][:10]))
            by_side: dict[str, int] = {}
            for p in inv["photos"]:
                by_side[p["side"]] = by_side.get(p["side"], 0) + 1
            marker = {
                "schema": FINISHED_SCHEMA,
                "session_id": session_id,
                "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "photos": len(inv["photos"]),
                "photos_by_side": by_side,
                "photo_bytes": sum(p["size"] for p in inv["photos"]),
                "unlisted_files": len(inv["unlisted"]),
                "clouds": inv["clouds"],
                "sweep": len(inv["sweep"]),
                "sweep_bytes": sum(inv["sweep"].values()),
            }
        if expected_photos is not None and expected_photos != marker["photos"]:
            raise Conflict(
                f"the host holds {marker['photos']} photographs, "
                f"the request expects {expected_photos}")
        # A marker sealed before sweeps were taken has no count: it held none.
        if expected_sweep is not None and expected_sweep != marker.get("sweep", 0):
            raise Conflict(
                f"the host holds {marker.get('sweep', 0)} sweep files, "
                f"the request expects {expected_sweep}")
        if not sealed:
            for stale in sdir.glob(f"{_TEMP_PREFIX}*.part"):
                try:
                    if time.time() - stale.stat().st_mtime > _STALE_UPLOAD_S:
                        stale.unlink()
                except OSError:   # still open (Windows), or just removed by its upload
                    pass
            # What is sealed is what was counted: no half-written tail stays
            # behind for a reader to trip over, now that nothing can replace it.
            _cut_manifest(sdir, manifest_len)
            _write_atomic(sdir, sdir / FINISHED_JSON,
                          json.dumps(marker, indent=2).encode("utf-8"))
        return marker


# ── reading back (the UI's capture monitor) ──────────────────────────────

#: Longest edge of a thumbnail, pixels.
THUMB_EDGE = 320


def _finite(value: Any) -> Any:
    """`value` with every NaN / infinity replaced by None. A row is stored
    as the phone sent it, bare `NaN` included; a JSON response may not carry
    one."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite(v) for v in value]
    return value


def rows(session_id: str, after: int = 0) -> dict[str, Any]:
    """The session's `photos.jsonl` rows from number `after` on, with the
    total and whether the session is finished — one cheap call for a viewer
    that follows a session as it grows and already holds the first `after`."""
    with _lock:
        sdir = _existing(session_id)
        manifest, _ = _load_manifest(sdir)
        return {
            "session_id": session_id,
            "total": len(manifest),
            "after": after,
            "rows": _finite(manifest[after:]),
            "finished": (sdir / FINISHED_JSON).is_file(),
        }


def photo_path(session_id: str, name: str) -> Path:
    """The stored photograph `photos/<name>` — the name held to the same
    pattern an upload is, so a read can no more leave the session than a
    write can."""
    if not _PHOTO_FILE.fullmatch(f"{PHOTOS_DIR}/{name}"):
        raise Refused(f"invalid photo name {name!r}, expected <left|right>_<NNNN>.jpg")
    path = _existing(session_id) / PHOTOS_DIR / name
    if not path.is_file():
        raise NotFound(f"session {session_id} has no {PHOTOS_DIR}/{name}")
    return path


def sweep_path(session_id: str, name: str) -> Path:
    """The stored sweep file `sweep/<name>`, its name held to the pattern an
    upload is."""
    _sweep_name(name)
    path = _existing(session_id) / SWEEP_DIR / name
    if not path.is_file():
        raise NotFound(f"session {session_id} has no {SWEEP_DIR}/{name}")
    return path


def thumbnail(session_id: str, name: str) -> bytes:
    """A small JPEG of a stored photograph, upright (EXIF orientation
    applied). Made on demand and kept in memory: the session directory stays
    exactly what the phone uploaded."""
    path = photo_path(session_id, name)
    try:
        return _thumbnail(str(path), path.stat().st_mtime_ns)
    except Exception as exc:  # noqa: BLE001 — PIL raises many types on a bad file
        raise Refused(f"{PHOTOS_DIR}/{name} cannot be decoded as a JPEG: {exc}") from None


@functools.lru_cache(maxsize=512)
def _thumbnail(path: str, _mtime_ns: int) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        # JPEG decodes straight to a reduced size: cheap for a 12 MP photo.
        im.draft("RGB", (THUMB_EDGE * 2, THUMB_EDGE * 2))
        im = ImageOps.exif_transpose(im)
        im.thumbnail((THUMB_EDGE, THUMB_EDGE))
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=80)
    return out.getvalue()


def list_sessions() -> list[dict[str, Any]]:
    """Every session on the host, newest id first."""
    root = settings.sessions_dir
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sdir in sorted(root.iterdir(), reverse=True):
        path = sdir / SESSION_JSON
        if not _SESSION_ID.fullmatch(sdir.name) or not path.is_file():
            continue
        try:
            doc = json.loads(path.read_bytes())
        except ValueError:
            continue
        manifest = sdir / MANIFEST
        out.append({
            "session_id": sdir.name,
            "started_utc": doc.get("started_utc") if isinstance(doc, dict) else None,
            # One row, one line — counted, not parsed: this runs per session.
            "photos": manifest.read_bytes().count(b"\n") if manifest.is_file() else 0,
            "sweep": len(_sweep_files(sdir)),
            "finished": (sdir / FINISHED_JSON).is_file(),
        })
    return out
