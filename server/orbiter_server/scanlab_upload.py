"""Machine scans go to ScanLab while they are being recorded.

ScanLab is the store of scans on the local network. With `ORBITER_SCANLAB_URL`
set, a scan's photos and sweep files are sent there as soon as they are
complete on this server's disk, and its manifest once the scan has ended;
ScanLab then makes a source of them (server/README.md, "ScanLab").

The scan never waits for this and never fails because of it: its files are on
the disk first, and this reads them from there. Without ScanLab — switched
off, or gone in the middle of a scan — they stay, and are sent once it
answers. A scan that is not there completely has a marker file in its folder,
so a restarted server goes on where it stopped.

The rig, the phone and this server may share one Wi-Fi, and a copy at full
speed during a scan has taken the rig off it before: while the rig is at work
the rate is capped (`ORBITER_SCANLAB_SCAN_MBIT`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import socket
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

import storage
from config import settings
from models import Manifest
from orbiter_model import model
from session_store import _SWEEP_FILE as SWEEP_FILE

log = logging.getLogger("orbiter.scanlab")

#: In a scan's folder from its start: {"state": "sending"}, then "done" with
#: the source it became. Hidden, so ScanLab's own ingest passes over it.
MARKER = ".scanlab.json"
MANIFEST = "manifest.json"

#: How often the scan being recorded is looked through for new files.
_PASS_EVERY_S = 3.0
#: Pauses between tries while ScanLab does not answer: the first, the longest.
_RETRY_FIRST_S, _RETRY_MAX_S = 5.0, 60.0
#: ScanLab names the files it misses and is asked again, this many times in a row.
_FINISH_ROUNDS = 3
_PIECE = 256 * 1024
#: ScanLab takes no larger file. It, or the proxy before it, breaks such a
#: transfer off, which does not tell it from a network that fails.
_MAX_FILE = 1 << 30
_TOKEN = re.compile(r"[!-~]+")            # what a header can carry
#: The answer to a file comes once it is in ScanLab's bucket, its preview made.
_TIMEOUT = httpx.Timeout(10.0, read=120.0, write=30.0)


class _Off(Exception):
    """ScanLab takes nothing from this server: a wrong address or token."""


class _Refused(Exception):
    """ScanLab does not take this scan, and asking again changes nothing."""


class _NotNow(Exception):
    """ScanLab answered that it could not; it may the next time."""


@dataclass
class _Scan:
    """What is known of a scan that is not in ScanLab yet, by file key. Its
    files never change once they are complete; the manifest is not in here."""

    hashes: dict[str, str] = field(default_factory=dict)
    sent: set[str] = field(default_factory=set)
    #: Tries that failed while ScanLab itself was there.
    failures: int = 0


def _files(scan_id: str) -> dict[str, Path | bytes] | None:
    """The scan's complete files by their key in ScanLab — the ones its own
    ingest takes from a scan's folder and the capture pool. The manifest comes
    as its bytes: it may be saved again while it is sent. None: no such scan
    any more."""
    folder = settings.scans_dir / scan_id
    try:
        manifest = (folder / MANIFEST).read_bytes()
    except FileNotFoundError:
        return None
    files: dict[str, Path | bytes] = {MANIFEST: manifest}
    sweep = folder / "sweep"
    if sweep.is_dir():
        files |= {f"sweep/{p.name}": p for p in sorted(sweep.iterdir())
                  if SWEEP_FILE.fullmatch(p.name)}
    for capture in Manifest.model_validate_json(manifest).captures:
        for name in (storage.ORIGINAL_NAME, storage.META_NAME):
            path = settings.captures_dir / capture.capture_id / name
            if path.is_file():
                files[f"captures/{capture.capture_id}/{name}"] = path
    return files


def _read(content: Path | bytes, offset: int) -> bytes:
    """One piece. The file is opened for each and not held: Windows deletes no
    file that someone has open, and a scan may be deleted while it is sent."""
    if isinstance(content, bytes):
        return content[offset:offset + _PIECE]
    with open(content, "rb") as f:
        f.seek(offset)
        return f.read(_PIECE)


def _sha256(content: Path | bytes) -> str:
    digest, offset = hashlib.sha256(), 0
    while piece := _read(content, offset):
        digest.update(piece)
        offset += len(piece)
    return digest.hexdigest()


def _mark(scan_id: str, **state: Any) -> None:
    """Write the scan's marker, unless the scan was deleted: its folder is not
    made again."""
    folder = settings.scans_dir / scan_id
    if (folder / MANIFEST).exists():
        tmp = folder / f"{MARKER}.tmp"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        storage.replace_atomic(tmp, folder / MARKER)


def _lacks(files: dict[str, Path | bytes]) -> list[str]:
    """What the scan's manifest speaks of and this server does not have."""
    manifest = json.loads(files[MANIFEST])
    lacks = []
    photos = sum(f"captures/{c['capture_id']}/{storage.ORIGINAL_NAME}" not in files
                 for c in manifest["captures"])
    if photos:
        lacks.append(f"{photos} photo(s) whose files are not on this server")
    sweep = manifest.get("sweep")
    # Files that could not be fetched, or a server that went down before the
    # recording's end: then the node's answer to the close is not there.
    if sweep and (sweep.get("left_on_node") or sweep.get("fetch_error")
                  or "state" not in (sweep.get("closed") or {})):
        lacks.append("the sweep files that were not fetched from the phone")
    return lacks


class ScanLabUpload:
    """The background task that sends the scans; see the module's docstring."""

    def __init__(self) -> None:
        #: Not in ScanLab yet, oldest first.
        self._scans: dict[str, _Scan] = {}
        self._recording: str | None = None
        self._say: Callable[[str, str], None] = lambda _level, msg: log.info(msg)
        self._task: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        #: ScanLab does not answer, and the operator has been told.
        self._down = False
        self._retry_s = _RETRY_FIRST_S
        #: When the capped rate allows the next piece (event loop time).
        self._next_piece = 0.0

    # ── called by the server ──

    def start(self, say: Callable[[str, str], None]) -> None:
        """Once the server is up: go on with the scans an earlier run left."""
        if not settings.scanlab_url:
            return
        self._say = say
        self._wake = asyncio.Event()
        for marker in sorted(settings.scans_dir.glob(f"*/{MARKER}")):
            try:
                if json.loads(marker.read_text(encoding="utf-8")).get("state") == "sending":
                    self._scans.setdefault(marker.parent.name, _Scan())
            except (OSError, ValueError, AttributeError) as exc:
                log.warning("%s: %s", marker, exc)
        if not _TOKEN.fullmatch(settings.scanlab_token):
            say("E", "ScanLab: ORBITER_SCANLAB_TOKEN is empty or holds a character a token "
                     "cannot have — no scans are sent until the server is restarted")
            return
        self._task = asyncio.create_task(self._run(), name="orbiter.scanlab")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait({task})       # whatever it ends with, the server shuts down

    def begin(self, scan_id: str) -> None:
        """A machine scan starts. Never raises: the scan goes on without this."""
        if not settings.scanlab_url:
            return
        try:
            _mark(scan_id, state="sending")
        except OSError as exc:
            self._say("W", f"ScanLab: this scan is not sent: {exc}")
            return
        self._scans[scan_id] = _Scan()
        self._recording = scan_id
        if self._task is not None and not self._task.done():
            self._say("I", f"ScanLab: this scan goes to {settings.scanlab_url} as it is recorded")
        else:
            self._say("W", "ScanLab: sending is off until the server is restarted; this scan "
                           "is sent then")
        self._look()

    def end(self, scan_id: str) -> None:
        """The scan has ended, however it did, and its manifest is saved."""
        if self._recording == scan_id:
            self._recording = None
            self._look()

    def _look(self) -> None:
        if self._wake is not None:
            self._wake.set()

    # ── the task ──

    @staticmethod
    def _client() -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=_TIMEOUT, headers={"Authorization": f"Bearer {settings.scanlab_token}"})

    async def _run(self) -> None:
        async with self._client() as client:
            while True:
                self._wake.clear()
                wait = _PASS_EVERY_S if self._recording else None
                failed = False
                # The scan being recorded has the network to itself.
                recording = self._recording in self._scans
                for scan_id in [self._recording] if recording else list(self._scans):
                    try:
                        if await self._pass(client, scan_id):
                            del self._scans[scan_id]
                    except _Off as exc:
                        self._say("E", f"ScanLab: {exc} — no scans are sent until the server "
                                       "is restarted; they stay here")
                        return
                    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                        log.info("ScanLab: %r, again in %.0f s", exc, self._retry_s)
                        failed = True
                        if not self._down:
                            self._down = True
                            self._say("W", f"ScanLab does not answer ({str(exc) or repr(exc)}) — "
                                           "scans stay here and are sent once it does")
                        break                # nor will it for the others
                    except (httpx.HTTPError, _NotNow, OSError) as exc:
                        log.info("scan %s to ScanLab: %r, again in %.0f s",
                                 scan_id, exc, self._retry_s)
                        failed = True
                        # Said at the second: the first may be a file that was
                        # deleted just now, with its photo or the whole scan.
                        self._scans[scan_id].failures += 1
                        if self._scans[scan_id].failures == 2:
                            self._say("W", f"ScanLab: scan {scan_id} is not there yet, it is "
                                           f"tried again: {str(exc) or repr(exc)}")
                    except Exception as exc:  # noqa: BLE001 — one scan must not stop the others
                        log.exception("scan %s to ScanLab", scan_id)
                        self._say("E", f"ScanLab: scan {scan_id} is not sent: {exc}")
                        del self._scans[scan_id]
                if failed:
                    wait = self._retry_s
                    self._retry_s = min(2 * self._retry_s, _RETRY_MAX_S)
                else:
                    self._retry_s = _RETRY_FIRST_S
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), wait)

    async def _pass(self, client: httpx.AsyncClient, scan_id: str) -> bool:
        """Send what there is of a scan; True once nothing is left to do."""
        # Asked before the files are: a scan that ends from here on gets
        # another pass.
        recording = scan_id == self._recording
        scan = self._scans[scan_id]
        files = await asyncio.to_thread(_files, scan_id)
        if files is None:
            log.info("scan %s was deleted before it was in ScanLab", scan_id)
            return True
        if not recording and len(files) == 1:
            if json.loads(files[MANIFEST])["captures"]:
                raise _Refused("none of its files is on this server but the manifest")
            log.info("scan %s recorded nothing: not sent to ScanLab", scan_id)
            (settings.scans_dir / scan_id / MARKER).unlink(missing_ok=True)
            return True
        for key, content in files.items():
            if self._recording not in (None, scan_id):
                return False                 # another scan has started: that one first
            if key != MANIFEST and key not in scan.hashes:
                scan.hashes[key] = await asyncio.to_thread(_sha256, content)
            if recording and key != MANIFEST and key not in scan.sent:
                await self._send(client, scan_id, key, content, scan.hashes[key])
                scan.sent.add(key)
        if recording:
            return False

        hashes = {key: scan.hashes[key] for key in files if key != MANIFEST}
        hashes[MANIFEST] = await asyncio.to_thread(_sha256, files[MANIFEST])
        for _ in range(_FINISH_ROUNDS):
            answer = self._checked(await client.post(
                f"{self._url(scan_id)}/finish",
                json={"files": hashes, "origin": f"{socket.gethostname()}:"
                                                 f"{(settings.scans_dir / scan_id).resolve()}"}))
            if "source" in answer:
                _mark(scan_id, state="done", source=answer["source"], url=settings.scanlab_url)
                self._say("I", f"ScanLab: scan {scan_id} is there as {answer['source']}")
                if answer.get("differs"):
                    self._say("W", f"ScanLab: what changed in scan {scan_id} after it got there "
                                   "is only here")
                if lacks := _lacks(files):
                    self._say("W", f"ScanLab: scan {scan_id} is there without "
                                   f"{' and '.join(lacks)}")
                return True
            for key in answer["missing"]:
                if self._recording is not None:
                    return False
                await self._send(client, scan_id, key, files[key], hashes[key])
        raise _NotNow(f"files of scan {scan_id} do not stay there")

    async def _send(self, client: httpx.AsyncClient, scan_id: str, key: str,
                    content: Path | bytes, sha256: str) -> None:
        size = len(content) if isinstance(content, bytes) else content.stat().st_size
        if size > _MAX_FILE:
            raise _Refused(f"{key} has {size / 2**30:.1f} GiB, ScanLab takes files up to "
                           f"{_MAX_FILE / 2**30:.0f} GiB")
        self._checked(await client.put(
            f"{self._url(scan_id)}/files/{key}", content=self._pieces(content),
            headers={"Content-Length": str(size), "X-File-Sha256": sha256}))

    async def _pieces(self, content: Path | bytes) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        offset = 0
        while piece := await asyncio.to_thread(_read, content, offset):
            offset += len(piece)
            cap = settings.scanlab_scan_mbit
            if cap > 0 and (model.scan_running or model.calibration_running):
                now = loop.time()
                self._next_piece = max(self._next_piece, now) + len(piece) * 8 / (cap * 1e6)
                await asyncio.sleep(self._next_piece - now)
            yield piece

    @staticmethod
    def _url(scan_id: str) -> str:
        return f"{settings.scanlab_url.rstrip('/')}/api/uploads/orbiter_scan/{scan_id}"

    def _checked(self, resp: httpx.Response) -> dict[str, Any]:
        """The answer's JSON, or the exception that says what to do about it."""
        if resp.is_success:
            if self._down:
                self._down = False
                self._say("I", "ScanLab: answers again")
            return resp.json()
        try:
            detail = resp.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = resp.reason_phrase
        said = f"{resp.request.method} answered {resp.status_code}: {detail}"
        # A redirect is a sign-in page in front of it; 404 and 405, another
        # server, or a ScanLab from before it took scans this way.
        if resp.is_redirect or resp.status_code in (401, 403, 404, 405):
            raise _Off(said)
        if resp.status_code in (400, 409, 411, 413):
            raise _Refused(said)
        raise _NotNow(said)


uploads = ScanLabUpload()
