"""The rig's machine samples, logged by the server while a capture node
records (docs/SWEEP.md, "Capture node: recording").

A sweep needs, for every film frame, where the machine was when it was
exposed: the rig's encoder samples on the ESP clock (`GET /poses`), and the
exchanges that map the phone's camera clock onto the ESP clock. Today's
capture nodes poll `GET /poses` themselves and write both into
`rig_NNNN.jsonl`. A node of the `easyscanner.hosted` protocol only makes the
exchanges, against the clock URL it is given, and writes them into
`clock_NNNN.jsonl`; the samples are the server's to log.

`RigLog` is that log: a thread of its own (not the event loop, which has
been saturated before and would then let the firmware's ring of ~5 s run
over) polls `GET /poses?after=…` for as long as the recording is open and
writes what it gets into the scan's `sweep/` folder, one epoch per rig boot.
With a node that writes its own rig log the server's is kept beside it as
`rig_server_0001.jsonl`, for comparison. `merge` joins the server's samples
with a node's clock exchanges into `rig_NNNN.jsonl` in the layout
`native/orbiter_native/sweep.py` reads, so processing does not change.

The server's log (`rig_server_0001.jsonl`), one JSON object per line:

    {"k":"epoch","boot":2864434397,"hz":200,"t2_us":123456789012}
    {"k":"s","seq":19300,"t_us":123456476210,"az":182.371,"el":35.004,"az_steps":1203345,"el_steps":-40211,"f":9}
    {"k":"ev","t_us":123450001234,"what":"laser","v":1}
    {"k":"gap","after":18000,"first":18340}

`epoch` opens the samples of one rig boot (`boot` as the rig says it, null
from a rig that does not); `s`, `ev` and `gap` are the lines of SWEEP.md's
`rig_NNNN.jsonl`. It has no `x` lines: the server's own exchanges with the rig
are on the server's clock, which no frame is stamped on.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

log = logging.getLogger("orbiter.rig_log")

#: The server's own log of the rig, in the scan's `sweep/` folder.
SERVER_LOG = "rig_server_0001.jsonl"
_SPOOL = f".{SERVER_LOG}.part"
#: How often the rig is asked for new samples. Its ring holds ~5 s (1024 at
#: 200 Hz) and a page 256 samples (1.3 s at 200 Hz): a full page is followed
#: by the next at once, so a poll a quarter of a second late loses nothing.
POLL_EVERY_S = 0.25
PAGE = 256
_TIMEOUT_S = 2.0
#: Pages read after the stop, to take the samples of the recording's last
#: moments: enough for a full ring.
_DRAIN_PAGES = 8


def open_client(base_url: str) -> httpx.Client:
    """The HTTP client the poller talks to the rig with (tests replace it)."""
    return httpx.Client(base_url=base_url, timeout=_TIMEOUT_S)


def _line(record: dict[str, Any]) -> str:
    return json.dumps(record, separators=(",", ":")) + "\n"


class RigLog:
    """Polls the rig at ``base_url`` for its machine samples on a thread of
    its own, from `start` to `stop`, into ``folder``/`SERVER_LOG` (written as
    a dot-file and given its name at the stop; no file when no sample came)."""

    def __init__(self, base_url: str, folder: Path, every_s: float = POLL_EVERY_S) -> None:
        self.base_url = base_url
        self.folder = folder
        self.every_s = every_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # The epoch being logged: its boot, the last sequence number and t2
        # taken, the events written (the rig repeats its last 32 every reply).
        self._epoch_open = False
        self._boot: Any = None
        self._after: int | None = None
        self._last_t2: int | None = None
        self._events: set[tuple[Any, ...]] = set()
        # Figures, for the manifest (written by the thread, read by anyone).
        self.polls = 0
        self.failed = 0
        self.samples = 0
        self.events = 0
        self.gaps = 0
        self.epochs = 0
        self.last_error: str | None = None
        self.file: str | None = None

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="orbiter.rig_log", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 15.0) -> dict[str, Any]:
        """Take the last samples, give the file its name, and return the
        figures. Blocks for up to ``timeout_s``: call it off the event loop."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout_s)
            if thread.is_alive():
                log.warning("the rig log did not stop within %.0f s: its samples stay in %s",
                            timeout_s, self.folder / _SPOOL)
        return self.figures()

    @property
    def running(self) -> bool:
        """Whether the thread is still polling (a `stop` that timed out)."""
        return self._thread is not None and self._thread.is_alive()

    def figures(self) -> dict[str, Any]:
        return {"file": self.file, "address": self.base_url, "polls": self.polls,
                "failed": self.failed, "samples": self.samples, "events": self.events,
                "gaps": self.gaps, "epochs": self.epochs, "last_error": self.last_error}

    # ── the thread ──

    def _run(self) -> None:
        spool = self.folder / _SPOOL
        try:
            with open_client(self.base_url) as client, open(spool, "w", encoding="utf-8") as out:
                while not self._stop.is_set():
                    if not self._poll(client, out):
                        self._stop.wait(self.every_s)
                for _ in range(_DRAIN_PAGES):
                    if not self._poll(client, out):
                        break
        except Exception as exc:  # noqa: BLE001 — the scan goes on without it
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            log.exception("the rig log stopped")
        self._finish(spool)

    def _finish(self, spool: Path) -> None:
        try:
            if self.samples:
                os.replace(spool, self.folder / SERVER_LOG)
                self.file = SERVER_LOG
            else:
                spool.unlink(missing_ok=True)
        except OSError as exc:
            self.last_error = f"the log could not be given its name: {exc}"[:300]
            log.warning("rig log %s: %s", spool, exc)

    def _fail(self, why: str) -> None:
        self.failed += 1
        if why != self.last_error:
            log.warning("rig log: GET %s/poses: %s", self.base_url, why)
        self.last_error = why[:300]

    def _poll(self, client: httpx.Client, out: Any) -> bool:
        """One page. True when the rig holds more than it gave (ask again
        at once)."""
        params: dict[str, int] = {"max": PAGE}
        if self._after is not None:
            params["after"] = self._after
        try:
            resp = client.get("/poses", params=params)
        except httpx.HTTPError as exc:
            self._fail(f"{type(exc).__name__}: {exc}")
            return False
        self.polls += 1
        if resp.status_code != 200:
            self._fail(f"HTTP {resp.status_code}")
            return False
        try:
            reply = resp.json()
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            self._fail("not a JSON object")
            return False
        boot, t2 = reply.get("boot"), _int(reply.get("t2_us"))
        first, last = _int(reply.get("first")), _int(reply.get("last"))
        before = self._after
        if self._epoch_open and self._new_clock(boot, t2, last):
            # Another clock: what this page holds was cut at an `after` of the
            # old one. Start the new epoch and ask again from its oldest.
            self._epoch_open, self._after = False, None
            return True
        if not self._epoch_open:
            self._open_epoch(out, boot, reply.get("hz"), t2)
        elif first is not None and self._after is not None and first > self._after + 1:
            out.write(_line({"k": "gap", "after": self._after, "first": first}))
            self.gaps += 1
        if t2 is not None:
            self._last_t2 = t2
        for s in reply.get("s") or []:
            if not (isinstance(s, list) and len(s) >= 7 and isinstance(s[0], int)):
                continue
            if self._after is not None and s[0] <= self._after:
                continue
            out.write(_line({"k": "s", "seq": s[0], "t_us": s[1], "az": s[2], "el": s[3],
                             "az_steps": s[4], "el_steps": s[5], "f": s[6]}))
            self._after = s[0]
            self.samples += 1
        for ev in reply.get("ev") or []:
            if not (isinstance(ev, list) and len(ev) >= 3):
                continue
            key = (ev[0], ev[1], ev[2])
            if key in self._events:
                continue
            self._events.add(key)
            out.write(_line({"k": "ev", "t_us": ev[0], "what": ev[1], "v": ev[2]}))
            self.events += 1
        out.flush()
        # Only a page that added something: a reply that held nothing new
        # (filtered samples, an `after` it ignores) must not be asked again at once.
        return (last is not None and self._after is not None
                and self._after != before and last > self._after)

    def _new_clock(self, boot: Any, t2: int | None, last: int | None) -> bool:
        """Whether the rig restarted since the last page: another `boot`,
        or (from a rig that gives none) its time or sequence going back."""
        if boot is not None or self._boot is not None:
            return boot != self._boot
        return ((t2 is not None and self._last_t2 is not None and t2 < self._last_t2)
                or (last is not None and self._after is not None and last < self._after))

    def _open_epoch(self, out: Any, boot: Any, hz: Any, t2: int | None) -> None:
        out.write(_line({"k": "epoch", "boot": boot, "hz": hz, "t2_us": t2}))
        self._epoch_open, self._boot = True, boot
        self._after, self._last_t2 = None, None
        self._events.clear()
        self.epochs += 1


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# ── the node's exchanges and the server's samples, as sweep.py reads them ────

#: A rig log segment as sweep.py finds it (a node's, or `merge`'s).
_RIG_FILE = re.compile(r"rig_[0-9]{4,6}\.jsonl")


def _read_lines(path: Path) -> Iterator[dict[str, Any]]:
    """The JSON objects of a JSON-lines file, one at a time."""
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                log.warning("%s: a line that is not JSON, skipped", path.name)
                continue
            if isinstance(record, dict):
                yield record


class _Parts:
    """`merge`'s output: `rig_NNNN.jsonl`, one per epoch, each written as a
    dot-file and given its name when complete; an epoch with nothing in it
    makes no file."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.written: list[str] = []
        self._out: Any = None
        self._boot: Any = None
        self._name = ""

    def begin(self, boot: Any) -> None:
        self.end()
        self._boot = boot

    def write(self, record: dict[str, Any]) -> None:
        if self._out is None:
            self._name = f"rig_{len(self.written) + 1:04d}.jsonl"
            self._out = open(self.folder / f".{self._name}.part", "w", encoding="utf-8")
            if self.written:
                self._out.write(_line({"k": "reboot", "boot": self._boot}))
        self._out.write(_line(record))

    def end(self) -> None:
        out, self._out = self._out, None
        if out is None:
            return
        with out:
            out.flush()
            os.fsync(out.fileno())
        os.replace(self.folder / f".{self._name}.part", self.folder / self._name)
        self.written.append(self._name)

    def drop(self) -> None:
        """After a failure: nothing of this call is left, no half-written
        file and none of the finished ones, so a retry can write them again."""
        out, self._out = self._out, None
        if out is not None:
            out.close()
            (self.folder / f".{self._name}.part").unlink(missing_ok=True)
        for name in self.written:
            (self.folder / name).unlink(missing_ok=True)
        self.written = []


def merge(folder: Path, clock_files: list[str], server_log: str | None) -> dict[str, Any]:
    """Write ``folder``/`rig_NNNN.jsonl`, one file per rig boot, from the
    node's clock exchanges (the `x` lines of ``clock_files``, in name order)
    and the server's samples (``server_log``, `RigLog`'s file): SWEEP.md's
    layout, which `sweep.py` reads unchanged. An exchange belongs to the boot
    its `boot` names; within a boot the lines go in ESP-time order (an
    exchange by its `t2_us`, after the samples of its time); every file after
    the first starts with a `reboot` line. Exchanges of a boot the server
    logged no sample of make a file of their own at the end (processing drops
    an epoch without samples). The server's log is read as a stream, in its
    own order (by time, already): only the exchanges are held in memory.
    Nothing is written when `rig_*.jsonl` files are there already (a node
    that logs the rig itself). Returns what was written."""
    if any(_RIG_FILE.fullmatch(p.name) for p in folder.iterdir()):
        return {"files": [], "error": "the folder has rig_NNNN.jsonl files already"}
    path = folder / server_log if server_log else None
    if path is not None and path.is_file():
        boots = [r.get("boot") for r in _read_lines(path) if r.get("k") == "epoch"]
        if len(set(map(repr, boots))) < len(boots):
            # Exchanges name their boot: with one boot shared by two epochs (no
            # boot from an old firmware, or a rig that flaps) they cannot be told apart.
            log.warning("%s: two epochs of one boot (%s): the exchanges cannot be assigned, "
                        "the raw files are kept", folder, boots)
            return {"files": [], "error": "two epochs of the log have the same boot; the "
                    "clock and server files are kept as they are (python -m "
                    "orbiter_server.rig_log merge <scan folder> after fixing the log)"}
    exchanges: dict[Any, list[dict[str, Any]]] = {}
    count = 0
    for name in sorted(clock_files):
        for record in _read_lines(folder / name):
            if record.get("k") == "x" and _int(record.get("t2_us")) is not None:
                exchanges.setdefault(record.get("boot"), []).append(record)
                count += 1
    for xs in exchanges.values():
        xs.sort(key=lambda x: x["t2_us"])
    parts = _Parts(folder)
    samples = 0
    pending: list[dict[str, Any]] = []      # this epoch's exchanges not written yet
    at = 0
    try:
        for record in _read_lines(path) if path is not None and path.is_file() else ():
            k = record.get("k")
            if k == "epoch":
                for x in pending[at:]:
                    parts.write(x)
                parts.begin(record.get("boot"))
                pending, at = exchanges.pop(record.get("boot"), []), 0
                continue
            if k not in ("s", "ev", "gap"):
                continue
            t_us = record.get("t_us")
            if k != "gap" and isinstance(t_us, (int, float)):
                while at < len(pending) and pending[at]["t2_us"] < t_us:
                    parts.write(pending[at])
                    at += 1
            parts.write(record)
            samples += k == "s"
        for x in pending[at:]:
            parts.write(x)
        for boot, xs in exchanges.items():
            parts.begin(boot)
            for x in xs:
                parts.write(x)
        parts.end()
    except BaseException:
        parts.drop()
        raise
    return {"files": parts.written, "exchanges": count, "samples": samples,
            "epochs": len(parts.written), "error": None}


def merge_scan(scan_folder: Path) -> dict[str, Any]:
    """`merge` for a scan folder left unmerged (the log thread had not
    finished, or the server stopped first): its `sweep/clock_*.jsonl` with
    `sweep/rig_server_0001.jsonl`, when there is no `rig_*.jsonl` yet."""
    sweep = scan_folder / "sweep"
    if not sweep.is_dir():
        return {"files": [], "error": f"{sweep} is not a folder"}
    clocks = sorted(p.name for p in sweep.iterdir() if re.fullmatch(r"clock_[0-9]{4,6}\.jsonl", p.name))
    if not clocks:
        return {"files": [], "error": "no clock_NNNN.jsonl in the folder"}
    server_log = SERVER_LOG if (sweep / SERVER_LOG).is_file() else None
    return merge(sweep, clocks, server_log)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "merge":
        sys.exit("usage: python -m orbiter_server.rig_log merge <scan folder>")
    result = merge_scan(Path(sys.argv[2]))
    print(json.dumps(result))
    sys.exit(1 if result.get("error") else 0)
