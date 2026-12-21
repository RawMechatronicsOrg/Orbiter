"""The server's log of the rig's machine samples (rig_log.py): the poller
against a scripted `GET /poses` (pages, a ring that ran over, repeated
events, a reboot), the merge of those samples with a capture node's clock
exchanges into the `rig_NNNN.jsonl` layout processing reads, and a scan with
sweeps that logs the rig beside each kind of node: one that writes its own
rig log (kept, the server's beside it) and one that writes only its clock
exchanges (joined with the server's samples)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import camera_io
import rig_log
import storage
from esp_proxy import esp
from orbiter_model import model
from test_scan_sweep import Bench, FakeNode, bench, run, scan, with_sweeps  # noqa: F401

RIG = "http://esp.test"


class PoseLog:
    """The firmware's pose log (docs/SWEEP.md, `GET /poses`): a ring of
    `ring` samples, its events, a boot number; `add` stores samples 5 ms
    apart, `reboot` starts a new clock."""

    def __init__(self, ring: int = 1024, boot: int = 1111) -> None:
        self.ring = ring
        self.boot = boot
        self.seq = 0
        self.t_us = 1_000_000
        self.held: list[list[Any]] = []
        self.events: list[list[Any]] = []
        self.requests: list[dict[str, str]] = []
        self.lock = threading.Lock()

    def add(self, n: int, az: float = 10.0, flags: int = 8) -> None:
        with self.lock:
            for _ in range(n):
                self.held.append([self.seq, self.t_us, round(az + self.seq * 0.01, 3), 35.0,
                                  1000 + self.seq, -40, flags])
                self.seq += 1
                self.t_us += 5000
            del self.held[:-self.ring]

    def event(self, what: str, value: int) -> None:
        with self.lock:
            self.events = (self.events + [[self.t_us, what, value]])[-32:]

    def reboot(self, boot: int) -> None:
        with self.lock:
            self.boot, self.seq, self.t_us = boot, 0, 500_000
            self.held, self.events = [], []

    def reply(self, after: int | None, most: int) -> dict[str, Any]:
        with self.lock:
            start = 0 if after is None else after + 1
            first = self.held[0][0] if self.held else 0
            last = self.held[-1][0] if self.held else -1
            samples = [s for s in self.held if s[0] >= start][:most]
            return {"t2_us": self.t_us, "hz": 200, "first": first, "last": last,
                    "s": samples, "ev": list(self.events), "boot": self.boot,
                    "t3_us": self.t_us + 40}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/poses":
            return httpx.Response(404)
        params = dict(request.url.params)
        self.requests.append(params)
        after = int(params["after"]) if "after" in params else None
        return httpx.Response(200, json=self.reply(after, min(256, int(params.get("max", 256)))))


def serve(monkeypatch: pytest.MonkeyPatch, poses: Any) -> None:
    monkeypatch.setattr(rig_log, "open_client", lambda base: httpx.Client(
        base_url=base, transport=httpx.MockTransport(poses)))


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def poll_all(log: rig_log.RigLog, out: Any) -> None:
    """Poll as the thread does, without its pauses."""
    with rig_log.open_client(log.base_url) as client:
        while log._poll(client, out):
            pass


# ── the poller ───────────────────────────────────────────────────────────


def test_pages_are_read_until_the_ring_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = PoseLog()
    poses.add(600)
    serve(monkeypatch, poses)
    log = rig_log.RigLog(RIG, tmp_path)
    with open(tmp_path / "log.jsonl", "w", encoding="utf-8") as out:
        poll_all(log, out)
        poses.add(10)
        poll_all(log, out)
    got = lines(tmp_path / "log.jsonl")
    assert got[0] == {"k": "epoch", "boot": 1111, "hz": 200, "t2_us": 1_000_000 + 600 * 5000}
    seqs = [r["seq"] for r in got if r["k"] == "s"]
    assert seqs == list(range(610))
    assert got[1] == {"k": "s", "seq": 0, "t_us": 1_000_000, "az": 10.0, "el": 35.0,
                      "az_steps": 1000, "el_steps": -40, "f": 8}
    # The first page from the oldest held, then after the last one taken.
    assert "after" not in poses.requests[0] and poses.requests[1]["after"] == "255"
    assert all(r["max"] == "256" for r in poses.requests)
    assert (log.samples, log.gaps, log.epochs) == (610, 0, 1)


def test_samples_the_ring_lost_are_a_gap_and_events_are_written_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = PoseLog(ring=100)
    poses.add(50)
    poses.event("laser", 1)
    serve(monkeypatch, poses)
    log = rig_log.RigLog(RIG, tmp_path)
    with open(tmp_path / "log.jsonl", "w", encoding="utf-8") as out:
        poll_all(log, out)
        poses.add(300)                       # more than the ring holds before the next poll
        poses.event("laser", 0)
        poll_all(log, out)
    got = lines(tmp_path / "log.jsonl")
    assert {"k": "gap", "after": 49, "first": 250} in got
    seqs = [r["seq"] for r in got if r["k"] == "s"]
    assert seqs == list(range(50)) + list(range(250, 350))
    events = [(r["what"], r["v"]) for r in got if r["k"] == "ev"]
    assert events == [("laser", 1), ("laser", 0)]
    assert (log.gaps, log.events) == (1, 2)


def test_a_reboot_starts_another_epoch_from_its_oldest_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = PoseLog()
    poses.add(300)
    serve(monkeypatch, poses)
    log = rig_log.RigLog(RIG, tmp_path)
    with open(tmp_path / "log.jsonl", "w", encoding="utf-8") as out:
        poll_all(log, out)
        poses.reboot(2222)
        poses.add(400)                       # the new clock's sequence passes the old `after`
        poll_all(log, out)
    got = lines(tmp_path / "log.jsonl")
    epochs = [i for i, r in enumerate(got) if r["k"] == "epoch"]
    assert [got[i]["boot"] for i in epochs] == [1111, 2222]
    second = [r["seq"] for r in got[epochs[1]:] if r["k"] == "s"]
    assert second == list(range(400))        # nothing of the new clock skipped
    assert log.epochs == 2


def test_a_page_that_adds_nothing_is_not_asked_again_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The rig says it holds up to 100 but gives nothing new (filtered samples,
    # or a reply that ignores `after`): the thread waits its pause.
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"t2_us": 5, "hz": 200, "first": 0, "last": 100,
                                         "s": [], "ev": [], "boot": 1})

    serve(monkeypatch, reply)
    log = rig_log.RigLog(RIG, tmp_path)
    with rig_log.open_client(RIG) as client, open(tmp_path / "log.jsonl", "w") as out:
        assert log._poll(client, out) is False
    # ... and one that did add samples below `last` is asked again
    poses = PoseLog()
    poses.add(300)
    serve(monkeypatch, poses)
    log = rig_log.RigLog(RIG, tmp_path)
    with rig_log.open_client(RIG) as client, open(tmp_path / "log.jsonl", "w") as out:
        assert log._poll(client, out) is True


def test_the_thread_names_its_file_at_the_stop_and_takes_the_last_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    poses = PoseLog()
    serve(monkeypatch, poses)
    log = rig_log.RigLog(RIG, tmp_path, every_s=0.01)
    log.start()
    for _ in range(5):
        poses.add(40)
        time.sleep(0.03)
    poses.add(7)                             # after the last poll, before the stop
    figures = log.stop()
    assert figures["file"] == rig_log.SERVER_LOG
    assert sorted(p.name for p in tmp_path.iterdir()) == [rig_log.SERVER_LOG]
    got = lines(tmp_path / rig_log.SERVER_LOG)
    assert [r["seq"] for r in got if r["k"] == "s"] == list(range(207))
    assert figures["samples"] == 207 and figures["failed"] == 0


def test_no_sample_no_file_and_the_failure_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host", request=request)

    serve(monkeypatch, down)
    log = rig_log.RigLog(RIG, tmp_path, every_s=0.01)
    log.start()
    time.sleep(0.05)
    figures = log.stop()
    assert list(tmp_path.iterdir()) == []
    assert figures["file"] is None and figures["failed"] >= 1
    assert "no route to host" in figures["last_error"]


# ── the merge ────────────────────────────────────────────────────────────


def exchange(phone_ns: int, esp_us: int, boot: int | None, delay_ns: int = 2_000_000) -> dict:
    """A clock exchange whose reference reads `esp_us` when the camera clock
    reads `phone_ns`, with a symmetric round trip of `delay_ns`."""
    out = {"k": "x", "t1_ns": phone_ns - delay_ns // 2, "t2_us": esp_us,
           "t3_us": esp_us + 50, "t4_ns": phone_ns + delay_ns // 2 + 50_000}
    if boot is not None:
        out["boot"] = boot
    return out


def write_lines(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def two_boot_folder(folder: Path) -> None:
    """The node's exchanges over two rig boots (phone = esp·1000 + 7e12 ns in
    the first, + 9e12 in the second) in two clock files, and the server's
    samples of both boots."""
    folder.mkdir(parents=True)
    first = [exchange(7_000_000_000_000 + t * 1000, t, 1111) for t in range(1_000_000, 3_000_000, 100_000)]
    second = [exchange(9_000_000_000_000 + t * 1000, t, 2222) for t in range(500_000, 1_500_000, 100_000)]
    write_lines(folder / "clock_0001.jsonl", first[:12])
    write_lines(folder / "clock_0002.jsonl", first[12:] + second)
    def sample(i: int) -> dict:
        return {"k": "s", "seq": i, "t_us": 1_000_000 + 5000 * i, "az": 0.03 * i, "el": 35.0,
                "az_steps": i, "el_steps": 0, "f": 9}

    # As the poller writes it: a gap before the page after it, events after
    # the samples of their page.
    server = [{"k": "epoch", "boot": 1111, "hz": 200, "t2_us": 1_000_000}]
    server += [sample(i) for i in range(199)]
    server += [{"k": "gap", "after": 198, "first": 200}]
    server += [sample(i) for i in range(200, 400)]
    server += [{"k": "ev", "t_us": 1_200_000, "what": "laser", "v": 1}]
    server += [{"k": "epoch", "boot": 2222, "hz": 200, "t2_us": 500_000}]
    server += [{"k": "s", "seq": i, "t_us": 500_000 + 5000 * i, "az": 90.0, "el": 45.0,
                "az_steps": i, "el_steps": 0, "f": 8} for i in range(200)]
    write_lines(folder / rig_log.SERVER_LOG, server)


def test_the_merge_writes_one_rig_file_per_boot_in_esp_time_order(tmp_path: Path) -> None:
    folder = tmp_path / "sweep"
    two_boot_folder(folder)
    result = rig_log.merge(folder, ["clock_0002.jsonl", "clock_0001.jsonl"], rig_log.SERVER_LOG)
    assert result == {"files": ["rig_0001.jsonl", "rig_0002.jsonl"], "exchanges": 30,
                      "samples": 599, "epochs": 2, "error": None}
    one, two = lines(folder / "rig_0001.jsonl"), lines(folder / "rig_0002.jsonl")
    assert {r["k"] for r in one} == {"x", "s", "ev", "gap"}
    assert sum(r["k"] == "x" for r in one) == 20 and sum(r["k"] == "s" for r in one) == 399
    assert two[0] == {"k": "reboot", "boot": 2222}
    assert all(r.get("boot") in (2222, None) for r in two)
    # Exchanges and samples in ESP-time order (an exchange by its t2); a gap
    # before the sample after it; events where the server logged them (their
    # order does not matter: processing takes them as a set).
    times = [r.get("t2_us", r.get("t_us")) for r in one if r["k"] in ("x", "s")]
    assert times == sorted(times)
    gap = next(i for i, r in enumerate(one) if r["k"] == "gap")
    assert one[gap + 1]["k"] == "s" and one[gap + 1]["seq"] == 200
    assert not list(folder.glob(".*"))       # no temporary file left


def test_processing_reads_the_merged_log_as_a_node_s_own(tmp_path: Path) -> None:
    sweep = pytest.importorskip("orbiter_native.sweep")
    scan_dir = tmp_path / "scans" / "scan-1"
    two_boot_folder(scan_dir / "sweep")
    (scan_dir / "manifest.json").write_text(json.dumps(
        {"sweep": {"camera": {"video_size": [4000, 3000]}}}), encoding="utf-8")
    rig_log.merge(scan_dir / "sweep", ["clock_0001.jsonl", "clock_0002.jsonl"],
                  rig_log.SERVER_LOG)
    epochs = sweep.epochs(sweep.load(scan_dir).records)
    assert len(epochs) == 2
    first, second = epochs
    # Each epoch has its own clock, fitted to its own exchanges.
    assert first.clock.esp_us(7_000_000_000_000 + 2_000_000 * 1000) == pytest.approx(
        2_000_000, abs=200)
    assert second.clock.esp_us(9_000_000_000_000 + 1_000_000 * 1000) == pytest.approx(
        1_000_000, abs=200)
    assert first.gaps == 1


def test_exchanges_of_a_boot_without_samples_and_a_node_s_own_log(tmp_path: Path) -> None:
    folder = tmp_path / "sweep"
    folder.mkdir()
    write_lines(folder / "clock_0001.jsonl",
                [exchange(5_000_000_000, 100, 7), exchange(6_000_000_000, 200, None),
                 {"k": "note", "text": "a line of another kind is skipped"}])
    result = rig_log.merge(folder, ["clock_0001.jsonl"], None)
    assert result["files"] == ["rig_0001.jsonl", "rig_0002.jsonl"]
    assert result["samples"] == 0
    assert lines(folder / "rig_0002.jsonl")[0] == {"k": "reboot", "boot": None}
    # A folder with a rig log already (a node that logs the rig itself): nothing written.
    again = rig_log.merge(folder, ["clock_0001.jsonl"], None)
    assert again["files"] == [] and "already" in again["error"]


def test_two_epochs_of_one_boot_are_not_merged_and_the_raw_files_stay(tmp_path: Path) -> None:
    folder = tmp_path / "sweep"
    folder.mkdir()
    write_lines(folder / "clock_0001.jsonl", [exchange(5_000_000_000, 100, None)])
    server = []
    for _ in range(2):                      # an old firmware: no boot, two epochs
        server += [{"k": "epoch", "boot": None, "hz": 200, "t2_us": 1},
                   {"k": "s", "seq": 0, "t_us": 1000, "az": 0.0, "el": 0.0,
                    "az_steps": 0, "el_steps": 0, "f": 0}]
    write_lines(folder / rig_log.SERVER_LOG, server)
    result = rig_log.merge(folder, ["clock_0001.jsonl"], rig_log.SERVER_LOG)
    assert result["files"] == [] and "same boot" in result["error"]
    assert sorted(p.name for p in folder.iterdir()) == ["clock_0001.jsonl", rig_log.SERVER_LOG]


def test_a_failed_merge_leaves_no_file_so_a_retry_can_write_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = tmp_path / "sweep"
    two_boot_folder(folder)
    write = rig_log._Parts.write

    def failing(self: Any, record: dict) -> None:
        if self.written:                     # the first file is complete: fail in the second
            raise OSError("disk full")
        write(self, record)

    monkeypatch.setattr(rig_log._Parts, "write", failing)
    with pytest.raises(OSError):
        rig_log.merge(folder, ["clock_0001.jsonl", "clock_0002.jsonl"], rig_log.SERVER_LOG)
    assert not [p for p in folder.iterdir() if p.name.startswith(("rig_0", "."))]
    monkeypatch.undo()
    again = rig_log.merge(folder, ["clock_0001.jsonl", "clock_0002.jsonl"], rig_log.SERVER_LOG)
    assert again["files"] == ["rig_0001.jsonl", "rig_0002.jsonl"]


def test_the_cli_merges_a_scan_folder_left_unmerged(tmp_path: Path) -> None:
    two_boot_folder(tmp_path / "sweep")
    result = rig_log.merge_scan(tmp_path)
    assert result["files"] == ["rig_0001.jsonl", "rig_0002.jsonl"] and result["error"] is None
    # once rig files exist it is refused, as `merge` is
    assert "already" in rig_log.merge_scan(tmp_path)["error"]
    assert "not a folder" in rig_log.merge_scan(tmp_path / "nowhere")["error"]


# ── a scan with sweeps ───────────────────────────────────────────────────


class LivePoses(PoseLog):
    """The pose log of the bench's turning table: every request first adds
    the samples of the time since the last one, at 200 Hz."""

    def __init__(self, rig: Any) -> None:
        super().__init__()
        self.rig = rig
        self.since = time.monotonic()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        now = time.monotonic()
        n = int((now - self.since) * 200)
        if n:
            self.since += n / 200
            self.add(n, az=self.rig.az_now())
        return super().__call__(request)


class ClockNode(FakeNode):
    """A capture node that logs only its clock exchanges, against the rig's
    pose log, as `clock_0001.jsonl` (HOSTED.md, "Clock")."""

    def __init__(self, timeline: list[str], poses: PoseLog) -> None:
        super().__init__(timeline)
        self.poses = poses

    def handler(self, request: httpx.Request) -> httpx.Response:
        resp = super().handler(request)
        if self.files.pop("rig_0001.jsonl", None) is not None:
            t = self.poses.t_us
            self.files["clock_0001.jsonl"] = "".join(
                json.dumps(exchange(3_000_000_000_000 + (t - k * 10_000) * 1000,
                                    t - k * 10_000, self.poses.boot)) + "\n"
                for k in range(20, 0, -1)).encode()
        return resp


@pytest.fixture
def posed(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> LivePoses:  # noqa: F811
    """The bench's rig with a pose log the server polls."""
    poses = LivePoses(bench.rig)
    serve(monkeypatch, poses)
    monkeypatch.setattr(esp, "has_pose_log", lambda: True)
    monkeypatch.setattr(rig_log, "POLL_EVERY_S", 0.02)
    return poses


def test_beside_a_node_that_logs_the_rig_the_server_s_log_is_kept(
    bench: Bench, posed: LivePoses,  # noqa: F811
) -> None:
    run(scan(bench, with_sweeps()))
    folder = bench.storage_dir / "scans" / model.current_scan_id / "sweep"
    names = {p.name for p in folder.iterdir()}
    assert {"rig_0001.jsonl", rig_log.SERVER_LOG, "run.json"} <= names
    assert (folder / "rig_0001.jsonl").read_bytes() == b'{"k":"x"}\n'     # the node's, as it is
    samples = [r for r in lines(folder / rig_log.SERVER_LOG) if r["k"] == "s"]
    assert len(samples) > 10 and [s["seq"] for s in samples] == list(range(len(samples)))
    record = storage.read_manifest(model.current_scan_id).sweep
    assert record["rig_log"]["file"] == rig_log.SERVER_LOG
    assert record["rig_log"]["samples"] == len(samples) and record["rig_log"]["epochs"] == 1
    assert record["rig_merge"] is None
    assert rig_log.SERVER_LOG not in [f["name"] for f in record["files"]]


def test_with_a_node_that_logs_only_its_clock_the_logs_are_joined(
    bench: Bench, posed: LivePoses, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    node = ClockNode(bench.rig.timeline, posed)
    transport = httpx.MockTransport(node.handler)
    monkeypatch.setattr(camera_io, "_client", lambda: httpx.AsyncClient(transport=transport))
    bench.node = node
    run(scan(bench, with_sweeps()))
    folder = bench.storage_dir / "scans" / model.current_scan_id / "sweep"
    names = {p.name for p in folder.iterdir()}
    assert {"clock_0001.jsonl", "rig_0001.jsonl", rig_log.SERVER_LOG, "run.json"} <= names
    assert node.files == {}                  # the clock file fetched and freed like any other
    merged = lines(folder / "rig_0001.jsonl")
    assert sum(r["k"] == "x" for r in merged) == 20
    assert sum(r["k"] == "s" for r in merged) == bench.record["rig_log"]["samples"] > 10
    record = storage.read_manifest(model.current_scan_id).sweep
    assert record["rig_merge"] == {"files": ["rig_0001.jsonl"], "exchanges": 20,
                                   "samples": record["rig_log"]["samples"], "epochs": 1,
                                   "error": None}
    assert "clock_0001.jsonl" in [f["name"] for f in record["files"]]


def test_the_join_waits_for_a_log_thread_that_has_not_stopped(
    bench: Bench, posed: LivePoses, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    node = ClockNode(bench.rig.timeline, posed)
    transport = httpx.MockTransport(node.handler)
    monkeypatch.setattr(camera_io, "_client", lambda: httpx.AsyncClient(transport=transport))
    monkeypatch.setattr(rig_log.RigLog, "running", property(lambda self: True))
    bench.node = node
    run(scan(bench, with_sweeps()))
    folder = bench.storage_dir / "scans" / model.current_scan_id / "sweep"
    assert not [p for p in folder.iterdir() if p.name.startswith("rig_0")]
    assert "had not stopped" in bench.record["rig_merge"]["error"]


def test_a_rig_without_a_pose_log_is_not_polled(bench: Bench) -> None:  # noqa: F811
    run(scan(bench, with_sweeps()))
    record = bench.record
    assert record["rig_log"] is None and record["rig_merge"] is None
    assert not any(p.name.startswith(("rig_server", ".rig_server"))
                   for p in (bench.storage_dir / "scans" / model.current_scan_id
                             / "sweep").iterdir())


def test_the_poller_does_not_run_on_the_event_loop(
    bench: Bench, posed: LivePoses, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    """Every request to the rig's pose log comes from the poller's thread."""
    threads: set[str] = set()

    def noted(request: httpx.Request) -> httpx.Response:
        threads.add(threading.current_thread().name)
        return posed(request)

    serve(monkeypatch, noted)
    run(scan(bench, with_sweeps()))
    assert threads == {"orbiter.rig_log"}
    assert bench.record["rig_log"]["samples"] > 0
