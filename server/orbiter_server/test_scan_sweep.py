"""A scan with sweeps (docs/SWEEP.md, "Scan with sweeps"): the stops shot as
always, every move between two of them a laser sweep the capture node films —
against a fake rig whose table turns while it spins, a fake pose stream that
feeds its azimuth to the model, and a fake capture node that records. The
order of the calls, the wrap at 360°, the closing sweep, the spin direction,
a sweep that times out, a scan stopped mid-sweep, the node's files fetched
and checked, and a plan without sweeps left as it was."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import camera_io
import commands
import scan_task
import storage
from config import settings
from esp_proxy import esp
from models import DiscretePlan, MotionPlan, ScanPathPoint, SweepPlan
from orbiter_model import model
from test_rig_control import MOTOR_CAL, FakeRig, connect

NODE = "http://node.test:8080"
#: The fake table turns this many times faster than its step rate says, so a
#: sweep takes a fraction of a second.
FAST = 200.0
#: Two rings of two stops; the second ring is staggered.
TWO_RINGS = [ScanPathPoint(index=0, az_deg=0.0, el_deg=0.0),
             ScanPathPoint(index=1, az_deg=180.0, el_deg=0.0),
             ScanPathPoint(index=2, az_deg=90.0, el_deg=30.0),
             ScanPathPoint(index=3, az_deg=270.0, el_deg=30.0)]
#: What the model is put back to after each test.
MODEL_KEYS = ("light", "laser", "control", "esp_online", "runner", "rig_features",
              "scan_running", "scan_action", "captures", "scan_failed_points",
              "scan_progress", "scan_total", "motor_cal", "axes", "motion_plan",
              "spinning_az", "spinning_el", "az", "el", "camera_url", "camera_kind",
              "camera_node", "current_scan_id", "machine_captured", "scan_dirty",
              "scan_saved_at", "scans", "calibration_status")


class TurningRig(FakeRig):
    """The fake firmware with a table that turns while AZ spins: `cw_sign`
    says which way `dir: cw` turns the azimuth, `stalls` spins leave it where
    it is. Light, laser and spin calls go on the shared `timeline`."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cw_sign = 1
        self.scale = FAST
        self.stalls = 0
        self.az, self.el = 0.0, 0.0
        self._rate, self._since = 0.0, time.monotonic()
        self.timeline: list[str] = []

    def az_now(self) -> float:
        return (self.az + self._rate * (time.monotonic() - self._since)) % 360.0

    def freeze(self, rate: float = 0.0) -> None:
        self.az, self._since, self._rate = self.az_now(), time.monotonic(), rate

    def state(self) -> dict[str, Any]:
        out = super().state()
        out["azimuth"], out["elevation"] = {"angle_deg": self.az_now()}, {"angle_deg": self.el}
        return out

    def post(self, path: str, body: dict[str, Any], owner: str | None) -> httpx.Response:
        resp = super().post(path, body, owner)
        if resp.status_code >= 400:
            return resp
        if path == "/spin" and body["axis"] == "az":
            sign = self.cw_sign if body["dir"] == "cw" else -self.cw_sign
            rate = sign * body["step_hz"] / MOTOR_CAL["az"]["steps_per_deg"] * self.scale
            if self.stalls:
                self.stalls -= 1
                rate = 0.0
            self.freeze(rate)
            self.spinning.add("az")
            self.timeline.append(f"spin {body['dir']}")
        elif path in ("/spin/stop", "/stop"):
            self.freeze()
            self.timeline.append("spin stop")
            # The next pose frame says so (the feeder ticks only every ~15 ms
            # on Windows, longer than the rest of a fast fake run can take).
            model.update(spinning_az=False)
        elif path == "/light":
            self.timeline.append(f"light {body['mode']}")
        elif path == "/laser":
            self.timeline.append(f"laser {'on' if body['enabled'] else 'off'}")
        return resp


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeNode:
    """The capture node's recording (SWEEP.md, "Capture node: recording"):
    a chunk and its sidecar for every stretch filmed, the rig log and
    `run.json` at the close; every answer is the recording's state."""

    def __init__(self, timeline: list[str]) -> None:
        self.timeline = timeline
        self.records = True
        self.refuse_open: tuple[int, str] | None = None
        self.rec_id: str | None = None
        self.state = "none"
        self.opened: dict[str, Any] | None = None
        self.files: dict[str, bytes] = {}
        self.chunks = 0
        #: name -> transfers served damaged (-1: every one)
        self.damaged: dict[str, int] = {}
        self.sha_header = True
        #: `/record/start` calls answered 503 (the camera could not film).
        self.refuse_starts = 0
        #: Why this phone cannot record: no `capabilities.record`, and every
        #: `/record` route answers 503 with it.
        self.cannot_record: str | None = None
        #: `/record/close` calls that get no answer (the Wi-Fi drops them).
        self.close_drops = 0
        self.close_times: list[float] = []
        self.fetched: list[str] = []
        self.deleted: list[str] = []

    def answer(self) -> dict[str, Any]:
        closed = self.state == "closed"
        return {"rec_id": self.rec_id, "state": self.state,
                "files": [{"name": n, "size": len(d), "sha256": sha(d)}
                          for n, d in sorted(self.files.items())],
                "camera": {"video_size": [4000, 3000], "fps": 30, "codec": "video/hevc"},
                # The rig log's statistics: final once closed.
                "rig": {"address": "esp.test", "pose_hz": 200,
                        "samples": 5000 if closed else 10},
                "frames": 30 * self.chunks, "chunks": self.chunks,
                "physical_ids": ["2"], "error": None,
                **({"outcome": "done", "reason": ""} if closed else {})}

    def _end_stretch(self) -> None:
        if self.state == "filming":
            self.chunks += 1
            n = f"{self.chunks:04d}"
            self.files[f"video_{n}.mp4"] = b"\x00\x00\x00\x18ftypisom" + n.encode() * 64
            self.files[f"video_{n}.json"] = json.dumps({"chunk": self.chunks}).encode()
        self.state = "open"

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        body = json.loads(request.content) if request.content else {}
        if path == "/status":
            return httpx.Response(200, json={"app": "camerastreamer", "state": "ready",
                                             "mode": "locked", "camera_id": "0"})
        if path == "/capabilities":
            caps: dict[str, Any] = {"camera_id": "0", "sensor_orientation": 90}
            if self.records and self.cannot_record is None:
                caps["record"] = {"version": 1, "idle_close_s": 60.0,
                                  "routes": ["POST /record/open"], "files": []}
            return httpx.Response(200, json=caps)
        if path.startswith("/record/") and self.cannot_record is not None:
            return httpx.Response(503, json={"error": self.cannot_record})
        if path == "/record/open":
            if self.refuse_open is not None:
                code, message = self.refuse_open
                return httpx.Response(code, json={"error": message})
            if self.state in ("open", "filming"):
                return httpx.Response(409, json={"error": f"recording {self.rec_id} is open"})
            self.rec_id, self.state, self.opened = body["rec_id"], "open", body
            self.timeline.append("record open")
            return httpx.Response(200, json=self.answer())
        if path in ("/record/start", "/record/stop", "/record/close"):
            op = path.rsplit("/", 1)[1]
            if body.get("rec_id") != self.rec_id:
                return httpx.Response(409, json={"error": "not the recording open"})
            if op == "close":
                self.close_times.append(time.monotonic())
                if self.close_drops:
                    self.close_drops -= 1
                    raise httpx.ConnectError("no route to host", request=request)
                if self.state != "closed":
                    self._end_stretch()
                    self.files["rig_0001.jsonl"] = b'{"k":"x"}\n'
                    self.files["run.json"] = b'{"outcome":"done"}'
                    self.state = "closed"
            elif self.state not in ("open", "filming"):
                return httpx.Response(409, json={"error": "no recording is open"})
            elif op == "start":
                if self.refuse_starts:
                    self.refuse_starts -= 1
                    return httpx.Response(503, json={"error": "no frame within 3 s"})
                self.state = "filming"
            else:
                self._end_stretch()
            self.timeline.append(f"record {op}")
            return httpx.Response(200, json=self.answer())
        if path == f"/record/{self.rec_id}" and method == "GET":
            return httpx.Response(200, json=self.answer())
        prefix = f"/record/{self.rec_id}/files/"
        if path.startswith(prefix):
            name = path[len(prefix):]
            if name not in self.files:
                return httpx.Response(404, json={"error": f"no file {name}"})
            if method == "DELETE":
                del self.files[name]
                self.deleted.append(name)
                return httpx.Response(200, json={"deleted": name})
            data = self.files[name]
            self.fetched.append(name)
            headers = {"X-File-Sha256": sha(data)} if self.sha_header else {}
            if self.damaged.get(name):
                if self.damaged[name] > 0:
                    self.damaged[name] -= 1
                data = b"#" + data[1:]           # a byte lost on the way
            return httpx.Response(200, content=data, headers=headers)
        return httpx.Response(404, json={"error": f"no route {path}"})


class Bench:
    def __init__(self, rig: TurningRig, node: FakeNode, storage_dir: Path) -> None:
        self.rig, self.node, self.storage_dir = rig, node, storage_dir

    @property
    def timeline(self) -> list[str]:
        return self.rig.timeline

    @property
    def record(self) -> dict[str, Any]:
        assert scan_task._sweep_record is not None
        return scan_task._sweep_record[1]


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    before = {k: getattr(model, k) for k in MODEL_KEYS}
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "scan_move_settle_s", 0.0)
    monkeypatch.setattr(settings, "scan_light_settle_s", 0.0)
    rig = connect(monkeypatch, TurningRig())
    node = FakeNode(rig.timeline)
    transport = httpx.MockTransport(node.handler)
    monkeypatch.setattr(camera_io, "_client", lambda: httpx.AsyncClient(transport=transport))
    camera_io._node_cache.clear()
    camera_io._caps_cache.clear()

    async def move(az: float, el: float) -> None:
        rig.freeze()
        rig.az, rig.el = az % 360.0, el
        model.update(az=rig.az, el=el)
        rig.timeline.append(f"move {az:g} {el:g}")

    async def trigger(shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        # The node refuses a still while it films; the scan must never ask.
        assert node.state != "filming", "a still was asked for while the node filmed"
        rig.timeline.append(f"shot {meta['index']}")
        return {"id": shot_id, "state": "exposed"}

    async def fetch(shot_id: str) -> tuple[bytes, dict[str, Any]]:
        return b"jpeg", {"id": shot_id, "verified": True, "deviations": [],
                         "profile_fingerprint": "abc123", "frame": {"iso": 100}}

    async def yes() -> bool:
        return True

    async def preset(_is_node: bool) -> str:
        return "native"

    async def nothing(*_args: Any) -> None:
        return None

    def save(scan_id: str, meta: Any, raw: bytes) -> tuple[str, None, None, None, int, int]:
        return f"cap-{meta.index}", None, None, None, 4032, 3024

    monkeypatch.setattr(scan_task, "plan_scan_path", lambda *_a: list(TWO_RINGS))
    monkeypatch.setattr(scan_task, "esp_move", move)
    monkeypatch.setattr(camera_io, "is_capture_node", yes)
    monkeypatch.setattr(camera_io, "capture_preset", preset)
    monkeypatch.setattr(camera_io, "trigger_shot", trigger)
    monkeypatch.setattr(camera_io, "fetch_shot", fetch)
    monkeypatch.setattr(camera_io, "release_shot", nothing)
    monkeypatch.setattr(camera_io, "set_torch", nothing)
    monkeypatch.setattr(camera_io, "require_ready", nothing)
    monkeypatch.setattr(scan_task.storage, "save_capture_with_thumb", save)
    monkeypatch.setattr(scan_task, "_persist_capture_now", nothing)
    monkeypatch.setattr(scan_task, "_OP_BACKOFF_S", (0.0, 0.0))
    monkeypatch.setattr(scan_task, "_SWEEP_FETCH_EVERY_S", 0.05)
    monkeypatch.setattr(scan_task, "_sweep_record", None)
    monkeypatch.setattr(scan_task, "_shutting_down", False)
    monkeypatch.setattr(scan_task, "_RECORD_RETRY_PAUSE_S", 0.01)
    monkeypatch.setattr(esp, "_POST_RETRY_BACKOFF_S", 0.0)
    model.update(camera_url=NODE, calibration_status="none", captures=[],
                 scan_failed_points=[], scan_progress=0, scan_running=False)
    scan_task._abort.clear()
    yield Bench(rig, node, tmp_path)
    scan_task._abort.clear()
    model.update(**before)
    camera_io._node_cache.clear()
    camera_io._caps_cache.clear()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def with_sweeps(light: str = "cross", actions: list[str] | None = None) -> DiscretePlan:
    """A plan with sweeps; the `bench` fixture makes its path `TWO_RINGS`."""
    return DiscretePlan(el_start_deg=0, el_max_deg=30, el_steps=1, az_step_deg=180,
                        actions=actions or ["photo"], sweep=SweepPlan(light=light))


async def feed_poses(rig: TurningRig) -> None:
    """The pose stream: the table's azimuth into the model, ~200 Hz."""
    while True:
        model.update(az=rig.az_now(), spinning_az="az" in rig.spinning)
        await asyncio.sleep(0.005)


async def scan(bench: Bench, plan: DiscretePlan,
               meanwhile: Any = None) -> None:
    """`start_scan` with `plan`, the pose stream running, until the run ends;
    `meanwhile` (a coroutine function) runs beside it."""
    await esp._hydrate()
    feeder = asyncio.create_task(feed_poses(bench.rig))
    try:
        await commands.dispatch(
            "start_scan", {"motion_plan": MotionPlan(discrete=plan).model_dump(mode="json")})
        if meanwhile is not None:
            await meanwhile()
        # Waited for, not awaited: a run ended by a shutdown ends cancelled.
        await asyncio.wait({scan_task._scan_task})
    finally:
        feeder.cancel()


async def run_discrete(bench: Bench, plan: DiscretePlan) -> None:
    await esp._hydrate()
    feeder = asyncio.create_task(feed_poses(bench.rig))
    try:
        await scan_task._run_discrete("scan-1", plan)
    finally:
        feeder.cancel()


SWEEP_CALLS = ["light cross", "laser on", "record start", "spin cw", "spin stop",
               "record stop", "laser off", "light off"]


# ── the run ──────────────────────────────────────────────────────────────


def test_a_two_ring_scan_sweeps_between_its_stops_in_order(bench: Bench) -> None:
    run(scan(bench, with_sweeps()))
    assert bench.timeline == [
        "record open",                       # before anything moves
        "laser off", "light off",            # a plan with sweeps starts from a dark rig
        "move 0 0", "shot 0",
        *SWEEP_CALLS, "move 180 0", "shot 1",
        *SWEEP_CALLS, "move 90 30", "shot 2",        # ring change: the sweep at EL 0
        *SWEEP_CALLS, "move 270 30", "shot 3",
        *SWEEP_CALLS,                                # the closing sweep
        "record close",
        "laser off", "light off",            # the run's own teardown
    ]
    record = bench.record
    assert [(s["from"], s["to"], s["el_deg"], s["az_from_deg"], s["az_to_deg"], s["outcome"])
            for s in record["segments"]] == [
        (0, 1, 0.0, 0.0, 180.0, "done"),
        (1, 2, 0.0, 180.0, 450.0, "done"),     # crosses 360: 180 -> 90 + 360
        (2, 3, 30.0, 90.0, 270.0, "done"),
        (3, 2, 30.0, 270.0, 450.0, "done"),    # the last ring closed: on to 90 + 360
    ]
    for s in record["segments"]:
        travel = s["az_to_deg"] - s["az_from_deg"] - record["lead_deg"]
        assert travel <= s["turned_deg"] < travel + 60
    assert record["direction"] == "cw"
    assert record["step_hz"] == round(3.0 * MOTOR_CAL["az"]["steps_per_deg"])
    assert record["closed"] == {"state": "closed", "outcome": "done", "reason": "", "frames": 120,
                                "chunks": 4, "physical_ids": ["2"], "error": None}
    assert record["camera"]["codec"] == "video/hevc"
    # The node was asked for the plan's film and the rig the proxy talks to.
    assert bench.node.opened == {"rec_id": record["rec_id"], "rig": "esp.test", "chunk_s": 5.0,
                                 "fps": 30, "bitrate": 80_000_000, "bitrate_mode": "vbr"}
    # Every photo, none under the sweep's light; the rig ends still, dark, released.
    assert [(c["index"], c["light"], c["laser"]) for c in model.captures] == [
        (i, "off", False) for i in range(4)]
    assert model.scan_failed_points == []
    rig = bench.rig
    assert (rig.spinning, rig.light, rig.laser_on, rig.holder) == (set(), "off", False, None)


def test_the_files_come_into_the_scan_and_leave_the_node(bench: Bench) -> None:
    run(scan(bench, with_sweeps()))
    scan_id = model.current_scan_id
    folder = bench.storage_dir / "scans" / scan_id / "sweep"
    names = [f"video_{n:04d}.{ext}" for n in range(1, 5) for ext in ("json", "mp4")]
    assert sorted(p.name for p in folder.iterdir()) == sorted(names + ["rig_0001.jsonl",
                                                                         "run.json"])
    assert bench.node.files == {}                # each freed once stored
    record = bench.record
    assert record["left_on_node"] == [] and record["fetch_error"] is None
    for f in record["files"]:
        data = (folder / f["name"]).read_bytes()
        assert (len(data), sha(data)) == (f["size"], f["sha256"])
    # The saved manifest carries the sweep block.
    manifest = storage.read_manifest(scan_id)
    assert manifest.sweep is not None
    assert len(manifest.sweep["segments"]) == 4 and len(manifest.sweep["files"]) == 10
    assert manifest.sweep["plan"]["light"] == "cross"


def test_a_sweep_leaving_a_ring_closes_it(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ring 0 starts at 90°, ring 1 at 0°: the sweep off ring 0 goes on past
    ring 1's first stop to 90 + 360, and the move onto the stop comes back."""
    monkeypatch.setattr(scan_task, "plan_scan_path", lambda *_a: [
        ScanPathPoint(index=0, az_deg=90.0, el_deg=0.0),
        ScanPathPoint(index=1, az_deg=270.0, el_deg=0.0),
        ScanPathPoint(index=2, az_deg=0.0, el_deg=30.0),
        ScanPathPoint(index=3, az_deg=180.0, el_deg=30.0)])
    run(run_discrete(bench, with_sweeps()))
    assert [(s["from"], s["to"], s["az_from_deg"], s["az_to_deg"])
            for s in bench.record["segments"]] == [
        (0, 1, 90.0, 270.0), (1, 2, 270.0, 450.0), (2, 3, 0.0, 180.0), (3, 2, 180.0, 360.0)]
    assert "move 0 30" in bench.timeline


@pytest.mark.parametrize(("cw_sign", "spins", "direction"), [
    (1, ["spin cw", "spin stop"] * 4, "cw"),
    # cw turns the azimuth down: the first sweep stops and turns the other way.
    (-1, ["spin cw", "spin stop", "spin ccw", "spin stop"] + ["spin ccw", "spin stop"] * 3, "ccw"),
])
def test_the_first_sweep_finds_the_direction_that_turns_up(
    bench: Bench, cw_sign: int, spins: list[str], direction: str,
) -> None:
    bench.rig.cw_sign = cw_sign
    run(scan(bench, with_sweeps()))
    assert [e for e in bench.timeline if e.startswith("spin")] == spins
    record = bench.record
    assert record["direction"] == direction
    assert [s["outcome"] for s in record["segments"]] == ["done"] * 4
    assert all(s["turned_deg"] > 0 for s in record["segments"])


def test_a_sweep_the_node_cannot_film_fails_alone(bench: Bench) -> None:
    """`/record/start` refused: that sweep fails before the table turns, the
    laser goes off, and the photographs are taken — the node is not filming."""
    bench.node.refuse_starts = 1
    run(scan(bench, with_sweeps()))
    timeline = bench.timeline
    first = timeline.index("light cross")
    assert timeline[first:timeline.index("move 180 0") + 1] == [
        "light cross", "laser on", "laser off", "light off", "move 180 0"]
    record = bench.record
    assert [s["outcome"] for s in record["segments"]] == ["failed", "done", "done", "done"]
    assert "503" in record["segments"][0]["error"]
    assert [c["index"] for c in model.captures] == [0, 1, 2, 3]
    assert model.scan_failed_points == []


def test_a_sweep_that_times_out_is_recorded_and_the_scan_goes_on(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scan_task, "_SWEEP_TIMEOUT_FACTOR", 2.0 / FAST)
    monkeypatch.setattr(scan_task, "_SWEEP_TIMEOUT_MARGIN_S", 0.3)
    said: list[tuple[str, str]] = []
    monkeypatch.setattr(scan_task, "_ui_log", lambda level, msg: said.append((level, msg)))
    bench.rig.stalls = 1                     # the first spin does not turn the table
    run(scan(bench, with_sweeps()))
    timeline = bench.timeline
    first = timeline.index("spin cw")
    # Stopped, film stopped, dark — then on to the stop with a plain move.
    assert timeline[first:timeline.index("move 180 0") + 1] == [
        "spin cw", "spin stop", "record stop", "laser off", "light off", "move 180 0"]
    record = bench.record
    assert [s["outcome"] for s in record["segments"]] == ["timeout", "done", "done", "done"]
    assert "turn at all" in record["segments"][0]["error"]
    assert record["direction"] == "cw"       # found by the next sweep
    assert [c["index"] for c in model.captures] == [0, 1, 2, 3]
    assert model.scan_failed_points == []
    assert any(level == "E" and "timeout" in msg for level, msg in said)


@pytest.mark.parametrize("how", ["stop", "shutdown"])
def test_a_scan_stopped_mid_sweep_leaves_the_rig_still_dark_and_closed(
    bench: Bench, how: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench.rig.scale = 1.0                    # 3 °/s: the sweep is under way for a minute
    slow = camera_io.fetch_shot

    async def slow_transfer(shot_id: str) -> tuple[bytes, dict[str, Any]]:
        await asyncio.sleep(0.5)             # still on its way when the scan is stopped
        return await slow(shot_id)

    monkeypatch.setattr(camera_io, "fetch_shot", slow_transfer)

    async def stop_mid_sweep() -> None:
        while "spin cw" not in bench.timeline:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        if how == "stop":
            scan_task.stop_scan()
        else:
            await scan_task.shutdown()

    run(scan(bench, with_sweeps(), stop_mid_sweep))
    rig, node = bench.rig, bench.node
    assert (rig.spinning, rig.light, rig.laser_on, rig.holder) == (set(), "off", False, None)
    assert node.state == "closed"
    timeline = bench.timeline
    after = timeline[timeline.index("spin cw"):]
    assert after[:4] == ["spin cw", "spin stop", "record stop", "laser off"]
    assert not any(e.startswith(("move", "shot")) for e in after)
    record = bench.record
    assert [s["outcome"] for s in record["segments"]] == ["stopped"]
    assert record["closed"]["state"] == "closed"
    # The photograph on its way is stored, also when the server shuts down.
    assert [c["index"] for c in model.captures] == [0]
    folder = bench.storage_dir / "scans" / model.current_scan_id / "sweep"
    here = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    if how == "stop":
        # What was filmed is in the scan all the same.
        assert {"video_0001.mp4", "video_0001.json", "rig_0001.jsonl", "run.json"} <= here
        assert node.files == {} and record["fetch_error"] is None
    else:
        # No time for the rest of the files: they stay on the node, none lost.
        assert "shutting down" in record["fetch_error"]
        assert here | set(node.files) == {"video_0001.mp4", "video_0001.json",
                                          "rig_0001.jsonl", "run.json"}
    assert model.scan_running is False


# ── the node's files ─────────────────────────────────────────────────────


@pytest.mark.parametrize("header", [True, False])
def test_a_damaged_transfer_is_fetched_again_and_never_stored(
    bench: Bench, header: bool,
) -> None:
    node = bench.node
    node.rec_id, node.state, node.sha_header = "rec-1", "closed", header
    once, always = b"\x00\x00\x00\x18ftypisom-1", b"\x00\x00\x00\x18ftypisom-2"
    node.files = {"video_0001.mp4": once, "video_0002.mp4": always, "notes.txt": b"hi"}
    node.damaged = {"video_0001.mp4": 1, "video_0002.mp4": -1}
    folder = bench.storage_dir / "sweep"
    changed: list[bool] = []

    async def go() -> scan_task._SweepFiles:
        async def note() -> None:
            changed.append(True)

        files = scan_task._SweepFiles("rec-1", folder, asyncio.Lock(), note)
        await files.fetch()
        return files

    files = run(go())
    assert (folder / "video_0001.mp4").read_bytes() == once
    assert node.fetched.count("video_0001.mp4") == 2
    # Never stored, never freed on the node, and said to be left there.
    assert not (folder / "video_0002.mp4").exists()
    assert node.fetched.count("video_0002.mp4") == scan_task._SWEEP_FETCH_ATTEMPTS
    assert node.deleted == ["video_0001.mp4"] and "video_0002.mp4" in node.files
    assert files.left == ["video_0002.mp4"]
    assert files.stored == {"video_0001.mp4": {"name": "video_0001.mp4", "size": len(once),
                                               "sha256": sha(once)}}
    # Not a sweep file: neither fetched nor freed. No partial file left behind.
    assert "notes.txt" not in node.fetched and "notes.txt" in node.files
    assert [p.name for p in folder.iterdir()] == ["video_0001.mp4"]
    assert changed == [True]


def test_a_file_already_stored_is_only_freed_on_the_node(bench: Bench) -> None:
    """The answer to a delete was lost: the next pass frees it, without
    fetching it again."""
    node = bench.node
    data = b"\x00\x00\x00\x18ftypisom-1"
    node.rec_id, node.state, node.files = "rec-1", "closed", {"video_0001.mp4": data}
    folder = bench.storage_dir / "sweep"
    folder.mkdir()
    (folder / "video_0001.mp4").write_bytes(data)

    async def go() -> None:
        async def note() -> None:
            return None

        await scan_task._SweepFiles("rec-1", folder, asyncio.Lock(), note).fetch()

    run(go())
    assert node.fetched == [] and node.deleted == ["video_0001.mp4"]


def test_a_file_is_on_the_disk_before_the_node_may_free_it(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    node = bench.node
    data = b"\x00\x00\x00\x18ftypisom-1"
    node.rec_id, node.state, node.files = "rec-1", "closed", {"video_0001.mp4": data}
    folder = bench.storage_dir / "sweep"
    events: list[str] = []
    fsync, replace, delete = scan_task.os.fsync, storage.replace_atomic, camera_io.record_delete

    def synced(fd: int) -> None:
        events.append("fsync")
        fsync(fd)

    def renamed(tmp: Any, path: Path) -> None:
        events.append(f"rename {Path(tmp).name} -> {path.name}")
        replace(tmp, path)

    async def freed(rec_id: str, name: str) -> bool:
        events.append(f"delete {name}")
        return await delete(rec_id, name)

    monkeypatch.setattr(scan_task.os, "fsync", synced)
    monkeypatch.setattr(storage, "replace_atomic", renamed)
    monkeypatch.setattr(camera_io, "record_delete", freed)

    async def go() -> None:
        async def note() -> None:
            return None

        await scan_task._SweepFiles("rec-1", folder, asyncio.Lock(), note).fetch()

    run(go())
    rename = ["rename .video_0001.mp4.part -> video_0001.mp4"]
    assert events == (["fsync"] + rename + (["fsync"] if scan_task.os.name == "posix" else [])
                      + ["delete video_0001.mp4"])
    assert (folder / "video_0001.mp4").read_bytes() == data


def test_a_close_without_an_answer_is_tried_again_after_a_pause(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scan_task, "_RECORD_RETRY_PAUSE_S", 0.15)
    bench.node.close_drops = 2               # a Wi-Fi drop over the first two tries
    run(scan(bench, with_sweeps()))
    times = bench.node.close_times
    assert len(times) == 3 and all(b - a >= 0.14 for a, b in zip(times, times[1:]))
    record = bench.record
    assert bench.node.state == "closed"
    # The node's final word is kept: its rig log statistics and the film's.
    assert record["closed"] == {"state": "closed", "outcome": "done", "reason": "",
                                "frames": 120, "chunks": 4, "physical_ids": ["2"],
                                "error": None}
    assert record["rig"]["samples"] == 5000
    assert record["fetch_error"] is None and bench.node.files == {}


def test_a_recording_that_cannot_be_closed_is_said_so(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    said: list[tuple[str, str]] = []
    monkeypatch.setattr(scan_task, "_ui_log", lambda level, msg: said.append((level, msg)))
    bench.node.close_drops = 99
    run(scan(bench, with_sweeps()))
    assert len(bench.node.close_times) == scan_task._RECORD_ATTEMPTS
    record = bench.record
    assert "no route to host" in record["closed"]["error"]
    assert any(level == "E" and "could not be closed" in msg and "60 s" in msg
               for level, msg in said)
    # The scan ends as it should otherwise: still, dark, released, its photos stored.
    rig = bench.rig
    assert (rig.spinning, rig.light, rig.laser_on, rig.holder) == (set(), "off", False, None)
    assert [c["index"] for c in model.captures] == [0, 1, 2, 3]
    assert storage.read_manifest(model.current_scan_id).sweep["closed"] == record["closed"]


# ── refused up front ─────────────────────────────────────────────────────


def no_scan_opened(bench: Bench) -> bool:
    return not (bench.storage_dir / "scans").exists()


def test_a_node_that_does_not_record_is_refused_before_anything_moves(bench: Bench) -> None:
    bench.node.records = False
    with pytest.raises(commands.CommandError, match="does not record"):
        run(scan(bench, with_sweeps()))
    assert bench.timeline == [] and no_scan_opened(bench) and bench.rig.holder is None


def test_a_node_that_cannot_film_on_the_sensor_clock_says_why(bench: Bench) -> None:
    bench.node.cannot_record = ("this phone (Android 12) has a REALTIME camera clock and "
                                "cannot film on the sensor clock")
    with pytest.raises(commands.CommandError, match="Android 12.*sensor clock"):
        run(scan(bench, with_sweeps()))
    assert bench.timeline == [] and no_scan_opened(bench) and bench.rig.holder is None


@pytest.mark.parametrize(("code", "reason"), [
    (409, "the locked white balance is frozen, not set by hand"),
    (409, "send exposure_ns (and iso) for the film: the locked exposure is longer than a frame"),
    (503, "cannot film next to full-size stills on this device"),
])
def test_a_node_that_will_not_film_refuses_with_its_reason(
    bench: Bench, code: int, reason: str,
) -> None:
    bench.node.refuse_open = (code, reason)
    with pytest.raises(commands.CommandError) as refused:
        run(scan(bench, with_sweeps()))
    assert reason in str(refused.value) and f"HTTP {code}" in str(refused.value)
    assert bench.timeline == [] and no_scan_opened(bench)
    # The lease taken for the run is given back.
    assert bench.rig.holder is None and len(bench.rig.posts("/control/release")) == 1


def test_a_rig_without_a_laser_is_refused(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = connect(monkeypatch, TurningRig(laser=False))
    bench.rig = rig
    with pytest.raises(commands.CommandError, match="films laser sweeps"):
        run(scan(bench, with_sweeps(light="off")))
    assert rig.posts() == [] and bench.node.opened is None


def test_a_sweep_light_the_rig_does_not_have_is_refused(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = connect(monkeypatch, TurningRig(lights=False))
    bench.rig = rig
    with pytest.raises(commands.CommandError, match="cross light"):
        run(scan(bench, with_sweeps(light="cross")))
    assert bench.node.opened is None


# ── without sweeps, as before ────────────────────────────────────────────


def test_a_plan_without_sweeps_neither_films_nor_spins(bench: Bench) -> None:
    plan = with_sweeps()
    plan = plan.model_copy(update={"sweep": None})
    run(run_discrete(bench, plan))
    assert bench.timeline == ["move 0 0", "shot 0", "move 180 0", "shot 1",
                              "move 90 30", "shot 2", "move 270 30", "shot 3"]
    assert bench.node.opened is None and scan_task._sweep_record is None
    assert MotionPlan.model_validate({"discrete": {"actions": ["photo"]}}).discrete.sweep is None


def test_the_sweep_plan_defaults_and_limits() -> None:
    plan = SweepPlan()
    assert plan.model_dump() == {
        "speed_deg_s": 3.0, "light": "off", "chunk_s": 5.0, "fps": 30, "bitrate": 80_000_000,
        "bitrate_mode": "vbr", "exposure_ns": None, "iso": None, "lead_deg": None}
    for bad in ({"speed_deg_s": 0}, {"speed_deg_s": 31}, {"light": "uv"}, {"fps": 0},
                {"chunk_s": 0.5}, {"bitrate": 1000}, {"bitrate_mode": "cbr"}, {"iso": 0},
                {"exposure_ns": 40_000_000}, {"lead_deg": -1}):
        with pytest.raises(ValueError):
            SweepPlan.model_validate(bad)
    assert DiscretePlan.model_validate({"sweep": {"speed_deg_s": 5}}).sweep.speed_deg_s == 5


def test_the_step_rate_comes_from_the_steps_per_degree(bench: Bench) -> None:
    from drive import axes_info

    model.update(axes=axes_info())               # not motor-calibrated: the gear ratio
    assert scan_task._sweep_step_hz(3.0) == 187  # SWEEP.md: 3 deg/s, step_hz 187
    model.update(axes=axes_info(MOTOR_CAL))
    assert scan_task._sweep_step_hz(3.0) == 184
