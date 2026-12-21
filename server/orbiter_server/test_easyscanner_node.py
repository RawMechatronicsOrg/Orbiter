"""A capture node of EasyScanner's hosted protocol (`easyscanner.hosted`
version 1) beside today's wire: the server tells them apart by `GET /status`
and speaks each its own way — the stills (`X-Sha256`), the app's calibration
at the top of a shot record and of `/capabilities`, the preview and the tilt
routes, a recording opened with a clock URL (the rig's `GET /poses?max=0`)
whose clock exchanges are joined with the server's own log of the rig, and a
phone in a version this server does not speak refused with that reason.

`HostedPhone` is written from the app's docs/HOSTED.md, not from its code."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pytest

import calibration
import camera_io
import camera_stream
import phone_sensor
import scan_task
import storage
from esp_proxy import esp
from orbiter_model import model
from test_rig_log import LivePoses, lines, posed  # noqa: F401
from test_scan_sweep import SWEEP_CALLS, Bench, bench, run, scan, with_sweeps  # noqa: F401

BASE = "http://phone.test:8080"
RIG_IP = "192.168.0.148"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
#: The app's own calibration of its camera (HOSTED.md, "intrinsics").
CALIB = {"fx": 1001.2, "fy": 1000.8, "cx": 639.1, "cy": 480.3, "width": 1280, "height": 960,
         "dist": [0.0812, -0.2141, 0.0003, -0.0001, 0.1520], "rms_px": 0.31,
         "focus_diopters": 2.22, "calibrated": True, "camera_id": "0"}
GEOMETRY = {"calibration": [3125.0, 3125.0, 2040.0, 1530.0, 0.0],
            "distortion": [0.01, -0.02, 0.0, 0.0, 0.0]}
#: The camera clock is the rig's, in ns, plus this.
CAMERA_MINUS_RIG_NS = 218_000_000_000_000
#: The keys of `/record/open` (HOSTED.md); the phone ignores any other. The
#: server must send these and no more.
OPEN_KEYS = {"rec_id", "chunk_s", "fps", "bitrate", "bitrate_mode", "exposure_ns", "iso",
             "imu_hz", "clock"}
#: `HostedRecorder.ROUTES`, as `/capabilities` lists them.
RECORD_ROUTES = ["POST /record/open", "POST /record/start", "POST /record/stop",
                 "POST /record/close", "GET /record/{rec_id}",
                 "GET /record/{rec_id}/files/{name}", "DELETE /record/{rec_id}/files/{name}"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def local_url(url: str) -> bool:
    """The phone's rule for a clock URL (HOSTED.md, "The reference";
    EasyScanner's `LocalAddress.httpUrl`): `http://`, an IPv4 literal on the
    local network (no leading zeros) or `localhost` or a `*.local` name, an
    optional port, no user name, no fragment."""
    if not url.lower().startswith("http://") or any(c <= " " or ord(c) >= 0x7F for c in url):
        return False
    rest = url[7:]
    authority = re.split(r"[/?]", rest, maxsplit=1)[0]
    if "#" in rest or "@" in authority:
        return False
    host, colon, port = authority.partition(":")
    if colon and not (port.isascii() and port.isdigit() and len(port) <= 5
                      and 1 <= int(port) <= 65535):
        return False
    host = host.lower()
    octets = host.split(".")
    if len(octets) == 4 and all(o.isascii() and o.isdigit() and len(o) <= 3 for o in octets):
        if any(int(o) > 255 or (len(o) > 1 and o[0] == "0") for o in octets):
            return False
        a, b = int(octets[0]), int(octets[1])
        return (a in (10, 127) or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)
                or (a == 169 and b == 254))
    label = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?")
    return host == "localhost" or (host.endswith(".local") and all(
        label.fullmatch(x) for x in host[:-len(".local")].split(".")))


class HostedPhone:
    """EasyScanner in hosted mode, as HOSTED.md describes it. ``reference``
    answers the clock URL (an exchange) or raises."""

    def __init__(self, version: Any = 1, timeline: list[str] | None = None,
                 reference: Any = None) -> None:
        self.status_extra: dict[str, Any] = {"protocol": "easyscanner.hosted",
                                             "protocol_version": version}
        self.mode = "locked"
        self.timeline = timeline if timeline is not None else []
        self.reference = reference
        self.calls: list[str] = []
        self.shots: dict[str, dict[str, Any]] = {}
        self.jpegs: dict[str, bytes] = {}
        self.bad_sha = False
        self.refusal: str | None = None
        self.rotation: dict[str, Any] | None = None
        self.gravity: dict[str, Any] | None = None
        self.rec: dict[str, Any] | None = None
        self.opened: dict[str, Any] | None = None
        self.files: dict[str, bytes] = {}
        self.exchanges: list[dict[str, Any]] = []
        self.chunks = 0
        self.deleted: list[str] = []

    # ── answers ──

    def profile(self) -> dict[str, Any] | None:
        if self.mode != "locked":
            return None
        return {"exposure_ns": 4_000_000, "iso": 200, "focus_diopters": 2.22,
                "focus_fixed": False, "wb_mode": "manual", "wb_gains": [1.92, 1.0, 1.0, 1.71],
                "torch": False}

    def status(self) -> dict[str, Any]:
        locked = self.mode == "locked"
        return {"app": "easyscanner", **self.status_extra,
                "app_version": "0.6.0", "state": "ready",
                "mode": self.mode, "settled": locked, "settle_issues": [],
                "control_op": None, "last_error": None, "camera_id": "0",
                "still_size": [4080, 3060], "profile": self.profile(),
                "profile_fingerprint": "3f9a0c1d22e4" if locked else None,
                "shots": {"queued": 0, "exposed": 0, "stored": len(self.shots), "failed": 0,
                          "stored_bytes": sum(map(len, self.jpegs.values()))},
                "recording": ({"rec_id": self.rec["rec_id"], "state": self.rec["state"]}
                              if self.rec and self.rec["state"] != "closed" else None),
                "storage_free_bytes": 52_000_000_000,
                "device": {"battery_pct": 81, "charging": True, "battery_temp_c": 31.5,
                           "thermal": "none"}}

    def capabilities(self) -> dict[str, Any]:
        record = None if self.refusal else {
            "version": 3, "routes": RECORD_ROUTES, "idle_close_s": 60,
            "files": ["video_NNNN.mp4", "video_NNNN.json", "imu_NNNN.bin",
                      "clock_NNNN.jsonl", "run.json"],
            "imu": {"kinds": [1, 2, 3, 4], "max_hz": 500}}
        return {"camera_id": "0", "lens_facing": "back", "lens": "main",
                "equivalent_focal_mm": 24.3, "sensor_orientation": 90, "manual_sensor": True,
                "focus_fixed": False, "focus_min_diopters": 10.0, "iso_range": [50, 3200],
                "exposure_range_ns": [10_000, 500_000_000], "still_size": [4080, 3060],
                "still_sizes": [[4080, 3060], [2040, 1530]], "preview_size": [640, 480],
                "intrinsics": CALIB, "record": record, "record_refusal": self.refusal}

    def camera(self) -> dict[str, Any]:
        return {"camera_id": "0", "timestamp_source": "realtime",
                "video_pts": "sensor_timestamp_us", "active_array": [4080, 3060],
                "video_size": [3840, 2880], "fps": 30, "codec": "video/hevc",
                "bitrate": 40_000_000, "bitrate_mode": "vbr", "key_frame_interval_s": 1,
                "chunk_s": 5, "sensor_orientation": 90, "exposure_ns": 4_000_000, "iso": 200,
                "focus_diopters": 2.22, "ois": False, "zoom": 1.0, "intrinsics": None,
                "geometry": GEOMETRY}

    def answer(self) -> dict[str, Any]:
        rec = self.rec or {}
        closed = rec.get("state") == "closed"
        return {"rec_id": rec.get("rec_id"), "state": rec.get("state"),
                "files": [{"name": n, "size": len(d), "sha256": sha(d)}
                          for n, d in sorted(self.files.items())],
                "camera": self.camera(),
                "clock": None if not rec.get("clock") else {
                    "url": rec["clock"], "exchanges": len(self.exchanges), "failed": 0,
                    "last_delay_ns": 2_100_000, "last_error": None},
                "frames": 30 * self.chunks, "chunks": self.chunks, "physical_ids": [],
                "error": None,
                **({"imu": {"requested_hz": rec["imu_hz"], "chunks": 0, "samples": 0,
                            "dropped": 0, "error": None}} if rec.get("imu_hz") else {}),
                **({"outcome": "done", "reason": ""} if closed else {})}

    # ── the clock ──

    def exchange(self) -> bool:
        try:
            got = self.reference(self.rec["clock"])
        except Exception:  # noqa: BLE001 — a failed exchange
            return False
        t2, t3 = got["t2_us"], got["t3_us"]
        line = {"k": "x", "t1_ns": t2 * 1000 + CAMERA_MINUS_RIG_NS - 1_000_000, "t2_us": t2,
                "t3_us": t3, "t4_ns": t3 * 1000 + CAMERA_MINUS_RIG_NS + 1_000_000}
        if "boot" in got:
            line["boot"] = got["boot"]
        self.exchanges.append(line)
        return True

    def clock_files(self) -> dict[str, bytes]:
        """A new `clock_NNNN.jsonl` for every `chunk_s` of camera time, the
        first one at the recording's first exchange."""
        span = int(float(self.rec["chunk_s"] or 5) * 1e9)
        first = self.exchanges[0]["t1_ns"] if self.exchanges else 0
        bins: dict[int, list[str]] = {}
        for x in self.exchanges:
            bins.setdefault((x["t1_ns"] - first) // span, []).append(json.dumps(x) + "\n")
        return {f"clock_{n + 1:04d}.jsonl": "".join(rows).encode()
                for n, rows in sorted(bins.items())} or {"clock_0001.jsonl": b""}

    def end_stretch(self) -> None:
        if self.rec["state"] == "filming":
            self.chunks += 1
            n = f"{self.chunks:04d}"
            self.files[f"video_{n}.mp4"] = b"\x00\x00\x00\x18ftypisom" + n.encode() * 64
            self.files[f"video_{n}.json"] = json.dumps({
                "chunk": self.chunks, "file": f"video_{n}.mp4", "codec": "video/hevc",
                "size": [3840, 2880], "frames": []}).encode()
        self.rec["state"] = "open"

    # ── routes ──

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append(f"{method} {path}")
        body = json.loads(request.content) if request.content else {}
        filming = bool(self.rec) and self.rec["state"] == "filming"
        if path == "/status":
            return httpx.Response(200, json=self.status())
        if path == "/capabilities":
            return httpx.Response(200, json=self.capabilities())
        if path == "/tilt":
            return httpx.Response(200, json={"rotation": self.rotation, "gravity": self.gravity})
        if path == "/preview":
            return httpx.Response(200, content=b"--frame\r\n",
                                  headers={"content-type": "multipart/x-mixed-replace; "
                                                           "boundary=frame"})
        if method == "POST" and path in ("/lock", "/profile", "/unlock"):
            if filming:
                return httpx.Response(409, json={"error": "filming"})
            self.mode = "metering" if path == "/unlock" else "locked"
            return httpx.Response(200, json={"mode": self.mode, "settled": self.mode == "locked",
                                             "settle_ms": 2140, "profile": self.profile(),
                                             "profile_fingerprint": self.status()[
                                                 "profile_fingerprint"]})
        if method == "POST" and path == "/shots":
            sid = body.get("id")
            if not isinstance(sid, str) or not ID.fullmatch(sid):
                return httpx.Response(400, json={"error": "bad id"})
            if sid in self.shots:
                return httpx.Response(200, json=self.shots[sid])
            if filming:
                return httpx.Response(409, json={"error": "filming: a still is taken between "
                                                          "the stretches, after POST /record/stop"})
            if self.mode != "locked":
                return httpx.Response(409, json={"error": "no locked profile"})
            jpeg = b"\xff\xd8jpeg-" + sid.encode() + b"\xff\xd9"
            self.jpegs[sid] = jpeg
            self.shots[sid] = {
                "id": sid, "state": "exposed", "meta": body.get("meta"), "error": None,
                "created_at_ms": 1766318400123, "profile": self.profile(),
                "profile_fingerprint": "3f9a0c1d22e4", "verified": True, "deviations": [],
                "frame": {"sensor_timestamp_ns": 218388412345678, "exposure_ns": 4_000_000,
                          "iso": 200, "focus_diopters": 2.2, "physical_camera_id": None},
                "latency_ms": {"to_exposed": 180, "to_stored": None},
                "width": 4080, "height": 3060, "bytes": len(jpeg), "sha256": sha(jpeg),
                "intrinsics": CALIB}
            return httpx.Response(201, json=self.shots[sid])
        if path.startswith("/shots/"):
            name = path[len("/shots/"):]
            sid = name.removesuffix(".jpg")
            if sid not in self.shots:
                return httpx.Response(404, json={"error": "no such shot"})
            if method == "DELETE":
                del self.shots[sid], self.jpegs[sid]
                return httpx.Response(200, json={"deleted": sid})
            self.shots[sid]["state"] = "stored"
            if name.endswith(".jpg"):
                jpeg = self.jpegs[sid]
                return httpx.Response(200, content=jpeg, headers={
                    "X-Sha256": "0" * 64 if self.bad_sha else sha(jpeg),
                    "Cache-Control": "no-store"})
            return httpx.Response(200, json=self.shots[sid])
        if path.startswith("/record"):
            return self.record(path, method, body)
        return httpx.Response(404, json={"error": "no such route"})

    def record(self, path: str, method: str, body: dict[str, Any]) -> httpx.Response:
        if self.refusal:
            return httpx.Response(503, json={"error": self.refusal})
        if path == "/record/open":
            rec_id, clock = body.get("rec_id"), body.get("clock")
            if not (isinstance(rec_id, str) and ID.fullmatch(rec_id)) \
                    or rec_id in ("open", "start", "stop", "close"):
                return httpx.Response(400, json={"error": "bad rec_id"})
            if clock is not None and not local_url(clock):
                return httpx.Response(400, json={"error": f"clock {clock!r} is not on the LAN"})
            if self.rec and self.rec["state"] != "closed":
                return httpx.Response(409, json={"error": "another recording is open"})
            self.rec = {"rec_id": rec_id, "state": "open", "clock": clock,
                        "chunk_s": body.get("chunk_s"), "imu_hz": body.get("imu_hz")}
            if clock is not None and not self.exchange():
                self.rec = None
                return httpx.Response(502, json={"error": "the clock reference did not answer"})
            self.opened = body
            self.timeline.append("record open")
            return httpx.Response(200, json=self.answer())
        if path in ("/record/start", "/record/stop", "/record/close"):
            op = path.rsplit("/", 1)[1]
            known = self.rec["rec_id"] if self.rec else None
            if op == "close" and body.get("rec_id") not in (None, known):
                return httpx.Response(404, json={"error": f"no recording {body['rec_id']}"})
            if not self.rec or body.get("rec_id", self.rec["rec_id"]) != self.rec["rec_id"]:
                return httpx.Response(409, json={"error": "not the recording open"})
            if op == "close":
                if self.rec["state"] != "closed":
                    self.end_stretch()
                    self.exchange()
                    clock_files = self.clock_files()
                    self.files.update(clock_files)
                    self.files["run.json"] = json.dumps({
                        "ended_utc": "2026-12-21T12:03:04Z", "outcome": "done", "reason": "",
                        "video_chunks": self.chunks, "clock_chunks": len(clock_files), "physical_ids": [],
                        "film": []}).encode()
                    self.rec["state"] = "closed"
            elif self.rec["state"] == "closed":
                return httpx.Response(409, json={"error": "no recording is open"})
            elif op == "start":
                self.exchange()
                self.rec["state"] = "filming"
            else:
                self.end_stretch()
                self.exchange()
            self.timeline.append(f"record {op}")
            return httpx.Response(200, json=self.answer())
        if self.rec and path == f"/record/{self.rec['rec_id']}" and method == "GET":
            return httpx.Response(200, json=self.answer())
        prefix = f"/record/{self.rec['rec_id']}/files/" if self.rec else "/record/-/files/"
        if path.startswith(prefix):
            name = path[len(prefix):]
            if name not in self.files:
                return httpx.Response(404, json={"error": f"no file {name}"})
            if method == "DELETE":
                del self.files[name]
                self.deleted.append(name)
                return httpx.Response(200, json={"deleted": name})
            data = self.files[name]
            return httpx.Response(200, content=data, headers={"X-Sha256": sha(data),
                                                              "Cache-Control": "no-store"})
        return httpx.Response(404, json={"error": "no such recording"})


def use(monkeypatch: pytest.MonkeyPatch, phone: Any) -> None:
    transport = httpx.MockTransport(phone)
    monkeypatch.setattr(camera_io, "_client", lambda: httpx.AsyncClient(transport=transport))
    camera_io._node_cache.clear()
    camera_io._caps_cache.clear()


@pytest.fixture
def phone(monkeypatch: pytest.MonkeyPatch) -> HostedPhone:
    fake = HostedPhone()
    use(monkeypatch, fake)
    monkeypatch.setattr(camera_io, "_PHOTO_BACKOFF_S", 0.0)
    previous = model.camera_url, model.camera_preset
    model.update(camera_url=BASE, camera_preset="native")
    yield fake
    model.update(camera_url=previous[0], camera_preset=previous[1],
                 camera_kind="none", camera_node=None, camera_quarter_turns=0)
    camera_io._node_cache.clear()
    camera_io._caps_cache.clear()


# ── which wire ───────────────────────────────────────────────────────────


def test_a_hosted_phone_is_a_capture_node_of_its_own_wire(phone: HostedPhone) -> None:
    assert run(camera_io.is_capture_node()) is True
    assert run(camera_io._node()) is camera_io.EASYSCANNER
    run(camera_io.monitor.refresh())
    assert (model.camera_kind, model.camera_quarter_turns) == ("capture_node", 1)
    node = model.camera_node
    assert node["version"] == "0.6.0"
    assert (node["protocol"], node["protocol_version"]) == ("easyscanner.hosted", 1)
    assert (node["mode"], node["thermal"], node["profile"]["iso"]) == ("locked", "none", 200)


def test_today_s_wire_is_still_today_s(phone: HostedPhone) -> None:
    """Today's EasyScanner (`"app": "camerastreamer"`, `vendor`) beside it."""
    assert run(camera_io._node()) is camera_io.EASYSCANNER
    phone.status_extra = {"app": "camerastreamer", "version": "0.4.9",
                          "vendor": "easyscanner", "running": True}
    assert run(camera_io._node()) is camera_io.EASYSCANNER       # as last asked
    camera_io._node_cache.clear()
    assert run(camera_io._node()) is camera_io.CAMERASTREAMER
    run(camera_io.monitor.refresh())
    assert model.camera_node["version"] == "0.4.9" and "protocol" not in model.camera_node


@pytest.mark.parametrize(("extra", "said"), [
    ({"protocol": "easyscanner.hosted", "protocol_version": 2}, "version 2"),
    ({"protocol": "easyscanner.hosted", "protocol_version": None}, "version None"),
    ({}, "does not speak"),
])
def test_a_protocol_this_server_does_not_speak_is_refused_with_its_reason(
    phone: HostedPhone, extra: dict[str, Any], said: str,
) -> None:
    phone.status_extra = extra
    assert run(camera_io.is_capture_node()) is True                # never an IP Webcam
    run(camera_io.monitor.refresh())
    assert model.camera_kind == "capture_node"
    assert model.camera_node["state"] == "unsupported"
    assert said in model.camera_node["last_error"]
    with pytest.raises(camera_io.ShotError, match=said):
        run(camera_io.require_ready())
    with pytest.raises(camera_io.CameraError, match=said):
        run(camera_io.fetch_photo())
    with pytest.raises(camera_io.CameraError, match=said):
        run(camera_io.node_control("lock", {}))
    assert not any(c.startswith(("POST", "DELETE")) or "photo" in c for c in phone.calls)


# ── stills, profile, calibration ─────────────────────────────────────────


def test_a_still_is_shot_checked_pulled_and_freed(phone: HostedPhone) -> None:
    jpeg, record = run(camera_io.fetch_photo_with_record())
    assert jpeg.startswith(b"\xff\xd8") and phone.shots == {}
    assert [c for c in phone.calls if c != "GET /status"][:1] == ["POST /shots"]
    assert record["intrinsics"] == CALIB
    summary = camera_io.shot_summary(record)
    assert summary["verified"] is True and summary["sensor_timestamp_ns"] == 218388412345678


def test_a_corrupted_still_is_caught_by_its_x_sha256(phone: HostedPhone) -> None:
    run(camera_io.trigger_shot("s1", {}))
    phone.bad_sha = True
    with pytest.raises(camera_io.ShotError, match="sha256"):
        run(camera_io.fetch_shot("s1"))


def test_the_app_s_calibration_is_the_geometry_calibration_s_start(phone: HostedPhone) -> None:
    _jpeg, record = run(camera_io.fetch_photo_with_record())
    caps = run(camera_io.capabilities())
    for rec, cap in ((record, None), (None, caps)):
        start, info = calibration.starting_camera((2560, 1920), rec, cap)
        assert info["source"] == "capture_node"
        assert start.fx == pytest.approx(1001.2 * 2) and start.cy == pytest.approx(
            (480.3 + 0.5) * 2 - 0.5)


def test_lock_and_unlock_go_through_to_the_node(phone: HostedPhone) -> None:
    phone.mode = "metering"
    assert run(camera_io.node_control("lock", {}))["mode"] == "locked"
    assert model.camera_node["mode"] == "locked"
    run(camera_io.node_control("unlock", {}))
    assert model.camera_node["mode"] == "metering"
    assert model.camera_node["profile"]["iso"] is None


# ── preview and tilt ─────────────────────────────────────────────────────


def test_the_preview_follows_the_wire(phone: HostedPhone) -> None:
    assert camera_stream.stream_url() == f"{BASE}/video"         # nothing seen there yet
    run(camera_io.monitor.refresh())
    assert camera_stream.stream_url() == f"{BASE}/preview"


def tilt(url: str, handler: Any) -> tuple[float, float]:
    async def go() -> tuple[float, float]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await phone_sensor.phone_sensor._fetch_tilt(client, url)

    return run(go())


@pytest.mark.parametrize("q_wxyz", [
    (1.0, 0.0, 0.0, 0.0),                                        # flat, screen up: lens down
    (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0),    # upright: lens level
    (0.9, 0.2, -0.3, 0.1),
])
def test_the_tilt_reads_as_the_same_angles_on_either_wire(
    phone: HostedPhone, q_wxyz: tuple[float, ...],
) -> None:
    norm = math.sqrt(sum(v * v for v in q_wxyz))
    w, x, y, z = (v / norm for v in q_wxyz)
    run(camera_io.monitor.refresh())
    phone.rotation = {"q_wxyz": [w, x, y, z], "heading_accuracy_rad": None, "t_ns": 5,
                      "age_ms": 40}
    hosted = tilt(BASE + "/", phone)
    assert any(c == "GET /tilt" for c in phone.calls)

    def ip_webcam(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/sensors.json"
        return httpx.Response(200, json={"rot_vector": {"unit": "", "data": [[5, [x, y, z, w, -1]]]}})

    camera_io._node_cache.clear()
    assert tilt(BASE + "/", ip_webcam) == pytest.approx(hosted)


def test_without_a_rotation_the_tilt_comes_from_gravity(phone: HostedPhone) -> None:
    run(camera_io.monitor.refresh())
    phone.gravity = {"xyz": [0.0, 9.81, 0.0], "source": "accelerometer", "t_ns": 5, "age_ms": 3}
    assert tilt(BASE + "/", phone) == pytest.approx((0.0, 0.0))  # upright: lens level
    phone.gravity = {"xyz": [0.0, 0.0, 9.81], "source": "accelerometer", "t_ns": 5, "age_ms": 3}
    assert tilt(BASE + "/", phone)[0] == pytest.approx(-90.0)    # flat: lens straight down
    phone.gravity = None
    with pytest.raises(RuntimeError, match="no rot_vector and no accel"):
        tilt(BASE + "/", phone)


# ── a scan with sweeps ───────────────────────────────────────────────────


@pytest.fixture
def hosted(bench: Bench, posed: LivePoses, monkeypatch: pytest.MonkeyPatch  # noqa: F811
           ) -> HostedPhone:
    """The bench with a hosted phone in place of today's node, and the rig at
    a LAN address (a clock URL must be on the LAN)."""
    def reference(url: str) -> dict[str, Any]:
        assert url == f"http://{RIG_IP}/poses?max=0"
        return posed.reply(None, 0)

    phone = HostedPhone(timeline=bench.rig.timeline, reference=reference)
    use(monkeypatch, phone)
    monkeypatch.setattr(esp, "base_url", f"http://{RIG_IP}")
    return phone


def test_a_scan_with_sweeps_on_a_hosted_phone(
    bench: Bench, hosted: HostedPhone, posed: LivePoses,  # noqa: F811
) -> None:
    run(scan(bench, with_sweeps()))
    # The same run as on today's wire.
    assert bench.timeline == [
        "record open", "laser off", "light off", "move 0 0", "shot 0",
        *SWEEP_CALLS, "move 180 0", "shot 1", *SWEEP_CALLS, "move 90 30", "shot 2",
        *SWEEP_CALLS, "move 270 30", "shot 3", *SWEEP_CALLS, "record close",
        "laser off", "light off"]
    record = bench.record
    assert hosted.opened == {"rec_id": record["rec_id"], "clock": f"http://{RIG_IP}/poses?max=0",
                             "chunk_s": 5.0, "fps": 30, "bitrate": 80_000_000,
                             "bitrate_mode": "vbr"}
    folder = bench.storage_dir / "scans" / model.current_scan_id / "sweep"
    names = {p.name for p in folder.iterdir()}
    videos = {f"video_{n:04d}.{e}" for n in range(1, 5) for e in ("mp4", "json")}
    assert names == videos | {"clock_0001.jsonl", "run.json", "rig_server_0001.jsonl",
                              "rig_0001.jsonl"}
    assert hosted.files == {}                # every file fetched, checked and freed
    # The camera block in Orbiter's stored layout, the clock block as the node said.
    assert record["camera"]["intrinsics"] == GEOMETRY
    assert record["camera"]["app_intrinsics"] is None
    assert "geometry" not in record["camera"] and record["camera"]["video_size"] == [3840, 2880]
    assert record["clock"]["url"] == f"http://{RIG_IP}/poses?max=0"
    assert record["clock"]["exchanges"] == len(hosted.exchanges) and record["rig"] is None
    assert record["closed"]["outcome"] == "done" and record["fetch_error"] is None
    # The node's exchanges and the server's samples, joined as processing reads them.
    merged = lines(folder / "rig_0001.jsonl")
    assert sum(r["k"] == "x" for r in merged) == len(hosted.exchanges)
    assert sum(r["k"] == "s" for r in merged) == record["rig_log"]["samples"] > 10
    assert record["rig_merge"]["files"] == ["rig_0001.jsonl"]
    assert storage.read_manifest(model.current_scan_id).sweep["clock"] == record["clock"]
    sweep = pytest.importorskip("orbiter_native.sweep")
    (epoch,) = sweep.epochs(sweep.load(folder.parent).records)
    t_us = posed.t_us
    assert epoch.clock.esp_us(t_us * 1000 + CAMERA_MINUS_RIG_NS) == pytest.approx(t_us, abs=50)


def test_a_clock_reference_that_does_not_answer_refuses_the_scan(
    bench: Bench, hosted: HostedPhone,  # noqa: F811
) -> None:
    def down(url: str) -> dict[str, Any]:
        raise OSError("connect timeout")

    hosted.reference = down
    with pytest.raises(Exception, match="502.*clock reference"):
        run(scan(bench, with_sweeps()))
    assert bench.timeline == [] and not (bench.storage_dir / "scans").exists()


def test_a_phone_that_cannot_record_says_why_from_its_capabilities(
    bench: Bench, hosted: HostedPhone,  # noqa: F811
) -> None:
    hosted.refusal = ("this phone (Android 12) stamps its camera REALTIME and cannot film "
                      "on the sensor clock")
    with pytest.raises(Exception, match="Android 12.*sensor clock"):
        run(scan(bench, with_sweeps()))
    assert bench.timeline == [] and "GET /record/capability-check" not in hosted.calls


def test_imu_and_clock_files_are_fetched_and_freed(
    tmp_path: Path, phone: HostedPhone,
) -> None:
    phone.rec = {"rec_id": "rec-1", "state": "closed", "clock": None}
    imu = b"ESIMU01\n" + (16).to_bytes(4, "little") + b'{"schema":1}    ' + b"\x00" * 48
    phone.files = {"imu_0001.bin": imu, "clock_0001.jsonl": b'{"k":"x"}\n',
                   "video_0001.mp4": b"\x00\x00\x00\x18ftypisom", "notes.txt": b"hi"}

    async def go() -> scan_task._SweepFiles:
        async def note() -> None:
            return None

        files = scan_task._SweepFiles("rec-1", tmp_path / "sweep", asyncio.Lock(), note)
        await files.fetch()
        return files

    files = run(go())
    assert sorted(files.stored) == ["clock_0001.jsonl", "imu_0001.bin", "video_0001.mp4"]
    assert (tmp_path / "sweep" / "imu_0001.bin").read_bytes() == imu
    assert sorted(phone.deleted) == ["clock_0001.jsonl", "imu_0001.bin", "video_0001.mp4"]
    assert list(phone.files) == ["notes.txt"]          # not a sweep file: left alone



# ── the clock URL: what the phone accepts ───────────────────────────────


@pytest.mark.parametrize(("rig", "url"), [
    ("192.168.0.148", "http://192.168.0.148/poses?max=0"),
    ("192.168.0.148:8080", "http://192.168.0.148:8080/poses?max=0"),
    ("10.1.2.3", "http://10.1.2.3/poses?max=0"),
    ("127.0.0.1", "http://127.0.0.1/poses?max=0"),
    ("localhost", "http://127.0.0.1/poses?max=0"),
    ("orbiter.local", "http://192.168.0.148/poses?max=0"),        # resolved here, not by the phone
    ("orbiter", "http://192.168.0.148/poses?max=0"),
    ("orbiter.lan:81", "http://192.168.0.148:81/poses?max=0"),
    ("orbiter.local.", "http://192.168.0.148/poses?max=0"),
])
def test_the_clock_url_is_the_rig_s_ipv4_address_in_the_phone_s_terms(
    monkeypatch: pytest.MonkeyPatch, rig: str, url: str,
) -> None:
    def resolve(host: str, *_a: Any, **_k: Any) -> list[Any]:
        if host in ("orbiter", "orbiter.lan", "orbiter.local", "orbiter.local."):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.0.148", 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 ("127.0.0.1" if host == "localhost" else host, 0))]

    monkeypatch.setattr(camera_io.socket, "getaddrinfo", resolve)
    got = camera_io.hosted_clock_url(rig)
    assert got == url and local_url(got)


@pytest.mark.parametrize(("rig", "said"), [
    ("8.8.8.8", "8.8.8.8"),                     # public
    ("[::1]", "no IPv4"),
    ("[::1]:8080", "no IPv4"),
    ("nowhere.lan", "no IPv4"),                 # does not resolve
    ("010.0.0.1", "not a local"),               # leading zero: octal to some resolvers
    ("", "not a host"),
    ("host:notaport", "not a host"),
])
def test_a_rig_the_phone_would_refuse_is_refused_here_naming_the_address(
    monkeypatch: pytest.MonkeyPatch, rig: str, said: str,
) -> None:
    def resolve(host: str, *_a: Any, **_k: Any) -> list[Any]:
        if host in ("::1", "nowhere.lan"):
            raise socket.gaierror("no such host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, 0))]

    monkeypatch.setattr(camera_io.socket, "getaddrinfo", resolve)
    with pytest.raises(camera_io.RecordError, match=said) as err:
        camera_io.hosted_clock_url(rig)
    assert err.value.status == 400
    if rig:
        assert repr(rig) in str(err.value) or rig.strip("[]").split(":")[0] in str(err.value)


@pytest.mark.parametrize(("host", "ok"), [
    ("192.168.1.2", True), ("10.0.0.1", True), ("172.16.0.1", True), ("172.31.255.255", True),
    ("169.254.1.1", True), ("127.0.0.1", True), ("localhost", True), ("orbiter.local", True),
    ("172.32.0.1", False), ("8.8.8.8", False), ("192.169.0.1", False), ("010.0.0.1", False),
    ("256.0.0.1", False), ("orbiter", False), ("orbiter.lan", False), ("orbiter.local.", False),
    ("::1", False), ("a_b.local", False), (".local", False),
])
def test_the_phone_s_host_rule_is_mirrored(host: str, ok: bool) -> None:
    assert camera_io.phone_accepts_host(host) is ok
    assert local_url(f"http://{host}/poses") is ok if ":" not in host else True


def test_a_scan_with_a_hostname_rig_sends_the_resolved_clock_url(
    bench: Bench, hosted: HostedPhone, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    monkeypatch.setattr(esp, "base_url", "http://orbiter:8080")
    monkeypatch.setattr(camera_io.socket, "getaddrinfo", lambda host, *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (RIG_IP, 0))])
    seen: list[str] = []
    bare = hosted.reference                  # insists on the bare address: give it that

    def reference(url: str) -> dict[str, Any]:
        seen.append(url)
        assert local_url(url)
        return bare(f"http://{RIG_IP}/poses?max=0")

    hosted.reference = reference
    run(scan(bench, with_sweeps()))
    assert set(seen) == {f"http://{RIG_IP}:8080/poses?max=0"}
    assert hosted.opened["clock"] == f"http://{RIG_IP}:8080/poses?max=0"
    assert set(hosted.opened) <= OPEN_KEYS      # what the server sent: the v1 keys, no more


def test_a_rig_with_no_address_the_phone_takes_refuses_the_scan_before_recording(
    bench: Bench, hosted: HostedPhone, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    monkeypatch.setattr(esp, "base_url", "http://8.8.8.8")
    with pytest.raises(Exception, match="8.8.8.8.*not a local one"):
        run(scan(bench, with_sweeps()))
    assert "POST /record/open" not in hosted.calls and bench.timeline == []


# ── what the phone says is passed on ─────────────────────────────────────


def test_a_409_on_a_still_is_the_phone_s_own_words(phone: HostedPhone) -> None:
    phone.mode = "metering"
    with pytest.raises(camera_io.ShotError, match=r"not locked \(no locked profile\).*lock it first"):
        run(camera_io.trigger_shot("s1", {}))
    phone.mode = "locked"
    phone.rec = {"rec_id": "r1", "state": "filming", "clock": None}
    with pytest.raises(camera_io.ShotError) as err:
        run(camera_io.trigger_shot("s2", {}))
    assert "filming" in str(err.value) and "lock it first" not in str(err.value)


def test_the_app_s_calibration_holds_only_near_the_focus_of_the_still() -> None:
    caps = {"intrinsics": CALIB}
    near = {"frame": {"focus_diopters": 2.3}}
    far = {"frame": {"focus_diopters": 2.6}}          # the phone left `intrinsics` out of it
    assert calibration.starting_camera((2560, 1920), near, caps)[1]["source"] == "capture_node"
    assert calibration.starting_camera((2560, 1920), far, caps)[1]["source"] != "capture_node"
    # a calibration that says nothing of its focus cannot be shown to hold at a known one
    no_focus = {"intrinsics": {k: v for k, v in CALIB.items() if k != "focus_diopters"}}
    assert calibration.starting_camera((2560, 1920), near, no_focus)[1]["source"] != "capture_node"
    # today's wire: no focus on either side, taken as before
    assert calibration.starting_camera((2560, 1920), {}, no_focus)[1]["source"] == "capture_node"


def test_an_old_wire_calibration_is_used_whatever_the_focus_of_the_still() -> None:
    # CameraStreamer: a shot record with frame.focus_diopters, capabilities in the old form
    k = [[3000.0, 0.0, 1280.0], [0.0, 3000.0, 960.0], [0.0, 0.0, 1.0]]
    caps = {"intrinsics": {"K": k, "image_size": [2560, 1920]}}
    record = {"frame": {"focus_diopters": 3.0}}
    camera, info = calibration.starting_camera((2560, 1920), record, caps)
    assert info["source"] == "capture_node"
    assert camera.fx == pytest.approx(3000.0)


def test_the_clock_and_imu_files_are_in_the_inventory_and_the_upload(tmp_path: Path) -> None:
    import scanlab_upload
    import session_store

    sweep = tmp_path / "sweep"
    sweep.mkdir()
    for name in ("video_0001.mp4", "clock_0001.jsonl", "imu_0001.bin", "run.json", "other.txt"):
        (sweep / name).write_bytes(b"x")
    # the host API's listing keeps to the names its own validator accepts
    assert set(session_store._sweep_files(tmp_path)) == {"video_0001.mp4", "run.json"}
    assert session_store._NODE_FILE.fullmatch("clock_0001.jsonl")
    assert scanlab_upload.SWEEP_FILE.fullmatch("clock_0002.jsonl")
    assert scanlab_upload.SWEEP_FILE.fullmatch("imu_0001.bin")


# ── the fake is the phone ────────────────────────────────────────────────


def test_a_clock_file_per_chunk_of_camera_time(
    phone: HostedPhone, monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = iter(range(0, 100_000_000, 4_000_000))      # 4 s of rig time per exchange
    phone.reference = lambda url: {"t2_us": next(t), "t3_us": 0}
    monkeypatch.setattr(camera_io.socket, "getaddrinfo", lambda h, *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (RIG_IP, 0))])
    run(camera_io.record_open("r1", RIG_IP, {"chunk_s": 5.0, "fps": 30, "bitrate": 80_000_000}))
    assert "imu" not in phone.answer()                  # no imu_hz: no key
    run(camera_io.record_start("r1"))
    run(camera_io.record_stop("r1"))
    run(camera_io.record_close("r1"))
    assert sorted(n for n in phone.files if n.startswith("clock_")) == [
        "clock_0001.jsonl", "clock_0002.jsonl", "clock_0003.jsonl"]
    with pytest.raises(camera_io.RecordError) as err:
        run(camera_io.record_close("never-opened"))
    assert err.value.status == 404
