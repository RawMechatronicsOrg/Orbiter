"""Machine scans sent to ScanLab while they are recorded (scanlab_upload.py),
against a fake ScanLab that keeps what it is sent: what goes when, ScanLab
gone and back, a server restarted in between, a wrong token, the order of two
scans, the capped rate — and the scan loop's two calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import scan_task
import scanlab_upload
import storage
from config import settings
from models import Capture, CreateScanReq, EncoderZero, Geometry, Vec3
from orbiter_model import model
from scanlab_upload import MARKER, ScanLabUpload
from test_scan_sweep import Bench, bench, run, scan, with_sweeps  # noqa: F401 — a fixture

TOKEN = "upload-token"
_ROUTE = re.compile(r"/api/uploads/orbiter_scan/([^/]+)/(?:files/(.+)|(finish))")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeScanLab:
    """The two calls of server/README.md, "ScanLab"."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str], bytes] = {}
        self.finished: dict[str, dict[str, str]] = {}
        self.log: list[str] = []
        self.down = False
        #: Scans for which the connection breaks in the middle of every call.
        self.breaking: set[str] = set()
        self.answer: httpx.Response | None = None
        #: Scans every call for which is answered 500.
        self.failing: set[str] = set()
        #: Keys whose next transfer arrives damaged.
        self.damage: set[str] = set()

    async def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("no route to host", request=request)
        if self.answer is not None:
            return self.answer
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"detail": "wrong or missing upload token"})
        scan_id, key, finish = _ROUTE.fullmatch(request.url.path).groups()
        if scan_id in self.breaking:
            raise httpx.ReadError("", request=request)
        if scan_id in self.failing:
            return httpx.Response(500, json={"detail": "storage"})
        body = await request.aread()
        if finish:
            files = json.loads(body)["files"]
            missing = [k for k, h in files.items() if sha(self.files.get((scan_id, k), b"")) != h]
            self.log.append(f"finish {scan_id} missing {len(missing)}")
            if scan_id not in self.finished:
                if missing:
                    return httpx.Response(200, json={"missing": missing})
                self.finished[scan_id] = files
            return httpx.Response(200, json={"source": f"{scan_id}-0",
                                             "differs": self.finished[scan_id] != files})
        assert int(request.headers["content-length"]) == len(body)
        assert "transfer-encoding" not in request.headers
        if key in self.damage:
            self.damage.discard(key)
            body = b"#" + body
        if sha(body) != request.headers["x-file-sha256"]:
            return httpx.Response(422, json={"detail": f"{key} arrived damaged"})
        self.files[scan_id, key] = body
        self.log.append(f"{scan_id} {key}")
        return httpx.Response(200, json={"stored": key})

    def keys(self, scan_id: str) -> set[str]:
        return {k for s, k in self.files if s == scan_id}


@pytest.fixture
def lab(monkeypatch: pytest.MonkeyPatch) -> FakeScanLab:
    fake = FakeScanLab()
    monkeypatch.setattr(settings, "scanlab_url", "http://scanlab.test/")
    monkeypatch.setattr(settings, "scanlab_token", TOKEN)
    monkeypatch.setattr(scanlab_upload, "_PASS_EVERY_S", 0.01)
    monkeypatch.setattr(scanlab_upload, "_RETRY_FIRST_S", 0.01)
    monkeypatch.setattr(scanlab_upload, "_RETRY_MAX_S", 0.02)
    monkeypatch.setattr(ScanLabUpload, "_client", staticmethod(lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(fake.handler),
        headers={"Authorization": f"Bearer {settings.scanlab_token}"})))
    return fake


class Server:
    """One run of the Orbiter server's uploader; `said` is its log panel."""

    def __init__(self) -> None:
        self.said: list[tuple[str, str]] = []
        self.uploads = ScanLabUpload()

    async def __aenter__(self) -> "Server":
        self.uploads.start(lambda level, msg: self.said.append((level, msg)))
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.uploads.stop()

    def levels(self, level: str) -> list[str]:
        return [msg for at, msg in self.said if at == level]


async def until(true: Callable[[], Any]) -> None:
    async with asyncio.timeout(5):
        while not true():
            await asyncio.sleep(0.005)


def new_scan() -> str:
    return storage.create_scan(CreateScanReq(
        geometry=Geometry(arm_radius_mm=300, camera_offset_mm=0, base_height_mm=0),
        encoder_zero=EncoderZero(az_zero_raw_deg=0, el_zero_raw_deg=0),
        machine_captured=True, path=[])).scan_id


def add_photo(scan_id: str, index: int) -> str:
    """A photo in the pool and the manifest, as the scan loop leaves one."""
    cap_id = f"2026-12-13T00-00-{index:02d}_{scan_id[-6:]}"
    folder = settings.captures_dir / cap_id
    folder.mkdir(parents=True)
    (folder / "original.jpg").write_bytes(f"photo {cap_id}".encode())
    (folder / "meta.json").write_text(json.dumps({"index": index}))
    (folder / "thumb.jpg").write_bytes(b"not sent")
    zero = Vec3(x=0, y=0, z=0)
    storage.append_capture(scan_id, Capture(
        index=index, az_deg=0, el_deg=0, camera_xyz_mm=zero, look_at_xyz_mm=zero,
        optical_axis_unit=zero, timestamp="2026-12-13T00:00:00+00:00", capture_id=cap_id,
        thumb_url="", full_url="", meta_url=""))
    return cap_id


def add_sweep(scan_id: str, name: str, data: bytes = b"video") -> None:
    folder = settings.scans_dir / scan_id / "sweep"
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(data)


def marker(scan_id: str) -> dict[str, Any]:
    return json.loads((settings.scans_dir / scan_id / MARKER).read_text())


def photo_keys(cap_id: str) -> set[str]:
    return {f"captures/{cap_id}/original.jpg", f"captures/{cap_id}/meta.json"}


def test_files_go_while_the_scan_is_recorded_and_the_manifest_at_its_end(lab: FakeScanLab) -> None:
    async def go() -> None:
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            assert marker(scan_id) == {"state": "sending"}
            first = add_photo(scan_id, 0)
            await until(lambda: lab.keys(scan_id) == photo_keys(first))
            add_sweep(scan_id, "video_0001.mp4")
            add_sweep(scan_id, ".video_0002.mp4.part", b"still coming")
            await until(lambda: "sweep/video_0001.mp4" in lab.keys(scan_id))
            second = add_photo(scan_id, 1)
            await until(lambda: photo_keys(second) <= lab.keys(scan_id))
            assert lab.finished == {}
            server.uploads.end(scan_id)
            await until(lambda: marker(scan_id)["state"] == "done")

            manifest = (settings.scans_dir / scan_id / "manifest.json").read_bytes()
            assert lab.files[scan_id, "manifest.json"] == manifest
            assert set(lab.finished[scan_id]) == (
                {"manifest.json", "sweep/video_0001.mp4"} | photo_keys(first) | photo_keys(second))
            # Each file went once.
            assert sorted(lab.log) == sorted(set(lab.log))
            assert marker(scan_id)["source"] == f"{scan_id}-0"
            assert server.levels("W") == server.levels("E") == []

    run(go())


def test_without_scanlab_the_scan_stays_and_goes_once_it_answers(lab: FakeScanLab) -> None:
    async def go() -> None:
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            before = add_photo(scan_id, 0)
            await until(lambda: lab.keys(scan_id))
            lab.down = True
            after = add_photo(scan_id, 1)
            await until(lambda: server.levels("W"))
            server.uploads.end(scan_id)
            await asyncio.sleep(0.1)
            assert len(server.levels("W")) == 1          # said once, not at every try
            assert marker(scan_id) == {"state": "sending"}
            lab.down = False
            await until(lambda: marker(scan_id)["state"] == "done")
            assert photo_keys(before) | photo_keys(after) < lab.keys(scan_id)
            assert "ScanLab: answers again" in server.levels("I")

    run(go())


def test_a_restarted_server_sends_only_what_is_missing(lab: FakeScanLab) -> None:
    async def go() -> None:
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            add_photo(scan_id, 0)
            await until(lambda: len(lab.keys(scan_id)) == 2)
        late = add_photo(scan_id, 1)
        lab.log.clear()
        async with Server() as server:
            await until(lambda: marker(scan_id)["state"] == "done")
            assert sorted(lab.log) == sorted(
                [f"{scan_id} {key}" for key in photo_keys(late) | {"manifest.json"}]
                + [f"finish {scan_id} missing 3", f"finish {scan_id} missing 0"])
        lab.log.clear()
        async with Server() as server:                   # done: not looked at again
            await asyncio.sleep(0.05)
            assert lab.log == [] and server.said == []

    run(go())


def test_a_damaged_transfer_is_sent_again(lab: FakeScanLab) -> None:
    async def go() -> None:
        lab.damage = {"sweep/video_0001.mp4"}
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            add_sweep(scan_id, "video_0001.mp4")
            await until(lambda: lab.keys(scan_id))
            assert lab.files[scan_id, "sweep/video_0001.mp4"] == b"video"

    run(go())


@pytest.mark.parametrize("how", ["failing", "breaking"])
def test_a_scan_that_keeps_failing_does_not_hold_up_the_others(lab: FakeScanLab, how: str) -> None:
    async def go() -> None:
        bad, good = new_scan(), new_scan()
        setattr(lab, how, {bad})
        async with Server() as server:
            for scan_id in (bad, good):
                server.uploads.begin(scan_id)
                add_photo(scan_id, 0)
                server.uploads.end(scan_id)
            await until(lambda: good in lab.finished)
            await asyncio.sleep(0.1)
            assert len(server.levels("W")) == 1 and bad in server.levels("W")[0]
            setattr(lab, how, set())
            await until(lambda: bad in lab.finished)

    run(go())


def test_a_lost_answer_to_finish_is_asked_for_again(lab: FakeScanLab) -> None:
    """The scan got there, the answer did not, and the scan was saved again."""
    async def go() -> None:
        scan_id = new_scan()
        add_photo(scan_id, 0)
        async with Server() as server:
            server.uploads.begin(scan_id)
            server.uploads.end(scan_id)
            await until(lambda: marker(scan_id)["state"] == "done")
        scanlab_upload._mark(scan_id, state="sending")
        add_photo(scan_id, 1)
        async with Server() as server:
            await until(lambda: marker(scan_id)["state"] == "done")
            assert "is only here" in server.levels("W")[0] and server.levels("E") == []

    run(go())


def test_no_file_is_held_open_while_it_is_sent(lab: FakeScanLab) -> None:
    """Windows deletes no open file: deleting a scan that is being sent has to
    delete all of it, and it is then not sent any further."""
    async def go() -> None:
        scan_id = new_scan()
        add_sweep(scan_id, "video_0001.mp4", b"\0" * (3 * scanlab_upload._PIECE))
        video = settings.scans_dir / scan_id / "sweep" / "video_0001.mp4"
        pieces = ScanLabUpload()._pieces(video)
        await anext(pieces)
        storage.delete_scan(scan_id)
        assert not (settings.scans_dir / scan_id).exists()
        with pytest.raises(FileNotFoundError):
            await anext(pieces)
        scanlab_upload._mark(scan_id, state="done")
        assert not (settings.scans_dir / scan_id).exists()

    run(go())


def test_a_scan_is_deleted_though_one_of_its_files_is_open_for_a_moment() -> None:
    """As its files are while they are hashed."""
    scan_id = new_scan()
    add_sweep(scan_id, "video_0001.mp4")
    with open(settings.scans_dir / scan_id / "sweep" / "video_0001.mp4", "rb") as reader:
        closing = threading.Timer(0.1, reader.close)
        closing.start()
        storage.delete_scan(scan_id)
        closing.join()
    assert not (settings.scans_dir / scan_id).exists()


def test_a_scan_deleted_in_the_middle_of_a_send_is_dropped_silently(
    lab: FakeScanLab, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def go() -> None:
        scan_id = new_scan()
        add_sweep(scan_id, "video_0001.mp4", b"\0" * (3 * scanlab_upload._PIECE))
        pieces = ScanLabUpload._pieces

        async def deleted_after_one(self: ScanLabUpload, content: Any) -> AsyncIterator[bytes]:
            async for piece in pieces(self, content):
                yield piece
                if isinstance(content, Path):
                    storage.delete_scan(scan_id)

        monkeypatch.setattr(ScanLabUpload, "_pieces", deleted_after_one)
        async with Server() as server:
            server.uploads.begin(scan_id)
            server.uploads.end(scan_id)
            await until(lambda: not server.uploads._scans)
            assert server.levels("W") == server.levels("E") == []
            assert not (settings.scans_dir / scan_id).exists()

    run(go())


def test_photos_whose_files_are_gone_are_named(lab: FakeScanLab) -> None:
    async def go() -> None:
        some, none = new_scan(), new_scan()
        for scan_id in (some, none):
            storage.delete_capture_media(add_photo(scan_id, 0))
        stays = add_photo(some, 1)
        async with Server() as server:
            for scan_id in (some, none):
                server.uploads.begin(scan_id)
                server.uploads.end(scan_id)
            await until(lambda: not server.uploads._scans)
            assert set(lab.finished) == {some}
            assert set(lab.finished[some]) == photo_keys(stays) | {"manifest.json"}
            assert "without 1 photo(s) whose files" in server.levels("W")[0]
            assert none in server.levels("E")[0] and marker(none) == {"state": "sending"}

    run(go())


def test_a_file_larger_than_scanlab_takes_is_not_tried(
    lab: FakeScanLab, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scanlab_upload, "_MAX_FILE", 100_000)

    async def go() -> None:
        large, good = new_scan(), new_scan()
        add_sweep(large, "video_0001.mp4", b"\0" * 100_001)
        add_photo(good, 0)
        async with Server() as server:
            for scan_id in (large, good):
                server.uploads.begin(scan_id)
                server.uploads.end(scan_id)
            await until(lambda: not server.uploads._scans)
            assert set(lab.finished) == {good} and lab.keys(large) == set()
            assert "sweep/video_0001.mp4" in server.levels("E")[0]

    run(go())


@pytest.mark.parametrize(("sweep", "left"), [
    (None, False),
    ({"closed": {"state": "closed", "error": None}, "left_on_node": [], "fetch_error": None}, False),
    ({"closed": {"state": "closed"}, "left_on_node": ["video_0002.mp4"]}, True),
    ({"closed": {"state": "closed"}, "fetch_error": "no route to host"}, True),
    ({"closed": {"error": "no route to host"}}, True),
    ({"closed": None}, True),                            # the server went down mid-scan
])
def test_a_scan_without_all_its_sweep_files_is_sent_and_said_so(
    lab: FakeScanLab, sweep: dict[str, Any] | None, left: bool,
) -> None:
    async def go() -> None:
        scan_id = new_scan()
        add_photo(scan_id, 0)
        storage.write_manifest(storage.read_manifest(scan_id).model_copy(update={"sweep": sweep}))
        async with Server() as server:
            server.uploads.begin(scan_id)
            server.uploads.end(scan_id)
            await until(lambda: marker(scan_id)["state"] == "done")
            assert [("not fetched from the phone" in w) for w in server.levels("W")] == [True] * left

    run(go())


@pytest.mark.parametrize("token", ["", "with space ", "пароль"])
def test_a_token_no_header_can_carry_is_said_at_the_start(
    lab: FakeScanLab, monkeypatch: pytest.MonkeyPatch, token: str,
) -> None:
    monkeypatch.setattr(settings, "scanlab_token", token)

    async def go() -> None:
        async with Server() as server:
            assert "ORBITER_SCANLAB_TOKEN" in server.levels("E")[0]
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            assert marker(scan_id) == {"state": "sending"}      # sent once the token is right

    run(go())


@pytest.mark.parametrize("answer", [
    httpx.Response(401, json={"detail": "wrong or missing upload token"}),
    httpx.Response(302, headers={"location": "/oauth2/start"}),
    httpx.Response(404, text="nothing here"),
    httpx.Response(405, text="nothing is written here"),
])
def test_a_wrong_address_or_token_is_said_and_stops_it(
    lab: FakeScanLab, answer: httpx.Response,
) -> None:
    async def go() -> None:
        lab.answer = answer
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            add_photo(scan_id, 0)
            await until(lambda: server.levels("E"))
            assert str(answer.status_code) in server.levels("E")[0]
            server.uploads.end(scan_id)
            later = new_scan()
            server.uploads.begin(later)
            assert "off until the server is restarted" in server.levels("W")[0]
            assert len(server.levels("E")) == 1
        # With the setting right, both go after the next start.
        add_photo(later, 0)
        lab.answer = None
        async with Server():
            await until(lambda: set(lab.finished) == {scan_id, later})

    run(go())


def test_a_scan_scanlab_refuses_does_not_hold_up_the_others(lab: FakeScanLab) -> None:
    async def go() -> None:
        first, second = new_scan(), new_scan()
        async with Server() as server:
            for scan_id in (first, second):
                server.uploads.begin(scan_id)
                add_photo(scan_id, 0)
                refused = httpx.Response(409, json={"detail": "finished with other files"})
                lab.answer = refused if scan_id == first else None
                server.uploads.end(scan_id)
                await until(lambda: server.levels("E") if scan_id == first else lab.finished)
            assert "finished with other files" in server.levels("E")[0]
            assert set(lab.finished) == {second}

    run(go())


def test_a_scan_being_recorded_goes_before_one_left_over(lab: FakeScanLab) -> None:
    async def go() -> None:
        old = new_scan()
        lab.down = True
        async with Server() as server:
            server.uploads.begin(old)
            for index in range(3):
                add_photo(old, index)
            server.uploads.end(old)
            await until(lambda: server.levels("W"))
            live = new_scan()
            server.uploads.begin(live)
            photo = add_photo(live, 0)
            lab.down = False
            await until(lambda: lab.keys(live) == photo_keys(photo))
            assert lab.keys(old) == set()
            server.uploads.end(live)
            await until(lambda: set(lab.finished) == {old, live})

    run(go())


def test_the_rate_is_capped_while_the_rig_scans(
    lab: FakeScanLab, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "scanlab_scan_mbit", 40.0)
    data = b"\0" * 1_000_000                             # 0.2 s at 40 Mbit/s

    async def send(running: bool) -> tuple[float, ScanLabUpload]:
        monkeypatch.setattr(model, "scan_running", running)
        uploads, loop = ScanLabUpload(), asyncio.get_running_loop()
        started = loop.time()
        assert b"".join([piece async for piece in uploads._pieces(data)]) == data
        return loop.time() - started, uploads

    took, _ = run(send(True))
    assert took >= 0.19
    _, uploads = run(send(False))
    assert uploads._next_piece == 0.0                    # never held back


def test_deleted_photos_deleted_scans_and_empty_scans(lab: FakeScanLab) -> None:
    async def go() -> None:
        lab.down = True
        kept, deleted, empty = new_scan(), new_scan(), new_scan()
        async with Server() as server:
            for scan_id in (kept, deleted, empty):
                server.uploads.begin(scan_id)
                if scan_id != empty:
                    gone, stays = add_photo(scan_id, 0), add_photo(scan_id, 1)
                    if scan_id == kept:
                        storage.delete_scan_capture(kept, gone)
                        expected = photo_keys(stays) | {"manifest.json"}
                server.uploads.end(scan_id)
            storage.delete_scan(deleted)
            lab.down = False
            await until(lambda: not server.uploads._scans)
            assert {s: set(f) for s, f in lab.finished.items()} == {kept: expected}
            assert not (settings.scans_dir / empty / MARKER).exists()
            assert server.levels("E") == []

    run(go())


def test_nothing_is_marked_or_sent_without_a_url(
    lab: FakeScanLab, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "scanlab_url", "")

    async def go() -> None:
        async with Server() as server:
            scan_id = new_scan()
            server.uploads.begin(scan_id)
            server.uploads.end(scan_id)
            assert server.uploads._task is None and server.said == []
            assert not (settings.scans_dir / scan_id / MARKER).exists()

    run(go())


@pytest.mark.parametrize("stopped", [False, True])
def test_the_scan_loop_says_when_a_scan_starts_and_ends(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, stopped: bool,  # noqa: F811
) -> None:
    """Begun before the rig moves; ended once the manifest is final, however
    the scan ends."""
    calls: list[tuple[str, str, Any]] = []

    class Uploads:
        def begin(self, scan_id: str) -> None:
            assert not any(entry.startswith("move") for entry in bench.timeline)
            calls.append(("begin", scan_id, None))

        def end(self, scan_id: str) -> None:
            calls.append(("end", scan_id, len(storage.read_manifest(scan_id).captures)))

    monkeypatch.setattr(scan_task, "scanlab", Uploads())

    async def stop() -> None:
        while not any(entry.startswith("shot") for entry in bench.timeline):
            await asyncio.sleep(0.005)
        scan_task.stop_scan()

    run(scan(bench, with_sweeps(), stop if stopped else None))
    (_, scan_id, _), (_, ended, photos) = calls
    assert [c[0] for c in calls] == ["begin", "end"] and ended == scan_id
    assert photos == len(model.captures) and (0 < photos < 4 if stopped else photos == 4)
