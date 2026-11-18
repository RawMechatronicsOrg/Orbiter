"""Host API, sweep files (/host/sessions/{id}/sweep/{name}): the video chunks,
frame sidecars and rig logs of a laser sweep (docs/SWEEP.md), uploaded into a
phone session while the phone is still filming, re-sent without harm, and
refused when they are not what their name says."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import session_store
from config import settings
from routes import host
# The helpers of the photo tests: the same session, rows and JPEGs.
from test_host_sessions import SID, create, jpeg, row, send, tree


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "host_token", "")
    return tmp_path / "sessions"


@pytest.fixture
def client(root: Path) -> TestClient:
    app = FastAPI()
    app.include_router(host.router)
    return TestClient(app)


def mp4(seed: int = 0, size: int = 256) -> bytes:
    """An `ftyp` box and then filler: all the host looks at in a chunk."""
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes([seed % 256]) * size


def sidecar(chunk: int) -> bytes:
    return json.dumps({
        "chunk": chunk, "file": f"video_{chunk:04d}.mp4", "codec": "video/hevc",
        "size": [4000, 3000],
        "frames": [{"ts_ns": 218388468934294 + 33333333 * k, "frame_number": 4711 + k,
                    "exposure_ns": 4000000, "iso": 200, "skew_ns": 18400000,
                    "duration_ns": 33333333, "focus_diopters": 2.22}
                   for k in range(3)],
    }, indent=2).encode()


def rig(segment: int) -> bytes:
    records = [
        {"k": "x", "t1_ns": 218388400000000 + segment, "t2_us": 123456789012,
         "t3_us": 123456789410, "t4_ns": 218388408120000},
        {"k": "s", "seq": 19300 + segment, "t_us": 123456476210, "az": 182.371,
         "el": 35.004, "az_steps": 1203345, "el_steps": -40211, "f": 9},
        {"k": "ev", "t_us": 123450001234, "what": "laser", "v": 1},
    ]
    return b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in records)


RUN = json.dumps({"ended_utc": "2026-11-18T17:31:02Z", "outcome": "done", "reason": "",
                  "video_chunks": 2, "rig_segments": 2, "rings": []}).encode()


def put(client: TestClient, name: str, data: Any, sid: str = SID,
        content_type: str = "application/octet-stream", headers: dict | None = None):
    return client.put(f"/host/sessions/{sid}/sweep/{name}", content=data,
                      headers={"Content-Type": content_type, **(headers or {})})


def finish(client: TestClient, body: Any = None, sid: str = SID):
    return client.post(f"/host/sessions/{sid}/finish",
                       **({} if body is None else {"json": body}))


# ── the happy path ───────────────────────────────────────────────────────


def test_a_sweep_uploaded_while_filming(client: TestClient, root: Path) -> None:
    create(client)
    files = {"video_0001.mp4": mp4(1), "video_0001.json": sidecar(1),
             "rig_0001.jsonl": rig(1)}
    for name, data in files.items():
        r = put(client, name, data)
        assert (r.status_code, r.json()) == (
            201, {"file": f"sweep/{name}", "size": len(data), "stored": True})
        # On disk, byte for byte, the moment the call returns.
        assert (root / SID / "sweep" / name).read_bytes() == data

    # The phone films on; the host lists what it holds, sorted by name.
    status = client.get(f"/host/sessions/{SID}").json()
    assert status["sweep"] == {"rig_0001.jsonl": len(rig(1)),
                               "video_0001.json": len(sidecar(1)),
                               "video_0001.mp4": len(mp4(1))}
    assert list(status["sweep"]) == sorted(status["sweep"])
    assert status["photos"] == [] and status["finished"] is False
    assert client.get("/host/sessions").json()[0]["sweep"] == 3

    more = {"video_0002.mp4": mp4(2, size=900), "video_0002.json": sidecar(2),
            "rig_0002.jsonl": rig(2), "run.json": RUN}
    for name, data in more.items():
        assert put(client, name, data).status_code == 201
    files.update(more)

    # A sweep with no photographs at all is finished on its sweep count.
    r = finish(client, {"sweep": 7})
    assert r.status_code == 200
    marker = r.json()
    assert marker == {
        "schema": "orbiter.host.finished.v1", "session_id": SID,
        "finished_utc": marker["finished_utc"], "photos": 0, "photos_by_side": {},
        "photo_bytes": 0, "unlisted_files": 0, "clouds": {},
        "sweep": 7, "sweep_bytes": sum(len(d) for d in files.values()),
    }
    assert json.loads((root / SID / "finished.json").read_text("utf-8")) == marker
    assert tree(root / SID) == {"session.json", "finished.json",
                                *(f"sweep/{name}" for name in files)}

    assert client.get("/host/sessions").json() == [
        {"session_id": SID, "started_utc": "2026-11-15T10:15:00Z",
         "photos": 0, "sweep": 7, "finished": True}]
    status = client.get(f"/host/sessions/{SID}").json()
    assert status["finish"] == marker
    assert status["sweep"] == {name: len(files[name]) for name in sorted(files)}


def test_a_session_with_photographs_and_a_sweep(client: TestClient, root: Path) -> None:
    create(client)
    for n in (1, 2):
        send(client, row(n), jpeg(n))
    put(client, "video_0001.mp4", mp4(1))
    put(client, "run.json", RUN)
    # Each count is checked on its own; either one wrong seals nothing.
    assert finish(client, {"photos": 2, "sweep": 3}).status_code == 409
    assert finish(client, {"photos": 3, "sweep": 2}).status_code == 409
    assert not (root / SID / "finished.json").exists()
    marker = finish(client, {"photos": 2, "sweep": 2}).json()
    assert (marker["photos"], marker["sweep"]) == (2, 2)
    assert marker["sweep_bytes"] == len(mp4(1)) + len(RUN)
    assert marker["photo_bytes"] == len(jpeg(1)) + len(jpeg(2))


def test_a_stored_sweep_file_is_served_back(client: TestClient, root: Path) -> None:
    create(client)
    files = {"video_0001.mp4": (mp4(1, size=300_000), "video/mp4"),
             "video_0001.json": (sidecar(1), "application/json"),
             "rig_0001.jsonl": (rig(1), "application/x-ndjson"),
             "run.json": (RUN, "application/json")}
    for name, (data, _) in files.items():
        put(client, name, data)
    for name, (data, media_type) in files.items():
        r = client.get(f"/host/sessions/{SID}/sweep/{name}")
        assert r.status_code == 200 and r.content == data   # byte for byte
        assert r.headers["content-type"].split(";")[0] == media_type
    base = f"/host/sessions/{SID}/sweep"
    assert client.get(f"{base}/video_0002.mp4").status_code == 404
    assert client.get("/host/sessions/nope/sweep/video_0001.mp4").status_code == 404
    assert client.get("/host/sessions/%2e%2e/sweep/video_0001.mp4").status_code == 400
    for name in ("video_1.mp4", "session.json", "%2e%2e", "..%5Csession.json"):
        r = client.get(f"{base}/{name}")
        assert r.status_code == 400 and "sweep file name" in r.json()["detail"]


# ── re-sends and conflicts ───────────────────────────────────────────────


def test_a_resend_changes_nothing_and_other_bytes_are_refused(
    client: TestClient, root: Path,
) -> None:
    create(client)
    assert put(client, "video_0001.mp4", mp4(1)).status_code == 201
    assert put(client, "rig_0001.jsonl", rig(1)).status_code == 201
    for _ in range(2):
        r = put(client, "video_0001.mp4", mp4(1))
        assert (r.status_code, r.json()) == (
            200, {"file": "sweep/video_0001.mp4", "size": len(mp4(1)), "stored": False})
        assert put(client, "rig_0001.jsonl", rig(1)).json()["stored"] is False

    assert put(client, "video_0001.mp4", mp4(9)).status_code == 409              # other bytes
    assert put(client, "video_0001.mp4", mp4(1, size=300)).status_code == 409    # other size
    r = put(client, "rig_0001.jsonl", rig(2))
    assert r.status_code == 409 and "different content" in r.json()["detail"]
    assert (root / SID / "sweep" / "video_0001.mp4").read_bytes() == mp4(1)
    assert (root / SID / "sweep" / "rig_0001.jsonl").read_bytes() == rig(1)
    assert tree(root / SID) == {"session.json", "sweep/video_0001.mp4",
                                "sweep/rig_0001.jsonl"}   # no temp left behind


def test_the_same_file_sent_from_many_requests_at_once_is_stored_once(
    client: TestClient, root: Path,
) -> None:
    create(client)
    codes: list[int] = []

    def upload(k: int) -> None:
        codes.append(put(client, f"video_000{k}.mp4", mp4(k)).status_code)

    threads = [threading.Thread(target=upload, args=(k,)) for k in (1, 2, 3) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200] * 15 + [201] * 3
    assert tree(root / SID) == {"session.json", *(f"sweep/video_000{k}.mp4" for k in (1, 2, 3))}


def test_a_finished_session_holds_its_sweep_files(client: TestClient, root: Path) -> None:
    create(client)
    put(client, "video_0001.mp4", mp4(1))
    # The phone holds two files, the host one: nothing is sealed.
    r = finish(client, {"sweep": 2})
    assert r.status_code == 409 and "holds 1 sweep" in r.json()["detail"]
    assert not (root / SID / "finished.json").exists()
    put(client, "rig_0001.jsonl", rig(1))
    first = finish(client, {"sweep": 2}).json()

    # A late re-send of a file it holds is still a success …
    assert put(client, "video_0001.mp4", mp4(1)).status_code == 200
    # … other bytes under that name, or a file it does not hold, are not.
    assert put(client, "video_0001.mp4", mp4(2)).status_code == 409
    r = put(client, "video_0002.mp4", mp4(2))
    assert r.status_code == 409 and "finished" in r.json()["detail"]
    # Finishing again: the same count is the same marker, another is a 409.
    assert finish(client, {"sweep": 2}).json() == first
    assert finish(client).json() == first
    assert finish(client, {"sweep": 3}).status_code == 409
    assert finish(client, {"photos": 0, "sweep": 2}).json() == first
    assert tree(root / SID) == {"session.json", "finished.json",
                                "sweep/video_0001.mp4", "sweep/rig_0001.jsonl"}


def test_a_resend_is_answered_from_the_stored_file(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    create(client)
    put(client, "video_0001.mp4", mp4(1))
    assert finish(client, {"sweep": 1}).status_code == 200
    real = session_store.put_sweep

    def cleared(session_id: str, name: str, tmp: Path, *rest: Any):
        tmp.unlink()   # what Linux lets a finish do to an upload's open temp file
        return real(session_id, name, tmp, *rest)

    monkeypatch.setattr(session_store, "put_sweep", cleared)
    r = put(client, "video_0001.mp4", mp4(1))
    assert (r.status_code, r.json()) == (
        200, {"file": "sweep/video_0001.mp4", "size": len(mp4(1)), "stored": False})
    assert put(client, "video_0001.mp4", mp4(2)).status_code == 409             # same size
    assert put(client, "video_0001.mp4", mp4(1, size=300)).status_code == 409   # other size
    assert (root / SID / "sweep" / "video_0001.mp4").read_bytes() == mp4(1)


def test_a_finish_during_an_upload_refuses_what_it_did_not_count(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    create(client)
    real = session_store.put_sweep

    def finished_meanwhile(session_id: str, name: str, tmp: Path, *rest: Any):
        session_store.finish(session_id)
        tmp.unlink()   # a stalled upload's temp file, cleared away
        return real(session_id, name, tmp, *rest)

    monkeypatch.setattr(session_store, "put_sweep", finished_meanwhile)
    r = put(client, "video_0001.mp4", mp4(1))
    assert r.status_code == 409 and "finished" in r.json()["detail"]
    assert tree(root / SID) == {"session.json", "finished.json"}


def test_finish_leaves_an_upload_in_flight_alone(client: TestClient, root: Path) -> None:
    create(client)
    put(client, "run.json", RUN)
    live = root / SID / ".upload-00000000000000aa.part"
    live.write_bytes(b"half a chunk, still being written")
    assert finish(client).status_code == 200
    assert live.read_bytes() == b"half a chunk, still being written"


def test_a_stored_file_is_flushed_into_its_directory(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    flushed: list[tuple[Path, set[str]]] = []
    monkeypatch.setattr(session_store, "_fsync_dir",
                        lambda path: flushed.append((path, {p.name for p in path.iterdir()})))
    create(client)
    assert put(client, "video_0001.mp4", mp4(1)).status_code == 201
    # The file is in sweep/ when sweep/ is flushed; so is sweep/ in the
    # session, the first time — and the answer comes after both.
    assert flushed == [(root / SID / "sweep", {"video_0001.mp4"}),
                       (root / SID, {"session.json", "photos", "sweep"})]
    flushed.clear()
    assert put(client, "rig_0001.jsonl", rig(1)).status_code == 201
    assert [path for path, _ in flushed] == [root / SID / "sweep"]
    flushed.clear()
    assert put(client, "rig_0001.jsonl", rig(1)).status_code == 200   # nothing new
    assert flushed == []


def test_flushing_a_directory_works_on_this_system(tmp_path: Path) -> None:
    session_store._fsync_dir(tmp_path)   # a real fsync on POSIX, nothing on Windows


def test_a_session_sealed_before_sweeps_counts_none(client: TestClient, root: Path) -> None:
    create(client)
    send(client, row(1), jpeg(1))
    # finished.json as a host without sweep files wrote it.
    old = {"schema": "orbiter.host.finished.v1", "session_id": SID,
           "finished_utc": "2026-11-15T10:42:07Z", "photos": 1,
           "photos_by_side": {"left": 1}, "photo_bytes": len(jpeg(1)),
           "unlisted_files": 0, "clouds": {}}
    (root / SID / "finished.json").write_text(json.dumps(old), "utf-8")
    assert finish(client, {"photos": 1, "sweep": 0}).json() == old
    assert finish(client, {"sweep": 1}).status_code == 409


@pytest.mark.parametrize("body", [
    b'{"sweep": null}', b'{"sweep": "3"}', b'{"sweep": 3.0}', b'{"sweep": true}',
    b'{"photos": 0, "sweep": [1]}'])
def test_finish_refuses_a_sweep_count_that_is_not_an_integer(
    client: TestClient, root: Path, body: bytes,
) -> None:
    create(client)
    put(client, "run.json", RUN)
    assert client.post(f"/host/sessions/{SID}/finish", content=body).status_code == 400
    assert not (root / SID / "finished.json").exists()


# ── names ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", [
    "video_0001.mp4", "video_9999.mp4", "video_10000.mp4", "video_999999.mp4",
    "video_0001.json", "video_123456.json", "rig_0001.jsonl", "rig_54321.jsonl",
    "run.json"])
def test_every_sweep_file_name_is_taken(client: TestClient, root: Path, name: str) -> None:
    create(client)
    data = {".mp4": mp4(1), ".json": RUN, ".jsonl": rig(1)}[Path(name).suffix]
    assert put(client, name, data).status_code == 201
    assert tree(root / SID) == {"session.json", f"sweep/{name}"}


@pytest.mark.parametrize("name", [
    # too few digits, too many, or a number written two ways
    "video_1.mp4", "video_001.mp4", "video_1234567.mp4", "video_00001.mp4",
    "video_000001.json", "rig_01234.jsonl",
    # an extension the kind does not have
    "rig_0001.json", "rig_0001.mp4", "video_0001.jsonl", "video_0001.mov", "run.jsonl",
    "run_0001.json", "VIDEO_0001.MP4", "video_0001.MP4", "Run.json",
    # the phone's temporary names, the session's own files, ways out
    ".video_0001.mp4.part", "video_0001.mp4.part", "session.json", "finished.json",
    "photos.jsonl", "laser.ply", "%2e%2e", "..%5Crun.json", "run.json%00",
    "video_0001.mp4%0A", "video_٠٠٠١.mp4", "video_0001.mp4 "])
def test_a_name_that_is_not_a_sweep_file_is_refused(
    client: TestClient, root: Path, tmp_path: Path, name: str,
) -> None:
    create(client)
    r = put(client, name, mp4(1))
    assert r.status_code == 400 and "sweep file name" in r.json()["detail"]
    assert client.get(f"/host/sessions/{SID}/sweep/{name}").status_code == 400
    assert tree(tmp_path) == {f"sessions/{SID}/session.json"}


def test_the_store_keeps_sweep_files_inside_the_session(root: Path, tmp_path: Path) -> None:
    session_store.create(json.dumps({"schema": session_store.SCHEMA,
                                     "session_id": SID}).encode())
    for bad in ("../session.json", "..\\run.json", "/run.json", "sweep/run.json",
                "", None):
        with pytest.raises(session_store.Refused):
            session_store.sweep_upload_path(SID, bad)
        with pytest.raises(session_store.Refused):
            session_store.sweep_path(SID, bad)
    with pytest.raises(session_store.Refused):
        session_store.sweep_upload_path("..", "run.json")
    assert tree(tmp_path) == {f"sessions/{SID}/session.json"}


# ── content ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name,data", [
    ("video_0001.mp4", b""),
    ("video_0001.mp4", b"\x00\x00\x00\x18fty"),
    ("video_0001.mp4", b"ftypisom" + b"\0" * 64),             # ftyp at the wrong place
    ("video_0001.mp4", b"\x00\x00\x00\x08moov" + b"\0" * 64),
    ("video_0001.mp4", b"\xff\xd8\xff\xe0" + b"\0" * 64),     # a JPEG
    ("video_0001.json", b""),
    ("video_0001.json", b"[]"),
    ("video_0001.json", b'"text"'),
    ("video_0001.json", b'{"chunk": 1'),
    ("run.json", b"\xef\xbb\xbf" + RUN),                     # UTF-8 with a BOM
    ("run.json", RUN.decode().encode("utf-16")),
    ("run.json", RUN.decode().encode("utf-16-le")),
    ("run.json", b'{"reason": "\xff"}'),                       # not UTF-8
    pytest.param("run.json", b"[" * 100_000, id="nested-too-deep"),
    ("rig_0001.jsonl", b'{"k":"x"}'),                          # torn: no final line break
    ("rig_0001.jsonl", rig(1) + b'{"k":"s","seq":1}'),
    ("rig_0001.jsonl", rig(1) + b'{"k":"s","se'),
    ("rig_0001.jsonl", b'{"k":"x"}\n[1]\n'),                   # a line that is no object
    ("rig_0001.jsonl", b'{"k":"x"}\nnot json\n'),
    ("rig_0001.jsonl", b'{"k":"x"} {"k":"s"}\n'),              # two objects on a line
    ("rig_0001.jsonl", b"\xef\xbb\xbf" + rig(1)),
    ("rig_0001.jsonl", rig(1).decode().encode("utf-16")),
    ("rig_0001.jsonl", b'{"what":"\xff"}\n'),
])
def test_a_file_that_is_not_what_its_name_says_is_refused(
    client: TestClient, root: Path, name: str, data: bytes,
) -> None:
    create(client)
    assert put(client, name, data).status_code == 400
    assert tree(root / SID) == {"session.json"}   # nothing stored, no temp left


@pytest.mark.parametrize("data", [
    b"", b"\n", b'{"k":"x"}\n\n{"k":"s"}\n', b'{"k":"x"}\r\n', b'  \n{"k":"x"}\n',
    b'{"k":"s","az":NaN}\n', '{"what":"läser"}\n'.encode()])
def test_a_rig_log_is_lines_of_json_objects(
    client: TestClient, root: Path, data: bytes,
) -> None:
    create(client)
    assert put(client, "rig_0001.jsonl", data).status_code == 201
    assert (root / SID / "sweep" / "rig_0001.jsonl").read_bytes() == data   # as sent


def test_a_sweep_file_wants_its_content_type_and_length(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "host_max_sweep_bytes", 1000)
    create(client)
    assert put(client, "video_0001.mp4", mp4(1), content_type="video/mp4").status_code == 415
    assert put(client, "run.json", RUN, content_type="application/json").status_code == 415

    def chunked():
        yield mp4(1, size=100)

    # No length to bound it by, or one some parsers would ignore: not read.
    assert put(client, "video_0001.mp4", chunked()).status_code == 411
    assert put(client, "video_0001.mp4", mp4(1),
               headers={"Transfer-Encoding": "chunked"}).status_code == 411
    big = mp4(1, size=1000 - len(mp4(1, size=0)))
    assert len(big) == 1000
    assert put(client, "video_0002.mp4", big + b"\0").status_code == 413   # one over
    assert put(client, "video_0001.mp4", big).status_code == 201           # exactly the cap
    assert tree(root / SID) == {"session.json", "sweep/video_0001.mp4"}
    # The type is a media type, not a string: case and parameters pass.
    assert put(client, "run.json", RUN,
               content_type="Application/Octet-Stream; x=1").status_code == 201


def test_sidecars_and_logs_have_a_cap_of_their_own(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "host_max_sweep_bytes", 5000)
    monkeypatch.setattr(settings, "host_max_sweep_json_bytes", 1000)
    create(client)

    def doc(size: int) -> bytes:   # a JSON object of exactly `size` bytes
        return b'{"p":"' + b"x" * (size - 8) + b'"}'

    assert put(client, "run.json", doc(1000)).status_code == 201             # exactly
    assert put(client, "video_0001.json", doc(1001)).status_code == 413      # one over
    assert put(client, "rig_0001.jsonl", doc(1000) + b"\n").status_code == 413
    assert put(client, "rig_0001.jsonl", doc(999) + b"\n").status_code == 201
    # A video chunk is held to the video cap only.
    assert put(client, "video_0001.mp4", mp4(1, size=3000)).status_code == 201
    assert put(client, "video_0002.mp4", mp4(2, size=5000)).status_code == 413
    assert tree(root / SID) == {"session.json", "sweep/run.json",
                                "sweep/rig_0001.jsonl", "sweep/video_0001.mp4"}

    read: list[int] = []

    def body():
        for i in range(4):
            read.append(i)
            yield b"x" * 1024

    # Refused on its declared length, before a byte of it is read.
    r = put(client, "video_0002.json", body(), headers={"Content-Length": "1001"})
    assert (r.status_code, read) == (413, [])


def test_a_sweep_file_for_an_unknown_session(client: TestClient, root: Path) -> None:
    assert put(client, "video_0001.mp4", mp4(1)).status_code == 404
    assert put(client, "video_0001.mp4", mp4(1), sid="%2e%2e").status_code == 400
    assert not root.exists()


# ── the token ────────────────────────────────────────────────────────────


def test_the_sweep_routes_want_the_token(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    create(client)
    put(client, "run.json", RUN)
    monkeypatch.setattr(settings, "host_token", "s3cret")
    calls = [
        lambda h: put(client, "video_0001.mp4", mp4(1), headers=h),
        lambda h: client.get(f"/host/sessions/{SID}/sweep/run.json", headers=h),
    ]
    for bad in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic s3cret"}):
        for call in calls:
            r = call(bad)
            assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
    assert tree(root / SID) == {"session.json", "sweep/run.json"}
    good = {"Authorization": "Bearer s3cret"}
    assert [call(good).status_code for call in calls] == [201, 200]

    read: list[int] = []

    def body():
        for i in range(4):
            read.append(i)
            yield b"x" * 1024

    r = client.put(f"/host/sessions/{SID}/sweep/video_0002.mp4", content=body(),
                   headers={"Content-Type": "application/octet-stream"})
    assert (r.status_code, read) == (401, [])   # refused before any byte was read
