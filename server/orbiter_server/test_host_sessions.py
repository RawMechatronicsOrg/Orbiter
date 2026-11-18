"""Host API (/host/sessions): a phone session uploaded photograph by
photograph, resumed after a break, re-sent without harm, and refused when it
is not what it claims to be."""

from __future__ import annotations

import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import session_store
from config import settings
from routes import host

SID = "20261115-101500"
PLY = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n"


def jpeg(seed: int = 0, size: int = 256) -> bytes:
    return b"\xff\xd8\xff\xe0" + bytes([seed % 256]) * size + b"\xff\xd9"


def session_json(session_id: str = SID, **extra: Any) -> dict[str, Any]:
    """What native/orbiter_native/photos.py::PhotoSession.to_dict writes."""
    return {
        "schema": "orbiter.native.photo_session.v1",
        "session_id": session_id,
        "started_utc": "2026-11-15T10:15:00Z",
        "board": None,
        "frame": "board — origin at the board centre, +z out of the printed face",
        "volume": {"height_mm": 400.0, "radius_mm": 150.0, "floor_mm": 5.0},
        "eyes": {"left": {"camera_id": "phone", "wh": [4000, 3000],
                          "intrinsics": {"fx": 3000.0, "fy": 3000.0, "cx": 2000.0,
                                         "cy": 1500.0, "dist": [0.0] * 5, "rms_px": 0.4},
                          "note": "raw sensor frame"}},
        "extrinsics": None,
        "params": {"capture": {}},
        **extra,
    }


def row(n: int, side: str = "left", **extra: Any) -> dict[str, Any]:
    """One photos.jsonl object as PhotoRecord.manifest writes it, plus the
    per-photo fields the phone adds and this server has never heard of."""
    return {
        "n": n, "side": side, "camera_id": "phone",
        "file": f"photos/{side}_{n:04d}.jpg",
        "stripe": f"stripe/{side}_{n:04d}.npz",
        "wh": [4000, 3000],
        "capture_mono": 10.0 + n, "pair_capture_mono": 10.0 + n,
        "pose": {"q_wxyz": [1.0, 0.0, 0.0, 0.0], "t_mm": [0.0, 0.0, 300.0 + n],
                 "convention": "board->camera, world=board"},
        "pose_frame": side, "pose_source": "table", "pose_composed": False,
        "pose_rms_px": 0.3, "pose_gap_deg": None, "pose_gap_mm": None,
        "pose_corners": 40, "pose_smooth_mm": 0.0, "sharpness": 120.5,
        "pass_id": 0, "laser_on": False, "stripe_pixels": 0,
        "stripe_shifted": False, "kept_points": 0,
        "light_mode": "cross", "table_deg": 12.5 * n, "arm_deg": 30.0,
        "future": {"nested": [1, 2.5, None], "text": "ünïcode"},
        **extra,
    }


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


def create(client: TestClient, doc: dict[str, Any] | None = None, **kw: Any):
    return client.post("/host/sessions", json=doc or session_json(), **kw)


def send(client: TestClient, r: dict[str, Any], data: bytes, sid: str = SID,
         content_type: str = "image/jpeg", **kw: Any):
    return client.post(
        f"/host/sessions/{sid}/photos",
        files={"file": ("upload.jpg", data, content_type)},
        data={"row": json.dumps(r)}, **kw)


def put_cloud(client: TestClient, name: str, data: bytes, sid: str = SID):
    return client.put(f"/host/sessions/{sid}/clouds/{name}", content=data,
                      headers={"Content-Type": "application/octet-stream"})


def tree(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}


def rows_on_disk(root: Path, sid: str = SID) -> list[dict[str, Any]]:
    text = (root / sid / "photos.jsonl").read_bytes().decode("utf-8")
    assert text.endswith("\n") and "\r" not in text
    return [json.loads(line) for line in text.splitlines()]


# ── the happy path ───────────────────────────────────────────────────────


def test_a_session_uploaded_photo_by_photo(client: TestClient, root: Path) -> None:
    doc = session_json()
    body = json.dumps(doc, indent=2).encode()
    r = client.post("/host/sessions", content=body,
                    headers={"Content-Type": "application/json"})
    assert (r.status_code, r.json()) == (201, {"session_id": SID, "created": True})
    assert (root / SID / "session.json").read_bytes() == body   # byte for byte
    # … and readable the way views.load_session opens it: as UTF-8 text.
    assert json.loads((root / SID / "session.json").read_text(encoding="utf-8")) == doc

    sent = [row(n) for n in (1, 2, 3)]
    for n, one in enumerate(sent, start=1):
        r = send(client, one, jpeg(n))
        assert (r.status_code, r.json()) == (
            201, {"file": one["file"], "size": len(jpeg(n)), "stored": True})
        # Each photograph is on disk and listed the moment its call returns.
        assert (root / SID / one["file"]).read_bytes() == jpeg(n)
        assert rows_on_disk(root) == sent[:n]

    for name in ("laser.ply", "scan.ply"):
        r = put_cloud(client, name, PLY)
        assert (r.status_code, r.json()) == (200, {"file": name, "size": len(PLY)})

    r = client.post(f"/host/sessions/{SID}/finish", json={"photos": 3})
    assert r.status_code == 200
    marker = r.json()
    assert marker == {
        "schema": "orbiter.host.finished.v1", "session_id": SID,
        "finished_utc": marker["finished_utc"], "photos": 3,
        "photos_by_side": {"left": 3},
        "photo_bytes": sum(len(jpeg(n)) for n in (1, 2, 3)),
        "unlisted_files": 0,
        "clouds": {"laser.ply": len(PLY), "scan.ply": len(PLY)},
        "sweep": 0, "sweep_bytes": 0,
    }
    assert json.loads((root / SID / "finished.json").read_text("utf-8")) == marker

    # Exactly the layout the native reader expects, plus the host's marker.
    assert tree(root / SID) == {
        "session.json", "photos.jsonl", "finished.json", "laser.ply", "scan.ply",
        "photos/left_0001.jpg", "photos/left_0002.jpg", "photos/left_0003.jpg"}

    status = client.get(f"/host/sessions/{SID}").json()
    assert status["finished"] is True and status["finish"] == marker
    assert status["photos"] == [
        {"file": f"photos/left_000{n}.jpg", "side": "left", "n": n, "size": len(jpeg(n))}
        for n in (1, 2, 3)]
    assert status["clouds"] == {"laser.ply": len(PLY), "scan.ply": len(PLY)}
    assert status["missing"] == [] and status["unlisted"] == []

    assert client.get("/host/sessions").json() == [
        {"session_id": SID, "started_utc": "2026-11-15T10:15:00Z",
         "photos": 3, "sweep": 0, "finished": True}]


def test_unknown_row_fields_survive_untouched(client: TestClient, root: Path) -> None:
    create(client)
    one = row(1, light_mode="parallel", table_deg=271.25, arm_deg=-12.0,
              pose_source="encoders", big=2**70, tiny=1e-300)
    # Pretty-printed with line breaks: still one line in photos.jsonl.
    r = client.post(f"/host/sessions/{SID}/photos",
                    files={"file": ("x.jpg", jpeg(1), "image/jpeg")},
                    data={"row": json.dumps(one, indent=2, ensure_ascii=False)})
    assert r.status_code == 201
    stored = rows_on_disk(root)
    assert stored == [one]
    assert list(stored[0]) == list(one)   # key order kept too
    assert stored[0]["future"]["text"] == "ünïcode"


def test_a_cloud_is_a_snapshot_replaced_each_time(client: TestClient, root: Path) -> None:
    create(client)
    assert put_cloud(client, "scan.ply", PLY).status_code == 200
    bigger = PLY + b"\x00" * 100
    assert put_cloud(client, "scan.ply", bigger).json()["size"] == len(bigger)
    assert (root / SID / "scan.ply").read_bytes() == bigger
    assert tree(root / SID) == {"session.json", "scan.ply"}   # no temp left behind


def test_listing_with_no_sessions(client: TestClient) -> None:
    assert client.get("/host/sessions").json() == []
    assert client.get(f"/host/sessions/{SID}").status_code == 404
    assert send(client, row(1), jpeg(1)).status_code == 404
    assert put_cloud(client, "scan.ply", PLY).status_code == 404
    assert client.post(f"/host/sessions/{SID}/finish").status_code == 404


# ── resume, re-sends, conflicts ──────────────────────────────────────────


def test_resume_after_a_partial_upload(client: TestClient, root: Path) -> None:
    create(client)
    for n in (1, 2):
        send(client, row(n), jpeg(n))
    # The link dropped. The phone asks what arrived and sends the rest.
    status = client.get(f"/host/sessions/{SID}").json()
    assert status["finished"] is False and status["finish"] is None
    have = {p["file"] for p in status["photos"]}
    assert have == {"photos/left_0001.jpg", "photos/left_0002.jpg"}
    for n in (1, 2, 3, 4):
        if row(n)["file"] not in have:
            assert send(client, row(n), jpeg(n)).status_code == 201
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 4}).status_code == 200
    assert [r["n"] for r in rows_on_disk(root)] == [1, 2, 3, 4]


def test_a_photo_whose_row_was_never_appended_is_completed_by_the_resend(
    client: TestClient, root: Path,
) -> None:
    create(client)
    send(client, row(1), jpeg(1))
    # The host died after the rename and before the append: a file with no
    # row, and half a line at the end of the manifest.
    (root / SID / "photos" / "left_0002.jpg").write_bytes(jpeg(2))
    with (root / SID / "photos.jsonl").open("ab") as f:
        f.write(b'{"n":2,"side":"left","fi')
    status = client.get(f"/host/sessions/{SID}").json()
    assert [p["n"] for p in status["photos"]] == [1]
    assert status["unlisted"] == ["photos/left_0002.jpg"]

    r = send(client, row(2), jpeg(2))
    assert (r.status_code, r.json()["stored"]) == (201, True)
    assert rows_on_disk(root) == [row(1), row(2)]   # the torn tail is gone
    assert client.get(f"/host/sessions/{SID}").json()["unlisted"] == []


def test_a_torn_manifest_tail_is_not_sealed_into_a_finished_session(
    client: TestClient, root: Path,
) -> None:
    create(client)
    send(client, row(1), jpeg(1))
    with (root / SID / "photos.jsonl").open("ab") as f:
        f.write(b'{"n":2,"si')
    # The phone gave up on photo 2 and finishes without a count.
    assert client.post(f"/host/sessions/{SID}/finish").json()["photos"] == 1
    # Every line left in the sealed manifest is a row a reader can parse.
    assert rows_on_disk(root) == [row(1)]


def test_an_unreadable_manifest_line_does_not_lock_the_session(
    client: TestClient, root: Path,
) -> None:
    create(client)
    for n in (1, 2, 3):
        send(client, row(n), jpeg(n))
    manifest = root / SID / "photos.jsonl"
    lines = manifest.read_bytes().splitlines(keepends=True)
    # A power cut left zeros where row 2 was; row 3 behind it survived.
    manifest.write_bytes(lines[0] + b"\0" * 64 + b"\n" + lines[2])

    status = client.get(f"/host/sessions/{SID}")
    assert status.status_code == 200
    # Good up to the damage; everything after it is the phone's to re-send.
    assert [p["n"] for p in status.json()["photos"]] == [1]
    assert status.json()["unlisted"] == ["photos/left_0002.jpg", "photos/left_0003.jpg"]
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 3}).status_code == 409
    for n in (2, 3):
        assert send(client, row(n), jpeg(n)).status_code == 201
    assert rows_on_disk(root) == [row(1), row(2), row(3)]
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 3}).status_code == 200


def test_an_unlisted_file_is_not_overwritten_by_a_different_resend(
    client: TestClient, root: Path,
) -> None:
    create(client)
    (root / SID / "photos" / "left_0001.jpg").write_bytes(jpeg(1))
    assert send(client, row(1), jpeg(2)).status_code == 409
    assert (root / SID / "photos" / "left_0001.jpg").read_bytes() == jpeg(1)
    assert not (root / SID / "photos.jsonl").exists()


def test_the_same_photo_sent_from_many_requests_at_once_is_stored_once(
    client: TestClient, root: Path,
) -> None:
    create(client)
    codes: list[int] = []

    def upload(n: int) -> None:
        codes.append(send(client, row(n), jpeg(n)).status_code)

    threads = [threading.Thread(target=upload, args=(n,)) for n in (1, 2, 3) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(codes) == [200] * 15 + [201] * 3
    assert sorted(r["n"] for r in rows_on_disk(root)) == [1, 2, 3]


def test_finish_clears_uploads_that_never_completed(client: TestClient, root: Path) -> None:
    create(client)
    send(client, row(1), jpeg(1))
    stale = root / SID / ".upload-0123456789abcdef.part"
    stale.write_bytes(b"half a cloud")
    hour_ago = time.time() - 3600   # untouched since: no upload is writing it
    os.utime(stale, (hour_ago, hour_ago))
    assert client.post(f"/host/sessions/{SID}/finish").status_code == 200
    assert tree(root / SID) == {
        "session.json", "photos.jsonl", "finished.json", "photos/left_0001.jpg"}


def test_resends_change_nothing(client: TestClient, root: Path) -> None:
    doc = session_json()
    assert create(client, doc).status_code == 201
    # Same content, different bytes (key order, whitespace): still the same.
    again = client.post(
        "/host/sessions", content=json.dumps(dict(reversed(doc.items())), indent=4),
        headers={"Content-Type": "application/json"})
    assert (again.status_code, again.json()) == (200, {"session_id": SID, "created": False})

    assert send(client, row(1), jpeg(1)).status_code == 201
    before = (root / SID / "photos.jsonl").read_bytes()
    for _ in range(2):
        r = send(client, row(1), jpeg(1))
        assert (r.status_code, r.json()["stored"]) == (200, False)
    assert (root / SID / "photos.jsonl").read_bytes() == before

    first = client.post(f"/host/sessions/{SID}/finish").json()
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 1}).json() == first
    # A late duplicate of a photo already stored is still a success …
    assert send(client, row(1), jpeg(1)).status_code == 200
    assert tree(root / SID) == {
        "session.json", "photos.jsonl", "finished.json", "photos/left_0001.jpg"}


def test_a_session_json_with_nan_is_equal_to_itself(client: TestClient) -> None:
    # The native writer puts a bare NaN where an rms was never solved.
    body = json.dumps(session_json(extrinsics={"rms_px": float("nan")}))
    assert "NaN" in body
    headers = {"Content-Type": "application/json"}
    assert client.post("/host/sessions", content=body, headers=headers).status_code == 201
    assert client.post("/host/sessions", content=body, headers=headers).status_code == 200


def test_conflicts(client: TestClient, root: Path) -> None:
    create(client)
    r = create(client, session_json(started_utc="2026-11-15T11:00:00Z"))
    assert r.status_code == 409
    assert json.loads((root / SID / "session.json").read_bytes()) == session_json()

    send(client, row(1), jpeg(1))
    assert send(client, row(1), jpeg(9)).status_code == 409              # other bytes
    assert send(client, row(1), jpeg(1, size=300)).status_code == 409    # other size
    assert send(client, row(1, light_mode="neutral"), jpeg(1)).status_code == 409
    assert (root / SID / "photos" / "left_0001.jpg").read_bytes() == jpeg(1)
    assert rows_on_disk(root) == [row(1)]


def test_finish_seals_the_session(client: TestClient, root: Path) -> None:
    create(client)
    send(client, row(1), jpeg(1))
    put_cloud(client, "laser.ply", PLY)
    # The phone holds two photographs, the host one: nothing is sealed.
    r = client.post(f"/host/sessions/{SID}/finish", json={"photos": 2})
    assert r.status_code == 409 and "holds 1" in r.json()["detail"]
    assert not (root / SID / "finished.json").exists()
    assert send(client, row(2), jpeg(2)).status_code == 201

    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 2}).status_code == 200
    assert send(client, row(3), jpeg(3)).status_code == 409
    assert put_cloud(client, "laser.ply", PLY).status_code == 409
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 3}).status_code == 409
    assert [r["n"] for r in rows_on_disk(root)] == [1, 2]
    assert not (root / SID / "photos" / "left_0003.jpg").exists()


def test_finish_refuses_a_row_without_its_file(client: TestClient, root: Path) -> None:
    create(client)
    for n in (1, 2):
        send(client, row(n), jpeg(n))
    (root / SID / "photos" / "left_0002.jpg").unlink()
    assert client.get(f"/host/sessions/{SID}").json()["missing"] == ["photos/left_0002.jpg"]
    r = client.post(f"/host/sessions/{SID}/finish")
    assert r.status_code == 409 and "photos/left_0002.jpg" in r.json()["detail"]
    assert not (root / SID / "finished.json").exists()
    # Re-sending the photograph puts the file back without a second row.
    assert send(client, row(2), jpeg(2)).status_code == 201
    assert rows_on_disk(root) == [row(1), row(2)]
    assert client.post(f"/host/sessions/{SID}/finish").status_code == 200


@pytest.mark.parametrize("body", [
    b"[1]", b'{"photos": "3"}', b'{"photos": true}', b'{"photos": null}',
    b'{"photos": 1.0}', b"{"])
def test_finish_refuses_a_malformed_body(client: TestClient, root: Path, body: bytes) -> None:
    create(client)
    assert client.post(f"/host/sessions/{SID}/finish", content=body).status_code == 400
    assert not (root / SID / "finished.json").exists()


# ── what is refused ──────────────────────────────────────────────────────


@pytest.mark.parametrize("schema", [
    "orbiter.native.photo_session.v2", "orbiter.scan.v1", "", None, 1])
def test_an_unknown_schema_is_refused(client: TestClient, root: Path, schema: Any) -> None:
    r = create(client, session_json(schema=schema))
    assert r.status_code == 400 and "schema" in r.json()["detail"]
    assert not root.exists()


@pytest.mark.parametrize("body", [
    b"", b"not json", b"[]", b'"text"', b"\xff\xfe",
    pytest.param(b"\xef\xbb\xbf" + json.dumps(session_json()).encode(), id="utf8-bom"),
    pytest.param(json.dumps(session_json()).encode("utf-16"), id="utf16-bom"),
    pytest.param(json.dumps(session_json()).encode("utf-16-le"), id="utf16-le"),
    pytest.param(b"[" * 100_000, id="nested-too-deep")])
def test_a_session_json_that_is_not_an_object_is_refused(
    client: TestClient, root: Path, body: bytes,
) -> None:
    r = client.post("/host/sessions", content=body,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert not root.exists()


@pytest.mark.parametrize("session_id", [
    "..", ".", "../evil", "..\\evil", "a/b", "a\\b", "/abs", "C:\\abs", "C:evil",
    "a.b", "sess ion", "-leading", "", "x" * 65, "nul", "com1", "lpt9", "séance",
    "Upper", "20261115-101500-A",
    pytest.param("a\x00b", id="nul-byte"), None, 7, ["a"]])
def test_a_session_id_that_could_name_a_path_is_refused(
    client: TestClient, root: Path, tmp_path: Path, session_id: Any,
) -> None:
    r = create(client, session_json(session_id=session_id))
    assert r.status_code == 400 and "session id" in r.json()["detail"]
    assert tree(tmp_path) == set()


@pytest.mark.parametrize("path_id", [
    "%2e%2e", "%2e", "..%5Cevil", "a.b", "nul", "x" * 65, "-x", "a%00b",
    "20261115-101500-A"])
def test_a_traversing_session_id_in_the_url_is_refused(
    client: TestClient, root: Path, tmp_path: Path, path_id: str,
) -> None:
    create(client)
    before = tree(tmp_path)
    assert client.get(f"/host/sessions/{path_id}").status_code == 400
    assert send(client, row(1), jpeg(1), sid=path_id).status_code == 400
    assert put_cloud(client, "scan.ply", PLY, sid=path_id).status_code == 400
    assert client.post(f"/host/sessions/{path_id}/finish").status_code == 400
    assert tree(tmp_path) == before


@pytest.mark.parametrize("file", [
    "photos/../../evil.jpg", "../left_0001.jpg", "/photos/left_0001.jpg",
    "photos\\left_0001.jpg", "photos/left_0001.jpg/../../x.jpg", "left_0001.jpg",
    "photos/left_0001.png", "photos/left_1.jpg", "photos/top_0001.jpg",
    "photos/left_0001.jpg\n", "photos/left_٠٠٠١.jpg", "session.json", "", None, 3])
def test_a_photo_name_that_could_name_a_path_is_refused(
    client: TestClient, root: Path, tmp_path: Path, file: Any,
) -> None:
    create(client)
    r = send(client, row(1, file=file), jpeg(1))
    assert r.status_code == 400 and "row.file" in r.json()["detail"]
    assert tree(tmp_path) == {f"sessions/{SID}/session.json"}


@pytest.mark.parametrize("bad", [
    {"n": 2}, {"side": "right"}, {"n": "1"}, {"n": 1.0}, {"n": True},
    {"file": "photos/left_00001.jpg"}])
def test_a_row_must_agree_with_its_own_file_name(
    client: TestClient, root: Path, bad: dict[str, Any],
) -> None:
    create(client)
    assert send(client, {**row(1), **bad}, jpeg(1)).status_code == 400
    assert tree(root / SID) == {"session.json"}


@pytest.mark.parametrize("name", [
    "evil.ply", "session.json", "photos.jsonl", "finished.json", "LASER.PLY",
    "laser.ply.bak", "%2e%2e", "..%5Csession.json"])
def test_only_whitelisted_clouds_are_taken(
    client: TestClient, root: Path, name: str,
) -> None:
    create(client)
    assert put_cloud(client, name, PLY).status_code == 400
    assert tree(root / SID) == {"session.json"}


def test_what_is_not_a_jpeg_or_a_ply_is_refused(client: TestClient, root: Path) -> None:
    create(client)
    assert send(client, row(1), b"\x89PNG\r\n\x1a\n" + b"\0" * 64).status_code == 400
    assert send(client, row(1), b"").status_code == 400
    assert send(client, row(1), jpeg(1), content_type="image/png").status_code == 415
    assert put_cloud(client, "scan.ply", b"solid ascii stl").status_code == 400
    assert put_cloud(client, "scan.ply", b"").status_code == 400
    assert client.put(f"/host/sessions/{SID}/clouds/scan.ply", content=PLY,
                      headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/host/sessions", content=json.dumps(session_json(SID + "-2")),
                       headers={"Content-Type": "text/plain"}).status_code == 415
    # A raw body where multipart was due, a missing part, a row that is no object.
    url = f"/host/sessions/{SID}/photos"
    assert client.post(url, content=jpeg(1),
                       headers={"Content-Type": "image/jpeg"}).status_code == 415
    assert client.post(url, files={"file": ("x.jpg", jpeg(1), "image/jpeg")}).status_code == 400
    assert client.post(url, data={"row": json.dumps(row(1))}).status_code == 415  # urlencoded
    r = client.post(url, files={"row": (None, json.dumps(row(1)))})   # no file part
    assert r.status_code == 400 and "two parts" in r.json()["detail"]
    r = client.post(url, files={"file": (None, json.dumps(row(1)))})  # `file` as text
    assert r.status_code == 400 and "two parts" in r.json()["detail"]
    for bad in ("[]", "{", "null"):
        assert client.post(url, files={"file": ("x.jpg", jpeg(1), "image/jpeg")},
                           data={"row": bad}).status_code == 400
    assert tree(root) == {f"{SID}/session.json"}
    # The part's type is a media type, not a string: case and parameters pass.
    assert send(client, row(1), jpeg(1), content_type="image/JPEG; x=1").status_code == 201


def test_size_caps(client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "host_max_json_bytes", 4096)
    monkeypatch.setattr(settings, "host_max_photo_bytes", 1000)
    monkeypatch.setattr(settings, "host_max_cloud_bytes", 2000)
    assert create(client, session_json(padding="x" * 5000)).status_code == 413
    assert not root.exists()
    create(client)

    assert send(client, row(1), jpeg(1, size=994)).status_code == 201     # exactly 1000
    assert send(client, row(2), jpeg(2, size=995)).status_code == 413     # one over
    # A row over the JSON cap is turned away by the multipart parser.
    assert send(client, row(3, padding="x" * 5000), jpeg(3)).status_code == 400
    # The same request once the total allowance is gone: refused on its
    # Content-Length (413) before the parser, which said 400, is ever started.
    monkeypatch.setattr(host, "_MULTIPART_OVERHEAD", 0)
    assert send(client, row(3, padding="x" * 5000), jpeg(3)).status_code == 413

    assert put_cloud(client, "scan.ply", PLY.ljust(2000, b"\0")).status_code == 200
    assert put_cloud(client, "scan.ply", PLY.ljust(2001, b"\0")).status_code == 413
    assert (root / SID / "scan.ply").stat().st_size == 2000   # the last good one
    assert client.post(f"/host/sessions/{SID}/finish",
                       content=b" " * 5000).status_code == 413
    assert tree(root / SID) == {
        "session.json", "photos.jsonl", "scan.ply", "photos/left_0001.jpg"}


def test_a_body_is_capped_even_when_it_declares_no_length(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "host_max_cloud_bytes", 2000)
    create(client)

    def chunked(total: int):
        yield PLY
        for _ in range(total // 500):
            yield b"\0" * 500

    url = f"/host/sessions/{SID}/clouds/scan.ply"
    headers = {"Content-Type": "application/octet-stream"}
    assert client.put(url, content=chunked(1000), headers=headers).status_code == 200
    assert client.put(url, content=chunked(5000), headers=headers).status_code == 413
    assert (root / SID / "scan.ply").stat().st_size == len(PLY) + 1000
    # A multipart body cannot be bounded without its length, so it is not read.
    boundary = b"--b\r\n"
    parts = [boundary, b'Content-Disposition: form-data; name="row"\r\n\r\n{}\r\n',
             b"--b--\r\n"]
    url = f"/host/sessions/{SID}/photos"
    r = client.post(url, content=iter(parts),
                    headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert r.status_code == 411
    # A length some parsers would ignore in favour of the chunked encoding.
    r = client.post(url, files={"file": ("x.jpg", jpeg(1), "image/jpeg")},
                    data={"row": json.dumps(row(1))},
                    headers={"Transfer-Encoding": "chunked"})
    assert r.status_code == 411
    assert tree(root / SID) == {"session.json", "scan.ply"}


# ── the token ────────────────────────────────────────────────────────────


def test_no_token_is_asked_for_when_none_is_set(client: TestClient) -> None:
    assert create(client).status_code == 201
    assert create(client, headers={"Authorization": "Bearer whatever"}).status_code == 200


def test_every_route_wants_the_token_when_one_is_set(
    client: TestClient, root: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "host_token", "s3cret")
    good = {"Authorization": "Bearer s3cret"}
    calls = [
        lambda h: client.get("/host/sessions", headers=h),
        lambda h: create(client, headers=h),
        lambda h: client.get(f"/host/sessions/{SID}", headers=h),
        lambda h: send(client, row(1), jpeg(1), headers=h),
        lambda h: client.put(f"/host/sessions/{SID}/clouds/scan.ply", content=PLY,
                             headers={"Content-Type": "application/octet-stream", **h}),
        lambda h: client.post(f"/host/sessions/{SID}/finish", headers=h),
    ]
    for bad in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret"},
                {"Authorization": "Basic s3cret"}, {"Authorization": "Bearer "}):
        for call in calls:
            r = call(bad)
            assert r.status_code == 401
            assert r.headers["www-authenticate"] == "Bearer"
    assert not root.exists()   # nothing was written for anyone without it

    assert [call(good).status_code for call in calls] == [200, 201, 200, 201, 200, 200]
    assert client.get("/host/sessions", headers={"Authorization": "bearer s3cret"}
                      ).status_code == 200   # the scheme is case-insensitive


def test_the_token_is_checked_before_any_body_is_read(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "host_token", "s3cret")
    for method, path, content_type in [
        ("POST", "/host/sessions", "application/json"),
        ("POST", f"/host/sessions/{SID}/photos", "multipart/form-data; boundary=b"),
        ("PUT", f"/host/sessions/{SID}/clouds/scan.ply", "application/octet-stream"),
        ("POST", f"/host/sessions/{SID}/finish", "application/json"),
    ]:
        read: list[int] = []

        def body():
            for i in range(4):
                read.append(i)
                yield b"x" * 1024

        r = client.request(method, path, content=body(),
                           headers={"Content-Type": content_type})
        # A handler that let FastAPI parse the body for it would have pulled
        # all of it in before this 401 was decided.
        assert (r.status_code, read) == (401, [])


# ── reading back: the UI's capture monitor ───────────────────────────────


def photo(width: int = 1200, height: int = 800, orientation: int | None = None) -> bytes:
    """A JPEG a decoder accepts: left half red, right half blue."""
    from PIL import Image

    im = Image.new("RGB", (width, height), (200, 30, 30))
    im.paste((30, 30, 200), (width // 2, 0, width, height))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90, exif=exif)
    return out.getvalue()


def test_rows_are_read_back_as_the_session_grows(client: TestClient, root: Path) -> None:
    create(client)
    url = f"/host/sessions/{SID}/rows"
    assert client.get(url).json() == {
        "session_id": SID, "total": 0, "after": 0, "rows": [], "finished": False}

    for n in (1, 2):
        send(client, row(n), jpeg(n))
    first = client.get(url).json()
    assert (first["total"], first["rows"]) == (2, [row(1), row(2)])
    # The viewer holds two rows and asks only for what came after them.
    send(client, row(3, light_mode="parallel", table_deg=40.0), jpeg(3))
    more = client.get(url, params={"after": 2}).json()
    assert (more["total"], more["after"], more["finished"]) == (3, 2, False)
    assert more["rows"] == [row(3, light_mode="parallel", table_deg=40.0)]
    assert client.get(url, params={"after": 3}).json()["rows"] == []
    assert client.get(url, params={"after": 99}).json()["rows"] == []

    client.post(f"/host/sessions/{SID}/finish")
    assert client.get(url, params={"after": 3}).json()["finished"] is True

    assert client.get(url, params={"after": -1}).status_code == 422
    assert client.get(url, params={"after": "x"}).status_code == 422
    assert client.get("/host/sessions/nope/rows").status_code == 404
    assert client.get("/host/sessions/%2e%2e/rows").status_code == 400


def test_a_row_with_nan_is_served_as_null(client: TestClient, root: Path) -> None:
    create(client)
    r = client.post(
        f"/host/sessions/{SID}/photos",
        files={"file": ("x.jpg", jpeg(1), "image/jpeg")},
        data={"row": json.dumps(row(1, pose_rms_px=float("nan"), deep=[float("inf")]))})
    assert r.status_code == 201
    assert "NaN" in (root / SID / "photos.jsonl").read_text("utf-8")   # stored as sent
    served = client.get(f"/host/sessions/{SID}/rows").json()["rows"][0]
    assert served["pose_rms_px"] is None and served["deep"] == [None]
    assert served["light_mode"] == "cross"


def test_a_photo_and_its_thumbnail_are_served(client: TestClient, root: Path) -> None:
    from PIL import Image

    create(client)
    wide, turned = photo(1200, 800), photo(1200, 800, orientation=6)
    send(client, row(1), wide)
    send(client, row(2), turned)
    base = f"/host/sessions/{SID}/photos"

    full = client.get(f"{base}/left_0001.jpg")
    assert full.status_code == 200 and full.content == wide          # byte for byte
    assert full.headers["content-type"] == "image/jpeg"

    thumb = client.get(f"{base}/left_0001.jpg/thumb")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    im = Image.open(io.BytesIO(thumb.content))
    assert im.size == (320, 213) and len(thumb.content) < len(wide) / 4
    red, blue = im.getpixel((40, 100)), im.getpixel((280, 100))
    assert red[0] > 150 > red[2] and blue[2] > 150 > blue[0]

    # EXIF says the phone was held on its side: the thumbnail comes upright.
    im = Image.open(io.BytesIO(client.get(f"{base}/left_0002.jpg/thumb").content))
    assert im.size == (213, 320)
    top, bottom = im.getpixel((100, 40)), im.getpixel((100, 280))
    assert top[0] > 150 > top[2] and bottom[2] > 150 > bottom[0]

    # Nothing was added to the session directory to do it.
    assert tree(root / SID) == {
        "session.json", "photos.jsonl", "photos/left_0001.jpg", "photos/left_0002.jpg"}


@pytest.mark.parametrize("name", [
    "session.json", "photos.jsonl", "left_1.jpg", "left_0001.png", "top_0001.jpg",
    "%2e%2e", "..%5Cleft_0001.jpg", "left_0001.jpg%00", "LEFT_0001.JPG"])
def test_a_read_cannot_name_anything_but_a_photo(
    client: TestClient, root: Path, name: str,
) -> None:
    create(client)
    send(client, row(1), photo())
    for url in (f"/host/sessions/{SID}/photos/{name}",
                f"/host/sessions/{SID}/photos/{name}/thumb"):
        r = client.get(url)
        assert r.status_code == 400 and "photo name" in r.json()["detail"]


def test_reading_what_is_not_there(client: TestClient, root: Path) -> None:
    create(client)
    send(client, row(1), jpeg(1))          # JPEG signature, nothing a decoder can use
    base = f"/host/sessions/{SID}/photos"
    assert client.get(f"{base}/left_0002.jpg").status_code == 404
    assert client.get(f"{base}/left_0002.jpg/thumb").status_code == 404
    assert client.get("/host/sessions/nope/photos/left_0001.jpg").status_code == 404
    assert client.get("/host/sessions/%2e%2e/photos/left_0001.jpg").status_code == 400
    # The stored bytes are served as they are; a thumbnail of them cannot be made.
    assert client.get(f"{base}/left_0001.jpg").content == jpeg(1)
    r = client.get(f"{base}/left_0001.jpg/thumb")
    assert r.status_code == 400 and "cannot be decoded" in r.json()["detail"]


def test_the_read_routes_want_the_token_too(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    create(client)
    send(client, row(1), photo())
    monkeypatch.setattr(settings, "host_token", "s3cret")
    for url in (f"/host/sessions/{SID}/rows",
                f"/host/sessions/{SID}/photos/left_0001.jpg",
                f"/host/sessions/{SID}/photos/left_0001.jpg/thumb"):
        assert client.get(url).status_code == 401
        assert client.get(url, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get(url, headers={"Authorization": "Bearer s3cret"}).status_code == 200


# ── the store, without HTTP ──────────────────────────────────────────────


def test_the_store_keeps_inside_the_sessions_directory(root: Path, tmp_path: Path) -> None:
    for bad in ("..", "../x", "a/b", "", "a.b", None):
        with pytest.raises(session_store.Refused):
            session_store.status(bad)
        with pytest.raises(session_store.Refused):
            session_store.upload_path(bad, "scan.ply")
    session_store.create(json.dumps(session_json()).encode())
    with pytest.raises(session_store.Refused):
        session_store.upload_path(SID, "../session.json")
    assert tree(tmp_path) == {f"sessions/{SID}/session.json"}


def test_the_native_reader_loads_an_ingested_session(client: TestClient, root: Path) -> None:
    views = pytest.importorskip(
        "orbiter_native.views", reason="orbiter_native is not importable here")
    create(client)
    for n in (1, 2, 3):
        assert send(client, row(n), jpeg(n)).status_code == 201
    put_cloud(client, "laser.ply", PLY)
    assert client.post(f"/host/sessions/{SID}/finish", json={"photos": 3}).status_code == 200

    info, photos = views.load_session(root / SID)
    assert info.session_id == SID and info.started_utc == "2026-11-15T10:15:00Z"
    assert info.rig.left is not None and info.rig.left.wh == (4000, 3000)
    assert [(p.side, p.n, p.file) for p in photos] == [
        ("left", n, f"photos/left_000{n}.jpg") for n in (1, 2, 3)]
    assert [float(p.t_mm[2]) for p in photos] == [301.0, 302.0, 303.0]
    for p in photos:
        assert (info.path / p.file).read_bytes() == jpeg(p.n)
