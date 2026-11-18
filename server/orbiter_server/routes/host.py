"""Host API: a phone uploads the sessions it scanned, photograph by photograph.

The phone is the master — it drives the rig, stores the session itself and
connects out to a host to hand it over in the background. This server is the
self-hosted host; the contract (docs/HOST_API.md) is written so a cloud
service can implement the same routes later. Storage and its rules live in
session_store.py; this module is the HTTP edge: the token, the size caps and
the content types.

These routes take bodies from the network, so no handler lets FastAPI read
one for it: a declared `File`/`Form`/body parameter is parsed BEFORE any
dependency runs, which would spool an upload of any size to disk before the
token or a cap was looked at. Each handler takes the bare `Request` and reads
it under its own cap, after the router's token check has passed.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from contextlib import contextmanager
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

import session_store
from config import settings


def _require_token(authorization: str | None = Header(None)) -> None:
    """`Authorization: Bearer <ORBITER_HOST_TOKEN>` when a token is set;
    nothing at all when it is not."""
    token = settings.host_token
    if not token:
        return
    scheme, _, given = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
            given.strip().encode(), token.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong bearer token",
                            headers={"WWW-Authenticate": "Bearer"})


router = APIRouter(prefix="/host/sessions", tags=["host"],
                   dependencies=[Depends(_require_token)])

#: Boundaries and part headers of a two-part multipart body. Generous: the
#: real caps are checked per part, this only bounds what is read at all.
_MULTIPART_OVERHEAD = 64 * 1024


@contextmanager
def _http_errors() -> Iterator[None]:
    """The store's refusals as the status codes the contract names."""
    try:
        yield
    except session_store.Refused as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except session_store.NotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except session_store.Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


def _require_type(request: Request, expected: str) -> None:
    got = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if got != expected:
        raise HTTPException(status_code=415,
                            detail=f"Content-Type must be {expected}, not {got or 'absent'}")


def _declared_length(request: Request, cap: int) -> int | None:
    """The request's Content-Length, refused at once when it is over `cap`."""
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    if not raw.isdigit():
        raise HTTPException(status_code=400, detail="invalid Content-Length")
    if int(raw) > cap:
        raise HTTPException(status_code=413,
                            detail=f"body of {raw} bytes is over the {cap}-byte limit")
    return int(raw)


async def _chunks(request: Request, cap: int):
    """The body as it arrives, stopped with a 413 the moment it passes `cap`
    — so a body with no Content-Length, or a false one, is still bounded."""
    _declared_length(request, cap)
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cap:
            raise HTTPException(status_code=413,
                                detail=f"body is over the {cap}-byte limit")
        yield chunk


async def _body(request: Request, cap: int) -> bytes:
    return b"".join([chunk async for chunk in _chunks(request, cap)])


@router.get("")
def list_sessions() -> list[dict]:
    """Every session on the host: id, start, row count, sweep file count,
    finished or not."""
    return session_store.list_sessions()


@router.post("")
async def create_session(request: Request, response: Response) -> dict:
    """Open a session. Body: the phone's `session.json`. 201 when created,
    200 when it was already here with the same content, 409 when it was here
    with different content."""
    _require_type(request, "application/json")
    body = await _body(request, settings.host_max_json_bytes)
    with _http_errors():
        session_id, created = await asyncio.to_thread(session_store.create, body)
    response.status_code = 201 if created else 200
    return {"session_id": session_id, "created": created}


@router.get("/{session_id}")
def session_status(session_id: str) -> dict:
    """What has arrived, so the phone can resume: the photographs listed,
    the clouds and sweep files with their sizes, and whether the session is
    finished."""
    with _http_errors():
        return session_store.status(session_id)


# A stored photograph never changes (the same name with other bytes is a
# 409), so a viewer may keep it. `private`: it may sit behind the token.
_PHOTO_CACHE = {"Cache-Control": "private, max-age=86400"}


@router.get("/{session_id}/rows")
def session_rows(session_id: str, after: int = Query(0, ge=0)) -> dict:
    """The `photos.jsonl` rows from number `after` on, the total, and whether
    the session is finished — for a viewer following an upload as it grows."""
    with _http_errors():
        return session_store.rows(session_id, after)


@router.get("/{session_id}/photos/{name}")
def get_photo(session_id: str, name: str) -> FileResponse:
    """A stored photograph, byte for byte."""
    with _http_errors():
        path = session_store.photo_path(session_id, name)
    return FileResponse(path, media_type="image/jpeg", headers=_PHOTO_CACHE)


@router.get("/{session_id}/photos/{name}/thumb")
def get_photo_thumb(session_id: str, name: str) -> Response:
    """A small upright JPEG of a stored photograph."""
    with _http_errors():
        data = session_store.thumbnail(session_id, name)
    return Response(content=data, media_type="image/jpeg", headers=_PHOTO_CACHE)


#: What a stored sweep file is served as, by its extension.
_SWEEP_TYPES = {".mp4": "video/mp4", ".json": "application/json",
                ".jsonl": "application/x-ndjson"}


@router.get("/{session_id}/sweep/{name}")
def get_sweep_file(session_id: str, name: str) -> FileResponse:
    """A stored sweep file, byte for byte. Never changes once stored, like a
    photograph."""
    with _http_errors():
        path = session_store.sweep_path(session_id, name)
    return FileResponse(path, media_type=_SWEEP_TYPES[path.suffix], headers=_PHOTO_CACHE)


@router.post("/{session_id}/photos")
async def add_photo(session_id: str, request: Request, response: Response) -> dict:
    """Add one photograph. Multipart: `file` (the JPEG, image/jpeg) and `row`
    (the JSON object the phone wrote to its photos.jsonl). 201 when stored,
    200 when the same photograph was already here, 409 when the name is taken
    by a different one or the session is finished."""
    _require_type(request, "multipart/form-data")
    cap = settings.host_max_photo_bytes
    # The multipart parser spools a file part of any size, so the total is
    # bounded before it starts. The HTTP server holds the body to the declared
    # length; a body that declares none cannot be bounded and is not read.
    # A Transfer-Encoding beside it makes some HTTP parsers ignore the length.
    if (_declared_length(request, cap + settings.host_max_json_bytes
                         + _MULTIPART_OVERHEAD) is None
            or "transfer-encoding" in request.headers):
        raise HTTPException(
            status_code=411,
            detail="Content-Length is required, without a Transfer-Encoding")
    async with request.form(max_files=1, max_fields=1,
                            max_part_size=settings.host_max_json_bytes) as form:
        file, row = form.get("file"), form.get("row")
        if not isinstance(file, UploadFile) or not isinstance(row, str):
            raise HTTPException(
                status_code=400,
                detail="expected two parts: `file` (the JPEG) and `row` (its JSON row)")
        if (file.content_type or "").split(";")[0].strip().lower() != "image/jpeg":
            raise HTTPException(status_code=415,
                                detail="the `file` part must be image/jpeg")
        jpeg = await file.read(cap + 1)
    if len(jpeg) > cap:
        raise HTTPException(status_code=413,
                            detail=f"photograph is over the {cap}-byte limit")
    with _http_errors():
        result, stored = await asyncio.to_thread(
            session_store.add_photo, session_id, row, jpeg)
    response.status_code = 201 if stored else 200
    return {**result, "stored": stored}


@router.put("/{session_id}/clouds/{name}")
async def put_cloud(session_id: str, name: str, request: Request) -> dict:
    """Replace a point cloud snapshot (`laser.ply` or `scan.ply`). Body: the
    raw PLY, application/octet-stream."""
    _require_type(request, "application/octet-stream")
    with _http_errors():
        tmp = session_store.upload_path(session_id, name)
    try:
        with tmp.open("wb") as f:
            async for chunk in _chunks(request, settings.host_max_cloud_bytes):
                # Off the event loop: half a gigabyte of disk writes would
                # otherwise stall the rig's own live loops.
                await asyncio.to_thread(f.write, chunk)
        with _http_errors():
            size = await asyncio.to_thread(session_store.put_cloud, session_id, name, tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return {"file": name, "size": size}


@router.put("/{session_id}/sweep/{name}")
async def put_sweep_file(session_id: str, name: str, request: Request,
                         response: Response) -> dict:
    """Store one file of the session's `sweep/` (docs/SWEEP.md): a video
    chunk, its frame sidecar, a rig log segment or `run.json`. Body: the raw
    file, application/octet-stream, with a Content-Length. 201 when stored,
    200 when the same bytes were already here, 409 when the name holds other
    bytes or the session is finished without this file."""
    _require_type(request, "application/octet-stream")
    # A video chunk is only looked at for its signature; everything else is
    # parsed in memory, so it gets a cap of its own, far below the video's.
    cap = (settings.host_max_sweep_bytes if name.endswith(".mp4")
           else settings.host_max_sweep_json_bytes)
    # Like a photograph: a body that does not say how long it is, or says it
    # beside a Transfer-Encoding, is not read.
    if (_declared_length(request, cap) is None
            or "transfer-encoding" in request.headers):
        raise HTTPException(
            status_code=411,
            detail="Content-Length is required, without a Transfer-Encoding")
    with _http_errors():
        tmp = session_store.sweep_upload_path(session_id, name)
    # What arrived, so a re-send is compared with the stored file without
    # needing the temp file again.
    digest, size = hashlib.sha256(), 0
    try:
        with tmp.open("wb") as f:
            async for chunk in _chunks(request, cap):
                await asyncio.to_thread(f.write, chunk)
                digest.update(chunk)
                size += len(chunk)
        with _http_errors():
            result, stored = await asyncio.to_thread(
                session_store.put_sweep, session_id, name, tmp, size, digest.digest())
    finally:
        tmp.unlink(missing_ok=True)
    response.status_code = 201 if stored else 200
    return {**result, "stored": stored}


@router.post("/{session_id}/finish")
async def finish_session(session_id: str, request: Request) -> dict:
    """Seal the session and return its `finished.json`. Optional JSON body
    `{"photos": N, "sweep": M}`, each optional: the number of photographs
    and of sweep files the phone holds — a different number on the host is a
    409 and nothing is sealed."""
    body = await _body(request, settings.host_max_json_bytes)
    expected: dict[str, int] = {}
    with _http_errors():
        if body.strip():
            doc = session_store.parse_object(body, "the finish body")
            for key in ("photos", "sweep"):
                if key in doc:
                    if type(doc[key]) is not int:
                        raise session_store.Refused(f"`{key}` must be an integer")
                    expected[key] = doc[key]
        return await asyncio.to_thread(session_store.finish, session_id,
                                       expected.get("photos"), expected.get("sweep"))
