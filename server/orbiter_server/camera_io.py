"""Camera HTTP I/O.

Talks to the phone on `model.camera_url`, which runs one of two apps. Only the
`scheme://host:port` of that URL matters — any path is stripped.

**CameraStreamer** (the rig's capture-node app, recognised by `GET /status` →
`"app": "camerastreamer"`) — the camera sits on a locked manual profile;
`trigger_shot` returns as soon as the frame is exposed (the rig may move), and
`fetch_shot` later pulls the JPEG, checks its SHA-256, reads the per-frame
verification and frees the phone's copy. The contract is the app's
docs/CAPTURE_API.md. A node that lists `record` in its capabilities also
films a scan's sweeps (`record_*`, docs/SWEEP.md "Capture node: recording").
Everything that depends on the wire a node speaks — routes, header and key
names — is in its adapter class; the functions here keep their names and ask
`_node` for the adapter of the phone on `camera_url`, chosen by its
`GET /status`:

  * `"app": "camerastreamer"` — today's wire (`CameraStreamerNode`), which
    EasyScanner's capture service also speaks until its hosted mode;
  * `"protocol": "easyscanner.hosted"`, `"protocol_version": 1` —
    EasyScanner's hosted mode (`EasyScannerNode`, the app's docs/HOSTED.md);
    another version, or `"app": "easyscanner"` with no protocol this server
    knows, is a capture node that is refused with that reason
    (`RefusedNode`), never taken for an IP Webcam;
  * anything else that answers on the port: IP Webcam.

**IP Webcam** (Pavel Khlebovich) — the legacy source, documented endpoints:

  * `/photoaf.jpg`  — trigger autofocus + capture (slow, sharp)
  * `/photo.jpg`    — capture with whatever focus is currently set (fast)
  * `/focus`        — fire single-shot AF (no photo)
  * `/nofocus`      — freeze the current focus distance (locks AF result)
  * `/enabletorch` / `/disabletorch` — camera LED

A still that cannot be taken raises `CameraError` — never a stand-in image: a
blank frame would silently poison a scan or a calibration.

`monitor` publishes which app answers (`model.camera_kind`), the capture
node's state (`model.camera_node`) and the quarter-turns the capture pipeline
applies to its frames (`model.camera_quarter_turns`) for the UI.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import socket
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse, urlsplit

import httpx

from camera_adapter import get_preset, sensor_preset_name
from orbiter_model import model

log = logging.getLogger("orbiter.camera_io")

#: Hard timeouts (s). `/photoaf.jpg` blocks the phone until AF settles —
#: full-resolution shots on the camera side can take 2-3 s plus transfer.
_PHOTOAF_TIMEOUT_S = 15.0
_CONTROL_TIMEOUT_S = 3.0


class CameraError(RuntimeError):
    """A still could not be taken or fetched (no camera configured, the phone
    unreachable, an HTTP error, not a JPEG)."""


def camera_base() -> str | None:
    """`scheme://netloc` of `model.camera_url`, or None if not configured.
    Any path component of `camera_url` is ignored — we know the endpoints.

    Reads the LIVE model (UI-editable), NOT the static `settings.camera_url`
    env default, to match `phone_sensor` / `camera_stream` — otherwise scan
    captures silently become placeholders whenever the URL was set via the UI
    rather than `ORBITER_CAMERA_URL`."""
    return base_of(model.camera_url)


def base_of(url: str | None) -> str | None:
    """`scheme://netloc` of a camera URL, or None when it has none."""
    if not url:
        return None
    try:
        p = urlparse(url)
    except Exception:  # noqa: BLE001
        return None
    if not p.scheme or not p.netloc:
        return None
    return f"{p.scheme}://{p.netloc}"


def reset_focus_lock() -> None:
    """No-op — kept for source compatibility with existing callers."""
    return None


#: Focus-distance sweep ranges (Pavel Khlebovich `/settings/focus_distance`).
#: The unit is opaque (looks like "diopters-ish": small = close, large = far).
#: Empirically the board sits at ~2-4 on our bench; we coarse-scan a wider
#: band first, then refine ±0.4 around the peak.
_FOCUS_COARSE_STEPS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 10.0)
_FOCUS_FINE_OFFSETS = (-0.4, -0.2, 0.0, 0.2, 0.4)

#: Settle delay after setting focus_distance — lens motor needs ~300-500 ms
#: to physically move + the image pipeline needs another frame to stabilise.
_FOCUS_SETTLE_S = 0.45


async def _sweep_sharpness(
    client: "httpx.AsyncClient",
    base: str,
    values: "Iterable[float]",
) -> list[tuple[float, float]]:
    """Set each focus distance, capture, compute Laplacian-variance sharpness.

    Returns ``[(distance, lap_var), ...]``. Failures contribute a 0.0
    sharpness so the caller can still pick the best of the rest.
    """
    import cv2  # local import — camera_io stays lean for callers that skip the focus sweep
    import numpy as np

    out: list[tuple[float, float]] = []
    for d in values:
        try:
            await client.post(
                f"{base}/settings/focus_distance?set={d:.3f}",
                timeout=_CONTROL_TIMEOUT_S,
            )
            await asyncio.sleep(_FOCUS_SETTLE_S)
            resp = await client.get(base + "/photo.jpg", timeout=_PHOTOAF_TIMEOUT_S)
            arr = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                out.append((d, 0.0))
                continue
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            out.append((d, var))
        except Exception:  # noqa: BLE001
            out.append((d, 0.0))
    return out


async def lock_focus() -> tuple[float | None, float | None]:
    """Manual-focus sweep: find peak-sharpness distance + freeze.

    Returns ``(best_distance, best_sharpness)`` — caller can stash in
    job logs for visibility. Returns ``(None, None)`` on any failure /
    no camera configured.

    Pavel Khlebovich's stock AF can't be trusted to hold a stable focal
    length across a long capture run. This routine bypasses that by
    going full manual:

      1. ``GET /focus`` — engages the manual-focus lock mode (Pavel
         Khlebovich now ignores AF entirely until ``/nofocus``).
      2. ``POST /settings/focus_distance?set=X`` over a coarse range +
         capture + measure Laplacian-variance sharpness for each. Pick
         the X with the highest sharpness.
      3. Refine around the coarse peak with +/-0.4 in 0.2 steps for
         sub-grid accuracy.
      4. Set the final distance and leave the camera there.

    Total time: ~30 s (9 + 5 captures with 0.45 s settle each). One-time
    cost in exchange for a single stable focal length across every frame.
    """
    base = camera_base()
    if base is None:
        return None, None
    try:
        async with httpx.AsyncClient(timeout=_PHOTOAF_TIMEOUT_S) as client:
            # Step 1: engage manual focus mode.
            await client.get(base + "/focus", timeout=_CONTROL_TIMEOUT_S)
            await asyncio.sleep(0.2)

            # Step 2: coarse sweep — find rough peak.
            coarse = await _sweep_sharpness(client, base, _FOCUS_COARSE_STEPS)
            if not any(v > 0 for _, v in coarse):
                log.warning("focus sweep returned no sharpness data — "
                            "focal length may drift across captures")
                return None, None
            best_d, best_v = max(coarse, key=lambda x: x[1])
            log.info(
                "focus coarse peak: d=%.2f sharp=%.0f  (curve: %s)",
                best_d, best_v,
                ", ".join(f"{d:.1f}→{v:.0f}" for d, v in coarse),
            )

            # Step 3: fine sweep around the coarse peak.
            fine_values = [
                round(best_d + off, 3)
                for off in _FOCUS_FINE_OFFSETS
                if best_d + off > 0
            ]
            fine = await _sweep_sharpness(client, base, fine_values)
            best_d, best_v = max(fine, key=lambda x: x[1])
            log.info(
                "focus fine peak: d=%.2f sharp=%.0f  (curve: %s)",
                best_d, best_v,
                ", ".join(f"{d:.2f}→{v:.0f}" for d, v in fine),
            )

            # Step 4: leave the lens at the best distance.
            await client.post(
                f"{base}/settings/focus_distance?set={best_d:.3f}",
                timeout=_CONTROL_TIMEOUT_S,
            )
            await asyncio.sleep(_FOCUS_SETTLE_S)
        log.info("camera focus locked at distance=%.2f (sharp=%.0f)",
                 best_d, best_v)
        return best_d, best_v
    except Exception as exc:  # noqa: BLE001
        log.warning("lock_focus failed (%s) — focal length may drift", exc)
        return None, None


async def unlock_focus() -> None:
    """Release the focus lock — call after the LAST shot of a sweep.

    Restores normal continuous-AF behaviour so the camera can re-focus
    for subsequent UI previews / single captures / new sessions.
    Idempotent and best-effort.
    """
    base = camera_base()
    if base is None:
        return
    try:
        async with httpx.AsyncClient(timeout=_CONTROL_TIMEOUT_S) as client:
            await client.get(base + "/nofocus")
        log.info("camera focus unlocked")
    except Exception:  # noqa: BLE001
        pass


async def fetch_photo(el_deg: float | None = None) -> bytes:
    """GET a still image at the camera's current (possibly locked) focus.

    Args:
      el_deg: ignored. Kept in the signature for source compatibility with
              callers that still pass it.

    On a capture node: one shot on its locked profile, waited for and pulled;
    a busy / not-yet-settled phone is retried with the same shot id.

    On IP Webcam: hits ``/photo.jpg`` (no AF trigger) — every shot uses
    whatever focal distance the lens currently holds. Callers that need a
    stable focal length across views must call ``lock_focus()`` first.

    Raises `CameraError` (`ShotError` on a capture node) when no photo was
    taken — the caller fails the shot, it never gets a blank stand-in."""
    return (await fetch_photo_with_record())[0]


async def fetch_photo_with_record() -> tuple[bytes, dict[str, Any] | None]:
    """`fetch_photo`, with the capture node's shot record beside the bytes
    (None on IP Webcam, which has none). The record is where a node says what
    it knows about the frame — the calibration reads the camera's intrinsics
    from it when the node reports them."""
    if await is_capture_node():
        return await _node_photo()
    return await fetch_webcam_photo(), None


async def capabilities() -> dict[str, Any]:
    """The capture node's ``GET /capabilities`` for the open camera. Raises
    `CameraError` when there is no camera URL or the node does not answer."""
    return await _capabilities(_require_base())


async def fetch_webcam_photo() -> bytes:
    """The IP Webcam half of `fetch_photo`, for callers that already know the
    phone is not a capture node. Raises `CameraError`."""
    base = camera_base()
    if base is None:
        raise CameraError("camera_url is not configured — set the camera URL in "
                          "Machine config → Connections (or ORBITER_CAMERA_URL)")
    try:
        resp = await _client().get(base + "/photo.jpg", timeout=_PHOTOAF_TIMEOUT_S)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise CameraError(f"camera {base}/photo.jpg: {exc!r}") from exc
    if not resp.content.startswith(b"\xff\xd8"):
        raise CameraError(f"camera {base}/photo.jpg: not a JPEG "
                          f"({resp.headers.get('content-type')}, {len(resp.content)} bytes)")
    return resp.content


async def set_torch(on: bool) -> None:
    """Toggle the phone LED. No-op + warning on failure (never fatal).

    On a capture node the torch is part of the locked profile: the change is
    applied and settled before this returns."""
    base = camera_base()
    if base is None:
        return
    if await is_capture_node():
        try:
            resp = await _client().post(f"{base}/profile", json={"torch": on},
                                        timeout=_PROFILE_TIMEOUT_S)
            if resp.status_code != 200 or not _body(resp).get("settled"):
                log.warning("torch %s: HTTP %d %s", on, resp.status_code, _error(resp))
        except Exception as exc:  # noqa: BLE001
            log.warning("torch %s failed: %s", on, exc)
        return
    endpoint = "/enabletorch" if on else "/disabletorch"
    try:
        async with httpx.AsyncClient(timeout=_CONTROL_TIMEOUT_S) as client:
            resp = await client.get(base + endpoint)
            resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.warning("torch %s failed: %s", endpoint, exc)


# ── capture nodes ───────────────────────────────────────────────────────────
#
# Every request whose route or answer depends on the wire a capture node
# speaks goes through its adapter (`CameraStreamerNode`): the functions below
# keep their names and ask `_node` for the adapter of the phone on
# `camera_url`. What every wire answers alike (`/status`, `/capabilities`,
# the profile's `state` and `mode`) is read here directly.

#: `POST /shots` returns at "exposed": the HAL queue plus the exposure, well
#: under a second; the phone waits up to 3 s (longer for long exposures) for
#: the camera to settle first.
_SHOT_TIMEOUT_S = 20.0
#: `GET /shots/{id}.jpg` waits on the phone until the file is written.
_FETCH_WAIT_MS = 30_000
_FETCH_TIMEOUT_S = 60.0
_PROFILE_TIMEOUT_S = 10.0
#: `POST /lock` meters auto 3A once (AF, AE, AWB converge): ~3 s on the bench.
_LOCK_TIMEOUT_S = 30.0
_NODE_APP = "camerastreamer"
#: How long an answer to "is this a capture node?" (and its capabilities)
#: holds for one URL. `monitor` refreshes both every few seconds.
_NODE_CACHE_S = 30.0
#: `fetch_photo` on a capture node: attempts for one photo. A busy or not yet
#: settled phone answers 503 and records nothing, so the same id is retried.
_PHOTO_ATTEMPTS = 3
_PHOTO_BACKOFF_S = 0.5
_LOCK_HINT = "lock it first (camera panel → Lock, or the Lock button on the phone)"

#: base -> (the adapter of the capture node there, or False: not a capture
#: node; when that was last asked).
_node_cache: dict[str, tuple["CameraStreamerNode | bool", float]] = {}
_caps_cache: dict[str, tuple[dict[str, Any], float]] = {}
_shot_counter = iter(range(1, 1 << 62))


class ShotError(CameraError):
    """A capture-node shot did not happen or could not be fetched.

    ``definitive`` — the phone says the shot itself failed: retrying the SAME
    id returns that failure again, a retry needs a new id. Otherwise (busy,
    not settled, network) the same id is safe to retry: the phone never
    shoots a known id twice and records nothing for a 503.

    ``retryable`` False — no retry helps until the operator acts (the phone
    is not locked on a profile)."""

    def __init__(self, message: str, definitive: bool = False, retryable: bool = True):
        super().__init__(message)
        self.definitive = definitive
        self.retryable = retryable


_shared: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _client() -> httpx.AsyncClient:
    """One keep-alive client per event loop for every capture-node call: a new
    connection costs the phone a thread and a WiFi round trip (20–70 ms on the
    bench), which would sit on the scan's critical path at every pose."""
    global _shared
    loop = asyncio.get_running_loop()
    if _shared is None or _shared[0] is not loop:
        _shared = (loop, httpx.AsyncClient(timeout=_SHOT_TIMEOUT_S))
    return _shared[1]


async def aclose() -> None:
    """Close the shared client (app shutdown)."""
    global _shared
    if _shared is not None:
        client, _shared = _shared[1], None
        await client.aclose()


def _body(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _error(resp: httpx.Response) -> str:
    return str(_body(resp).get("error") or resp.text[:200])


def _require_base() -> str:
    base = camera_base()
    if base is None:
        raise ShotError("camera_url is not configured")
    return base


def new_shot_id(prefix: str) -> str:
    """A process-unique shot id (the phone accepts ``[A-Za-z0-9_-]``)."""
    return f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{next(_shot_counter)}"


# ── capture node: recording (docs/SWEEP.md, "Capture node: recording") ─────
#
# A scan with sweeps films every move between two stops: one recording per
# scan, opened before the first move, filmed in stretches (`start` / `stop`),
# closed at the end. Every call answers the recording's state, its files with
# their sizes and SHA-256, and the `camera` block; a file stays on the node
# until it is deleted, after the server has stored it.

#: `open` rebuilds the camera session for the encoder and, on today's wire,
#: asks the rig for its pose log (a hosted node makes its first clock
#: exchange with the rig instead); `start` returns once the first frame is
#: in (the node gives up after 3 s); `close` finishes the film and writes
#: `run.json`.
_RECORD_OPEN_TIMEOUT_S = 30.0
_RECORD_TIMEOUT_S = 15.0
#: A file download: the longest wait for the next piece of it.
_RECORD_FILE_TIMEOUT_S = 60.0
_RECORD_PIECE = 1 << 20


class RecordError(CameraError):
    """A recording request the capture node refused or did not answer:
    ``status`` is its HTTP answer, None when there was none (the request may
    have been carried out)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


#: Profile operations the UI may run on the node (`POST /camera/node/{op}`).
NODE_OPS: dict[str, str] = {
    "lock": "/lock",        # meter auto 3A once, freeze it as the profile
    "profile": "/profile",  # patch the profile; `{}` re-locks the saved one
    "unlock": "/unlock",    # back to auto 3A; the saved profile stays
}


class CameraStreamerNode:
    """The CameraStreamer capture node's wire (recognised by `GET /status` →
    `"app": "camerastreamer"`; the contract is the app's docs/CAPTURE_API.md),
    which EasyScanner's capture service also speaks. One instance serves
    every node of this wire: each method reads `camera_url` as it runs."""

    #: The MJPEG preview. IP Webcam serves the same route, so a phone that is
    #: not a capture node is previewed here too.
    preview_path = "/video"
    #: The phone's orientation, in IP Webcam's layout and on its route
    #: (relative to `camera_url`, as IP Webcam's own routes are).
    tilt_path = "sensors.json"
    #: The headers a still's and a recording file's SHA-256 come in.
    shot_sha_header = "X-Shot-Sha256"
    file_sha_header = "X-File-Sha256"

    # ── what the UI shows ──

    def summary(self, status: dict[str, Any], caps: dict[str, Any] | None) -> dict[str, Any]:
        """The slow-moving part of the node's ``GET /status`` (no per-frame
        values, so the model only broadcasts real changes)."""
        profile = status.get("profile") or {}
        device = status.get("device") or {}
        free = status.get("storage_free_bytes")
        return {
            "version": status.get("version"),
            "state": status.get("state"),
            "mode": status.get("mode"),
            "settled": status.get("settled"),
            "settle_issues": status.get("settle_issues") or [],
            "control_op": status.get("control_op"),
            "last_error": status.get("last_error"),
            "camera_id": status.get("camera_id"),
            "still_size": status.get("still_size"),
            "sensor_orientation": (caps or {}).get("sensor_orientation"),
            "profile_fingerprint": status.get("profile_fingerprint"),
            "profile": {k: profile.get(k) for k in
                        ("exposure_ns", "iso", "focus_diopters", "wb_mode", "torch")},
            "shots": status.get("shots") or {},
            # Rounded to 100 MB: the exact count moves with every file the phone
            # writes, and each change would rebroadcast the whole summary.
            "storage_free_bytes": (round(free / 1e8) * 100_000_000
                                   if isinstance(free, (int, float)) else None),
            "battery_pct": device.get("battery_pct"),
            "charging": device.get("charging"),
            "thermal": device.get("thermal"),
        }

    def tilt(self, data: dict[str, Any]) -> tuple[Any, Any]:
        """The latest rotation-vector entry ``[t, [qx, qy, qz, qw, accuracy]]``
        (the quaternion turns device-frame vectors into the world frame) and
        the latest accelerometer entry ``[t, [x, y, z]]`` (m/s², device frame)
        of an answer from `tilt_path`; None for one it has none of."""
        rv = (data.get("rot_vector") or {}).get("data") or []
        accel = (data.get("accel") or {}).get("data") or []
        return (rv[-1] if rv else None), (accel[-1] if accel else None)

    # ── profile ──

    async def control(self, op: str, body: dict[str, Any]) -> dict[str, Any]:
        """Run one of `NODE_OPS` and return the node's answer. Raises
        `CameraError`."""
        base = _require_base()
        try:
            resp = await _client().post(f"{base}{NODE_OPS[op]}", json=body,
                                        timeout=_LOCK_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise CameraError(f"phone {op}: {exc!r}") from exc
        if resp.status_code != 200:
            raise CameraError(f"phone {op}: HTTP {resp.status_code} {_error(resp)}")
        return _body(resp)

    # ── stills ──

    async def trigger_shot(self, shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        base = _require_base()
        try:
            resp = await _client().post(f"{base}/shots",
                                        json={"id": shot_id, "meta": meta, "wait": "exposed"},
                                        timeout=_SHOT_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise ShotError(f"shot {shot_id}: {exc!r}") from exc
        record = _body(resp)
        if resp.status_code == 409:
            # The phone's own words: 409 is also "filming", not only "no locked profile".
            said = _error(resp)
            if not said or "lock" in said.lower():
                said = (f"the phone camera is not locked ({said}) — {_LOCK_HINT}" if said
                        else f"the phone camera is not locked — {_LOCK_HINT}")
            raise ShotError(f"shot {shot_id}: {said}", retryable=False)
        if resp.status_code not in (200, 201) or record.get("state") == "failed":
            raise ShotError(f"shot {shot_id}: HTTP {resp.status_code} "
                            f"{record.get('error') or _error(resp)}",
                            definitive=record.get("state") == "failed")
        if record.get("state") not in ("exposed", "stored"):
            raise ShotError(f"shot {shot_id}: not exposed in time (state {record.get('state')})")
        return record

    async def fetch_shot(self, shot_id: str) -> tuple[bytes, dict[str, Any]]:
        base = _require_base()
        try:
            client = _client()
            resp = await client.get(f"{base}/shots/{shot_id}.jpg",
                                    params={"wait_ms": _FETCH_WAIT_MS}, timeout=_FETCH_TIMEOUT_S)
            if resp.status_code != 200:
                raise ShotError(f"fetch {shot_id}: HTTP {resp.status_code} {_error(resp)}",
                                definitive=resp.status_code in (404, 409))
            jpeg = resp.content
            want = resp.headers.get(self.shot_sha_header)
            if want and hashlib.sha256(jpeg).hexdigest() != want:
                raise ShotError(f"fetch {shot_id}: sha256 mismatch")
            record = _body(await client.get(f"{base}/shots/{shot_id}",
                                            timeout=_CONTROL_TIMEOUT_S))
        except httpx.HTTPError as exc:
            raise ShotError(f"fetch {shot_id}: {exc!r}") from exc
        if record.get("state") == "failed":
            log.warning("shot %s recovered after a phone-side failure (%s): unverified",
                        shot_id, record.get("error"))
        elif record.get("deviations"):
            log.warning("shot %s was not shot as locked: %s", shot_id,
                        "; ".join(record["deviations"]))
        return jpeg, record

    async def release_shot(self, shot_id: str) -> None:
        try:
            resp = await _client().delete(f"{_require_base()}/shots/{shot_id}",
                                          timeout=_CONTROL_TIMEOUT_S)
            if resp.status_code not in (200, 404):
                log.warning("shot %s stays on the phone: delete HTTP %d %s",
                            shot_id, resp.status_code, _error(resp))
        except Exception as exc:  # noqa: BLE001
            log.warning("shot %s stays on the phone: %s", shot_id, exc)

    # ── recording ──

    async def record_refusal(self) -> str | None:
        base = _require_base()
        try:
            resp = await _client().get(f"{base}/record/capability-check",
                                       timeout=_CONTROL_TIMEOUT_S)
        except httpx.HTTPError:
            return None
        return _error(resp) if resp.status_code == 503 else None

    async def _record_post(self, op: str, body: dict[str, Any],
                           timeout: float) -> dict[str, Any]:
        base = _require_base()
        try:
            resp = await _client().post(f"{base}/record/{op}", json=body, timeout=timeout)
        except httpx.HTTPError as exc:
            raise RecordError(f"record {op}: {exc!r}") from exc
        if resp.status_code != 200:
            raise RecordError(f"record {op}: HTTP {resp.status_code} {_error(resp)}",
                              resp.status_code)
        return _body(resp)

    async def record_open(self, rec_id: str, rig: str, film: dict[str, Any]) -> dict[str, Any]:
        return await self._record_post("open", {"rec_id": rec_id, "rig": rig, **film},
                                       _RECORD_OPEN_TIMEOUT_S)

    async def record_start(self, rec_id: str) -> dict[str, Any]:
        return await self._record_post("start", {"rec_id": rec_id}, _RECORD_TIMEOUT_S)

    async def record_stop(self, rec_id: str) -> dict[str, Any]:
        return await self._record_post("stop", {"rec_id": rec_id}, _RECORD_TIMEOUT_S)

    async def record_close(self, rec_id: str) -> dict[str, Any]:
        return await self._record_post("close", {"rec_id": rec_id}, _RECORD_OPEN_TIMEOUT_S)

    async def record_status(self, rec_id: str) -> dict[str, Any]:
        base = _require_base()
        try:
            resp = await _client().get(f"{base}/record/{rec_id}", timeout=_RECORD_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise RecordError(f"record {rec_id}: {exc!r}") from exc
        if resp.status_code != 200:
            raise RecordError(f"record {rec_id}: HTTP {resp.status_code} {_error(resp)}",
                              resp.status_code)
        return _body(resp)

    async def record_fetch(self, rec_id: str, name: str, dest: Path) -> tuple[int, str]:
        base = _require_base()
        digest = hashlib.sha256()
        size = 0
        try:
            async with _client().stream("GET", f"{base}/record/{rec_id}/files/{name}",
                                        timeout=_RECORD_FILE_TIMEOUT_S) as resp:
                if resp.status_code != 200:
                    await resp.aread()
                    raise RecordError(f"fetch {name}: HTTP {resp.status_code} {_error(resp)}",
                                      resp.status_code)
                with open(dest, "wb") as out:
                    async for piece in resp.aiter_bytes(_RECORD_PIECE):
                        out.write(piece)
                        digest.update(piece)
                        size += len(piece)
                said = resp.headers.get(self.file_sha_header)
        except httpx.HTTPError as exc:
            raise RecordError(f"fetch {name}: {exc!r}") from exc
        sha = digest.hexdigest()
        if said and said.lower() != sha:
            raise RecordError(f"fetch {name}: sha256 mismatch with its {self.file_sha_header}")
        return size, sha

    async def record_delete(self, rec_id: str, name: str) -> bool:
        try:
            resp = await _client().delete(f"{_require_base()}/record/{rec_id}/files/{name}",
                                          timeout=_CONTROL_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            log.warning("sweep file %s stays on the phone: %s", name, exc)
            return False
        if resp.status_code not in (200, 404):
            log.warning("sweep file %s stays on the phone: delete HTTP %d %s",
                        name, resp.status_code, _error(resp))
            return False
        return True


#: The adapter of today's wire — also what is used for a phone that has not
#: said yet what it speaks.
CAMERASTREAMER = CameraStreamerNode()

#: EasyScanner's hosted mode (its docs/HOSTED.md): `GET /status` names the
#: protocol and its version; these are the versions this server speaks.
_HOSTED = "easyscanner.hosted"
_HOSTED_VERSIONS = frozenset({1})
#: The clock reference a hosted node is given for a recording: the rig's
#: pose log with no samples, which answers `t2_us`, `t3_us` and `boot`.
_CLOCK_PATH = "/poses?max=0"
_MDNS_LABEL = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?")


def phone_accepts_host(host: str) -> bool:
    """The phone's rule for a host in a clock URL (EasyScanner's
    `LocalAddress.isLocal`, HOSTED.md "The reference"): an IPv4 literal in
    10/8, 127/8, 172.16/12, 192.168/16 or 169.254/16 (no leading zeros),
    `localhost`, or an mDNS name `*.local`. Anything else — IPv6, a public
    address, `orbiter.lan`, `orbiter.local.` — is refused with 400."""
    h = host.lower()
    octets = h.split(".")
    if len(octets) == 4 and all(o.isascii() and o.isdigit() and len(o) <= 3 for o in octets):
        if any(int(o) > 255 or (len(o) > 1 and o[0] == "0") for o in octets):
            return False
        a, b = int(octets[0]), int(octets[1])
        return (a in (10, 127) or (a == 172 and 16 <= b <= 31)
                or (a == 192 and b == 168) or (a == 169 and b == 254))
    return h == "localhost" or (h.endswith(".local") and all(
        _MDNS_LABEL.fullmatch(x) for x in h[: -len(".local")].split(".")))


def hosted_clock_url(rig: str) -> str:
    """The clock URL for the rig at ``rig`` (`host` or `host:port`, as the
    proxy talks to it), in a form the phone accepts: the rig's IPv4 address,
    resolved here — a name like `orbiter` or `orbiter.lan` the phone refuses,
    and `orbiter.local` it would have to resolve over mDNS itself. Raises
    `RecordError` (status 400, nothing opened) naming the address when there
    is no such address."""
    parts = urlsplit(f"//{rig}")
    try:
        host, port = parts.hostname, parts.port
    except ValueError:
        host, port = None, None
    if not host:
        raise RecordError(f"the rig address {rig!r} is not a host the capture node can use "
                          "for its clock", 400)
    try:
        ip = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except (OSError, UnicodeError):
        ip = None
    if ip is None or not phone_accepts_host(ip):
        raise RecordError(
            f"the rig at {rig!r} is not reachable for the phone's clock: it has "
            f"{'no IPv4 address' if ip is None else 'the address ' + ip + ', not a local one'}"
            " (the phone takes only 10/8, 172.16/12, 192.168/16, 169.254/16 and 127/8)", 400)
    return f"http://{ip}{f':{port}' if port else ''}{_CLOCK_PATH}"


def _hosted_camera(camera: Any) -> Any:
    """A hosted node's `camera` block in Orbiter's stored layout (today's
    wire's): the phone's geometry under `intrinsics`, as today's node names
    it, and the app's own calibration, which today's node does not give,
    under `app_intrinsics`."""
    if not isinstance(camera, dict):
        return camera
    out = {k: v for k, v in camera.items() if k not in ("geometry", "intrinsics")}
    out["intrinsics"] = camera.get("geometry")
    out["app_intrinsics"] = camera.get("intrinsics")
    return out


class EasyScannerNode(CameraStreamerNode):
    """EasyScanner's hosted mode, protocol `easyscanner.hosted` version 1
    (the app's docs/HOSTED.md): today's routes and answers with the
    differences that document's "Changes" table lists, which are what this
    class holds. Recognised by `GET /status` → `"protocol":
    "easyscanner.hosted", "protocol_version": 1`.

    The recording is given a clock URL in place of the rig's address — the
    rig's `GET /poses?max=0` — and the node logs only its clock exchanges
    (`clock_NNNN.jsonl`); the rig's samples are the server's to log
    (`rig_log`)."""

    preview_path = "/preview"
    tilt_path = "/tilt"
    shot_sha_header = "X-Sha256"
    file_sha_header = "X-Sha256"

    def summary(self, status: dict[str, Any], caps: dict[str, Any] | None) -> dict[str, Any]:
        out = super().summary(status, caps)
        out["version"] = status.get("app_version")
        out.update(app=status.get("app"), protocol=status.get("protocol"),
                   protocol_version=status.get("protocol_version"))
        return out

    def tilt(self, data: dict[str, Any]) -> tuple[Any, Any]:
        """`GET /tilt`'s blocks as today's entries: the rotation
        (`q_wxyz`, scalar first, device → world) as ``[t_ns, [x, y, z, w]]``,
        gravity (m/s², device frame, +9.81 along the axis that points up —
        the accelerometer's sign) as ``[t_ns, [x, y, z]]``."""
        rot, grav = data.get("rotation"), data.get("gravity")
        rot_entry = accel_entry = None
        if isinstance(rot, dict) and isinstance(rot.get("q_wxyz"), list) \
                and len(rot["q_wxyz"]) == 4:
            w, x, y, z = rot["q_wxyz"]
            rot_entry = [rot.get("t_ns"), [x, y, z, w]]
        if isinstance(grav, dict) and isinstance(grav.get("xyz"), list):
            accel_entry = [grav.get("t_ns"), list(grav["xyz"])]
        return rot_entry, accel_entry

    async def record_refusal(self) -> str | None:
        """`capabilities.record_refusal`, asked with `record_capabilities`."""
        why = (await _capabilities(_require_base())).get("record_refusal")
        return str(why) if why else None

    async def record_open(self, rec_id: str, rig: str, film: dict[str, Any]) -> dict[str, Any]:
        clock = await asyncio.to_thread(hosted_clock_url, rig)
        return await self._record_post(
            "open", {"rec_id": rec_id, "clock": clock, **film}, _RECORD_OPEN_TIMEOUT_S)

    async def _record_post(self, op: str, body: dict[str, Any],
                           timeout: float) -> dict[str, Any]:
        answer = await super()._record_post(op, body, timeout)
        return {**answer, "camera": _hosted_camera(answer.get("camera"))}

    async def record_status(self, rec_id: str) -> dict[str, Any]:
        answer = await super().record_status(rec_id)
        return {**answer, "camera": _hosted_camera(answer.get("camera"))}


EASYSCANNER = EasyScannerNode()


class RefusedNode(EasyScannerNode):
    """A phone that says it is EasyScanner in a protocol, or a version of
    it, this server does not speak. It is a capture node — never taken for an
    IP Webcam — but nothing is asked of it: every operation fails with
    ``reason``."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def summary(self, status: dict[str, Any], caps: dict[str, Any] | None) -> dict[str, Any]:
        out = super().summary(status, None)
        out.update(state="unsupported", last_error=self.reason)
        return out

    async def control(self, op: str, body: dict[str, Any]) -> dict[str, Any]:
        raise CameraError(self.reason)

    async def trigger_shot(self, shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        raise ShotError(self.reason, retryable=False)

    async def fetch_shot(self, shot_id: str) -> tuple[bytes, dict[str, Any]]:
        raise ShotError(self.reason, retryable=False)

    async def release_shot(self, shot_id: str) -> None:
        return None

    async def record_refusal(self) -> str | None:
        return self.reason

    async def _record_post(self, op: str, body: dict[str, Any],
                           timeout: float) -> dict[str, Any]:
        raise RecordError(self.reason)

    async def record_status(self, rec_id: str) -> dict[str, Any]:
        raise RecordError(self.reason)

    async def record_fetch(self, rec_id: str, name: str, dest: Path) -> tuple[int, str]:
        raise RecordError(self.reason)

    async def record_delete(self, rec_id: str, name: str) -> bool:
        return False


def _recognise(status: dict[str, Any]) -> CameraStreamerNode | None:
    """The adapter for the wire a ``GET /status`` answer names: today's
    (`"app": "camerastreamer"`), EasyScanner's hosted protocol in a version
    this server speaks, or a refusal for one it does not; None when the
    answer is not a capture node's."""
    if status.get("app") == _NODE_APP:
        return CAMERASTREAMER
    protocol, version = status.get("protocol"), status.get("protocol_version")
    if protocol == _HOSTED:
        if version in _HOSTED_VERSIONS and not isinstance(version, bool):
            return EASYSCANNER
        return RefusedNode(
            f"the phone speaks {_HOSTED} version {version!r}; this server speaks version "
            f"{', '.join(str(v) for v in sorted(_HOSTED_VERSIONS))} — update the server")
    if status.get("app") == "easyscanner":
        return RefusedNode(
            f"the phone is EasyScanner in a protocol this server does not speak "
            f"({protocol!r}) — update the server, or the app")
    return None


def _node_answer(resp: httpx.Response) -> CameraStreamerNode | bool | None:
    """The adapter for the capture node a ``GET /status`` answer comes from;
    False when it does not come from a capture node; None when it says
    neither (a 5xx: something answers, but is failing)."""
    if resp.status_code >= 500:
        return None
    if resp.status_code == 200:
        return _recognise(_body(resp)) or False
    return False


async def _wire(base: str) -> CameraStreamerNode | bool:
    """`is_capture_node`'s answer for ``base``, as the node's adapter (False:
    not a capture node), with its cache."""
    hit = _node_cache.get(base)
    now = time.monotonic()
    if hit is not None and now - hit[1] < _NODE_CACHE_S:
        return hit[0]
    try:
        resp = await _client().get(f"{base}/status", timeout=_CONTROL_TIMEOUT_S)
    except Exception:  # noqa: BLE001 — unreachable: nothing new to cache
        return hit[0] if hit else False
    node = _node_answer(resp)
    if node is None:
        return hit[0] if hit else False
    _node_cache[base] = (node, now)
    return node


async def _node() -> CameraStreamerNode:
    """The adapter for the phone on `camera_url`: the wire its ``GET /status``
    named when last asked (however long ago — `monitor` asks every few
    seconds), asked now when it never was. Today's wire when it never
    answered as a capture node, and with no camera URL: the operation then
    fails on that as it always has."""
    base = camera_base()
    if base is None:
        return CAMERASTREAMER
    if base not in _node_cache:
        await _wire(base)
    hit = _node_cache.get(base)
    return hit[0] if hit is not None and hit[0] else CAMERASTREAMER


def cached_node(base: str | None) -> CameraStreamerNode:
    """The adapter of the capture node last seen at ``base``, without asking
    the phone: for the preview and the tilt, which are read on connections of
    their own. Today's wire when none was seen there — its preview and tilt
    routes are IP Webcam's too."""
    hit = _node_cache.get(base) if base else None
    return hit[0] if hit is not None and hit[0] else CAMERASTREAMER


async def is_capture_node() -> bool:
    """True when ``camera_url`` points at a capture node.

    Answers are cached per URL for `_NODE_CACHE_S` (`monitor` refreshes them).
    When the phone does not answer, or answers 5xx, the last answer for the
    URL stands — a known node stays a node through a WiFi blip, so a shot is
    never sent down the IP Webcam path; with no answer yet, False."""
    base = camera_base()
    if base is None:
        return False
    return bool(await _wire(base))


async def require_ready() -> None:
    """Raises `CameraError` unless shots can be attempted at all: a camera URL
    is set and, on a capture node, the phone is ready and locked on a profile
    — a scan or a calibration must never run on auto exposure."""
    if camera_base() is None:
        raise CameraError("camera_url is not configured — set the camera URL in "
                          "Machine config → Connections")
    if await is_capture_node():
        node = await _node()
        if isinstance(node, RefusedNode):
            raise ShotError(node.reason, retryable=False)
        await require_locked_node()


async def require_locked_node() -> dict[str, Any]:
    """The node's ``GET /status``; raises unless it is ready and locked on a
    profile — a scan must never start on auto exposure."""
    base = _require_base()
    try:
        resp = await _client().get(f"{base}/status", timeout=_CONTROL_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise ShotError(f"phone status: {exc!r}") from exc
    status = _body(resp)
    if resp.status_code != 200:
        raise ShotError(f"phone status: HTTP {resp.status_code} {_error(resp)}")
    if status.get("state") != "ready":
        raise ShotError(f"phone camera is {status.get('state')}: {status.get('last_error')}")
    if status.get("mode") != "locked":
        raise ShotError(f"phone camera is not locked on a profile — {_LOCK_HINT}")
    return status


async def trigger_shot(shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Shoot ``shot_id`` and return once the frame is exposed — the rig may
    move as soon as this returns. The JPEG stays on the phone until
    `fetch_shot`. Raises `ShotError`."""
    return await (await _node()).trigger_shot(shot_id, meta)


async def fetch_shot(shot_id: str) -> tuple[bytes, dict[str, Any]]:
    """Wait for ``shot_id``'s JPEG on the phone and take it (SHA-256 checked)
    with its final record (the per-frame verification). The phone keeps its
    copy until `release_shot` — call that once the photo is safely stored.
    Safe to retry. Raises `ShotError`."""
    return await (await _node()).fetch_shot(shot_id)


async def release_shot(shot_id: str) -> None:
    """Free the phone's copy of a stored shot. Best effort: a shot left behind
    only costs phone storage (it shows up in ``GET /shots?state=stored``)."""
    await (await _node()).release_shot(shot_id)


def shot_summary(record: dict[str, Any]) -> dict[str, Any]:
    """What a capture keeps of the phone's shot record: identity, the profile
    it was shot with, and whether the camera reported exactly that."""
    frame = record.get("frame") or {}
    return {
        "id": record.get("id"),
        "state": record.get("state"),
        "error": record.get("error"),
        "profile_fingerprint": record.get("profile_fingerprint"),
        "verified": record.get("verified"),
        "deviations": record.get("deviations") or [],
        "sensor_timestamp_ns": frame.get("sensor_timestamp_ns"),
        "exposure_ns": frame.get("exposure_ns"),
        "iso": frame.get("iso"),
        "focus_diopters": frame.get("focus_diopters"),
        "physical_camera_id": frame.get("physical_camera_id"),
        "latency_ms": record.get("latency_ms"),
    }


async def _node_photo() -> tuple[bytes, dict[str, Any]]:
    """One photo off the capture node, with its shot record: shoot, pull,
    free the phone's copy. Retries reuse the shot id until the phone says the
    shot itself failed."""
    shot_id = new_shot_id("photo")
    for attempt in range(1, _PHOTO_ATTEMPTS + 1):
        try:
            await trigger_shot(shot_id, {"source": "orbiter-server fetch_photo"})
            jpeg, record = await fetch_shot(shot_id)
            break
        except ShotError as exc:
            if attempt == _PHOTO_ATTEMPTS or not exc.retryable:
                raise
            log.warning("photo %s failed (attempt %d/%d): %s — retrying",
                        shot_id, attempt, _PHOTO_ATTEMPTS, exc)
            if exc.definitive:
                shot_id = new_shot_id("photo")
            await asyncio.sleep(_PHOTO_BACKOFF_S * attempt)
    await release_shot(shot_id)
    return jpeg, record


async def _capabilities(base: str) -> dict[str, Any]:
    """The open camera's ``GET /capabilities``, cached per URL like
    `is_capture_node`. Raises `ShotError`."""
    hit = _caps_cache.get(base)
    now = time.monotonic()
    if hit is not None and now - hit[1] < _NODE_CACHE_S:
        return hit[0]
    try:
        resp = await _client().get(f"{base}/capabilities", timeout=_CONTROL_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise ShotError(f"phone capabilities: {exc!r}") from exc
    if resp.status_code != 200:
        raise ShotError(f"phone capabilities: HTTP {resp.status_code} {_error(resp)}")
    caps = _body(resp)
    _caps_cache[base] = (caps, now)
    return caps


def _sensor_preset(caps: dict[str, Any]) -> str:
    """The `sensor*` preset for the node's open camera. Raises `ShotError`
    when its capabilities carry no usable ``sensor_orientation``."""
    deg = caps.get("sensor_orientation")
    if isinstance(deg, bool) or not isinstance(deg, (int, float)):
        raise ShotError(f"phone capabilities carry no sensor_orientation ({deg!r})")
    return sensor_preset_name(int(deg))


async def capture_preset(is_node: bool) -> str:
    """The `camera_adapter` preset the next capture is stored with, for the
    path the caller takes (``is_node`` from `is_capture_node`, asked once per
    shot so the preset and the shot cannot disagree).

    A capture node shoots sensor-native pixels (EXIF says "no rotation"), so
    its preset follows the camera's sensor orientation — the rotation that
    turns those pixels upright for a phone mounted in its natural (portrait)
    orientation, which is how the rig holds it — unless the operator set an
    explicit `sensor0/90/180/270` as `model.camera_preset` for a phone mounted
    some other way (the v2 bench holds it landscape, upside down, and keeps
    those pixels as they are: `sensor0`). IP Webcam keeps the operator's
    `model.camera_preset`. Raises `ShotError` when the node does not say —
    a capture must not guess its orientation."""
    if not is_node:
        return model.camera_preset
    if model.camera_preset in SENSOR_PRESETS:
        return model.camera_preset
    return _sensor_preset(await _capabilities(_require_base()))


#: Presets that pin a capture node's photo rotation instead of following its
#: sensor orientation (see `capture_preset`).
SENSOR_PRESETS = frozenset(f"sensor{deg}" for deg in (0, 90, 180, 270))


# ── capture node: recording ────────────────────────────────────────────────


async def record_capabilities() -> dict[str, Any] | None:
    """The node's ``capabilities.record`` (`{version, routes, idle_close_s,
    files}`), None when it cannot record. Asked fresh, not from the cache: an
    app updated a moment ago may record now. Raises `ShotError` when the node
    does not answer."""
    base = _require_base()
    _caps_cache.pop(base, None)
    record = (await _capabilities(base)).get("record")
    return record if isinstance(record, dict) else None


async def record_refusal() -> str | None:
    """Why a node without ``capabilities.record`` cannot record, when it
    says: its ``/record`` routes then answer 503 with the reason (a phone
    below Android 13 whose camera clock is not the sensor's). None when it
    does not say (an app that cannot record at all answers 404)."""
    return await (await _node()).record_refusal()


async def record_open(rec_id: str, rig: str, film: dict[str, Any]) -> dict[str, Any]:
    """Open recording ``rec_id``: the node sets the encoder up on the locked
    camera. On today's wire it starts logging the rig at ``rig`` (its
    address); a hosted node instead makes clock exchanges with that rig's
    `GET /poses?max=0`, at the rig's IPv4 address as resolved here (400 when
    it has none the phone accepts) and leaves the samples to the server. ``film`` is
    `chunk_s`, `fps`, `bitrate`, `bitrate_mode` and, when not the locked
    profile's, `exposure_ns` / `iso`. Opening the same open id again is
    answered as it is. Raises `RecordError` — 409 another recording is open,
    no locked profile, a white balance not set by hand, a rig without a pose
    log; 502 the rig does not answer; 503 the camera cannot film."""
    return await (await _node()).record_open(rec_id, rig, film)


async def record_start(rec_id: str) -> dict[str, Any]:
    """Film from now on, in a new chunk; returns once the first frame is in."""
    return await (await _node()).record_start(rec_id)


async def record_stop(rec_id: str) -> dict[str, Any]:
    """Stop filming at the next frame; the chunk under way gets its name."""
    return await (await _node()).record_stop(rec_id)


async def record_close(rec_id: str) -> dict[str, Any]:
    """End the recording for good (`run.json` written). Idempotent."""
    return await (await _node()).record_close(rec_id)


async def record_status(rec_id: str) -> dict[str, Any]:
    """``GET /record/{rec_id}``: state, files ``[{name, size, sha256}]``,
    camera, rig. Raises `RecordError`."""
    return await (await _node()).record_status(rec_id)


async def record_fetch(rec_id: str, name: str, dest: Path) -> tuple[int, str]:
    """Stream file ``name`` of the recording into ``dest`` and return its size
    and SHA-256 as received. Raises `RecordError` when it does not come, or
    does not match the SHA-256 header it came with; the caller checks it
    against what the node lists before it keeps it."""
    return await (await _node()).record_fetch(rec_id, name, dest)


async def record_delete(rec_id: str, name: str) -> bool:
    """Free the node's copy of a file the server has stored. Best effort: a
    file left behind is listed again and deleted on the next pass."""
    return await (await _node()).record_delete(rec_id, name)


async def node_control(op: str, body: dict[str, Any]) -> dict[str, Any]:
    """Run one of `NODE_OPS` on the capture node and return its answer (the
    apply result). Raises `CameraError`."""
    if op not in NODE_OPS:
        raise CameraError(f"unknown capture-node operation {op!r}")
    base = _require_base()
    if not await is_capture_node():
        raise CameraError(f"{base} is not a capture node")
    answer = await (await _node()).control(op, body)
    await monitor.refresh()
    return answer


# ── camera monitor (what the UI shows about the phone) ─────────────────────

#: Status poll cadence (s). `GET /status` is a few kB of JSON.
_MONITOR_INTERVAL_S = 2.0


class CameraMonitor:
    """Polls the phone and publishes what kind of camera answers on
    `model.camera_url` — ``none`` (no URL), ``offline``, ``ipwebcam``,
    ``capture_node`` — plus the node's state and the preview orientation."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="orbiter.camera_monitor")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while True:
            try:
                await self.refresh()
            except Exception:  # noqa: BLE001 — the monitor must outlive a bad answer
                log.exception("camera monitor refresh failed")
            await asyncio.sleep(_MONITOR_INTERVAL_S)

    async def refresh(self) -> None:
        """Probe the phone once and publish the result."""
        base = camera_base()
        turns = get_preset(model.camera_preset).extra_cw_quarter_turns % 4
        if base is None:
            model.update(camera_kind="none", camera_node=None, camera_quarter_turns=turns)
            return
        try:
            resp = await _client().get(f"{base}/status", timeout=_CONTROL_TIMEOUT_S)
        except Exception:  # noqa: BLE001 — unreachable or a malformed URL
            resp = None
        node = None if resp is None else _node_answer(resp)
        if node is None:
            model.update(camera_kind="offline", camera_node=None, camera_quarter_turns=turns)
            return
        status = _body(resp)
        _node_cache[base] = (node, time.monotonic())
        if not node:
            # Any other HTTP answer on the camera port is taken for IP Webcam.
            model.update(camera_kind="ipwebcam", camera_node=None, camera_quarter_turns=turns)
            return
        cached = _caps_cache.get(base)
        if cached is not None and cached[0].get("camera_id") != status.get("camera_id"):
            del _caps_cache[base]   # the camera was switched on the phone
        try:
            caps: dict[str, Any] | None = await _capabilities(base)
            turns = get_preset(_sensor_preset(caps)).extra_cw_quarter_turns % 4
        except ShotError:
            caps = None
        model.update(camera_kind="capture_node", camera_node=node.summary(status, caps),
                     camera_quarter_turns=turns)


monitor = CameraMonitor()
