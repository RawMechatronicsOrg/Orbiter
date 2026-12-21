"""An emulated capture node: the phone app as the server's `camera_io`
speaks to it, for a test bench without a phone — on today's wire (the
CameraStreamer app's, the default) or on EasyScanner's hosted protocol
(`easyscanner.hosted` version 1, the app's docs/HOSTED.md: `wire="hosted"`).

Every photograph is a rendering of the platform's tiles (`markermap.synth`, the
renderer the calibration tests use) from where a known synthetic machine puts
the camera at the angles the emulated rig reads at the moment of exposure. So a
geometry calibration on the bench solves and has a truth to come back to, and a
scan stores photographs that match its poses.

Served: `GET /status`, `GET /capabilities`, `POST /lock`, `POST /profile`,
`POST /unlock`, `POST /shots` (returns at "exposed"), `GET /shots`,
`GET /shots/{id}.jpg` (waits for the file, `X-Shot-SHA256`; `X-Sha256` on
the hosted wire), `GET /shots/{id}`, `DELETE /shots/{id}`, and the MJPEG
preview (`/video`; `/preview` on the hosted wire). Not served: sweep
recording (`capabilities` lists no `record`, so the server does not ask; the
hosted wire says why in `record_refusal`) and the tilt.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from typing import Any, AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from markermap import core as mm
from markermap import synth
from rig import Rig

log = logging.getLogger("stand.camera")

#: The camera the calibration has to find (the same as the calibration tests').
SIZE = (1600, 1200)
CAMERA = mm.Intrinsics(1150.0, 1150.0, 800.0, 600.0, (-0.10, 0.04, 0.0004, -0.0003, 0.0))
SENSOR_ORIENTATION = 90
PREVIEW_SCALE = 0.4
PREVIEW_FPS = 5.0
SHOT_ID = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
KEEP_SHOTS = 300
#: Brightness with no rig light and no torch: dimmer, still readable.
DARK = 0.75
#: The wires the emulator speaks: today's, and EasyScanner's hosted protocol.
WIRES = ("camerastreamer", "hosted")


class Scene:
    """The synthetic machine and the tiles on its platform."""

    def __init__(self, seed: int = 93, n_tiles: int = 7) -> None:
        self.truth = synth.rig_truth(harmonics=False)
        self.spec = mm.PLATFORM
        self.world = synth.rig_world(np.random.default_rng(seed), n=n_tiles, spec=self.spec)

    def render(self, az: float, el: float, scale: float = 1.0, seed: int = 0,
               gain: float = 1.0) -> bytes:
        s = scale
        size = (round(SIZE[0] * s), round(SIZE[1] * s))
        intr = CAMERA if s == 1.0 else mm.Intrinsics(
            CAMERA.fx * s, CAMERA.fy * s, (CAMERA.cx + 0.5) * s - 0.5,
            (CAMERA.cy + 0.5) * s - 0.5, CAMERA.dist)
        img = synth.render([(self.spec, self.world)], *synth.rig_camera_at(self.truth, az, el),
                           intr, size, seed=seed)
        if gain != 1.0:
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92 if s == 1.0 else 75])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return jpeg.tobytes()


class Node:
    """The phone: a camera profile, its lock, and the shots it holds."""

    def __init__(self, rig: Rig, scene: Scene, locked: bool = True,
                 wire: str = "camerastreamer") -> None:
        if wire not in WIRES:
            raise ValueError(f"wire must be one of {WIRES}, not {wire!r}")
        self.rig, self.scene = rig, scene
        self.wire = wire
        self.mode = "locked" if locked else "auto"
        self.profile = {"exposure_ns": 8_000_000, "iso": 100, "focus_diopters": 4.2,
                        "wb_mode": "manual", "torch": False}
        self.control_op: str | None = None
        self.shots: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.files: dict[str, bytes] = {}
        self.ready: dict[str, asyncio.Event] = {}
        self.taken = 0

    def fingerprint(self) -> str:
        raw = json.dumps(self.profile, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def gain(self) -> float:
        return 1.0 if (self.rig.light != "off" or self.profile["torch"]) else DARK

    @property
    def hosted(self) -> bool:
        return self.wire == "hosted"

    def status(self) -> dict[str, Any]:
        states = [r["state"] for r in self.shots.values()]
        identity = ({"app": "easyscanner", "protocol": "easyscanner.hosted",
                     "protocol_version": 1, "app_version": "emulator"} if self.hosted
                    else {"app": "camerastreamer", "version": "emulator"})
        return {
            **identity, "state": "ready", "mode": self.mode,
            "settled": self.control_op is None, "settle_issues": [],
            "control_op": self.control_op, "last_error": None, "camera_id": "0",
            "still_size": list(SIZE), "profile_fingerprint": self.fingerprint(),
            "profile": dict(self.profile),
            "shots": {"taken": self.taken, "exposed": states.count("exposed"),
                      "stored": states.count("stored")},
            "storage_free_bytes": 50_000_000_000 - sum(map(len, self.files.values())),
            "device": {"model": "Orbiter stand emulator", "battery_pct": 87, "charging": True,
                       "thermal": "none"},
        }

    def capabilities(self) -> dict[str, Any]:
        if self.hosted:
            preview = [round(SIZE[0] * PREVIEW_SCALE), round(SIZE[1] * PREVIEW_SCALE)]
            return {"camera_id": "0", "lens_facing": "back", "lens": "main",
                    "sensor_orientation": SENSOR_ORIENTATION, "manual_sensor": True,
                    "still_size": list(SIZE), "still_sizes": [list(SIZE)],
                    "preview_size": preview, "intrinsics": None, "record": None,
                    "record_refusal": "the stand emulator does not record"}
        return {"app": "camerastreamer", "camera_id": "0", "vendor": "emulator",
                "sensor_orientation": SENSOR_ORIENTATION, "still_size": list(SIZE),
                "facing": "back"}

    async def apply(self, op: str, patch: dict[str, Any]) -> dict[str, Any]:
        """Lock / patch the profile; the camera settles for a moment."""
        self.control_op = op
        try:
            await asyncio.sleep(1.0 if op == "lock" else 0.3)
            for key in ("exposure_ns", "iso", "focus_diopters", "wb_mode", "torch"):
                if key in patch:
                    self.profile[key] = patch[key]
            self.mode = "auto" if op == "unlock" else "locked"
        finally:
            self.control_op = None
        return {"status": "ok", "settled": True, "mode": self.mode,
                "profile": dict(self.profile), "profile_fingerprint": self.fingerprint()}

    def shoot(self, shot_id: str, meta: Any) -> dict[str, Any]:
        """Expose now at the rig's current reading; the file is written after."""
        az, el = self.rig.az_user, self.rig.el
        self.taken += 1
        record = {
            "id": shot_id, "state": "exposed", "error": None, "meta": meta,
            "profile_fingerprint": self.fingerprint(), "verified": True, "deviations": [],
            "frame": {"sensor_timestamp_ns": time.monotonic_ns(),
                      "exposure_ns": self.profile["exposure_ns"], "iso": self.profile["iso"],
                      "focus_diopters": self.profile["focus_diopters"],
                      "physical_camera_id": "0"},
            "latency_ms": 12, "size": None, "sha256": None,
            "emulator": {"az_deg": round(az, 3), "el_deg": round(el, 3),
                         "light": self.rig.light, "laser": self.rig.laser},
        }
        self.shots[shot_id] = record
        self.ready[shot_id] = asyncio.Event()
        asyncio.get_running_loop().create_task(self._store(shot_id, az, el, self.gain()))
        while len(self.shots) > KEEP_SHOTS:
            old, _ = self.shots.popitem(last=False)
            self.files.pop(old, None)
            self.ready.pop(old, None)
        return record

    async def _store(self, shot_id: str, az: float, el: float, gain: float) -> None:
        record = self.shots[shot_id]
        try:
            jpeg = await asyncio.to_thread(self.scene.render, az, el, 1.0, self.taken, gain)
        except Exception as exc:  # noqa: BLE001 — the shot fails, the node lives on
            log.exception("render of %s failed", shot_id)
            record.update(state="failed", error=f"render failed: {exc}")
        else:
            self.files[shot_id] = jpeg
            record.update(state="stored", size=len(jpeg), sha256=hashlib.sha256(jpeg).hexdigest())
        event = self.ready.get(shot_id)
        if event is not None:
            event.set()


def create_app(node: Node) -> FastAPI:
    app = FastAPI(title="Orbiter capture-node emulator")

    async def body_of(req: Request) -> dict[str, Any]:
        raw = await req.body()
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = None
        return data if isinstance(data, dict) else {"__bad__": True}

    def error(code: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=code)

    @app.get("/status")
    async def status() -> dict[str, Any]:
        return node.status()

    @app.get("/capabilities")
    async def capabilities() -> dict[str, Any]:
        return node.capabilities()

    @app.post("/lock")
    async def lock(req: Request) -> Any:
        return await node.apply("lock", {})

    @app.post("/profile")
    async def profile(req: Request) -> Any:
        body = await body_of(req)
        if "__bad__" in body:
            return error(400, "bad body")
        return await node.apply("profile", body)

    @app.post("/unlock")
    async def unlock() -> Any:
        return await node.apply("unlock", {})

    @app.post("/shots")
    async def shots_post(req: Request) -> Any:
        body = await body_of(req)
        shot_id = body.get("id")
        if not isinstance(shot_id, str) or not SHOT_ID.match(shot_id):
            return error(400, "id must be 1-96 of [A-Za-z0-9_-]")
        if shot_id in node.shots:                     # a known id is never shot twice
            return node.shots[shot_id]
        if node.mode != "locked":
            return error(409, "the camera is not locked on a profile")
        if node.control_op is not None:
            return error(503, f"camera busy: {node.control_op}")
        return node.shoot(shot_id, body.get("meta"))

    @app.get("/shots")
    async def shots_list(state: str | None = None) -> Any:
        return {"shots": [r for r in node.shots.values() if state in (None, r["state"])]}

    @app.get("/shots/{name}")
    async def shot_get(name: str, wait_ms: int = 0) -> Any:
        if not name.endswith(".jpg"):
            record = node.shots.get(name)
            return record if record is not None else error(404, "no such shot")
        shot_id = name[:-4]
        if shot_id not in node.shots:
            return error(404, "no such shot")
        event = node.ready.get(shot_id)
        if event is not None and not event.is_set() and wait_ms > 0:
            try:
                await asyncio.wait_for(event.wait(), wait_ms / 1000.0)
            except asyncio.TimeoutError:
                pass
        record = node.shots.get(shot_id) or {}
        jpeg = node.files.get(shot_id)
        if jpeg is None:
            return error(409 if record.get("state") == "failed" else 503,
                         record.get("error") or "not stored yet")
        header = "X-Sha256" if node.hosted else "X-Shot-SHA256"
        return Response(jpeg, media_type="image/jpeg", headers={header: record["sha256"]})

    @app.delete("/shots/{shot_id}")
    async def shot_delete(shot_id: str) -> Any:
        if node.shots.pop(shot_id, None) is None:
            return error(404, "no such shot")
        node.files.pop(shot_id, None)
        node.ready.pop(shot_id, None)
        return {"status": "ok"}

    @app.get("/video")
    @app.get("/preview")
    async def video(req: Request) -> Any:
        if req.url.path != ("/preview" if node.hosted else "/video"):
            return error(404, "no such route")

        async def frames() -> AsyncIterator[bytes]:
            period = 1.0 / PREVIEW_FPS
            last_key, jpeg = None, b""
            while True:
                started = time.monotonic()
                key = (round(node.rig.az_user, 1), round(node.rig.el, 1), node.gain())
                if key != last_key:
                    jpeg = await asyncio.to_thread(node.scene.render, key[0], key[1],
                                                   PREVIEW_SCALE, 0, key[2])
                    last_key = key
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))

        return StreamingResponse(frames(),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    return app
