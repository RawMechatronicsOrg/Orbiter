"""Orbiter server — FastAPI app.

Run locally:
    uvicorn orbiter_server.app:app --reload --port 8000

The app brings up:
  * the ESP32 proxy (REST + WebSocket to the firmware),
  * the WebSocket hub (broadcasts scene + model patches to browsers),
  * the live camera MJPEG stream,
  * the scan-task autosave loop.

The kit deliberately excludes the live triangulator and the photogrammetry
job orchestration found in the parent research rig. The ChArUco hand-eye
geometry calibration *is* included here (see calibration.py and the
`calibrate_geometry` command).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

import camera_adapter
import camera_io
import discovery
import scan_task
from camera_stream import stream as camera_stream
from config import settings
from esp_proxy import esp
from geom.arm import load_arm
from geom.rig_model import rig_glb_path, rig_identity
from logsetup import install_loop_exception_handler, setup_logging
from orbiter_model import PERSISTED_FIELDS, model
from phone_sensor import phone_sensor
from routes import captures, command, firmware, photos, scans, stereo, stream, ws
from ws_hub import hub

# Non-blocking queue → data/logs/server.log; uvicorn access log off. See
# logsetup.py for why a blocked stdout pipe must never stall the event loop.
setup_logging("server")
# The ESP proxy polls /state ~4 Hz — silence httpx's per-request INFO line.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("orbiter.app")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup: bring up the WS hub, the ESP32 proxy and the camera stream;
    launch the scan autosave loop. Shutdown unwinds in reverse so each
    component's teardown can still talk to its dependencies."""
    install_loop_exception_handler(asyncio.get_running_loop())
    try:
        model.update(rig_id=rig_identity())
    except OSError as exc:  # no GLB: calibrations then read as stale
        log.error("cannot identify the rig GLB: %s", exc)
    # The scene and every camera pose need the v4 arm: a GLB without its
    # cad/v4 joint report stops the start here, with the reason, rather than
    # inside the first scene build.
    arm = load_arm()
    model.update(arm_model={"settings": arm.model_settings.as_dict(),
                            "limits": {k: list(v) for k, v in arm.limits.items()},
                            "el_model_deg": arm.el_model_deg})
    hub.start(model)
    scan_task.publish_scan_list()   # populate model.scans so the Library lists
                                    # already-saved scans on first connect
    esp.on_log = hub.emit_log   # firmware log frames -> /ws/scene `log` messages
    await esp.start()
    await discovery.start()     # mDNS browser; respects model.esp_autodiscover
    await phone_sensor.start()  # polls camera_url/sensors.json for IMU tilt
    scan_task.start_autosave()
    await camera_stream.start()
    await camera_io.monitor.start()   # camera kind + capture-node state for the UI
    try:
        yield
    finally:
        await scan_task.stop_autosave()
        await camera_io.monitor.stop()
        await camera_stream.stop()
        await camera_io.aclose()
        await phone_sensor.stop()
        await discovery.stop()
        await esp.stop()
        await hub.stop()
        camera_adapter.shutdown_thumb_pool()


app = FastAPI(
    title="Orbiter Server",
    description=(
        "FastAPI service for the 2-axis Orbiter turntable: ESP32 proxy, "
        "scan-session manifests, photo storage, live camera adapter, "
        "WebSocket scene graph."
    ),
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(scans.router)
app.include_router(photos.router)
app.include_router(captures.router)
app.include_router(command.router)
app.include_router(firmware.router)
app.include_router(stereo.router)
app.include_router(stream.router)
app.include_router(ws.router)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok",
        "service": "orbiter-server",
        "storage_dir": str(settings.storage_dir.resolve()),
        "captures_dir": str(settings.captures_dir.resolve()),
    }


@app.get("/debug/model", tags=["meta"])
def debug_model() -> dict:
    """Read-only snapshot of the authoritative model state. Mutations go
    through the WS command channel."""
    return model.to_dict()


@app.get("/config/rig.glb", tags=["meta"])
def rig_glb() -> FileResponse:
    """The rig GLB this server models (`geom.rig_model.rig_glb_path`), so the
    viewer draws exactly the mechanics the poses are computed on."""
    return FileResponse(rig_glb_path(), media_type="model/gltf-binary")


@app.get("/config", tags=["meta"])
def get_config() -> dict:
    """The machine configuration — rig build params, camera preset, render
    preferences (the persisted, config-like model fields)."""
    return {k: getattr(model, k) for k in sorted(PERSISTED_FIELDS)}


def main() -> None:
    """Console-script entry point: run uvicorn with this app."""
    import uvicorn

    uvicorn.run(
        "orbiter_server.app:app",
        host="0.0.0.0",
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
