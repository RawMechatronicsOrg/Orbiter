"""Orbiter server — FastAPI app.

Run locally:
    uvicorn orbiter_server.app:app --reload --port 8000

The app brings up:
  * the ESP32 proxy (REST + WebSocket to the firmware),
  * the WebSocket hub (broadcasts scene + model patches to browsers),
  * the live camera MJPEG stream,
  * the scan-task autosave loop.

The kit deliberately excludes the live triangulator and the photogrammetry
job orchestration found in the parent research rig. The geometry calibration
*is* included here — on the marker map of tiles (see calibration.py,
markermap/ and the `calibrate_geometry` command).
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import camera_adapter
import camera_io
import commands
import discovery
import scan_task
from camera_stream import stream as camera_stream
from config import settings
from esp_proxy import esp
from geom.rig_model import rig_identity
from logsetup import install_loop_exception_handler, setup_logging
from orbiter_model import PERSISTED_FIELDS, model
from phone_sensor import phone_sensor
from routes import captures, command, firmware, host, photos, scans, stereo, stream, ws
from scanlab_upload import uploads as scanlab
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
    scanlab.start(scan_task._ui_log)  # machine scans to ScanLab, when it is configured
    try:
        yield
    finally:
        # A scan or a calibration sweep in flight ends first, while the rig
        # link is still up: its teardown switches the rig's light and laser
        # off and gives the control lease back.
        await commands.shutdown_calibration()
        await scan_task.shutdown()
        await scan_task.stop_autosave()
        await scanlab.stop()    # what is not sent yet goes after the next start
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
app.include_router(host.router)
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
