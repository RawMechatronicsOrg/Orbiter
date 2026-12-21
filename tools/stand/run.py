"""The test bench: an emulated rig and an emulated capture node in one process,
the camera rendering from the rig's live angles.

    python tools/stand/run.py --data .omc/stand/data

With `--data`, the server's state file in that folder is pointed at the two
emulators (and mDNS discovery turned off, so a real rig on the network cannot
take the server over). Start the server on that folder afterwards:
`ORBITER_STORAGE_DIR=<folder>`. Python 3.11+, with the server's dependencies.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# `markermap` (the renderer) lives in the server package, which imports flat.
sys.path.append(str(HERE.parents[1] / "server" / "orbiter_server"))

import uvicorn  # noqa: E402

import camera  # noqa: E402
import rig  # noqa: E402


def point_server_at(data: Path, host: str, rig_port: int, camera_port: int) -> Path:
    """Write the emulators' addresses into the server's state file in `data`,
    keeping whatever else it holds."""
    path = data / "orbiter_state.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    state.update(esp_ip=f"{host}:{rig_port}", camera_url=f"http://{host}:{camera_port}/",
                 esp_autodiscover=False)
    data.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


class _Server(uvicorn.Server):
    """Ctrl+C stops both servers, not only the one whose handler won."""

    group: list["_Server"] = []

    def handle_exit(self, sig: int, frame: object) -> None:
        for server in self.group:
            server.should_exit = True


async def serve(args: argparse.Namespace) -> None:
    the_rig = rig.Rig(az_dps=args.az_dps, el_dps=args.el_dps,
                      landing_noise_deg=args.landing_noise)
    node = camera.Node(the_rig, camera.Scene(), locked=not args.unlocked, wire=args.wire)
    apps = [(rig.create_app(the_rig), args.rig_port), (camera.create_app(node), args.camera_port)]
    servers = [_Server(uvicorn.Config(app, host=args.host, port=port, log_level="warning",
                                      ws="websockets")) for app, port in apps]
    _Server.group = servers
    await asyncio.gather(*(s.serve() for s in servers))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--rig-port", type=int, default=8181)
    p.add_argument("--camera-port", type=int, default=8182)
    p.add_argument("--data", type=Path, help="server storage folder to point at the emulators")
    p.add_argument("--az-dps", type=float, default=30.0, help="AZ top speed, deg/s")
    p.add_argument("--el-dps", type=float, default=12.0, help="EL top speed, deg/s")
    p.add_argument("--landing-noise", type=float, default=0.1,
                   help="spread of where a move lands, deg")
    p.add_argument("--unlocked", action="store_true",
                   help="start the camera on auto (Lock it from the UI before a scan)")
    p.add_argument("--wire", choices=camera.WIRES, default="camerastreamer",
                   help="the capture node's wire: today's (default), or EasyScanner's "
                        "hosted protocol (easyscanner.hosted v1)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.data is not None:
        path = point_server_at(args.data.resolve(), args.host, args.rig_port, args.camera_port)
        logging.info("server state %s -> rig %s:%d, camera %s:%d", path, args.host,
                     args.rig_port, args.host, args.camera_port)
    logging.info("rig on http://%s:%d, capture node on http://%s:%d", args.host, args.rig_port,
                 args.host, args.camera_port)
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
