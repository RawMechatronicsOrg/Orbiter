"""An emulated Orbiter rig: the firmware's HTTP + WebSocket API (docs/API.md)
over a simulated two-axis machine, for a test bench without hardware.

What it models: both axes turning at a top speed toward a `/move` target and
landing within a tenth of a degree, open-loop spins, the motion runner with its
task ids and `task` frames, `/stop`, the control lease and what its running out
switches off, lights and laser, encoder zeros, the pose log (`GET /poses`),
motor calibration as a timed task, reboot, Wi-Fi and OTA answers.

What it does not: microstep timing, encoder noise and harmonics (the camera
emulator renders from the readings, through a machine with its own errors),
the I2C bus and its gaps in the pose log, a real firmware image.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import random
import time
from collections import deque
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

log = logging.getLogger("stand.rig")

LIGHT_MODES = ("off", "cross", "parallel", "neutral")
EL_MIN_DEG, EL_MAX_DEG = -25.0, 90.0
#: Where the arm meets the frame: a spin is not range-checked, the mechanics are.
EL_STOP_LOW, EL_STOP_HIGH = -28.8, 95.0
EL_ZERO_FACTORY = 138.296
#: An EL zero of its own, not the factory value (which the server reads as "not set").
EL_ZERO = 141.5
POSE_HZ = 100
POSE_LEN = 1024
WS_POSE_EVERY = 4            # ticks: 25 Hz pose frames, as the firmware sends
SPIN_DEFAULT_HZ = 525
LEASE_TTL_DEFAULT = 30
LEASE_PATHS = {
    "/move", "/spin", "/test/jog", "/zero", "/calibrate", "/calibrate/el_sign",
    "/motor/calibrate", "/motor/calibration", "/motor/compensation",
    "/wifi", "/wifi/forget", "/ota", "/reboot",
}


def _axis_cal(steps_per_deg: float, max_dps: float, dir_sign: int) -> dict[str, Any]:
    return {"valid": True, "steps_per_deg": steps_per_deg, "steps_per_deg_coarse": steps_per_deg,
            "max_step_hz": round(steps_per_deg * max_dps), "max_speed_dps": max_dps,
            "dir_sign": dir_sign, "revolutions": 3, "refine_steps": 0, "compensation": False,
            "has_profile": False, "profile_peak_deg": 0.0, "profile_rms_deg": 0.0}


class Task:
    def __init__(self, task_id: int, kind: str, timeout_s: float) -> None:
        self.id, self.kind = task_id, kind
        self.status, self.result = "running", {}
        self.started = time.monotonic()
        self.deadline = self.started + timeout_s
        self.target: dict[str, float] = {}
        self.hz: dict[str, float] = {}

    def view(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "status": self.status, "result": self.result}


class Rig:
    """The machine and the firmware state the API reports."""

    def __init__(self, az_dps: float = 30.0, el_dps: float = 12.0,
                 landing_noise_deg: float = 0.1, mac: str = "02:00:00:0e:ab:01") -> None:
        self.mac = mac
        self.max_dps = {"az": az_dps, "el": el_dps}
        self.landing_noise_deg = landing_noise_deg
        self.motor_cal = {"az": _axis_cal(62.2222, az_dps, 1), "el": _axis_cal(88.8894, el_dps, 1)}
        self.motor_cal_run = {"active": False, "axis": "az", "phase": "idle", "progress": 0.0,
                              "speed_dps": 0.0, "message": ""}
        self.zero = {"az": 0.0, "el": EL_ZERO}
        self.el_sign = 1
        self.station_ssid = "EmulatorNet"
        self.clients: set[asyncio.Queue[str]] = set()
        self.az, self.el = 0.0, 0.0     # encoder readings; absolute, a reboot keeps them
        self._reset_volatile()

    # ── boot ──

    def _reset_volatile(self) -> None:
        """What a reboot loses: RAM state, clocks, the pose log, the lease."""
        self.t0 = time.monotonic()
        self.boot = random.getrandbits(32)
        self.steps = {"az": 0.0, "el": 0.0}
        self.motors = False
        self.light, self.laser = "off", False
        self.spin: dict[str, float] = {}            # axis -> deg/s, signed
        self.spin_hz: dict[str, int] = {}
        self.task: Task | None = None
        self.last_task: Task | None = None
        self.next_task_id = 1
        self.holder: dict[str, Any] | None = None   # owner, label, expires_at
        self.poses: deque[list[Any]] = deque(maxlen=POSE_LEN)
        self.pose_seq = 0
        self.events: deque[list[Any]] = deque(maxlen=32)
        self.log_seq = 0
        self.tick_n = 0
        self.stats = {"ok": 0, "slow": 0, "failed": 0, "busy": 0,
                      "win_last_us": 610, "win_max_us": 900, "rest_ms_total": 0}

    def now_us(self) -> int:
        return int((time.monotonic() - self.t0) * 1e6)

    def now_ms(self) -> int:
        return self.now_us() // 1000

    # ── what the API reports ──

    @property
    def az_user(self) -> float:
        return self.az % 360.0

    def motion_state(self) -> str:
        if self.task is not None and self.task.kind in ("move", "jog"):
            return "moving"
        if self.spin:
            return "spinning"
        return "idle"

    def control(self) -> dict[str, Any]:
        h = self._lease()
        if h is None:
            return {"owner": None}
        return {"owner": h["owner"], "label": h["label"], "expires_in_s": self._expires_in(h)}

    def state(self) -> dict[str, Any]:
        runner = (self.task or self.last_task)
        return {
            "state": self.motion_state(),
            "motors_enabled": self.motors,
            "light": self.light,
            "laser": self.laser,
            "spinning_az": "az" in self.spin,
            "spinning_el": "el" in self.spin,
            "azimuth": {"angle_deg": round(self.az_user, 3)},
            "elevation": {"angle_deg": round(self.el, 3)},
            "calibration": {"az_zero_raw_deg": self.zero["az"], "el_zero_raw_deg": self.zero["el"],
                            "el_sign": self.el_sign},
            "runner": runner.view() if runner else
                      {"id": 0, "kind": "unknown", "status": "idle", "result": {}},
            "motor_cal": {"active": self.motor_cal_run["active"],
                          **{ax: {k: self.motor_cal[ax][k] for k in
                                  ("valid", "steps_per_deg", "max_speed_dps", "dir_sign")}
                             for ax in ("az", "el")}},
            "control": self.control(),
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok", "device": "Orbiter", "chip": "ESP32-D0WD-V3 (emulated)",
            "revision": 3, "cores": 2, "mac": self.mac, "free_heap_bytes": 214320,
            "uptime_ms": self.now_ms(), "reset_reason": "software", "idf_version": "v6.0.1",
            "api_version": 1, "firmware_version": "emulator", "firmware_built": "",
            "board": "wired", "wifi_mode": "station",
            "capabilities": {
                "lights": {"modes": list(LIGHT_MODES)}, "laser": True, "ota": True,
                "wifi_config": True, "control_lease": True, "stop": True,
                "poses": {"hz": POSE_HZ, "len": POSE_LEN},
                "elevation": {"min_deg": EL_MIN_DEG, "max_deg": EL_MAX_DEG},
            },
        }

    def flags(self) -> int:
        return ((1 if self.laser else 0) | (2 if "az" in self.spin else 0)
                | (4 if "el" in self.spin else 0) | (8 if self.motors else 0)
                | (16 if self.task is not None and self.task.kind in ("move", "jog") else 0))

    # ── frames out ──

    def _send(self, frame: dict[str, Any]) -> None:
        text = json.dumps(frame, separators=(",", ":"))
        for q in list(self.clients):
            if q.qsize() > 200:       # a stalled client: drop the oldest, as the firmware does
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            q.put_nowait(text)

    def emit(self, lvl: str, tag: str, msg: str) -> None:
        self.log_seq += 1
        self._send({"kind": "log", "seq": self.log_seq, "ts_ms": self.now_ms(),
                    "lvl": lvl, "tag": tag, "msg": msg})
        log.info("[%s] %s", tag, msg)

    def event(self, what: str, value: int) -> None:
        self.events.append([self.now_us(), what, value])

    # ── lease ──

    def _lease(self) -> dict[str, Any] | None:
        return self.holder

    @staticmethod
    def _expires_in(h: dict[str, Any]) -> int:
        return max(1, math.ceil(h["expires_at"] - time.monotonic()))

    def held_body(self) -> dict[str, Any]:
        h = self.holder or {}
        return {"status": "held", "owner": h.get("owner"), "label": h.get("label"),
                "expires_in_s": self._expires_in(h) if h else 0}

    def lease_blocks(self, path: str, body: dict[str, Any], owner: str | None) -> bool:
        if self.holder is None or owner == self.holder["owner"]:
            return False
        if path in LEASE_PATHS:
            return True
        if path == "/motors":
            return body.get("enabled") is True
        if path == "/light":
            return body.get("mode") != "off"
        if path == "/laser":
            return body.get("enabled") is True
        return False

    def _lease_ran_out(self) -> None:
        self.emit("W", "control", f"lease of {self.holder['owner']} ran out — "
                                  "spins stopped, light and laser off")
        self.holder = None
        self.stop_spins("both")
        self.set_light("off")
        self.set_laser(False)

    # ── outputs ──

    def set_light(self, mode: str) -> None:
        if mode != self.light:
            self.light = mode
            self.event("light", LIGHT_MODES.index(mode))

    def set_laser(self, on: bool) -> None:
        if on != self.laser:
            self.laser = on
            self.event("laser", int(on))

    # ── motion ──

    def start_task(self, kind: str, timeout_s: float) -> Task:
        task = Task(self.next_task_id, kind, timeout_s)
        self.next_task_id += 1
        self.task = task
        self.motors = True
        return task

    def end_task(self, status: str, result: dict[str, Any] | None = None) -> None:
        task = self.task
        if task is None:
            return
        task.status = status
        task.result = result if result is not None else {
            "azimuth_deg": round(self.az_user, 3), "elevation_deg": round(self.el, 3),
            "duration_ms": int((time.monotonic() - task.started) * 1000)}
        self.task, self.last_task = None, task
        frame: dict[str, Any] = {"kind": "task", "task_id": task.id, "ts_ms": self.now_ms(),
                                 "status": status}
        if task.result:
            frame["result"] = task.result
        self._send(frame)
        if task.kind == "motor_cal":
            self.motor_cal_run.update(active=False, phase="done" if status == "done" else status,
                                      progress=1.0 if status == "done" else
                                      self.motor_cal_run["progress"], speed_dps=0.0)

    def stop_spins(self, axis: str) -> list[str]:
        stopped = [a for a in ("az", "el") if a in self.spin and axis in (a, "both")]
        for a in stopped:
            del self.spin[a]
            self.spin_hz.pop(a, None)
            self.event(f"spin_{a}", 0)
        return stopped

    def _turn(self, axis: str, delta_deg: float) -> None:
        if axis == "az":
            self.az += delta_deg
        else:
            self.el = min(EL_STOP_HIGH, max(EL_STOP_LOW, self.el + delta_deg))
        self.steps[axis] += delta_deg * self.motor_cal[axis]["steps_per_deg"]

    def tick(self, dt: float) -> None:
        if self.holder is not None and time.monotonic() >= self.holder["expires_at"]:
            self._lease_ran_out()
        for axis, dps in list(self.spin.items()):
            self._turn(axis, dps * dt)
        task = self.task
        if task is not None:
            if task.kind in ("move", "jog"):
                self._step_move(task, dt)
            elif task.kind == "motor_cal":
                self._step_motor_cal(task, dt)
        self.tick_n += 1
        self.pose_seq_sample()
        if self.tick_n % WS_POSE_EVERY == 0:
            self._send({"kind": "pose", "ts_ms": self.now_ms(), "az": round(self.az_user, 3),
                        "el": round(self.el, 3), "st": self.motion_state(), "motors": self.motors,
                        "sp_az": "az" in self.spin, "sp_el": "el" in self.spin})

    def pose_seq_sample(self) -> None:
        self.poses.append([self.pose_seq, self.now_us(), round(self.az_user, 3),
                           round(self.el, 3), int(self.steps["az"]), int(self.steps["el"]),
                           self.flags()])
        self.pose_seq += 1
        self.stats["ok"] += 1

    def _step_move(self, task: Task, dt: float) -> None:
        done = True
        for axis, target in task.target.items():
            pos = self.az if axis == "az" else self.el
            err = target - pos
            step = task.hz.get(axis, self.max_dps[axis]) * dt
            if abs(err) <= step:
                self._turn(axis, err)
            else:
                self._turn(axis, math.copysign(step, err))
                done = False
        if done:
            for axis in task.target:
                self._turn(axis, random.gauss(0.0, self.landing_noise_deg / 2)
                           if self.landing_noise_deg else 0.0)
            ms = int((time.monotonic() - task.started) * 1000)
            self.emit("I", "motion", f"{task.kind} done in {ms} ms — "
                                     f"AZ={self.az_user:.2f}° EL={self.el:.2f}° OK")
            self.end_task("done")
        elif time.monotonic() >= task.deadline:
            self.emit("W", "motion", f"{task.kind} timed out")
            self.end_task("timeout")

    def _step_motor_cal(self, task: Task, dt: float) -> None:
        axis = self.motor_cal_run["axis"]
        dps = min(20.0, self.max_dps[axis])
        self._turn(axis, dps * dt if axis == "az" else 0.0)
        total = 360.0 / dps if axis == "az" else 4.0
        progress = min(1.0, (time.monotonic() - task.started) / total)
        self.motor_cal_run.update(progress=round(progress, 3), speed_dps=dps,
                                  phase="measure" if progress < 1 else "done")
        if progress >= 1.0:
            cal = self.motor_cal[axis]
            cal["valid"] = True
            self.emit("I", "motorcal", f"{axis} calibrated: {cal['steps_per_deg']:.4f} steps/deg")
            self.end_task("done", {"axis": axis, "steps_per_deg": cal["steps_per_deg"],
                                   "max_speed_dps": cal["max_speed_dps"],
                                   "dir_sign": cal["dir_sign"]})

    # ── reboot ──

    def reboot(self) -> None:
        self.emit("W", "system", "rebooting")
        for q in list(self.clients):
            q.put_nowait("")              # "" tells the socket to close
        self._reset_volatile()


def _bad(message: str, code: int = 400) -> JSONResponse:
    return JSONResponse({"status": "error", "message": message}, status_code=code)


def create_app(rig: Rig) -> FastAPI:
    async def ticker() -> None:
        period = 1.0 / POSE_HZ
        last = time.monotonic()
        while True:
            await asyncio.sleep(period)
            now = time.monotonic()
            try:
                rig.tick(now - last)
            except Exception:  # noqa: BLE001 — the machine must keep turning
                log.exception("tick failed")
            last = now

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(ticker())
        rig.emit("I", "system", "emulated rig up")
        yield
        task.cancel()

    app = FastAPI(title="Orbiter rig emulator", lifespan=lifespan)

    async def body_of(req: Request) -> dict[str, Any] | JSONResponse:
        raw = await req.body()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            return _bad("bad body")
        return data if isinstance(data, dict) else _bad("bad body")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return rig.health()

    @app.get("/state")
    async def state() -> dict[str, Any]:
        return rig.state()

    @app.get("/poses")
    async def poses(after: str | None = None, max: str | None = None) -> Any:  # noqa: A002
        t2 = rig.now_us()
        try:
            after_n = int(after) if after is not None else None
            max_n = min(256, int(max)) if max is not None else 256
            if (after_n is not None and after_n < 0) or max_n < 0:
                raise ValueError
        except ValueError:
            return _bad("after and max must be non-negative integers")
        held = list(rig.poses)
        first = held[0][0] if held else 0
        last = held[-1][0] if held else -1
        start = 0 if after_n is None else after_n + 1
        samples = [s for s in held if s[0] >= start][:max_n]
        return {"t2_us": t2, "hz": POSE_HZ, "first": first, "last": last, "s": samples,
                "ev": list(rig.events), "stats": rig.stats, "boot": rig.boot,
                "t3_us": rig.now_us()}

    @app.get("/motor/calibration")
    async def motor_calibration() -> dict[str, Any]:
        return {"run": dict(rig.motor_cal_run), "az": rig.motor_cal["az"],
                "el": rig.motor_cal["el"]}

    @app.get("/test/encoder")
    async def test_encoder() -> dict[str, Any]:
        def one(axis: str, user: float) -> dict[str, Any]:
            return {"raw_deg": round((user + rig.zero[axis]) % 360.0, 3),
                    "angle_deg": round(user, 3), "magnet": "ok"}
        return {"az": one("az", rig.az_user), "el": one("el", rig.el)}

    @app.get("/wifi")
    async def wifi() -> dict[str, Any]:
        return {"mode": "station", "ssid": rig.station_ssid, "ip": "127.0.0.1", "rssi_dbm": -48,
                "credentials": "stored", "station_ssid": rig.station_ssid,
                "ap_ssid": "Orbiter-AB01", "ap_clients": 0}

    @app.websocket("/ws/log")
    async def ws_log(ws: WebSocket) -> None:
        await ws.accept()
        q: asyncio.Queue[str] = asyncio.Queue()
        rig.clients.add(q)
        try:
            while True:
                text = await q.get()
                if not text:
                    await ws.close()
                    return
                await ws.send_text(text)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            rig.clients.discard(q)

    @app.post("/{path:path}")
    async def post(path: str, req: Request) -> Any:
        path = "/" + path
        if path == "/ota":
            image = await req.body()
            body: dict[str, Any] = {}
        else:
            parsed = await body_of(req)
            if isinstance(parsed, JSONResponse):
                return parsed
            body = parsed
        owner = req.headers.get("x-orbiter-owner")
        if rig.lease_blocks(path, body, owner):
            return JSONResponse(rig.held_body(), status_code=409)
        handler = ROUTES.get(path)
        if handler is None:
            return JSONResponse({"status": "error", "message": "Nothing matches the given URI"},
                                status_code=404)
        if path == "/ota":
            return await handler(rig, {"size": len(image)})
        return await handler(rig, body)

    return app


# ── POST handlers: (rig, body) -> response ──

async def _claim(rig: Rig, body: dict[str, Any]) -> Any:
    owner, label = body.get("owner"), body.get("label", "")
    ttl = body.get("ttl_s", LEASE_TTL_DEFAULT)
    if (not isinstance(owner, str) or not 1 <= len(owner) <= 32
            or not all(33 <= ord(c) <= 126 for c in owner)
            or not isinstance(label, str) or len(label) > 32
            or isinstance(ttl, bool) or not isinstance(ttl, int) or not 5 <= ttl <= 120):
        return _bad("bad body")
    if rig.holder and rig.holder["owner"] != owner and not body.get("force"):
        return JSONResponse(rig.held_body(), status_code=409)
    rig.holder = {"owner": owner, "label": label, "expires_at": time.monotonic() + ttl}
    return {"status": "ok", "owner": owner, "label": label, "expires_in_s": ttl}


async def _release(rig: Rig, body: dict[str, Any]) -> Any:
    owner = body.get("owner")
    if not isinstance(owner, str) or not owner:
        return _bad("bad body")
    if rig.holder and rig.holder["owner"] != owner and not body.get("force"):
        return JSONResponse(rig.held_body(), status_code=409)
    rig.holder = None
    return {"status": "ok"}


async def _move(rig: Rig, body: dict[str, Any]) -> Any:
    az, el = body.get("azimuth_deg"), body.get("elevation_deg")
    if az is None and el is None:
        return _bad("azimuth_deg or elevation_deg required")
    if el is not None and not EL_MIN_DEG <= float(el) <= EL_MAX_DEG:
        return _bad("elevation_deg out of range -25..+90")
    if rig.task is not None or rig.motor_cal_run["active"]:
        return JSONResponse({"status": "busy"}, status_code=409)
    task = rig.start_task("move", float(body.get("timeout_ms") or 15000) / 1000.0)
    if az is not None:
        delta = (float(az) - rig.az_user + 180.0) % 360.0 - 180.0   # the short way round
        task.target["az"] = rig.az + delta
    if el is not None:
        task.target["el"] = float(el)
    for axis in ("az", "el"):
        hz = int(body.get(f"{axis}_hz_max") or 0)
        if hz > 0:
            dps = hz / rig.motor_cal[axis]["steps_per_deg"]
            task.hz[axis] = min(dps, rig.max_dps[axis] * 2)
    return JSONResponse({"status": "accepted", "task_id": task.id, "kind": "move"},
                        status_code=202)


async def _jog(rig: Rig, body: dict[str, Any]) -> Any:
    axis, steps = body.get("axis"), body.get("steps")
    if axis not in ("az", "el") or not isinstance(steps, int) or not 1 <= abs(steps) <= 100000:
        return _bad("axis and steps required")
    if rig.task is not None:
        return JSONResponse({"status": "busy"}, status_code=409)
    sign = -1 if body.get("dir") == "ccw" else 1
    task = rig.start_task("jog", 30.0)
    pos = rig.az if axis == "az" else rig.el
    task.target[axis] = pos + sign * steps / rig.motor_cal[axis]["steps_per_deg"]
    return JSONResponse({"status": "accepted", "task_id": task.id, "kind": "jog"},
                        status_code=202)


async def _spin(rig: Rig, body: dict[str, Any]) -> Any:
    axis = body.get("axis")
    direction = body.get("dir", "cw")
    if axis not in ("az", "el") or direction not in ("cw", "ccw"):
        return _bad("axis must be az or el, dir cw or ccw")
    if rig.task is not None and rig.task.kind in ("move", "jog"):
        return JSONResponse({"status": "busy", "message": "move running"}, status_code=409)
    if rig.motor_cal_run["active"]:
        return JSONResponse({"status": "busy", "message": "motor calibration running"},
                            status_code=409)
    hz = int(body.get("step_hz") or 0)
    if hz <= 0 or hz > 10000:
        hz = SPIN_DEFAULT_HZ
    dps = hz / rig.motor_cal[axis]["steps_per_deg"] * (1 if direction == "cw" else -1)
    if axis not in rig.spin:
        rig.event(f"spin_{axis}", 1)
    rig.spin[axis], rig.spin_hz[axis] = dps, hz
    rig.motors = True
    return {"status": "ok", "axis": axis, "dir": direction, "step_hz": hz}


async def _spin_stop(rig: Rig, body: dict[str, Any]) -> Any:
    rig.stop_spins(body.get("axis", "both"))
    return {"status": "ok"}


async def _stop(rig: Rig, body: dict[str, Any]) -> Any:
    task = rig.task
    stopped = {"move": bool(task and task.kind == "move"), "jog": bool(task and task.kind == "jog"),
               "spin_az": "az" in rig.spin, "spin_el": "el" in rig.spin,
               "motor_calibration": bool(task and task.kind == "motor_cal")}
    rig.stop_spins("both")
    if task is not None:
        rig.emit("W", "motion", f"{task.kind} cancelled by /stop")
        rig.end_task("cancelled")
    return {"status": "ok", "stopped": stopped, "idle": True}


async def _motors(rig: Rig, body: dict[str, Any]) -> Any:
    if not isinstance(body.get("enabled"), bool):
        return _bad("enabled must be true or false")
    rig.motors = body["enabled"]
    return {"status": "ok", "enabled": rig.motors}


async def _light(rig: Rig, body: dict[str, Any]) -> Any:
    mode = body.get("mode")
    if mode not in LIGHT_MODES:
        return _bad("mode must be one of off, cross, parallel, neutral")
    rig.set_light(mode)
    return {"status": "ok", "mode": mode}


async def _laser(rig: Rig, body: dict[str, Any]) -> Any:
    if not isinstance(body.get("enabled"), bool):
        return _bad("enabled must be true or false")
    rig.set_laser(body["enabled"])
    return {"status": "ok", "enabled": rig.laser}


async def _calibrate(rig: Rig, body: dict[str, Any]) -> Any:
    axis, mode = body.get("axis", "both"), body.get("mode", "current")
    if axis not in ("az", "el", "both") or mode not in ("current", "explicit", "reset"):
        return _bad("axis az|el|both, mode current|explicit|reset")
    for a in ("az", "el"):
        if axis not in (a, "both"):
            continue
        user = rig.az_user if a == "az" else rig.el
        raw = (user + rig.zero[a]) % 360.0
        if mode == "current":
            new = raw
        elif mode == "reset":
            new = 0.0 if a == "az" else EL_ZERO_FACTORY
        else:
            value = body.get(f"{a}_raw_deg")
            if not isinstance(value, (int, float)):
                return _bad(f"{a}_raw_deg required for explicit mode")
            new = float(value)
        shift = new - rig.zero[a]
        rig.zero[a] = round(new % 360.0, 3)
        if a == "az":
            rig.az -= shift
        else:
            rig.el = (rig.el - shift + 180.0) % 360.0 - 180.0
    return {"status": "ok", "axis": axis, "mode": mode,
            "az_zero_raw_deg": rig.zero["az"], "el_zero_raw_deg": rig.zero["el"]}


async def _zero(rig: Rig, body: dict[str, Any]) -> Any:
    return await _calibrate(rig, {**body, "mode": "current"})


async def _el_sign(rig: Rig, body: dict[str, Any]) -> Any:
    sign = body.get("el_sign", body.get("sign"))
    if sign not in (1, -1):
        return _bad("el_sign must be 1 or -1")
    rig.el_sign = sign
    return {"status": "ok", "el_sign": sign}


async def _motor_calibrate(rig: Rig, body: dict[str, Any]) -> Any:
    axis = body.get("axis")
    if axis not in ("az", "el"):
        return _bad("axis must be az or el")
    if rig.task is not None or rig.spin:
        return JSONResponse({"status": "busy"}, status_code=409)
    task = rig.start_task("motor_cal", 600.0)
    rig.motor_cal_run.update(active=True, axis=axis, phase="measure", progress=0.0,
                             message="emulated")
    rig.emit("I", "motorcal", f"{axis} calibration started")
    return JSONResponse({"status": "accepted", "task_id": task.id, "kind": "motor_cal"},
                        status_code=202)


async def _motor_calibrate_cancel(rig: Rig, body: dict[str, Any]) -> Any:
    if rig.task is not None and rig.task.kind == "motor_cal":
        rig.end_task("error", {"message": "cancelled"})
        return {"status": "ok", "message": "cancelling"}
    return {"status": "ok", "message": "nothing running"}


async def _motor_calibration(rig: Rig, body: dict[str, Any]) -> Any:
    axis = body.get("axis")
    spd, sign = body.get("steps_per_deg"), body.get("dir_sign")
    if axis not in ("az", "el") or (spd is None and sign is None) \
            or (spd is not None and not 1 <= float(spd) <= 2000) or sign not in (None, 1, -1):
        return _bad("axis, steps_per_deg 1..2000 and/or dir_sign 1|-1")
    if rig.task is not None or rig.spin:
        return JSONResponse({"status": "busy"}, status_code=409)
    cal = rig.motor_cal[axis]
    if spd is not None:
        cal["steps_per_deg"] = float(spd)
    if sign is not None:
        cal["dir_sign"] = sign
    return {"status": "ok", "axis": axis, "steps_per_deg": cal["steps_per_deg"],
            "dir_sign": cal["dir_sign"]}


async def _motor_compensation(rig: Rig, body: dict[str, Any]) -> Any:
    axis, enabled = body.get("axis"), body.get("enabled")
    if axis not in ("az", "el") or not isinstance(enabled, bool):
        return _bad("axis az|el and enabled true|false")
    rig.motor_cal[axis]["compensation"] = enabled
    return {"status": "ok", "axis": axis, "enabled": enabled}


def _later(rig: Rig) -> None:
    asyncio.get_running_loop().call_later(0.5, rig.reboot)


def _idle_or_409(rig: Rig) -> JSONResponse | None:
    if rig.task is not None or rig.spin:
        return _bad("stop the axes first", 409)
    return None


async def _reboot(rig: Rig, body: dict[str, Any]) -> Any:
    _later(rig)
    return {"status": "ok", "message": "rebooting"}


async def _wifi(rig: Rig, body: dict[str, Any]) -> Any:
    ssid, password = body.get("ssid"), body.get("password")
    if not isinstance(ssid, str) or not 1 <= len(ssid.encode()) <= 32 \
            or not isinstance(password, str) \
            or not (password == "" or 8 <= len(password.encode()) <= 63):
        return _bad("bad body")
    if (busy := _idle_or_409(rig)) is not None:
        return busy
    rig.station_ssid = ssid
    _later(rig)
    return {"status": "ok", "message": "saved, rebooting"}


async def _wifi_forget(rig: Rig, body: dict[str, Any]) -> Any:
    if (busy := _idle_or_409(rig)) is not None:
        return busy
    _later(rig)
    return {"status": "ok", "message": "forgotten, rebooting"}


async def _ota(rig: Rig, body: dict[str, Any]) -> Any:
    if (busy := _idle_or_409(rig)) is not None:
        return busy
    if not body.get("size"):
        return _bad("empty body")
    rig.emit("I", "ota", f"image of {body['size']} bytes accepted (emulated, not run)")
    _later(rig)
    return {"status": "ok", "message": "updated, rebooting"}


ROUTES = {
    "/control/claim": _claim, "/control/release": _release,
    "/move": _move, "/test/jog": _jog, "/spin": _spin, "/spin/stop": _spin_stop, "/stop": _stop,
    "/motors": _motors, "/light": _light, "/laser": _laser,
    "/calibrate": _calibrate, "/zero": _zero, "/calibrate/el_sign": _el_sign,
    "/motor/calibrate": _motor_calibrate, "/motor/calibrate/cancel": _motor_calibrate_cancel,
    "/motor/calibration": _motor_calibration, "/motor/compensation": _motor_compensation,
    "/reboot": _reboot, "/wifi": _wifi, "/wifi/forget": _wifi_forget, "/ota": _ota,
}
