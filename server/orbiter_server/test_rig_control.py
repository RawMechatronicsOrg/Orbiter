"""The rig shared with a phone app: lights and laser through the proxy and the
command layer, who holds the firmware's control lease, the server's own runs
as a polite client of it, and Stop — against a fake firmware, with and
without each of the newer routes."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import camera_io
import commands
import esp_proxy
import scan_task
from config import settings
from drive import axes_info
from esp_proxy import LEASE_LABEL, LEASE_OWNER, EspError, EspHeld, esp
from orbiter_model import model
from routes import command as command_route
from ws_hub import hub

PHONE = {"owner": "phone-7f3a", "label": "EasyScanner on Pixel"}
MOTOR_CAL = {"active": False,
             "az": {"valid": True, "steps_per_deg": 61.2, "max_speed_dps": 40.0, "dir_sign": -1},
             "el": {"valid": True, "steps_per_deg": 90.0, "max_speed_dps": 6.0, "dir_sign": 1}}
#: What the firmware takes from anyone while the lease is held.
ALWAYS = {"/stop", "/spin/stop", "/control/claim", "/control/release"}


class FakeRig:
    """The ESP32 as the firmware contract describes it. Each newer feature
    can be left out, the way a rig still running an older build lacks it."""

    def __init__(self, *, lease: bool = True, lights: bool = True, laser: bool = True,
                 stop: bool = True, capabilities: bool = True) -> None:
        self.lease, self.lights, self.has_laser = lease, lights, laser
        self.has_stop, self.capabilities = stop, capabilities
        self.light, self.laser_on = "off", False
        self.holder: dict[str, Any] | None = None
        self.spinning: set[str] = set()
        self.motor_cal_active = False
        self.down = False
        #: False: /state does not carry `light` / `laser` although the outputs exist.
        self.state_reports_outputs = True
        #: GET /state / GET /health answer 500 (the device is there, the read fails).
        self.state_broken = False
        self.health_broken = False
        #: (method, path, JSON body, X-Orbiter-Owner header)
        self.requests: list[tuple[str, str, Any, str | None]] = []

    # ── what a test asks about ──

    def posts(self, path: str | None = None) -> list[tuple[str, Any, str | None]]:
        return [(p, body, owner) for m, p, body, owner in self.requests
                if m == "POST" and (path is None or p == path)]

    def bodies(self, path: str) -> list[Any]:
        return [body for _, body, _ in self.posts(path)]

    def hold(self, by: dict[str, str] = PHONE, ttl: float = 20.0) -> None:
        self.holder = {**by, "expires_in_s": ttl}

    # ── the firmware ──

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "state": "idle", "motors_enabled": True,
            "spinning_az": "az" in self.spinning, "spinning_el": "el" in self.spinning,
            "azimuth": {"angle_deg": 1.0}, "elevation": {"angle_deg": 2.0},
            "calibration": {"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 138.296},
            "runner": {"id": 7, "kind": "move", "status": "done", "result": {}},
            "motor_cal": {**MOTOR_CAL, "active": self.motor_cal_active},
        }
        if self.lights and self.state_reports_outputs:
            out["light"] = self.light
        if self.has_laser and self.state_reports_outputs:
            out["laser"] = self.laser_on
        if self.lease:
            out["control"] = dict(self.holder) if self.holder else {"owner": None}
        return out

    def health(self) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "ok", "device": "Orbiter"}
        if self.capabilities:
            caps: dict[str, Any] = {"ota": True, "elevation": {"min_deg": -25, "max_deg": 90}}
            if self.lights:
                caps["lights"] = {"modes": ["off", "cross", "parallel", "neutral"]}
            if self.has_laser:
                caps["laser"] = True
            if self.lease:
                caps["control_lease"] = True
            if self.has_stop:
                caps["stop"] = True
            out.update(api_version=1, board="wired", wifi_mode="station", capabilities=caps)
        return out

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("unreachable", request=req)
        raw = req.read()
        body = json.loads(raw) if raw else None
        owner = req.headers.get("x-orbiter-owner")
        path = req.url.path
        self.requests.append((req.method, path, body, owner))
        if req.method == "GET":
            if path == "/state":
                return (httpx.Response(500) if self.state_broken
                        else httpx.Response(200, json=self.state()))
            if path == "/health":
                return (httpx.Response(500) if self.health_broken
                        else httpx.Response(200, json=self.health()))
            return httpx.Response(404)
        return self.post(path, body or {}, owner)

    def post(self, path: str, body: dict[str, Any], owner: str | None) -> httpx.Response:
        present = {
            "/light": self.lights, "/laser": self.has_laser, "/stop": self.has_stop,
            "/control/claim": self.lease, "/control/release": self.lease,
        }
        if not present.get(path, True):
            return httpx.Response(404, text="Nothing matches the given URI")
        harmless = (path in ALWAYS or (path, body) in (
            ("/light", {"mode": "off"}), ("/laser", {"enabled": False}),
            ("/motors", {"enabled": False})))
        if self.holder and owner != self.holder["owner"] and not harmless:
            return httpx.Response(409, json={"status": "held", **self.holder})

        if path == "/control/claim":
            if self.holder and self.holder["owner"] != body["owner"] and not body.get("force"):
                return httpx.Response(409, json={"status": "held", **self.holder})
            self.holder = {"owner": body["owner"], "label": body["label"],
                           "expires_in_s": body["ttl_s"]}
            return httpx.Response(200, json={"status": "ok", **self.holder})
        if path == "/control/release":
            if self.holder and self.holder["owner"] == body.get("owner"):
                self.holder = None
            return httpx.Response(200, json={"status": "ok"})
        if path == "/light":
            self.light = body["mode"]
            return httpx.Response(200, json={"status": "ok", "mode": self.light})
        if path == "/laser":
            self.laser_on = body["enabled"]
            return httpx.Response(200, json={"status": "ok", "enabled": self.laser_on})
        if path == "/stop":
            self.spinning.clear()
            self.motor_cal_active = False
            return httpx.Response(200, json={"status": "ok"})
        if path == "/spin/stop":
            self.spinning.clear()
            return httpx.Response(200, json={"status": "ok"})
        if path == "/motor/calibrate":
            self.motor_cal_active = True
            return httpx.Response(202, json={"status": "accepted", "task_id": 8})
        if path == "/motor/calibrate/cancel":
            self.motor_cal_active = False
            return httpx.Response(200, json={"status": "ok"})
        if path == "/move":
            return httpx.Response(202, json={"status": "accepted", "task_id": 7})
        return httpx.Response(200, json={"status": "ok"})


def connect(monkeypatch: pytest.MonkeyPatch, rig: FakeRig) -> FakeRig:
    """Point the process-wide proxy at `rig`, as a freshly started server."""
    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(rig), base_url="http://esp.test")

    monkeypatch.setattr(esp, "_client", client())
    monkeypatch.setattr(esp, "_stop_client", client)
    monkeypatch.setattr(esp, "_http_lock", asyncio.Lock(), raising=False)
    monkeypatch.setattr(esp, "base_url", "http://esp.test")
    for name, value in {
        "_state_seen": False, "_last_state_at": 0.0, "_last_pose_at": 0.0,
        "_caps": None, "_state_keys": frozenset(), "_lease_until": 0.0,
        "_lease_renew": None, "_lease_hold": None, "_on_lease_lost": None,
        "_run_active": False, "_stop_seq": 0, "_caps_retry_at": 0.0,
        "_stream_task": None, "_poll_task": None, "_stopping": asyncio.Event(),
        "_el_watchdog": None, "_poll_throttled": False, "_degraded_logged": False,
        "on_log": None,
    }.items():
        monkeypatch.setattr(esp, name, value)
    return rig


@pytest.fixture
def rig(tmp_path, monkeypatch) -> FakeRig:
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(esp_proxy, "_HOLD_GRACE_S", 0.01)
    scan_task._abort.clear()
    yield connect(monkeypatch, FakeRig())
    scan_task._abort.clear()
    model.update(
        light=None, laser=None, control=None, esp_online=False, runner=None,
        rig_features={"lights": None, "laser": False, "stop": False, "control_lease": False},
        scan_running=False, calibration_running=False, spinning_az=False,
        spinning_el=False, motor_cal=None, axes=axes_info(),
        encoder_zero_initialized=False)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def hydrate() -> None:
    """What the proxy does when the firmware stream connects."""
    await esp._hydrate()


def owners(rig: FakeRig, path: str) -> list[str | None]:
    return [owner for _, _, owner in rig.posts(path)]


# ── what the proxy reads ─────────────────────────────────────────────────


def test_state_carries_light_laser_and_who_holds_control(rig: FakeRig) -> None:
    rig.light, rig.laser_on = "cross", True
    rig.hold(PHONE, ttl=17.5)
    run(hydrate())
    assert (model.light, model.laser) == ("cross", True)
    assert model.control == {"owner": "phone-7f3a", "label": "EasyScanner on Pixel",
                             "expires_in_s": 17.5, "mine": False}
    assert model.motors_on is True   # the fields it always carried still arrive
    assert model.rig_features == {
        "lights": ["off", "cross", "parallel", "neutral"], "laser": True,
        "stop": True, "control_lease": True}

    rig.holder = None
    rig.light, rig.laser_on = "off", False
    run(esp.fetch_state())
    assert (model.light, model.laser, model.control) == ("off", False, {"owner": None})


def test_a_lease_held_by_this_server_is_marked_mine(rig: FakeRig) -> None:
    rig.hold({"owner": LEASE_OWNER, "label": LEASE_LABEL}, ttl=30)
    run(esp.fetch_state())
    assert model.control["mine"] is True and model.control["label"] == "Orbiter server"


def test_an_older_firmware_reports_none_of_it(monkeypatch: pytest.MonkeyPatch, rig: FakeRig) -> None:
    connect(monkeypatch, FakeRig(lease=False, lights=False, laser=False, stop=False,
                                 capabilities=False))
    run(hydrate())
    assert (model.light, model.laser, model.control) == (None, None, None)
    assert model.rig_features == {
        "lights": None, "laser": False, "stop": False, "control_lease": False}
    assert model.esp_online is True and model.motors_on is True


def test_outputs_without_a_capability_list_are_found_in_the_state(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    # A build with the light and laser outputs but from before /health listed
    # capabilities, and one whose /health does not answer at all.
    for old in (FakeRig(lease=False, stop=False, capabilities=False), None):
        if old is None:
            old = FakeRig(lease=False, stop=False)
            real = old.__call__
            old.__call__ = None  # type: ignore[method-assign]

            def no_health(req: httpx.Request, real=real) -> httpx.Response:
                return httpx.Response(500) if req.url.path == "/health" else real(req)

            monkeypatch.setattr(esp, "_client", httpx.AsyncClient(
                transport=httpx.MockTransport(no_health), base_url="http://esp.test"))
            for name in ("_caps", "_state_keys"):
                monkeypatch.setattr(esp, name, None if name == "_caps" else frozenset())
        else:
            connect(monkeypatch, old)
        run(hydrate())
        assert model.rig_features == {
            "lights": ["off", "cross", "parallel", "neutral"], "laser": True,
            "stop": False, "control_lease": False}


def test_a_state_without_the_fields_clears_them(rig: FakeRig) -> None:
    run(hydrate())
    assert model.light == "off"
    # The proxy is pointed at another rig, one without lights.
    esp._apply_state({"state": "idle", "motors_enabled": False})
    assert (model.light, model.laser, model.control) == (None, None, None)
    assert model.rig_features["lights"] == ["off", "cross", "parallel", "neutral"]  # from /health
    esp._caps = {}
    esp._publish_features()
    assert model.rig_features["lights"] is None


def test_state_is_refreshed_beside_a_live_stream(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    """`light`, `laser` and `control` are not in the pose frames, so /state is
    read at a slow cadence while the stream delivers — and a failed read
    beside a live stream does not call the rig offline."""
    monkeypatch.setattr(esp_proxy, "_POLL_INTERVAL_S", 0.005)
    monkeypatch.setattr(esp_proxy, "_STATE_REFRESH_S", 0.1)
    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(esp, "on_log", logged.append)
    pose = json.dumps({"kind": "pose", "az": 1.0, "el": 2.0, "st": "idle", "motors": True})

    async def stream_for(seconds: float) -> None:
        esp._stopping.clear()
        poll = asyncio.create_task(esp._poll_loop())
        try:
            for _ in range(int(seconds / 0.005)):
                esp._handle_frame(pose)
                await asyncio.sleep(0.005)
        finally:
            poll.cancel()
            with pytest.raises(asyncio.CancelledError):
                await poll

    rig.light = "neutral"
    rig.hold(PHONE)
    began = time.monotonic()
    run(stream_for(0.3))
    elapsed = time.monotonic() - began
    reads = [r for r in rig.requests if r[:2] == ("GET", "/state")]
    # Paced by the refresh interval, not by the poll tick 20 times faster.
    assert 2 <= len(reads) <= elapsed / 0.1 + 2
    assert model.light == "neutral" and model.control["owner"] == "phone-7f3a"
    assert logged == []                   # nothing "degraded" about it

    # A refresh that fails outright (not a transient hiccup the poll skips
    # anyway) while the stream still delivers: the rig is not "offline".
    rig.state_broken = True
    before = len(rig.requests)
    seen_online: list[bool] = []

    def watch(patch: dict[str, Any]) -> None:
        if "esp_online" in patch:
            seen_online.append(patch["esp_online"])

    model._subscribers.append(watch)
    try:
        run(stream_for(0.35))
    finally:
        model._subscribers.remove(watch)
    assert len(rig.requests) > before          # the failing refresh was attempted
    # Never called offline, not even for the instant before the next pose frame.
    assert model.esp_online is True and False not in seen_online


# ── lights, laser ────────────────────────────────────────────────────────


def test_light_and_laser_commands(rig: FakeRig) -> None:
    async def go() -> None:
        await hydrate()
        for mode in ("cross", "parallel", "neutral", "off"):
            assert (await commands.dispatch("light", {"mode": mode}))["mode"] == mode
            assert model.light == mode
        await commands.dispatch("laser", {"enabled": True})
        assert model.laser is True and rig.laser_on is True
        await commands.dispatch("laser", {"enabled": False})
        assert model.laser is False

    run(go())
    assert rig.bodies("/light") == [{"mode": m} for m in ("cross", "parallel", "neutral", "off")]
    assert rig.bodies("/laser") == [{"enabled": True}, {"enabled": False}]
    # One-off manual commands claim no lease and carry no owner.
    assert rig.posts("/control/claim") == [] and set(owners(rig, "/light")) == {None}


@pytest.mark.parametrize(("name", "args"), [
    ("light", {}), ("light", {"mode": "strobe"}), ("light", {"mode": None}),
    ("light", {"mode": ["cross"]}),
    ("laser", {}), ("laser", {"enabled": "true"}), ("laser", {"enabled": 1}),
    ("laser", {"enabled": None}),
])
def test_bad_light_and_laser_arguments_reach_nothing(
    rig: FakeRig, name: str, args: dict[str, Any],
) -> None:
    with pytest.raises(commands.CommandError):
        run(commands.dispatch(name, args))
    assert rig.posts() == []


def test_the_light_modes_are_the_ones_the_rig_lists(rig: FakeRig) -> None:
    model.update(rig_features={**model.rig_features, "lights": ["off", "uv"]})
    run(commands.dispatch("light", {"mode": "uv"}))
    with pytest.raises(commands.CommandError, match="off, uv"):
        run(commands.dispatch("light", {"mode": "cross"}))
    assert rig.bodies("/light") == [{"mode": "uv"}]


def test_a_firmware_without_the_outputs_says_so(monkeypatch: pytest.MonkeyPatch, rig: FakeRig) -> None:
    connect(monkeypatch, FakeRig(lights=False, laser=False))
    with pytest.raises(EspError, match="no light control"):
        run(commands.dispatch("light", {"mode": "cross"}))
    with pytest.raises(EspError, match="no laser output"):
        run(commands.dispatch("laser", {"enabled": True}))
    assert (model.light, model.laser) == (None, None)


# ── who is driving ───────────────────────────────────────────────────────


def test_a_command_refused_as_held_says_who_holds_the_rig(rig: FakeRig) -> None:
    rig.hold(PHONE, ttl=42)
    with pytest.raises(EspHeld) as held:
        run(commands.dispatch("motors", {"enabled": True}))
    assert held.value.holder == {**PHONE, "expires_in_s": 42.0}
    assert "EasyScanner on Pixel" in str(held.value) and "42 s" in str(held.value)
    # Told once, not hammered: `held` is not the runner's transient 409 busy.
    assert len(rig.posts("/motors")) == 1

    # What the phone must always be able to rely on from anyone still passes.
    async def harmless() -> None:
        await commands.dispatch("light", {"mode": "off"})
        await commands.dispatch("laser", {"enabled": False})
        await commands.dispatch("motors", {"enabled": False})

    run(harmless())
    assert rig.holder["owner"] == "phone-7f3a"   # and nobody was pushed out


def test_the_ui_is_told_who_holds_the_rig(rig: FakeRig) -> None:
    rig.hold(PHONE, ttl=9)
    sent: list[dict[str, Any]] = []

    class Socket:
        async def send_json(self, message: dict[str, Any]) -> None:
            sent.append(message)

    async def go() -> None:
        await hub._run_command(Socket(), {"name": "light", "args": {"mode": "cross"}})
        await hub._run_command(Socket(), {"name": "light", "args": {"mode": "nope"}})

    run(go())
    held, plain = (m["data"] for m in sent)
    assert held["ok"] is False and held["held"] == {**PHONE, "expires_in_s": 9.0}
    assert "EasyScanner on Pixel" in held["error"]
    assert plain["ok"] is False and "held" not in plain


def test_the_http_command_route_answers_409_when_held(rig: FakeRig) -> None:
    rig.hold(PHONE)
    app = FastAPI()
    app.include_router(command_route.router)
    r = TestClient(app).post("/command/laser", json={"enabled": True})
    assert r.status_code == 409 and "EasyScanner on Pixel" in r.json()["detail"]


def test_take_over_is_a_forced_claim_and_release_gives_it_back(rig: FakeRig) -> None:
    rig.hold(PHONE)

    async def go() -> None:
        with pytest.raises(EspHeld):                       # asking nicely is refused
            await commands.dispatch("take_control", {})
        assert rig.holder["owner"] == "phone-7f3a"
        control = await commands.dispatch("take_control", {"force": True})
        assert control["mine"] is True and control["expires_in_s"] == 120
        await commands.dispatch("laser", {"enabled": True})   # now passes, as the owner
        await commands.dispatch("take_control", {})           # the UI's keep-alive
        await commands.dispatch("release_control", {})

    run(go())
    assert rig.bodies("/control/claim") == [
        {"owner": LEASE_OWNER, "label": LEASE_LABEL, "ttl_s": 120, "force": force}
        for force in (False, True, False)]
    assert owners(rig, "/laser") == [LEASE_OWNER]
    assert rig.bodies("/control/release") == [{"owner": LEASE_OWNER}]
    assert rig.holder is None and model.control == {"owner": None}
    assert esp.holds_lease is False


def test_take_over_on_a_firmware_without_a_lease(monkeypatch: pytest.MonkeyPatch, rig: FakeRig) -> None:
    connect(monkeypatch, FakeRig(lease=False))
    with pytest.raises(commands.CommandError, match="no control lease"):
        run(commands.dispatch("take_control", {"force": True}))
    run(commands.dispatch("release_control", {}))    # nothing held: nothing sent
    assert rig.posts("/control/release") == []


def test_a_lapsed_take_over_stops_sending_the_owner(rig: FakeRig) -> None:
    async def go() -> None:
        await commands.dispatch("take_control", {"force": True})
        esp._lease_until = 1.0          # long ago on the monotonic clock: it ran out
        rig.holder = None               # …and the firmware dropped it too
        await commands.dispatch("motors", {"enabled": True})

    run(go())
    assert owners(rig, "/motors") == [None]


# ── the server's own runs ────────────────────────────────────────────────


def test_a_run_claims_renews_sends_the_owner_and_releases(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    monkeypatch.setattr(esp_proxy, "_LEASE_RENEW_S", 0.02)

    async def a_run() -> None:
        async with esp.run_lease():
            assert esp.holds_lease and esp.run_holds_lease
            assert model.control["mine"] is True
            await esp.motors(True)
            await asyncio.sleep(0.09)
            await esp.light("cross")
        assert not esp.holds_lease and not esp.run_holds_lease

    run(a_run())
    claims = rig.bodies("/control/claim")
    assert claims[0] == {"owner": LEASE_OWNER, "label": LEASE_LABEL, "ttl_s": 30, "force": False}
    assert 3 <= len(claims) <= 7 and all(c == claims[0] for c in claims)   # renewed
    assert owners(rig, "/motors") == [LEASE_OWNER] and owners(rig, "/light") == [LEASE_OWNER]
    assert rig.posts()[-1] == ("/control/release", {"owner": LEASE_OWNER}, LEASE_OWNER)
    assert rig.holder is None


@pytest.mark.parametrize("ending", ["failure", "cancellation"])
def test_a_run_releases_however_it_ends(rig: FakeRig, ending: str) -> None:
    async def a_run() -> None:
        async with esp.run_lease():
            if ending == "failure":
                raise RuntimeError("the camera fell off")
            await asyncio.sleep(60)

    async def go() -> None:
        task = asyncio.create_task(a_run())
        await asyncio.sleep(0.02)
        if ending == "cancellation":
            task.cancel()
        with pytest.raises(RuntimeError if ending == "failure" else asyncio.CancelledError):
            await task

    run(go())
    assert rig.bodies("/control/release") == [{"owner": LEASE_OWNER}]
    assert rig.holder is None and not esp.holds_lease


def test_a_run_is_refused_while_someone_else_drives(rig: FakeRig) -> None:
    rig.hold(PHONE, ttl=33)

    async def a_run() -> None:
        async with esp.run_lease():
            raise AssertionError("the run started")

    with pytest.raises(EspHeld, match="EasyScanner on Pixel"):
        run(a_run())
    assert rig.holder["owner"] == "phone-7f3a" and not esp.holds_lease
    assert rig.posts("/control/release") == []


def test_a_run_on_a_firmware_without_a_lease_just_runs(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    old = connect(monkeypatch, FakeRig(lease=False))
    monkeypatch.setattr(esp_proxy, "_LEASE_RENEW_S", 0.01)

    async def a_run() -> None:
        async with esp.run_lease():
            assert not esp.holds_lease and not esp.run_holds_lease
            await esp.motors(True)
            await asyncio.sleep(0.05)

    run(a_run())
    assert [p for p, _, _ in old.posts()] == ["/control/claim", "/motors"]   # asked once
    assert owners(old, "/motors") == [None]


@pytest.mark.parametrize("noticed_by", ["renewal", "state", "command"])
def test_a_run_learns_that_the_rig_was_taken_over(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig, noticed_by: str,
) -> None:
    monkeypatch.setattr(esp_proxy, "_LEASE_RENEW_S", 0.02 if noticed_by == "renewal" else 60)
    lost: list[str] = []
    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(esp, "on_log", logged.append)

    async def a_run() -> None:
        async with esp.run_lease(on_lost=lambda: lost.append("lost")):
            rig.hold(PHONE)                      # the phone forces a take-over
            if noticed_by == "renewal":
                await asyncio.sleep(0.08)
            elif noticed_by == "state":
                await esp.fetch_state()
            else:
                with pytest.raises(EspHeld):
                    await esp.motors(True)
            assert lost == ["lost"] and not esp.holds_lease
            # From here on the run's requests are refused like anyone's.
            with pytest.raises(EspHeld):
                await esp.motors(True)

    run(a_run())
    assert lost == ["lost"]
    assert any("taken over by EasyScanner on Pixel" in m["msg"] for m in logged)
    assert rig.holder["owner"] == "phone-7f3a"       # and it was not taken back
    assert rig.bodies("/control/release") == []      # nothing of ours to release


def test_a_lease_that_cannot_be_renewed_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    monkeypatch.setattr(esp_proxy, "_LEASE_RENEW_S", 0.02)
    monkeypatch.setattr(esp, "_POST_RETRY_BACKOFF_S", 0.0)
    lost: list[str] = []

    async def a_run() -> None:
        async with esp.run_lease(on_lost=lambda: lost.append("lost")):
            esp._lease_until = asyncio.get_running_loop().time() + 0.05   # a short term
            rig.down = True
            await asyncio.sleep(0.2)
            assert lost == ["lost"]

    run(a_run())


def test_shutting_the_server_down_releases_the_lease_and_stops_nothing(rig: FakeRig) -> None:
    """The proxy's own shutdown (`esp.stop`, called by the app's lifespan) is
    not the rig's Stop: it gives the lease back and leaves a rig the phone may
    be driving alone."""
    async def go() -> None:
        await esp.acquire_run_lease()
        assert rig.holder["owner"] == LEASE_OWNER
        await esp.stop()

    run(go())
    assert [p for p, _, _ in rig.posts()] == ["/control/claim", "/control/release"]
    assert rig.posts("/stop") == [] and rig.holder is None
    assert esp._stopping.is_set() and not esp.run_holds_lease and not esp._run_active
    # …and Stop is the other one.
    assert run(commands.dispatch("stop", {})) == {"status": "ok", "stopped": "all"}
    assert rig.bodies("/stop") == [{}]


def test_a_restarted_server_takes_its_own_lease_up_again(rig: FakeRig) -> None:
    """The firmware still holds a lease for this server from before a
    restart. The new process must not be locked out by it, must say it is its
    own, and must be able to give it back."""
    rig.hold({"owner": LEASE_OWNER, "label": LEASE_LABEL}, ttl=100)

    async def before_any_state() -> None:
        assert not esp.holds_lease
        await commands.dispatch("laser", {"enabled": True})

    run(before_any_state())
    # Refused once without the owner id, then sent again with it.
    assert owners(rig, "/laser") == [None, LEASE_OWNER] and rig.laser_on is True

    async def after_a_state() -> None:
        esp._lease_until = 0.0                    # a fresh process again
        await esp.fetch_state()
        assert esp.holds_lease and model.control["mine"] is True
        await commands.dispatch("motors", {"enabled": True})
        await commands.dispatch("release_control", {})

    run(after_a_state())
    assert owners(rig, "/motors") == [LEASE_OWNER]
    assert rig.bodies("/control/release") == [{"owner": LEASE_OWNER}] and rig.holder is None


def test_a_lease_that_ran_out_is_not_released(rig: FakeRig) -> None:
    async def go() -> None:
        await commands.dispatch("take_control", {"force": True})
        esp._lease_until = 1.0          # long ago: the take-over ran out…
        rig.hold(PHONE)                 # …and the phone has the rig now
        await commands.dispatch("release_control", {})

    run(go())
    assert rig.posts("/control/release") == [] and rig.holder["owner"] == "phone-7f3a"


def test_two_runs_cannot_take_the_rig_at_once(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    monkeypatch.setattr(esp_proxy, "_LEASE_RENEW_S", 0.02)

    async def go() -> None:
        results = await asyncio.gather(
            esp.acquire_run_lease(), esp.acquire_run_lease(), return_exceptions=True)
        refused = [r for r in results if isinstance(r, EspError)]
        assert len(refused) == 1 and "already using the rig" in str(refused[0])
        await esp.release()
        claims = len(rig.posts("/control/claim"))
        await asyncio.sleep(0.1)        # five renewal intervals
        # No renewal task was left behind to keep the rig locked.
        assert len(rig.posts("/control/claim")) == claims
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        assert pending == []

    run(go())
    assert rig.holder is None and not esp._run_active


def test_starting_a_scan_twice_opens_one_scan(rig: FakeRig, scan: dict[str, Any]) -> None:
    proceed = asyncio.Event()

    async def sweep() -> None:
        await proceed.wait()

    scan["sweep"] = sweep

    async def go() -> None:
        results = await asyncio.gather(
            commands.dispatch("start_scan", {}), commands.dispatch("start_scan", {}),
            return_exceptions=True)
        refused = [r for r in results if isinstance(r, Exception)]
        assert len(refused) == 1 and "already" in str(refused[0])
        proceed.set()
        await scan_task._scan_task

    run(go())
    assert scan["opened"] == 1 and rig.holder is None and not esp._run_active
    assert len(rig.posts("/control/release")) == 1


def test_a_move_that_waited_behind_a_stop_is_not_sent(rig: FakeRig) -> None:
    async def go() -> None:
        await esp.fetch_state()
        await esp._http_lock.acquire()           # e.g. a /state read in flight
        try:
            moving = asyncio.create_task(esp.move(azimuth_deg=30.0))
            await asyncio.sleep(0.02)            # it is queued behind the lock
            await commands.dispatch("stop", {})  # /stop goes out on its own client
        finally:
            esp._http_lock.release()
        with pytest.raises(EspError, match="not sent"):
            await moving
        # What is asked for after the stop is a new decision, and is sent.
        await esp.move(azimuth_deg=40.0)

    run(go())
    assert rig.bodies("/stop") == [{}]
    assert [b["azimuth_deg"] for b in rig.bodies("/move")] == [40.0]


def test_an_unanswered_health_is_not_asked_on_every_poll(rig: FakeRig) -> None:
    rig.health_broken = True

    async def go() -> None:
        for _ in range(5):
            await esp._read_capabilities()

    run(go())
    assert len([r for r in rig.requests if r[:2] == ("GET", "/health")]) == 1
    assert esp._caps is None                     # still unknown: Stop tries /stop first

    rig.health_broken = False
    esp._caps_retry_at = 0.0                     # the retry interval has passed
    run(esp._read_capabilities())
    assert model.rig_features["stop"] is True


def test_a_motor_calibration_on_a_firmware_without_a_lease_ends_its_run(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig,
) -> None:
    old = connect(monkeypatch, FakeRig(lease=False))

    async def go() -> None:
        await esp.fetch_state()
        await commands.dispatch("motor_calibrate", {"axis": "az"})
        assert esp._run_active and not esp.run_holds_lease
        old.motor_cal_active = False             # the firmware finished
        await esp.fetch_state()
        for _ in range(100):
            if not esp._run_active:
                break
            await asyncio.sleep(0.02)
        assert not esp._run_active
        await commands.dispatch("motor_calibrate", {"axis": "az"})   # a next run starts

    run(go())
    assert len(old.posts("/motor/calibrate")) == 2
    assert old.posts("/control/release") == []


# ── scan, motor calibration (the calibration run: test_calibration_run.py) ───────────────────────────


@pytest.fixture
def scan(monkeypatch: pytest.MonkeyPatch, rig: FakeRig) -> dict[str, Any]:
    """`scan_task.start_scan` with the camera and the storage stood in for;
    the sweep itself is what each test makes of `seen["sweep"]`."""
    seen: dict[str, Any] = {"opened": 0, "saved": 0}

    async def ready() -> None:
        return None

    async def new_active_scan(machine_captured: bool = False) -> dict[str, Any]:
        seen["opened"] += 1
        return {"scan_id": "scan-1", "total": 4}

    async def save_active_scan() -> dict[str, Any]:
        seen["saved"] += 1
        return {}

    async def set_torch(_on: bool) -> None:
        return None

    async def sweep(_scan_id: str, _plan: Any, film: Any = None) -> None:
        await seen["sweep"]()

    monkeypatch.setattr(camera_io, "require_ready", ready)
    monkeypatch.setattr(camera_io, "set_torch", set_torch)
    monkeypatch.setattr(scan_task, "new_active_scan", new_active_scan)
    monkeypatch.setattr(scan_task, "save_active_scan", save_active_scan)
    monkeypatch.setattr(scan_task, "_run_discrete", sweep)
    monkeypatch.setattr(model, "calibration_status", "none")
    return seen


def test_a_scan_holds_the_lease_for_its_whole_sweep(rig: FakeRig, scan: dict[str, Any]) -> None:
    async def sweep() -> None:
        assert model.scan_running and esp.run_holds_lease
        await esp.motors(True)

    scan["sweep"] = sweep

    async def go() -> None:
        assert (await commands.dispatch("start_scan", {}))["scan_id"] == "scan-1"
        await scan_task._scan_task

    run(go())
    assert [p for p, _, _ in rig.posts()] == ["/control/claim", "/motors", "/control/release"]
    assert owners(rig, "/motors") == [LEASE_OWNER]
    assert rig.holder is None and model.scan_running is False and scan["saved"] == 1


def test_a_failed_scan_still_releases(rig: FakeRig, scan: dict[str, Any]) -> None:
    async def sweep() -> None:
        raise RuntimeError("3 consecutive points failed")

    scan["sweep"] = sweep

    async def go() -> None:
        await commands.dispatch("start_scan", {})
        await scan_task._scan_task

    run(go())
    assert rig.bodies("/control/release") == [{"owner": LEASE_OWNER}] and rig.holder is None


def test_a_scan_is_refused_while_the_phone_drives(rig: FakeRig, scan: dict[str, Any]) -> None:
    rig.hold(PHONE)
    with pytest.raises(EspHeld, match="EasyScanner on Pixel"):
        run(commands.dispatch("start_scan", {}))
    # Refused before anything was opened or moved.
    assert scan["opened"] == 0 and model.scan_running is False
    assert [p for p, _, _ in rig.posts()] == ["/control/claim"]


def test_a_scan_that_cannot_be_opened_gives_the_lease_back(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig, scan: dict[str, Any],
) -> None:
    async def no_disk(machine_captured: bool = False) -> dict[str, Any]:
        raise RuntimeError("disk full")

    monkeypatch.setattr(scan_task, "new_active_scan", no_disk)
    with pytest.raises(commands.CommandError, match="disk full"):
        run(commands.dispatch("start_scan", {}))
    assert rig.holder is None and not esp.holds_lease


def test_a_scan_stops_when_the_rig_is_taken_over(rig: FakeRig, scan: dict[str, Any]) -> None:
    async def sweep() -> None:
        rig.hold(PHONE)
        await esp.fetch_state()        # the next state refresh shows the new holder
        assert scan_task._abort.is_set()

    scan["sweep"] = sweep

    async def go() -> None:
        await commands.dispatch("start_scan", {})
        await scan_task._scan_task

    run(go())
    assert rig.holder["owner"] == "phone-7f3a"


def test_a_scan_runs_on_a_firmware_without_a_lease(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig, scan: dict[str, Any],
) -> None:
    old = connect(monkeypatch, FakeRig(lease=False, stop=False, capabilities=False))

    async def sweep() -> None:
        await esp.motors(True)

    scan["sweep"] = sweep

    async def go() -> None:
        await commands.dispatch("start_scan", {})
        await scan_task._scan_task

    run(go())
    assert owners(old, "/motors") == [None] and scan["saved"] == 1


def test_a_motor_calibration_holds_the_lease_until_the_firmware_is_done(rig: FakeRig) -> None:
    async def go() -> None:
        await esp.fetch_state()
        ack = await commands.dispatch("motor_calibrate", {"axis": "az", "arm_removed": False})
        assert ack["task_id"] == 8
        # The command has returned; the run goes on in the firmware.
        for _ in range(4):
            await asyncio.sleep(0.03)
            assert esp.run_holds_lease and rig.holder["owner"] == LEASE_OWNER
        await commands.dispatch("motor_calibrate_cancel", {})
        await esp.fetch_state()                    # /state: no longer running
        for _ in range(100):
            if rig.holder is None:
                break
            await asyncio.sleep(0.02)

    run(go())
    assert owners(rig, "/motor/calibrate") == [LEASE_OWNER]
    assert owners(rig, "/motor/calibrate/cancel") == [LEASE_OWNER]
    assert rig.holder is None and not esp.holds_lease


def test_a_motor_calibration_that_is_refused_or_fails_holds_nothing(rig: FakeRig) -> None:
    rig.hold(PHONE)
    with pytest.raises(EspHeld):
        run(commands.dispatch("motor_calibrate", {"axis": "az"}))
    assert rig.posts("/motor/calibrate") == []

    rig.holder = None
    rig.down = True
    esp._POST_RETRY_BACKOFF_S, backoff = 0.0, esp._POST_RETRY_BACKOFF_S
    try:
        with pytest.raises(EspError):
            run(commands.dispatch("motor_calibrate", {"axis": "az"}))
    finally:
        esp._POST_RETRY_BACKOFF_S = backoff
    assert not esp.holds_lease and not esp.run_holds_lease


def test_release_control_is_refused_during_a_run(rig: FakeRig) -> None:
    async def go() -> None:
        async with esp.run_lease():
            with pytest.raises(commands.CommandError, match="stop the run"):
                await commands.dispatch("release_control", {})
            assert rig.holder["owner"] == LEASE_OWNER

    run(go())


# ── stop ─────────────────────────────────────────────────────────────────


def test_stop_uses_the_firmware_stop_and_passes_while_held(rig: FakeRig) -> None:
    rig.hold(PHONE)
    rig.spinning = {"az", "el"}
    out = run(commands.dispatch("stop", {}))
    assert out == {"status": "ok", "stopped": "all"}
    assert [p for p, _, _ in rig.posts()] == ["/stop"]
    assert rig.spinning == set() and rig.holder["owner"] == "phone-7f3a"
    assert scan_task._abort.is_set()     # and the server's own scan is told to stop


@pytest.mark.parametrize("capabilities", ["listed", "none", "unread"])
def test_stop_on_a_firmware_without_the_route(
    monkeypatch: pytest.MonkeyPatch, rig: FakeRig, capabilities: str,
) -> None:
    # A capability list without `stop`, or a firmware from before the list,
    # tells the proxy not to ask. While /health has not been read yet it asks
    # once, gets the 404, and falls back the same way.
    old = connect(monkeypatch, FakeRig(stop=False, capabilities=capabilities != "none"))

    async def go() -> dict[str, Any]:
        if capabilities != "unread":
            await hydrate()
        old.spinning = {"el"}
        old.motor_cal_active = True
        await esp.fetch_state()
        return await commands.dispatch("stop", {})

    out = run(go())
    assert out["stopped"] == ["spin", "motor calibration"] and "no /stop" in out["message"]
    # Only the axis reported spinning: a /spin/stop for an idle axis breaks a move.
    assert old.bodies("/spin/stop") == [{"axis": "el"}]
    assert old.bodies("/motor/calibrate/cancel") == [{}]
    assert len(old.posts("/stop")) == (1 if capabilities == "unread" else 0)

    old.requests.clear()
    old.spinning.clear()
    old.motor_cal_active = False
    run(esp.fetch_state())
    assert run(commands.dispatch("stop", {}))["stopped"] == []
    assert old.posts("/spin/stop") == [] and old.posts("/motor/calibrate/cancel") == []


def test_stop_reports_a_rig_it_cannot_reach(rig: FakeRig) -> None:
    rig.down = True
    with pytest.raises(EspError, match="/stop"):
        run(commands.dispatch("stop", {}))
