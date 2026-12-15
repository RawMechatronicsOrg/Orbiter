"""The scan loop lighting each photo itself: a photo under each of the rig's
LEDs and one with the line laser, against a fake rig and a fake camera —
switch, settle, shoot, off; off again when the shot fails, the scan is stopped
or its task is cancelled; what each capture records; and the export that
picks photos by light."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import camera_io
import commands
import esp_proxy
import scan_task
import sfm_export
import storage
from config import settings
from drive import axes_info
from esp_proxy import LEASE_OWNER, esp
from models import Capture, DiscretePlan, Manifest, MotionPlan, ScanPathPoint
from orbiter_model import model
from routes import scans as scans_route
from test_camera_node import BASE as PHONE_URL
from test_camera_node import FakePhone
from test_rig_control import PHONE, FakeRig, connect

ALL_LIT = ["photo", "photo_cross", "photo_parallel", "photo_neutral", "photo_laser"]


class Bench:
    """The fake rig and a fake camera on one timeline. A shot notes what the
    rig was lighting the scene with at the instant it was exposed — the fact
    the capture's metadata has to agree with."""

    def __init__(self, rig: FakeRig) -> None:
        self.rig = rig
        self.events: list[tuple[float, str]] = []
        #: index -> what `trigger_shot` does instead of exposing.
        self.fail: dict[int, Exception] = {}
        self.block: dict[int, asyncio.Event] = {}
        self.exposing = asyncio.Event()
        self.sent_meta: list[dict[str, Any]] = []
        post = rig.post

        def recorded(path: str, body: dict[str, Any], owner: str | None) -> httpx.Response:
            if path in ("/light", "/laser"):
                self.note(f"{path} {json.dumps(body, separators=(',', ':'))}")
            return post(path, body, owner)

        rig.post = recorded  # type: ignore[method-assign]

    def note(self, what: str) -> None:
        self.events.append((time.monotonic(), what))

    @property
    def log(self) -> list[str]:
        return [what for _, what in self.events]

    def when(self, what: str) -> float:
        return next(t for t, w in self.events if w == what)

    async def move(self, az: float, el: float) -> None:
        self.note(f"move {az:.0f}")

    async def trigger(self, shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
        index = meta["index"]
        self.sent_meta.append(meta)
        self.exposing.set()
        if index in self.block:
            await self.block[index].wait()
        if index in self.fail:
            self.note(f"shot {index} failed")
            raise self.fail[index]
        self.note(f"shot {index} light={self.rig.light} laser={self.rig.laser_on}")
        return {"id": shot_id, "state": "exposed"}


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    monkeypatch.setattr(settings, "scan_move_settle_s", 0.0)
    monkeypatch.setattr(settings, "scan_light_settle_s", 0.0)
    fake = Bench(connect(monkeypatch, FakeRig()))

    async def fetch(shot_id: str) -> tuple[bytes, dict[str, Any]]:
        return b"jpeg", {"id": shot_id, "verified": True, "deviations": [],
                         "profile_fingerprint": "abc123", "frame": {"iso": 100}}

    async def yes() -> bool:
        return True

    async def preset(_is_node: bool) -> str:
        return "native"

    async def nothing(*_args: Any) -> None:
        return None

    def save(scan_id: str, meta: Any, raw: bytes) -> tuple[str, None, None, None, int, int]:
        return f"cap-{meta.index}", None, None, None, 4032, 3024

    # One pose, so a timeline is one point's (the planner itself has its tests).
    monkeypatch.setattr(scan_task, "plan_scan_path", lambda *_a: [
        ScanPathPoint(index=0, az_deg=0.0, el_deg=0.0)])
    monkeypatch.setattr(scan_task, "esp_move", fake.move)
    monkeypatch.setattr(camera_io, "is_capture_node", yes)
    monkeypatch.setattr(camera_io, "capture_preset", preset)
    monkeypatch.setattr(camera_io, "trigger_shot", fake.trigger)
    monkeypatch.setattr(camera_io, "fetch_shot", fetch)
    monkeypatch.setattr(camera_io, "release_shot", nothing)
    monkeypatch.setattr(camera_io, "set_torch", nothing)
    monkeypatch.setattr(camera_io, "require_ready", nothing)
    monkeypatch.setattr(scan_task.storage, "save_capture_with_thumb", save)
    monkeypatch.setattr(scan_task, "_persist_capture_now", nothing)
    monkeypatch.setattr(scan_task, "_OP_BACKOFF_S", (0.0, 0.0))
    monkeypatch.setattr(esp, "_POST_RETRY_BACKOFF_S", 0.0)
    plan_before = model.motion_plan
    model.update(captures=[], scan_failed_points=[], scan_progress=0)
    scan_task._abort.clear()
    yield fake
    scan_task._abort.clear()
    model.update(
        light=None, laser=None, control=None, esp_online=False, runner=None,
        rig_features={"lights": None, "laser": False, "stop": False, "control_lease": False},
        scan_running=False, scan_action=None, captures=[], scan_failed_points=[],
        scan_progress=0, motor_cal=None, axes=axes_info(), motion_plan=plan_before)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def one_point(actions: list[str]) -> DiscretePlan:
    """A plan with these actions; the `bench` fixture makes it a single pose."""
    return DiscretePlan(el_start_deg=0, el_max_deg=0, el_steps=0, az_step_deg=360,
                        actions=actions)


async def sweep(plan: DiscretePlan) -> None:
    await esp._hydrate()          # the rig's state and capabilities are known
    await scan_task._run_discrete("scan", plan)


# ── the sequence ─────────────────────────────────────────────────────────


def test_each_action_switches_shoots_and_switches_off(bench: Bench) -> None:
    run(sweep(one_point(ALL_LIT)))
    assert bench.log == [
        # a plan that lights its own photos starts from a dark rig
        '/laser {"enabled":false}', '/light {"mode":"off"}',
        "move 0",
        # photo: the rig's lights are not touched
        "shot 0 light=off laser=False",
        '/light {"mode":"cross"}', "shot 1 light=cross laser=False", '/light {"mode":"off"}',
        '/light {"mode":"parallel"}', "shot 2 light=parallel laser=False",
        '/light {"mode":"off"}',
        '/light {"mode":"neutral"}', "shot 3 light=neutral laser=False",
        '/light {"mode":"off"}',
        # laser: lights off first, laser on, shot, laser off
        '/light {"mode":"off"}', '/laser {"enabled":true}',
        "shot 4 light=off laser=True", '/laser {"enabled":false}',
    ]
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)
    assert model.scan_action is None


def test_a_capture_records_what_lit_it(bench: Bench) -> None:
    run(sweep(one_point(ALL_LIT)))
    assert [(c["index"], c["action"], c["light"], c["laser"]) for c in model.captures] == [
        (0, "photo", "off", False),
        (1, "photo_cross", "cross", False),
        (2, "photo_parallel", "parallel", False),
        (3, "photo_neutral", "neutral", False),
        (4, "photo_laser", "off", True),
    ]
    # The phone's own shot record is told the same.
    assert [(m["action"], m["light"], m["laser"]) for m in bench.sent_meta] == [
        ("photo", "off", False), ("photo_cross", "cross", False),
        ("photo_parallel", "parallel", False), ("photo_neutral", "neutral", False),
        ("photo_laser", "off", True)]
    # …and every capture still validates as a manifest entry.
    for c in model.captures:
        Capture.model_validate(c)


def test_only_the_laser_still_goes_to_the_live_cloud(
        bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    offered: list[tuple[int, float, float, bytes]] = []
    monkeypatch.setattr(scan_task.cloud, "offer", lambda *a: offered.append(a))
    run(sweep(one_point(ALL_LIT)))
    # The angles the encoders gave as it was exposed, as its capture records.
    laser = model.captures[4]
    assert offered == [(4, laser["az_deg"], laser["el_deg"], b"jpeg", laser["planned_el_deg"])]


def test_a_plain_photo_leaves_the_operators_light_alone(bench: Bench) -> None:
    bench.rig.light = "neutral"          # switched on by hand before the scan
    run(sweep(one_point(["photo"])))
    assert bench.log == ["move 0", "shot 0 light=neutral laser=False"]
    assert bench.rig.light == "neutral" and model.captures[0]["light"] == "neutral"


def test_the_ui_is_told_which_action_is_under_way(bench: Bench) -> None:
    seen: list[Any] = []

    def watch(patch: dict[str, Any]) -> None:
        if "scan_action" in patch:
            seen.append(patch["scan_action"])

    model._subscribers.append(watch)
    try:
        run(sweep(one_point(["photo", "photo_cross", "photo_laser"])))
    finally:
        model._subscribers.remove(watch)
    assert seen == ["photo", None, "photo_cross", None, "photo_laser", None]


def test_the_settle_times_are_waited(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "scan_move_settle_s", 0.12)
    monkeypatch.setattr(settings, "scan_light_settle_s", 0.08)
    run(sweep(one_point(["photo", "photo_cross", "photo_laser"])))
    moved = bench.when("move 0")
    assert bench.when("shot 0 light=off laser=False") - moved >= 0.11
    assert (bench.when("shot 1 light=cross laser=False")
            - bench.when('/light {"mode":"cross"}')) >= 0.07
    assert (bench.when("shot 2 light=off laser=True")
            - bench.when('/laser {"enabled":true}')) >= 0.07


def test_the_default_settle_after_a_move_is_the_calibrations() -> None:
    import calibration
    from config import Settings

    fields = Settings.model_fields       # the defaults, whatever .env says
    assert fields["scan_move_settle_s"].default == calibration._SETTLE_S == 0.8
    assert 0.0 < fields["scan_light_settle_s"].default <= 1.0


# ── never left on ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("action", "on"), [
    ("photo_cross", '/light {"mode":"cross"}'),
    ("photo_laser", '/laser {"enabled":true}'),
])
def test_a_failed_shot_switches_off_again(bench: Bench, action: str, on: str) -> None:
    bench.fail[0] = camera_io.ShotError("the camera fell over")
    run(sweep(one_point([action, "photo"])))
    off = '/light {"mode":"off"}' if action == "photo_cross" else '/laser {"enabled":false}'
    # After the dark start, each of the three attempts switched on, failed,
    # and switched off again.
    log = [e for e in bench.log if e in (on, off, "shot 0 failed")]
    assert log == [off] + [on, "shot 0 failed", off] * 3
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)
    assert [f["stage"] for f in model.scan_failed_points] == [action]
    assert model.captures == []          # the point failed: its other action is skipped


@pytest.mark.parametrize("action", ["photo_cross", "photo_laser"])
def test_a_cancelled_scan_switches_off(bench: Bench, action: str) -> None:
    bench.block[0] = asyncio.Event()     # the camera never answers

    async def go() -> None:
        task = asyncio.create_task(sweep(one_point([action])))
        await asyncio.wait_for(bench.exposing.wait(), 5)
        lit = bench.rig.light == "cross" if action == "photo_cross" else bench.rig.laser_on
        assert lit
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(go())
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)
    assert model.scan_action is None


def test_a_stopped_scan_switches_off_and_takes_no_more(bench: Bench) -> None:
    bench.block[0] = asyncio.Event()

    async def go() -> None:
        task = asyncio.create_task(sweep(one_point(["photo_cross", "photo_laser"])))
        await asyncio.wait_for(bench.exposing.wait(), 5)
        scan_task.stop_scan()            # Stop, while the cross photo is being taken
        bench.block[0].set()
        await task

    run(go())
    assert bench.log == ['/laser {"enabled":false}', '/light {"mode":"off"}',
                         "move 0", '/light {"mode":"cross"}',
                         "shot 0 light=cross laser=False", '/light {"mode":"off"}']
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)


def test_stop_during_a_retry_pause_does_not_light_up_again(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first laser shot fails; the operator presses Stop while the loop
    waits to retry. The laser must not come on for a second attempt."""
    monkeypatch.setattr(scan_task, "_OP_BACKOFF_S", (0.15, 0.15))
    bench.fail[0] = camera_io.ShotError("the camera fell over")

    async def go() -> None:
        task = asyncio.create_task(sweep(one_point(["photo_laser"])))
        await asyncio.wait_for(bench.exposing.wait(), 5)
        await asyncio.sleep(0.05)            # inside the pause before attempt 2
        assert "shot 0 failed" in bench.log
        scan_task.stop_scan()
        del bench.fail[0]                    # a second attempt would succeed
        await task

    run(go())
    assert bench.log.count('/laser {"enabled":true}') == 1
    assert not any(e.startswith("shot 0 light") for e in bench.log)
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)


def test_shutting_the_server_down_mid_scan_leaves_the_rig_dark(
    bench: Bench, start: dict[str, int],
) -> None:
    """What the app's lifespan does on the way out: the scan is ended first,
    while the rig link is up, then the proxy is shut down."""
    bench.block[0] = asyncio.Event()         # the cross photo is being taken

    async def go() -> None:
        await esp._hydrate()
        await commands.dispatch("start_scan", plan_with(["photo_cross", "photo_laser"]))
        await asyncio.wait_for(bench.exposing.wait(), 5)
        assert bench.rig.light == "cross" and bench.rig.holder["owner"] == LEASE_OWNER
        await scan_task.shutdown()
        assert scan_task._scan_task.done()
        await esp.stop()

    run(go())
    rig = bench.rig
    assert (rig.light, rig.laser_on) == ("off", False)
    assert rig.holder is None and rig.posts("/stop") == []
    assert model.scan_running is False and model.scan_action is None


def test_the_app_shuts_a_scan_down_before_the_rig_link() -> None:
    import inspect

    import app as server_app

    teardown = inspect.getsource(server_app.lifespan).split("finally:")[1]
    assert "scan_task.shutdown()" in teardown
    assert teardown.index("scan_task.shutdown()") < teardown.index("esp.stop()")


# ── a known, dark start ──────────────────────────────────────────────────


def test_a_laser_left_on_by_hand_is_not_in_the_lit_photos(bench: Bench) -> None:
    bench.rig.laser_on = True                # switched on by hand before the scan
    bench.rig.light = "neutral"
    run(sweep(one_point(["photo", "photo_cross"])))
    assert bench.log == [
        '/laser {"enabled":false}', '/light {"mode":"off"}', "move 0",
        # also the plain photo: dark from the first pose on, not only after
        # the first lit action has switched the light off.
        "shot 0 light=off laser=False",
        '/light {"mode":"cross"}', "shot 1 light=cross laser=False", '/light {"mode":"off"}',
    ]
    assert [(c["light"], c["laser"]) for c in model.captures] == [
        ("off", False), ("cross", False)]
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)


def test_a_laser_that_comes_on_mid_scan_is_switched_off_for_a_lit_photo(bench: Bench) -> None:
    async def go() -> None:
        await esp._hydrate()
        bench.rig.laser_on = True            # by another client, on a rig without a lease
        await esp.fetch_state()
        await scan_task._take_with_action("scan", 0, 0.0, 0.0, "photo_cross", "shot-0")

    run(go())
    assert bench.log == ['/laser {"enabled":false}', '/light {"mode":"cross"}',
                         "shot 0 light=cross laser=False", '/light {"mode":"off"}']


def test_what_lit_the_photo_is_recorded_even_when_state_does_not_say(
    monkeypatch: pytest.MonkeyPatch, bench: Bench,
) -> None:
    """A firmware that lists the lights in /health but does not report them
    in /state: the capture records what the action switched on, not the
    `None` the next /state refresh leaves in the model."""
    quiet = FakeRig()
    quiet.state_reports_outputs = False
    Bench.__init__(bench, connect(monkeypatch, quiet))

    async def go() -> None:
        await esp._hydrate()
        assert model.light is None and model.rig_features["lights"]
        original = bench.trigger

        async def trigger(shot_id: str, meta: dict[str, Any]) -> dict[str, Any]:
            await esp.fetch_state()          # a refresh lands just before the shot
            return await original(shot_id, meta)

        monkeypatch.setattr(camera_io, "trigger_shot", trigger)
        await scan_task._run_discrete("scan", one_point(["photo_cross", "photo_laser"]))

    run(go())
    assert [(c["action"], c["light"], c["laser"]) for c in model.captures] == [
        ("photo_cross", "cross", False), ("photo_laser", "off", True)]


def test_a_light_that_cannot_be_switched_off_is_reported_not_raised(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    said: list[tuple[str, str]] = []
    monkeypatch.setattr(scan_task, "_ui_log", lambda level, msg: said.append((level, msg)))
    bench.rig.down = True
    run(scan_task._rig_outputs_off(light=True, laser=True))
    assert [level for level, _ in said] == ["E", "E"]
    assert "the laser" in said[0][1] and "may still be ON" in said[0][1]
    assert "the light" in said[1][1]


def test_the_end_of_a_run_switches_off_what_the_plan_used(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def nothing(*_args: Any, **_kw: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(scan_task, "save_active_scan", nothing)

    async def crash(_scan_id: str, _plan: Any, film: Any = None) -> None:
        # The sweep dies between a switch-on and its switch-off (it cannot,
        # the `finally` is there — this is the second line of defence).
        bench.rig.light, bench.rig.laser_on = "cross", True
        raise RuntimeError("boom")

    monkeypatch.setattr(scan_task, "_run_discrete", crash)
    run(scan_task._run_motion_plan("scan", MotionPlan(discrete=one_point(ALL_LIT))))
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)

    # A plan without lit actions leaves the operator's light as it is.
    bench.rig.light = "neutral"
    monkeypatch.setattr(scan_task, "_run_discrete", nothing)
    run(scan_task._run_motion_plan("scan", MotionPlan(discrete=one_point(["photo"]))))
    assert bench.rig.light == "neutral"


# ── refused up front ─────────────────────────────────────────────────────


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch, bench: Bench) -> dict[str, int]:
    """`start_scan` with the storage stood in for; counts scans opened."""
    seen = {"opened": 0}

    async def new_active_scan(machine_captured: bool = False) -> dict[str, Any]:
        seen["opened"] += 1
        return {"scan_id": "scan-1", "total": 1}

    async def saved() -> dict[str, Any]:
        return {}

    monkeypatch.setattr(scan_task, "new_active_scan", new_active_scan)
    monkeypatch.setattr(scan_task, "save_active_scan", saved)
    monkeypatch.setattr(model, "calibration_status", "none")
    return seen


def plan_with(actions: list[str]) -> dict[str, Any]:
    return {"motion_plan": {"discrete": one_point(actions).model_dump()}}


@pytest.mark.parametrize(("rig_kwargs", "actions", "says"), [
    ({"lights": False, "laser": False, "capabilities": False},
     ["photo", "photo_cross"], "reports no lights"),
    ({"lights": False}, ["photo_parallel", "photo_neutral"], "neutral and parallel light"),
    ({"laser": False}, ["photo_cross", "photo_laser"], "no laser output"),
])
def test_a_plan_the_rig_cannot_light_is_refused_before_anything_moves(
    monkeypatch: pytest.MonkeyPatch, bench: Bench, start: dict[str, int],
    rig_kwargs: dict[str, bool], actions: list[str], says: str,
) -> None:
    old = connect(monkeypatch, FakeRig(**rig_kwargs))

    async def go() -> None:
        await esp._hydrate()
        with pytest.raises(commands.CommandError, match=says):
            await commands.dispatch("start_scan", plan_with(actions))

    run(go())
    assert start["opened"] == 0 and bench.log == [] and old.posts() == []
    assert model.scan_running is False


def test_a_rig_that_is_not_connected_is_not_called_a_rig_without_lights(
    bench: Bench, start: dict[str, int],
) -> None:
    model.update(esp_online=False)
    with pytest.raises(commands.CommandError, match="not connected"):
        run(commands.dispatch("start_scan", plan_with(["photo_cross"])))
    assert start["opened"] == 0


def test_a_rig_that_lists_other_lights(bench: Bench, start: dict[str, int]) -> None:
    model.update(esp_online=True,
                 rig_features={**model.rig_features, "lights": ["off", "cross"]})
    with pytest.raises(commands.CommandError, match="reports only off, cross"):
        run(commands.dispatch("start_scan", plan_with(["photo_cross", "photo_neutral"])))
    assert start["opened"] == 0


def test_the_plain_actions_need_no_lights(
    monkeypatch: pytest.MonkeyPatch, bench: Bench, start: dict[str, int],
) -> None:
    old = connect(monkeypatch, FakeRig(lease=False, lights=False, laser=False,
                                       stop=False, capabilities=False))

    async def go() -> None:
        await esp._hydrate()
        await commands.dispatch("start_scan", plan_with(["photo", "photo_flash"]))
        await scan_task._scan_task

    run(go())
    assert start["opened"] == 1 and [c["action"] for c in model.captures] == [
        "photo", "photo_flash"]
    # No light on this firmware: the capture says so, and nothing was asked of it.
    assert [(c["light"], c["laser"]) for c in model.captures] == [(None, None)] * 2
    assert old.posts("/light") == [] and old.posts("/laser") == []


def test_the_light_and_laser_calls_of_a_run_carry_the_lease_owner(
    bench: Bench, start: dict[str, int],
) -> None:
    async def go() -> None:
        await esp._hydrate()
        await commands.dispatch("start_scan", plan_with(ALL_LIT))
        await scan_task._scan_task

    run(go())
    rig = bench.rig
    lights, lasers = rig.posts("/light"), rig.posts("/laser")
    assert len(lights) >= 7 and len(lasers) >= 2
    assert {owner for _, _, owner in lights + lasers} == {LEASE_OWNER}
    assert rig.holder is None and (rig.light, rig.laser_on) == ("off", False)
    assert [c["light"] for c in model.captures] == ["off", "cross", "parallel", "neutral", "off"]


def test_a_rig_taken_over_mid_scan_ends_dark(bench: Bench, start: dict[str, int]) -> None:
    """The phone takes the rig while the cross photo is being taken. The scan
    stops; switching off is something the firmware takes from anyone."""
    bench.block[0] = asyncio.Event()

    async def go() -> None:
        await esp._hydrate()
        await commands.dispatch("start_scan", plan_with(["photo_cross", "photo_laser"]))
        await asyncio.wait_for(bench.exposing.wait(), 5)
        bench.rig.hold(PHONE)
        await esp.fetch_state()              # the server sees the new holder
        bench.block[0].set()
        await scan_task._scan_task

    run(go())
    assert scan_task._abort.is_set()
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)
    # The laser was only ever switched off: at the dark start as the lease
    # owner, and at the end without it — which the firmware takes from anyone.
    assert bench.rig.posts("/laser") == [("/laser", {"enabled": False}, LEASE_OWNER),
                                         ("/laser", {"enabled": False}, None)]
    assert bench.rig.holder["owner"] == "phone-7f3a"


# ── manifests, old and new ───────────────────────────────────────────────


def old_capture(index: int, **extra: Any) -> dict[str, Any]:
    """A capture as a manifest from before these fields has it."""
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {
        "index": index, "az_deg": 20.0 * index, "el_deg": 10.0,
        "camera_xyz_mm": {"x": 300.0, "y": 0.0, "z": 50.0}, "look_at_xyz_mm": zero,
        "optical_axis_unit": {"x": -1.0, "y": 0.0, "z": 0.0},
        "camera_quat": [0.0, 0.0, 0.0, 1.0], "quat_frame": "stored",
        "timestamp": "2026-10-01T10:00:00+00:00", "action": "photo",
        "capture_id": f"cap-{index}", "thumb_url": f"/captures/cap-{index}/thumb",
        "full_url": f"/captures/cap-{index}/full", "meta_url": f"/captures/cap-{index}/meta",
        "stored_width": 4032, "stored_height": 3024,
        **extra,
    }


def manifest_dict(captures: list[dict[str, Any]], scan_id: str = "scan-a") -> dict[str, Any]:
    return {
        "scan_id": scan_id, "created": "2026-10-01T10:00:00+00:00",
        "geometry": {"arm_radius_mm": 300.0, "camera_offset_mm": 80.0, "base_height_mm": 45.0},
        "encoder_zero": {"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 138.3},
        "captures": captures,
        "motion_plan": {"mode": "discrete", "discrete": {"actions": ["photo", "photo_flash"]}},
    }


def test_an_old_manifest_still_loads() -> None:
    manifest = Manifest.model_validate(manifest_dict([old_capture(0), old_capture(1)]))
    assert [(c.light, c.laser) for c in manifest.captures] == [(None, None)] * 2
    # Written back, the new fields are there and say "not recorded".
    again = Manifest.model_validate(json.loads(manifest.model_dump_json()))
    assert again == manifest and again.captures[0].light is None


def test_plans_old_and_new_validate() -> None:
    assert MotionPlan.model_validate(
        {"discrete": {"actions": ["photo", "photo_flash"]}}).discrete.actions == [
            "photo", "photo_flash"]
    assert MotionPlan.model_validate({"discrete": {"actions": ALL_LIT}}).discrete.actions == ALL_LIT
    with pytest.raises(ValueError):
        MotionPlan.model_validate({"discrete": {"actions": ["photo_uv"]}})


def test_the_capture_meta_file_says_what_lit_the_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image

    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    (tmp_path / "scans" / "scan-a").mkdir(parents=True)
    out = Path(tmp_path / "frame.jpg")
    Image.new("RGB", (64, 48), (120, 80, 40)).save(out, "JPEG")
    base = {k: v for k, v in old_capture(0).items()
            if k not in ("capture_id", "thumb_url", "full_url", "meta_url")}
    from models import CaptureMeta

    lit = CaptureMeta.model_validate({**base, "action": "photo_cross",
                                      "light": "cross", "laser": False})
    cap_id, *_ = storage.save_capture_with_thumb("scan-a", lit, out.read_bytes())
    meta = json.loads((tmp_path / "captures" / cap_id / "meta.json").read_text("utf-8"))
    assert (meta["action"], meta["light"], meta["laser"]) == ("photo_cross", "cross", False)

    unlit = CaptureMeta.model_validate(base)      # a firmware without lights
    cap_id, *_ = storage.save_capture_with_thumb("scan-a", unlit, out.read_bytes())
    meta = json.loads((tmp_path / "captures" / cap_id / "meta.json").read_text("utf-8"))
    assert "light" not in meta and "laser" not in meta


# ── export by light ──────────────────────────────────────────────────────


@pytest.fixture
def stored_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A stored scan of two poses, each shot plain, under the three lights and
    with the laser; plus one capture from before the fields existed."""
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    captures = []
    lit = [("photo", "off", False), ("photo_cross", "cross", False),
           ("photo_parallel", "parallel", False), ("photo_neutral", "neutral", False),
           ("photo_laser", "off", True)]
    for pose in range(2):
        for k, (action, light, laser) in enumerate(lit):
            index = pose * len(lit) + k
            captures.append(old_capture(index, az_deg=90.0 * pose, action=action,
                                        light=light, laser=laser))
    captures.append(old_capture(10, az_deg=200.0))        # no light recorded
    captures.append(old_capture(11, az_deg=220.0, action="photo_flash",
                                light="off", laser=False))  # lit by the phone's torch
    for c in captures:
        pool = tmp_path / "captures" / c["capture_id"]
        pool.mkdir(parents=True)
        (pool / "original.jpg").write_bytes(b"\xff\xd8" + c["capture_id"].encode())
    storage._atomic_write_json(tmp_path / "scans" / "scan-a" / "manifest.json",
                               manifest_dict(captures))
    return "scan-a"


def test_the_priors_carry_what_lit_each_photo(stored_scan: str) -> None:
    priors = sfm_export.build_sfm_priors(stored_scan)
    assert len(priors["images"]) == 12 and "selection" not in priors
    assert [(i["action"], i["light"], i["laser"]) for i in priors["images"][:5]] == [
        ("photo", "off", False), ("photo_cross", "cross", False),
        ("photo_parallel", "parallel", False), ("photo_neutral", "neutral", False),
        ("photo_laser", "off", True)]
    assert (priors["images"][10]["light"], priors["images"][10]["laser"]) == (None, None)


def test_the_priors_can_pick_one_light(stored_scan: str) -> None:
    priors = sfm_export.build_sfm_priors(stored_scan, light="cross")
    assert [i["light"] for i in priors["images"]] == ["cross", "cross"]
    assert [i["az_deg"] for i in priors["images"]] == [0.0, 90.0]
    assert priors["selection"] == {"light": "cross", "images": 2, "of": 12}
    assert priors["rig"]["sensors"][0]["images"] == 2      # the rig is built from them only

    # "off" is the unlit photos — never the laser ones, which are also
    # light=off, nor the ones the phone's own torch lit.
    off = sfm_export.build_sfm_priors(stored_scan, light="off")
    assert [(i["action"], i["laser"]) for i in off["images"]] == [("photo", False)] * 2

    with pytest.raises(ValueError, match="no photos taken under the 'uv' light"):
        sfm_export.build_sfm_priors(stored_scan, light="uv")


def test_the_export_route_stages_only_the_selected_photos(
    stored_scan: str, tmp_path: Path,
) -> None:
    app = FastAPI()
    app.include_router(scans_route.router)
    client = TestClient(app)
    photos = tmp_path / "scans" / stored_scan / "photos"

    r = client.post(f"/scans/{stored_scan}/sfm_priors")
    assert r.status_code == 200 and r.json()["light"] is None
    assert r.json()["photos_ready"] == 12 and len(list(photos.iterdir())) == 12
    assert r.json()["warning"] is None

    r = client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "parallel"})
    assert r.status_code == 200
    assert (r.json()["light"], r.json()["photos_ready"]) == ("parallel", 2)
    # COLMAP reads every file in photos/: only the selection may be there.
    staged = sorted(p.name for p in photos.iterdir())
    priors = json.loads((tmp_path / "scans" / stored_scan / "sfm_priors.json").read_text("utf-8"))
    assert staged == sorted(i["file"].removeprefix("photos/") for i in priors["images"])
    assert len(staged) == 2
    # The originals are still in the pool.
    assert len(list((tmp_path / "captures").iterdir())) == 12
    assert r.json()["warning"] is None          # no COLMAP workspace yet

    # A light nothing was shot under: refused, and what is staged stays.
    r = client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "uv"})
    assert r.status_code == 400 and "no photos" in r.json()["detail"]
    assert sorted(p.name for p in photos.iterdir()) == staged
    assert client.post(f"/scans/{stored_scan}/sfm_priors",
                       params={"light": "../x"}).status_code == 422

    # A COLMAP workspace from the earlier selection would not notice a new one.
    (tmp_path / "scans" / stored_scan / "colmap").mkdir()
    r = client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "parallel"})
    assert r.json()["warning"] is None          # the same selection again
    r = client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "cross"})
    assert "colmap/ workspace" in r.json()["warning"]

    # Without a light everything is staged again.
    r = client.post(f"/scans/{stored_scan}/sfm_priors")
    assert r.json()["photos_ready"] == 12 and "colmap/" in r.json()["warning"]
    assert len(list(photos.iterdir())) == 12


def test_a_staged_photo_whose_original_is_gone_is_not_deleted(
    stored_scan: str, tmp_path: Path,
) -> None:
    storage.materialize_scan_photos(stored_scan)
    photos = tmp_path / "scans" / stored_scan / "photos"
    assert len(list(photos.iterdir())) == 12
    # The pool lost capture 0's original: the staged file is the last copy.
    (tmp_path / "captures" / "cap-0" / "original.jpg").unlink()
    storage.materialize_scan_photos(stored_scan, sfm_export.under_light("cross"))
    left = sorted(p.name for p in photos.iterdir())
    assert len(left) == 3 and any(name.startswith("000_") for name in left)


def test_a_failed_staging_leaves_the_priors_as_they_were(
    stored_scan: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = FastAPI()
    app.include_router(scans_route.router)
    client = TestClient(app)
    client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "cross"})
    priors_file = tmp_path / "scans" / stored_scan / "sfm_priors.json"
    before = priors_file.read_bytes()

    def in_use(*_a: Any, **_kw: Any) -> None:
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(storage, "materialize_scan_photos", in_use)
    r = client.post(f"/scans/{stored_scan}/sfm_priors", params={"light": "neutral"})
    assert r.status_code == 409 and "left as it was" in r.json()["detail"]
    assert priors_file.read_bytes() == before


# ── the phone on the arm as the camera ───────────────────────────────────


def test_a_capture_node_with_extra_fields_is_still_a_capture_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EasyScanner's capture service answers like CameraStreamer, plus a
    `vendor` in /status and keys of its own in the shot record."""
    phone = FakePhone()
    plain = phone.handler

    def handler(request: httpx.Request) -> httpx.Response:
        resp = plain(request)
        if resp.status_code < 300 and resp.headers.get("content-type", "").startswith(
                "application/json"):
            body = resp.json()
            if isinstance(body, dict):
                body.update(vendor="easyscanner", rig={"light": "cross", "laser": False},
                            extra=[1, 2, 3])
                if isinstance(body.get("frame"), dict):
                    body["frame"]["lens"] = "main"
                return httpx.Response(resp.status_code, json=body)
        return resp

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(camera_io, "_client", lambda: httpx.AsyncClient(transport=transport))
    monkeypatch.setattr(camera_io, "_PHOTO_BACKOFF_S", 0.0)
    camera_io._node_cache.clear()
    camera_io._caps_cache.clear()
    previous = model.camera_url, model.camera_preset
    model.update(camera_url=PHONE_URL, camera_preset="native")
    try:
        async def go() -> None:
            assert await camera_io.is_capture_node() is True
            await camera_io.require_ready()
            await camera_io.trigger_shot("s-1", {"index": 0, "light": "cross", "laser": False})
            jpeg, record = await camera_io.fetch_shot("s-1")
            assert jpeg.startswith(b"\xff\xd8")
            summary = camera_io.shot_summary(record)
            # Only what the server keeps; the extra keys are not carried along.
            assert summary["id"] == "s-1" and summary["verified"] is True
            assert "vendor" not in summary and "rig" not in summary
            await camera_io.release_shot("s-1")

        run(go())
        assert phone.shots == {}
    finally:
        model.update(camera_url=previous[0], camera_preset=previous[1],
                     camera_kind="none", camera_node=None, camera_quarter_turns=0)
        camera_io._node_cache.clear()
        camera_io._caps_cache.clear()
