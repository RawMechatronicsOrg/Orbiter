"""The photograph of the tiles a scan starts with (camera_seat.py): how the
camera sits on the arm today, taken up in the scan's poses, its manifest, its
live cloud and its export — and what the scan does when the photograph is no
good, or shows another rig than the calibration's.

A fake rig and a fake camera that renders the platform as a known synthetic
machine shows it; between the calibration and the scan the camera is moved on
the arm."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import calibration
import camera_io
import camera_seat
import commands
import scan_task
import sfm_export
import storage
from config import settings
from esp_proxy import esp
from geom.rig import scan_extrinsic
from geom.scan_path import plan_scan_path
from geom.transforms import RX180, quat_to_matrix
from markermap import core as mm
from markermap import synth
from models import DiscretePlan, SweepPlan
from orbiter_model import model
from test_calibration_run import CAMERA, SIZE, ZEROS, Bench, run, set_up, tear_down, until
from test_rig_control import PHONE

#: How the camera has moved on the arm since the calibration, in its own
#: frame: what the head of the bench rig did in an evening.
MOVED = (np.radians([0.5, -0.4, 0.3]), np.array([1.5, -2.0, 1.0]))
#: …and what no head does by itself: the arm was rebuilt.
FAR = (np.radians([0.0, 4.0, 0.0]), np.array([0.0, 25.0, 0.0]))

#: A short scan whose rings lie round 40 degrees, and its number of stops.
PLAN = DiscretePlan(el_start_deg=20.0, el_max_deg=60.0, el_steps=1, az_step_deg=180.0,
                    actions=["photo"])
STOPS = len(plan_scan_path(PLAN.el_start_deg, PLAN.el_max_deg, PLAN.el_steps, PLAN.az_step_deg))


def move_camera(bench: Bench, turn: np.ndarray, shift: np.ndarray) -> None:
    """The camera sits differently on the true machine's arm."""
    R, t = mm._mul((mm._exp(bench.truth["X_r"]), bench.truth["X_t"]), (mm._exp(turn), shift))
    bench.truth = {**bench.truth, "X_r": mm._log(R), "X_t": t}


def true_world_from_camera(bench: Bench, az: float, el: float) -> np.ndarray:
    R, t = synth.rig_camera_at(bench.truth, az, el)
    return np.block([[R.T, (-R.T @ t)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])


def calibrated_model(bench: Bench) -> mm.RigModel:
    """The calibration of the machine as it stands now, exactly."""
    truth, ref = bench.truth, next(iter(bench.world))
    R, t = bench.world[ref]
    return mm.RigModel(
        calib_extrinsic={"rvec": truth["X_r"].tolist(), "t": truth["X_t"].tolist()},
        calib_map_world={"rvec": mm._log(R).tolist(), "t": t.tolist()},
        turntable_axis=(truth["cx"], 0.0),
        rocker_correction={"rvec": [truth["rx"], 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        el_encoder_scale=truth["k"],
        camera_fx=CAMERA.fx, camera_fy=CAMERA.fy, camera_cx=CAMERA.cx, camera_cy=CAMERA.cy,
        camera_distortion=list(CAMERA.dist))


def tile_map(bench: Bench) -> mm.MarkerMap:
    ref = next(iter(bench.world))
    home = mm._inv(*bench.world[ref])
    return mm.MarkerMap(spec=bench.spec, frame=f"tile:{ref}",
                        poses={k: mm._mul(home, pose) for k, pose in bench.world.items()})


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    """The rig calibrated, and the scan's camera and waits stood in for. The
    scans and captures are real files under `tmp_path`."""
    made = set_up(monkeypatch, tmp_path)
    made.said = []

    async def no() -> bool:
        return False

    async def preset(_is_node: bool) -> str:
        return "native"

    async def webcam() -> bytes:
        return (await made.photo())[0]

    async def nothing(*_a: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr(camera_io, "is_capture_node", no)
    monkeypatch.setattr(camera_io, "capture_preset", preset)
    monkeypatch.setattr(camera_io, "fetch_webcam_photo", webcam)
    monkeypatch.setattr(camera_io, "set_torch", nothing)
    monkeypatch.setattr(settings, "scan_move_settle_s", 0.0)
    monkeypatch.setattr(settings, "scan_light_settle_s", 0.0)
    monkeypatch.setattr(scan_task, "_OP_BACKOFF_S", (0.0, 0.0))
    monkeypatch.setattr(scan_task, "_ui_log", lambda level, msg: made.said.append((level, msg)))
    calibration.apply(SimpleNamespace(model=calibrated_model(made), map=tile_map(made)),
                      {"when": "T1", "camera": {"image_size": list(SIZE)}}, dict(ZEROS), None)
    assert model.calibration_status == "current"
    plan_before = model.motion_plan
    yield made
    tear_down()
    model.update(motion_plan=plan_before, captures=[], current_scan_id=None,
                 machine_captured=False, scan_camera_seat=None, scan_failed_points=[],
                 scan_running=False, scan_progress=0, scan_total=0, scan_dirty=False)


def scan(bench: Bench, actions: tuple[str, ...] = ("photo",), sweep: SweepPlan | None = None,
         meanwhile: Any = None) -> dict[str, Any]:
    """Run a scan of `PLAN` to its end, with `meanwhile` beside it; its
    manifest as written."""
    plan = PLAN.model_copy(update={"actions": list(actions), "sweep": sweep})

    async def go() -> str:
        await esp._hydrate()
        started = await commands.dispatch(
            "start_scan", {"motion_plan": {"discrete": plan.model_dump()}})
        if meanwhile is not None:
            await meanwhile()
        # Waited for, not awaited: a run ended by a shutdown ends cancelled.
        await asyncio.wait([scan_task._scan_task])
        return started["scan_id"]

    scan_id = run(go())
    return json.loads((settings.scans_dir / scan_id / "manifest.json").read_text("utf-8"))


def did(bench: Bench) -> list[str]:
    """What the rig and the camera did, without who held the rig."""
    return [e.split(" holder")[0] for e in bench.events if not e.startswith(("/control", "/stop"))]


def worst_position_error(bench: Bench, manifest: dict[str, Any]) -> float:
    """The captures' camera positions against the true machine's, mm."""
    assert manifest["captures"]
    return max(float(np.linalg.norm(
        np.array([c["camera_xyz_mm"][k] for k in "xyz"])
        - true_world_from_camera(bench, c["az_deg"], c["el_deg"])[:3, 3]))
        for c in manifest["captures"])


# ── the mount from one photograph ────────────────────────────────────────


def test_one_photograph_gives_the_moved_mount(bench: Bench) -> None:
    """Exactly, from an exact pose: at the photograph, and so everywhere the
    arm goes — on an arm whose correction is not nothing, too."""
    bench.truth["arm"] = lambda el: np.array(
        [*np.radians([0.01 * el, 0.2, -0.004 * el]), 0.5, 0.02 * el, -0.3])
    rings = [15.0, 40.0, 65.0]
    table = [bench.truth["arm"](el) for el in rings]
    rig = dataclasses.replace(calibrated_model(bench), arm_correction={
        "el_deg": rings, "rot_deg": [np.degrees(row[:3]).tolist() for row in table],
        "shift_mm": [row[3:].tolist() for row in table]})
    Rz, tz = bench.world[next(iter(bench.world))]

    def camera_from_map(az: float, el: float) -> tuple[np.ndarray, np.ndarray]:
        return mm._mul(synth.rig_camera_at(bench.truth, az, el), (Rz, tz))

    mount, moved_mm, moved_deg = rig.seat(100.0, 40.0, *camera_from_map(100.0, 40.0))
    assert moved_mm == pytest.approx(0.0, abs=1e-6) and moved_deg == pytest.approx(0.0, abs=1e-5)
    assert np.allclose(mount["t"], rig.calib_extrinsic["t"], atol=1e-6)

    move_camera(bench, *MOVED)
    mount, moved_mm, moved_deg = rig.seat(100.0, 40.0, *camera_from_map(100.0, 40.0))
    assert moved_mm == pytest.approx(np.linalg.norm(MOVED[1]), abs=1e-6)
    assert moved_deg == pytest.approx(math.degrees(np.linalg.norm(MOVED[0])), abs=1e-5)
    today = dataclasses.replace(rig, calib_extrinsic=mount)
    for az, el in ((0.0, 15.0), (250.0, 65.0), (100.0, 40.0)):
        assert np.allclose(today.world_from_camera(az, el),
                           true_world_from_camera(bench, az, el), atol=1e-6)


def test_the_photograph_is_taken_between_the_rings() -> None:
    assert camera_seat.elevation([20.0, 40.0, 60.0]) == 40.0
    assert camera_seat.elevation([0.0, 10.0]) == camera_seat.EL_LOW
    assert camera_seat.elevation([60.0, 80.0]) == camera_seat.EL_HIGH


def test_a_seat_is_only_for_the_calibration_it_was_measured_under() -> None:
    stored, own = {"rvec": [0, 0, 0], "t": [1, 0, 0]}, {"rvec": [0, 0, 0], "t": [2, 0, 0]}
    seat = {"mount": own, "calibration": "T1"}
    assert scan_extrinsic(stored, {"when": "T1"}, seat) is own
    assert scan_extrinsic(stored, {"when": "T2"}, seat) is stored      # calibrated again
    assert scan_extrinsic(None, None, seat) is None                    # reset
    assert scan_extrinsic(stored, {"when": "T1"}, None) is stored
    assert scan_extrinsic(stored, {"when": "T1"}, {**seat, "mount": None}) is stored


# ── a scan ───────────────────────────────────────────────────────────────


def test_a_scan_takes_up_how_the_camera_sits_today(bench: Bench) -> None:
    move_camera(bench, *MOVED)
    before = model.calib_extrinsic
    manifest = scan(bench)
    seat = manifest["camera_seat"]

    # One photograph before the first stop: approached from below in both
    # axes, between the rings, under the neutral light, which goes off again.
    # Then under the first ring, for the arm to come to that from below too.
    assert did(bench)[:7] == ["move 7 32", "move 15 40", '/light {"mode":"neutral"}', "shot 0",
                              '/light {"mode":"off"}', "move 0 12", "move 0 20"]
    assert bench.shots[0]["light"] == "neutral" and bench.shots[0]["laser"] is False
    assert len(bench.shots) == 1 + len(manifest["captures"]) == 1 + STOPS

    # What it found, and the poses with it.
    assert seat["reason"] is None and seat["calibration"] == "T1"
    assert seat["moved_mm"] == pytest.approx(np.linalg.norm(MOVED[1]), abs=0.7)
    assert seat["moved_deg"] == pytest.approx(math.degrees(np.linalg.norm(MOVED[0])), abs=0.1)
    assert np.allclose(seat["mount"]["t"], bench.truth["X_t"], atol=0.7)
    assert worst_position_error(bench, manifest) < 0.8
    for c in manifest["captures"]:
        R = quat_to_matrix(c["camera_quat"]) @ RX180
        true = true_world_from_camera(bench, c["az_deg"], c["el_deg"])
        assert mm._angle_deg(R, true[:3, :3]) < 0.1

    # The calibration is as it was; the photograph is kept with the scan.
    assert model.calib_extrinsic == before
    photo = settings.scans_dir / manifest["scan_id"] / camera_seat.PHOTO_NAME
    assert cv2.imread(str(photo)).shape[:2] == SIZE[::-1]
    assert [level for level, _ in bench.said] == ["I", "I"]
    assert "before the first stop" in bench.said[0][1] and "taken up" in bench.said[1][1]


def test_without_the_photograph_the_same_scan_is_millimetres_off(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check on the test above: the camera did move that far."""
    move_camera(bench, *MOVED)

    async def skip(*_a: Any) -> None:
        return None

    monkeypatch.setattr(scan_task, "_seat_camera", skip)
    manifest = scan(bench)
    assert manifest["camera_seat"] is None
    assert worst_position_error(bench, manifest) > 2.0


def test_the_next_scan_measures_its_own(bench: Bench) -> None:
    move_camera(bench, *MOVED)
    first = scan(bench)["camera_seat"]
    move_camera(bench, -MOVED[0], np.zeros(3))
    bench.shots.clear()
    second = scan(bench)["camera_seat"]
    assert second["moved_deg"] < 0.1 < first["moved_deg"]
    run(scan_task.new_active_scan())
    assert model.scan_camera_seat is None
    assert scan_task._scan_extrinsic() == model.calib_extrinsic


def test_the_export_and_the_live_cloud_have_the_scans_mount(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    move_camera(bench, *MOVED)
    begun: list[Any] = []
    monkeypatch.setattr(scan_task.cloud, "begin", lambda rig, *_a: begun.append(rig))
    monkeypatch.setattr(scan_task.cloud, "offer", lambda *_a: None)
    manifest = scan(bench, ("photo", "photo_laser"))
    mount = manifest["camera_seat"]["mount"]
    assert [rig.calib_extrinsic for rig in begun] == [mount]

    # The export factors every pose into the table's turn and the arm; with
    # another mount than the poses were made with, the factors do not give the
    # poses back.
    stored = storage.read_manifest(manifest["scan_id"])
    state = model.to_dict()
    for seat, agrees in ((stored.camera_seat, True), (None, False)):
        geom = sfm_export._geom_params_from_state(state, seat)
        assert (list(geom.extrinsic.t) == pytest.approx(mount["t"])) is agrees
    monkeypatch.setattr(sfm_export, "_load_calibration_state", lambda: state)
    captured: list[Any] = []
    real = sfm_export.build_rig
    monkeypatch.setattr(sfm_export, "build_rig",
                        lambda caps, geom: captured.append(geom) or real(caps, geom))
    sfm_export.build_sfm_priors(manifest["scan_id"])
    assert list(captured[0].extrinsic.t) == pytest.approx(mount["t"])


class StubFilm:
    """A capture node's recording: on while the rig sweeps, off at the stops."""

    filming = False

    def __init__(self, bench: Bench) -> None:
        self.note = bench.events.append

    def begin(self, *_a: Any) -> None:
        self.note("film begins")

    async def sweep(self, *_a: Any) -> None:
        self.note("sweep")

    async def end(self) -> None:
        self.note("film ends")

    async def fetch_rest(self) -> None:
        return None


def test_a_scan_with_sweeps_starts_with_the_photograph_too(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    move_camera(bench, *MOVED)

    async def opened(_sweep: Any) -> StubFilm:
        return StubFilm(bench)

    async def yes() -> None:
        return None

    monkeypatch.setattr(scan_task._Film, "open", opened)
    monkeypatch.setattr(scan_task, "_check_node_records", yes)
    manifest = scan(bench, sweep=SweepPlan())
    assert manifest["camera_seat"]["mount"] and worst_position_error(bench, manifest) < 0.8
    events = did(bench)
    assert events.index("film begins") < events.index("shot 0") < events.index("sweep")


# ── the rig's light ──────────────────────────────────────────────────────


def test_a_light_left_on_by_hand_stays_on(bench: Bench) -> None:
    """For a plan that lights nothing: its photos are taken under that light,
    and so is this one."""
    bench.rig.light = "cross"
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"]
    assert [e for e in bench.events if e.startswith("/light")] == []
    assert {shot["light"] for shot in bench.shots} == {"cross"}


def test_the_light_goes_off_when_the_server_stops(bench: Bench) -> None:
    bench.block[0] = asyncio.Event()

    async def stop_the_server() -> None:
        await until(lambda: bench.waiting == 0, scan_task._scan_task)
        assert bench.rig.light == "neutral"
        await scan_task.shutdown(timeout_s=0.2)

    manifest = scan(bench, meanwhile=stop_the_server)
    assert bench.rig.light == "off" and bench.rig.holder is None
    assert manifest["captures"] == [] and not model.scan_running


# ── when the photograph is no good ───────────────────────────────────────


def test_a_scan_goes_on_without_a_photograph(bench: Bench) -> None:
    move_camera(bench, *MOVED)
    bench.fail = {i: camera_io.CameraError("no answer") for i in range(scan_task._OP_ATTEMPTS)}
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"] is None
    assert "no answer" in manifest["camera_seat"]["reason"]
    assert len(manifest["captures"]) == STOPS
    assert bench.rig.light == "off"
    assert bench.said[-1][0] == "W" and "no answer" in bench.said[-1][1]
    # The calibration's mount, not a half-made one.
    c = manifest["captures"][0]
    want = calibration.rig_model().world_from_camera(c["az_deg"], c["el_deg"])[:3, 3]
    assert np.allclose([c["camera_xyz_mm"][k] for k in "xyz"], want, atol=2e-3)


@pytest.mark.parametrize("node", [False, True], ids=["webcam", "capture node"])
def test_a_photograph_is_tried_again_once_over(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, node: bool,
) -> None:
    """An IP Webcam has one try and is asked again; a capture node has tried
    again by itself before it says no."""
    async def is_node() -> bool:
        return node

    monkeypatch.setattr(camera_io, "is_capture_node", is_node)
    monkeypatch.setattr(scan_task, "_sweep", lambda *_a: asyncio.sleep(0))
    bench.fail = {0: camera_io.CameraError("read timeout")}
    seat = scan(bench)["camera_seat"]
    assert (seat["mount"] is None) is node and len(bench.shots) == (1 if node else 2)


def test_the_scan_goes_on_when_the_arm_does_not_get_under_the_first_ring(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    move = bench.move

    async def stuck(azimuth_deg: float | None = None, elevation_deg: float | None = None,
                    **kw: Any) -> dict[str, Any]:
        if elevation_deg == 12.0:
            raise RuntimeError("the arm is stuck")
        return await move(azimuth_deg, elevation_deg, **kw)

    monkeypatch.setattr(esp, "move_and_await", stuck)
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"] and len(manifest["captures"]) == STOPS
    assert bench.said[-1][0] == "W" and "under the first ring" in bench.said[-1][1]


def test_a_rig_that_does_not_reach_the_photograph(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    move = bench.move

    async def stuck(azimuth_deg: float | None = None, **kw: Any) -> dict[str, Any]:
        if azimuth_deg == camera_seat.AZ_DEG:
            raise RuntimeError("the arm is stuck")
        return await move(azimuth_deg, **kw)

    monkeypatch.setattr(esp, "move_and_await", stuck)
    manifest = scan(bench)
    assert "stuck" in manifest["camera_seat"]["reason"]
    assert len(manifest["captures"]) == len(bench.shots) == STOPS


def test_the_mount_is_kept_when_the_photograph_cannot_be_saved(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    write = Path.write_bytes

    def full(path: Path, data: bytes) -> int:
        if path.name == camera_seat.PHOTO_NAME:
            raise OSError("No space left on device")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", full)
    assert scan(bench)["camera_seat"]["mount"]
    assert any(level == "W" and "No space left" in said for level, said in bench.said)


def test_a_photograph_of_another_size(bench: Bench) -> None:
    """The calibration is for the image it was solved on."""
    model.update(calib_image_size=[SIZE[0] // 2, SIZE[1] // 2])
    seat = scan(bench)["camera_seat"]
    assert seat["mount"] is None and "the calibration is for 800x600" in seat["reason"]


def test_too_little_of_the_tiles_leaves_the_calibrations_mount(bench: Bench) -> None:
    move_camera(bench, *MOVED)
    for key in list(bench.world)[1:]:
        del bench.world[key]
    manifest = scan(bench)
    seat = manifest["camera_seat"]
    assert seat["mount"] is None and "too little of the tiles" in seat["reason"]
    assert len(manifest["captures"]) == STOPS and bench.said[-1][0] == "W"


def test_no_tiles_at_all(bench: Bench) -> None:
    bench.world = {}
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"] is None
    assert "no tiles seen" in manifest["camera_seat"]["reason"]
    assert len(manifest["captures"]) == STOPS


def move_tiles(bench: Bench, *which: int, by: float) -> list[Any]:
    """These tiles were laid elsewhere since the calibration."""
    keys = [list(bench.world)[i] for i in which]
    for n, key in enumerate(keys):
        R, t = bench.world[key]
        bench.world[key] = (R, t + by * np.array([math.cos(2.0 * n), math.sin(2.0 * n), 0.0]))
    return keys


@pytest.mark.parametrize("by", [5.0, 12.0])
def test_a_tile_that_was_moved_is_left_out(bench: Bench, by: float) -> None:
    move_camera(bench, *MOVED)
    key, = move_tiles(bench, 2, by=by)
    manifest = scan(bench)
    seat = manifest["camera_seat"]
    assert seat["mount"] and seat["moved_tile"] == str(key)
    assert f"tile {key} is not where" in seat["warning"] and bench.said[-1][0] == "W"
    assert worst_position_error(bench, manifest) < 1.0


def test_several_tiles_that_were_moved(bench: Bench) -> None:
    """Nothing says which of them to believe: the calibration's mount stays."""
    move_tiles(bench, 0, 2, 4, by=6.0)
    seat = scan(bench)["camera_seat"]
    assert seat["mount"] is None and "not where they were" in seat["reason"]


def test_tiles_that_moved_and_a_camera_far_off(bench: Bench) -> None:
    """Whichever of the two it was, the calibration is for another rig."""
    move_camera(bench, *FAR)
    move_tiles(bench, 0, 2, 4, by=6.0)
    manifest = scan(bench)
    assert manifest["captures"] == []
    assert "not this rig's any more" in manifest["camera_seat"]["reason"]
    assert math.degrees(manifest["camera_seat"]["rms_px"] / CAMERA.fx) > camera_seat.MAX_TILES_DEG


def test_three_tiles_cannot_call_the_scan_off(bench: Bench) -> None:
    """One of so few, moved, puts the camera anywhere: a scan is not refused
    on their word."""
    for key in list(bench.world)[3:]:
        del bench.world[key]
    move_camera(bench, *FAR)
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"] is None
    assert "only 3" in manifest["camera_seat"]["reason"]
    assert len(manifest["captures"]) == STOPS


def test_another_rig_is_not_scanned(bench: Bench) -> None:
    """The arm was rebuilt and the calibration is the old one's."""
    move_camera(bench, *FAR)
    manifest = scan(bench)
    assert manifest["captures"] == [] and len(bench.shots) == 1
    assert manifest["camera_seat"]["mount"] is None
    assert "not this rig's any more" in manifest["camera_seat"]["reason"]
    level, said = bench.said[-1]
    assert level == "E" and "aborted" in said and "calibrate again" in said
    assert bench.rig.holder is None and bench.rig.light == "off" and not model.scan_running
    assert (settings.scans_dir / manifest["scan_id"] / camera_seat.PHOTO_NAME).is_file()


def test_a_camera_far_off_but_in_reach_is_used_with_a_warning(bench: Bench) -> None:
    move_camera(bench, np.radians([0.0, 2.2, 0.0]), np.zeros(3))
    manifest = scan(bench)
    assert manifest["camera_seat"]["mount"] and "calibrate again" in manifest["camera_seat"]["warning"]
    assert worst_position_error(bench, manifest) < 0.8
    assert bench.said[-1][0] == "W"


# ── when there is nothing to measure against, and Stop ───────────────────


def test_an_uncalibrated_rig_scans_as_before(bench: Bench) -> None:
    model.reset_calibration()
    manifest = scan(bench)
    assert manifest["camera_seat"] is None
    assert len(bench.shots) == len(manifest["captures"]) == STOPS
    assert bench.moves[0] == (0.0, 20.0) and bench.said == []


@pytest.mark.parametrize("leg", [0, 1], ids=["on the way", "on arrival"])
@pytest.mark.parametrize("how", ["stop", "taken over"])
def test_a_scan_stopped_on_the_way_to_the_photograph_does_nothing_more(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, leg: int, how: str,
) -> None:
    """Not one more move, and the light is not touched: the operator, or the
    client that took the rig over, may be driving it already."""
    move = bench.move
    bench.rig.light = "off"

    async def stopped(*args: Any, **kw: Any) -> dict[str, Any]:
        done = await move(*args, **kw)
        if len(bench.moves) == leg + 1:
            if how == "stop":
                await commands.dispatch("stop_scan", {})
            else:
                bench.rig.hold(PHONE)
                await esp.fetch_state()     # the next refresh shows the new holder
        return done

    monkeypatch.setattr(esp, "move_and_await", stopped)
    manifest = scan(bench)
    assert did(bench) == ["move 7 32", "move 15 40"][:leg + 1]
    assert bench.shots == [] and manifest["captures"] == []
    assert manifest["camera_seat"] is None and not model.scan_running


def test_stop_while_the_arm_comes_to_rest(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "scan_move_settle_s", 0.5)

    async def stop() -> None:
        await until(lambda: len(bench.moves) == 2, scan_task._scan_task)
        await commands.dispatch("stop_scan", {})

    scan(bench, meanwhile=stop)
    assert did(bench) == ["move 7 32", "move 15 40"] and bench.shots == []


def test_stop_during_the_photograph(bench: Bench) -> None:
    bench.block[0] = asyncio.Event()

    async def stop() -> None:
        await until(lambda: bench.waiting == 0, scan_task._scan_task)
        assert bench.rig.light == "neutral"
        await commands.dispatch("stop_scan", {})
        bench.block[0].set()

    manifest = scan(bench, meanwhile=stop)
    assert did(bench)[-1] == '/light {"mode":"off"}' and len(bench.shots) == 1
    assert bench.rig.light == "off" and bench.rig.holder is None
    assert manifest["captures"] == [] and not model.scan_running
