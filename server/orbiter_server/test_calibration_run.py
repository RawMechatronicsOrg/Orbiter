"""The geometry calibration run on the marker map, end to end: the server
drives a fake rig through its stops, a fake camera renders the platform's
tiles as a known synthetic machine would show them, and the solve has to give
that machine back — in the model the scan loop already reads.

Also: what the run refuses and why, the control lease, the light, a stop in
the middle, and state files from the single-board calibration."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import math
import shutil
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import calibration
import camera_io
import commands
import scan_task
import sfm_export
from config import settings
from drive import axes_info
from esp_proxy import LEASE_OWNER, EspHeld, esp
from geom.pose import turntable_split_at
from markermap import core as mm
from markermap import synth
from orbiter_model import CALIBRATION_FIELDS, ModelState, landmark_key, model
from test_rig_control import PHONE, FakeRig, connect

#: The camera on the synthetic rig: what the solve has to find.
SIZE = (1600, 1200)
CAMERA = mm.Intrinsics(1150.0, 1150.0, 800.0, 600.0, (-0.10, 0.04, 0.0004, -0.0003, 0.0))
#: The encoder zeros the fake firmware reports: an EL zero of its own (not the
#: firmware default, which reads as "not set").
ZEROS = {"az_zero_raw_deg": 0.0, "el_zero_raw_deg": 141.5}
MOTORS = {"active": False,
          "az": {"valid": True, "steps_per_deg": 61.2, "max_speed_dps": 40.0, "dir_sign": -1},
          "el": {"valid": True, "steps_per_deg": 90.0, "max_speed_dps": 6.0, "dir_sign": 1}}


class Bench:
    """A fake rig and a fake camera on one timeline.

    Moves are instant and land exactly on the commanded angles, which the
    model then reports as its encoder readings. A photograph is a rendering
    of the platform's tiles from where the TRUE machine puts the camera at
    those readings."""

    def __init__(self, rig: FakeRig, n_tiles: int = 7) -> None:
        self.rig = rig
        self.truth = synth.rig_truth(harmonics=False)
        self.spec = calibration.group_spec(calibration.calibration_group())
        self.world = synth.rig_world(np.random.default_rng(93), n=n_tiles, spec=self.spec)
        self.events: list[str] = []
        self.moves: list[tuple[float, float]] = []
        self.shots: list[dict[str, Any]] = []
        self.record: dict[str, Any] | None = None
        #: stop index -> what the camera does instead of a photograph
        self.fail: dict[int, Exception] = {}
        self.block: dict[int, asyncio.Event] = {}
        #: the stop whose photograph the run is now waiting for, if it is held
        self.waiting: int | None = None
        post, state = rig.post, rig.state

        def zeroed() -> dict[str, Any]:
            return {**state(), "calibration": dict(ZEROS)}

        rig.state = zeroed  # type: ignore[method-assign]

        def recorded(path: str, body: dict[str, Any], owner: str | None):
            if path in ("/light", "/laser", "/stop") or path.startswith("/control/"):
                self.events.append(f"{path} {json.dumps(body, separators=(',', ':'))}")
            return post(path, body, owner)

        rig.post = recorded  # type: ignore[method-assign]

    async def move(self, azimuth_deg: float | None = None, elevation_deg: float | None = None,
                   timeout_ms: int = 0) -> dict[str, Any]:
        az = model.az if azimuth_deg is None else float(azimuth_deg)
        el = model.el if elevation_deg is None else float(elevation_deg)
        holder = self.rig.holder["owner"] if self.rig.holder else None
        self.moves.append((az, el))
        self.events.append(f"move {az:.0f} {el:.0f} holder={holder}")
        model.update(az=az % 360.0, el=el)
        return {"status": "done"}

    async def photo(self) -> tuple[bytes, dict[str, Any] | None]:
        index = len(self.shots)
        if index in self.block:
            self.waiting = index
            await self.block[index].wait()
        az, el = float(model.az), float(model.el)
        self.shots.append({"az": az, "el": el, "light": self.rig.light,
                           "laser": self.rig.laser_on})
        if index in self.fail:
            self.events.append(f"shot {index} failed")
            raise self.fail[index]
        self.events.append(f"shot {index}")
        image = synth.render([(self.spec, self.world)],
                             *synth.rig_camera_at(self.truth, az, el), CAMERA, SIZE, seed=index)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok
        return jpeg.tobytes(), self.record


def set_up(mp: pytest.MonkeyPatch, storage: Path, rig: FakeRig | None = None) -> Bench:
    """A server freshly connected to the fake rig, zeroed, with the fake
    camera in place of the phone."""
    mp.setattr(settings, "storage_dir", storage)
    mp.setattr(calibration, "_SETTLE_S", 0.0)
    bench = Bench(connect(mp, rig or FakeRig()))

    async def nothing(*_a: Any, **_kw: Any) -> None:
        return None

    async def yes() -> bool:
        return True

    async def caps() -> dict[str, Any]:
        return {"sensor_orientation": 90, "vendor": "easyscanner"}

    mp.setattr(esp, "move_and_await", bench.move)
    mp.setattr(camera_io, "fetch_photo_with_record", bench.photo)
    mp.setattr(camera_io, "require_ready", nothing)
    mp.setattr(camera_io, "is_capture_node", yes)
    mp.setattr(camera_io, "capabilities", caps)
    model.update(encoder_zero=dict(ZEROS), rig_id="rig-a", az=0.0, el=0.0)
    return bench


def tear_down() -> None:
    model.reset_calibration()
    fresh = ModelState()
    model.update(
        light=None, laser=None, control=None, esp_online=False, runner=None,
        rig_features={"lights": None, "laser": False, "stop": False, "control_lease": False},
        calibration_running=False, calib_progress=None, calib_last_run=None,
        encoder_zero={}, encoder_zero_initialized=False, motor_cal=None, axes=axes_info(),
        rig_id="", az=0.0, el=0.0, landmark_groups=fresh.landmark_groups,
        calib_group=fresh.calib_group, calib_image_size=None,
        camera_fx=fresh.camera_fx, camera_fy=fresh.camera_fy, camera_cx=fresh.camera_cx,
        camera_cy=fresh.camera_cy, camera_distortion=fresh.camera_distortion,
        turntable_axis=None)
    scan_task._abort.clear()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def until(condition: Any, running: asyncio.Task[Any], timeout_s: float = 30.0) -> None:
    """Wait for the run to get somewhere — and fail, not spin, if it ends
    first (its own error is the message) or never gets there."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while not condition():
        if running.done():
            running.result()
            raise AssertionError("the run ended before it got there")
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"the run never got there: {model.calib_progress}")
        await asyncio.sleep(0.01)


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    made = set_up(monkeypatch, tmp_path)
    yield made
    tear_down()


def camera_from_tile(R_wc: np.ndarray, t_wc: np.ndarray,
                     tile: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(world->camera) composed with (tile->world): the tile in the camera."""
    return R_wc @ tile[0], R_wc @ tile[1] + t_wc


# ── the whole run, once ──────────────────────────────────────────────────


@pytest.fixture(scope="module")
def solved(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One full run on the synthetic rig (the `quick` sweep: two elevation
    rings of eight azimuths and two repeats, eighteen rendered photographs),
    and everything the tests below look at, taken before the model is put
    back. The solve is the slow part, so it runs once."""
    storage = tmp_path_factory.mktemp("calibration")
    mp = pytest.MonkeyPatch()
    out: dict[str, Any] = {"storage": storage}
    try:
        bench = set_up(mp, storage)
        real_solve = calibration.solve

        def solve(*args: Any, **kw: Any) -> Any:
            bench.events.append("solve")
            got = real_solve(*args, **kw)
            out.setdefault("solved_once", got)
            return got

        mp.setattr(calibration, "solve", solve)

        async def go() -> None:
            await esp._hydrate()
            model.update(motor_cal=copy.deepcopy(MOTORS), axes=axes_info(MOTORS))
            out["report"] = await commands.dispatch("calibrate_geometry", {"preset": "quick"})
            out["model"] = copy.deepcopy(model.to_dict())
            out["state_file"] = json.loads(
                (storage / "orbiter_state.json").read_text(encoding="utf-8"))
            # What the scan loop will compute for a capture, at angles nobody
            # photographed: T_world<-camera from the model's own fields.
            geom = scan_task._geom_params()
            poses = {}
            for az, el in ((100.0, 45.0), (250.0, 20.0), (10.0, 62.0), (330.0, 38.0)):
                world_from_base, base_from_cam = turntable_split_at(az, el, geom)
                poses[(az, el)] = world_from_base @ base_from_cam
            out["scan_poses"] = poses
            out["rig_model"] = calibration.rig_model()
            out["turntable"] = sfm_export.build_turntable_info()
            # "Test accuracy" where the rig now stands (the last stop).
            out["accuracy"] = await commands.dispatch("test_calibration_accuracy", {})
            out["accuracy_msg"] = model.calib_test_msg
            # The folder as the sweep left it — and then the same photographs
            # solved again from it, as a dry run: no sweep.
            out["run_dir"] = Path(out["report"]["run_dir"])
            out["files"] = sorted(p.name for p in out["run_dir"].iterdir())
            out["run_info"] = json.loads(
                (out["run_dir"] / "run.json").read_text(encoding="utf-8"))
            quiet = (len(bench.moves), len(bench.shots), len(bench.rig.posts()))
            out["resolved"] = await commands.dispatch(
                "calibrate_geometry", {"run": out["run_dir"].name, "apply": False})
            out["resolve_was_quiet"] = (
                len(bench.moves), len(bench.shots), len(bench.rig.posts())) == quiet
            out["model_after_resolve"] = copy.deepcopy(model.to_dict())
            out["files_after_resolve"] = sorted(p.name for p in out["run_dir"].iterdir())

        run(go())
        out["bench"] = bench
        out["posts"] = list(bench.rig.posts())
    finally:
        tear_down()
        mp.undo()
    return out


def test_the_run_recovers_the_machine(solved: dict[str, Any]) -> None:
    report, truth = solved["report"], solved["bench"].truth
    machine = report["machine"]
    assert report["ok"] is True and report["applied"] is True
    assert machine["terms"] == ["axis", "rocker", "el_scale"]
    # This arm is one hinge, and a table of corrections buys it nothing.
    assert machine["arm_correction"] is None and solved["model"]["arm_correction"] is None
    assert machine["turntable_cx_mm"] == pytest.approx(truth["cx"], abs=1.0)
    assert machine["rocker_tilt_deg"] == pytest.approx(math.degrees(truth["rx"]), abs=0.2)
    assert machine["el_encoder_scale"] == pytest.approx(truth["k"], abs=3e-3)
    # Enabled, so tried; the true machine has none, and the held-out photographs
    # do not get better with them, so they are not carried.
    assert machine["az_harmonics_deg"] is None
    assert np.allclose(machine["camera_on_arm_mm"], truth["X_t"], atol=2.0)
    # The camera, from a field-of-view guess alone.
    cam = report["camera"]
    assert cam["fx"] == pytest.approx(CAMERA.fx, rel=0.01)
    assert cam["fy"] == pytest.approx(CAMERA.fy, rel=0.01)
    assert cam["cx"] == pytest.approx(CAMERA.cx, abs=6.0)
    assert cam["cy"] == pytest.approx(CAMERA.cy, abs=6.0)
    assert cam["dist"][0] == pytest.approx(CAMERA.dist[0], abs=0.02)
    assert cam["image_size"] == list(SIZE)
    assert report["rms_model_px"] < 1.0 and report["rms_free_px"] < 1.0


def test_the_scan_loops_poses_are_the_true_machines(solved: dict[str, Any]) -> None:
    """The point of the whole thing: at angles the sweep never visited, the
    pose the scan loop records for a capture is where the camera really is —
    measured against the tiles, which are the physical thing.

    The camera's position is held to 1.5 mm. Its direction is held to a
    quarter of a degree and no tighter, because a solved principal point a
    few pixels from the true one is absorbed by the mount as a rotation
    (2.6 px at f = 1150 is 0.13 degrees): the two are told apart only by
    what they do together, which is the third check — where the solved
    camera at the predicted pose puts the tiles in the image. (Only the
    tiles: the solved distortion is fitted where tiles were seen, and is an
    extrapolation in the rest of the frame.)"""
    bench, state = solved["bench"], solved["model"]
    cam = solved["report"]["camera"]
    solved_camera = mm.Intrinsics(cam["fx"], cam["fy"], cam["cx"], cam["cy"], tuple(cam["dist"]))
    # The tiles' centres, in the reference tile's frame, mm.
    R_ref, t_ref = bench.world[mm.MarkerMap.from_json(state["calib_map"]).reference]
    platform = np.array([R_ref.T @ (t - t_ref) for _R, t in bench.world.values()])

    def image_of(camera: mm.Intrinsics, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        pixels, _ = cv2.projectPoints(platform, cv2.Rodrigues(R)[0], t, camera.K, camera.D)
        return pixels.reshape(-1, 2)

    tile_map = mm.MarkerMap.from_json(state["calib_map"])
    placed = state["calib_map_world"]
    Rz, tz = mm._exp(np.asarray(placed["rvec"], float)), np.asarray(placed["t"], float)
    for (az, el), world_from_cam in solved["scan_poses"].items():
        # The solver's own model says the same as the server's frame graph.
        assert np.allclose(world_from_cam, solved["rig_model"].world_from_camera(az, el),
                           atol=1e-6)
        # camera <- map, from the scan loop's world <- camera and the map's placement
        R_cw = world_from_cam[:3, :3].T
        t_cw = -R_cw @ world_from_cam[:3, 3]
        R_scan, t_scan = R_cw @ Rz, R_cw @ tz + t_cw
        # …against the true camera relative to the same tile (the map's frame
        # is its reference tile's).
        ref = tile_map.reference
        R_true, t_true = camera_from_tile(
            *synth.rig_camera_at(bench.truth, az, el), bench.world[ref])
        centre_error = np.linalg.norm(R_scan.T @ t_scan - R_true.T @ t_true)
        assert centre_error < 1.5, (az, el, centre_error)
        assert mm._angle_deg(R_scan, R_true) < 0.25, (az, el)
        off = np.abs(image_of(solved_camera, R_scan, t_scan) - image_of(CAMERA, R_true, t_true))
        assert off.max() < 2.5, (az, el, off.max())      # under 1 mm on the platform


def test_the_result_is_in_the_fields_the_scan_loop_reads(solved: dict[str, Any]) -> None:
    state, saved = solved["model"], solved["state_file"]
    assert state["calibrated"] is True and state["calibration_status"] == "current"
    assert state["calib_rig_id"] == "rig-a" and state["calib_encoder_zero"] == ZEROS
    assert state["calib_landmarks"] == landmark_key(state["landmark_groups"][0])
    for key in ("calib_extrinsic", "calib_map_world", "calib_map", "turntable_axis",
                "rocker_correction", "el_encoder_scale", "camera_fx", "camera_distortion",
                "calib_image_size", "calib_report", "calib_landmarks"):
        assert state[key] is not None, key
        assert saved[key] == json.loads(json.dumps(state[key])), key     # persisted as is
    assert "calib_board_world" not in state and "charuco_squares_x" not in state
    assert state["calib_map"]["name"] == "platform"
    assert len(state["calib_map"]["landmarks"]) == 7
    assert state["calib_report"] == json.loads(json.dumps(solved["report"]))
    # A restarted server reads the same calibration back.
    again = ModelState()
    for key, value in saved.items():
        setattr(again, key, value)
    again.update(rig_id="rig-a", encoder_zero=dict(ZEROS))
    assert again.calibration_status == "current"


def test_the_report_says_how_far_to_trust_it(solved: dict[str, Any]) -> None:
    report = solved["report"]
    overall = report["holdout"]["overall"]
    assert overall["n"] >= 2 and overall["pos_rms_mm"] < 1.0 and overall["rot_rms_deg"] < 0.1
    assert set(report["holdout"]["rings"]) == {"30", "55"}        # per elevation ring
    assert [row["terms"] for row in report["ladder"]] == [
        [], ["axis"], ["axis", "rocker"], ["axis", "rocker", "el_scale"],
        ["axis", "rocker", "el_scale", "az_harmonics"],
        ["axis", "rocker", "el_scale", "arm_correction"],
        ["axis", "rocker", "el_scale", "az_harmonics", "arm_correction"]]
    assert report["frame_warps"]["frames_tested"] >= 10
    assert report["photos"] == {"planned": 18, "taken": 18, "used": 18,
                                "lost": [], "not_used": []}
    assert report["tiles"]["mapped"] == [f"P{n}" for n in range(1, 8)]
    assert report["tiles"]["unconnected"] == [] and report["tiles"]["suspect"] == []
    assert report["map"]["frames_used"] == 18
    # Three spans between tile centres for a ruler — and against the true
    # tiles they are right to half a percent (on these 1600 px renderings
    # the map comes out about 0.3 % small: a fifth of a pixel on a square).
    world = solved["bench"].world
    assert len(report["tiles"]["spans"]) == 3
    for span in report["tiles"]["spans"]:
        true = float(np.linalg.norm(world[span["a"]][1] - world[span["b"]][1]))
        assert true > 150.0 and span["mm"] == pytest.approx(true, rel=0.005), span
    # The two repeated stops landed where they were the first time — at the
    # platform too, and no ring is taken to have been photographed in two
    # seatings of the arm.
    again = report["repeatability"]
    assert len(again["stops"]) == 2 and again["pos_rms_mm"] < 0.5
    assert again["object_rms_mm"] < 0.5 and again["kept"] == {}
    assert set(again["rings"]) == {"30", "55"}
    assert not any(ring["moved"] for ring in again["rings"].values())
    # Ring by ring: every photograph was used, and a ring fits with a camera
    # mount of its own no better than under the machine.
    assert set(report["rings"]) == {"30", "55"}
    for ring in report["rings"].values():
        assert ring["used"] == ring["photos"] == 9 and ring["excluded_px"] is None
        assert ring["ring_px"] < 1.0 and ring["model_px"] < 1.0
    assert report["rms_rings_px"] < 1.0 and "excluded" not in report["photos"]
    # The gate passed it, and says against what.
    gate = report["acceptance"]
    assert gate["ok"] is True and gate["reasons"] == [] and "refused" not in report
    assert gate["measured"]["holdout_px"] < gate["limits"]["predict_px"]
    assert gate["measured"]["camera_at_bound"] == []
    assert isinstance(report["warnings"], list)
    # Which camera the solve started from, and that it was a guess.
    start = report["camera_start"]
    assert start["source"] == "field_of_view"
    assert "typical field of view" in start["detail"] and "tilted tiles" in start["detail"]
    assert start["fx"] == pytest.approx(CAMERA.fx, rel=0.15)
    assert report["group"]["square_mm"] == pytest.approx(22.56)


def test_the_sweep_holds_the_lease_and_the_solve_does_not(solved: dict[str, Any]) -> None:
    # (what follows the solve is the accuracy check of the fixture)
    events = solved["bench"].events[:solved["bench"].events.index("solve") + 1]
    claim = next(i for i, e in enumerate(events) if e.startswith("/control/claim"))
    release = next(i for i, e in enumerate(events) if e.startswith("/control/release"))
    moves = [i for i, e in enumerate(events) if e.startswith("move")]
    shots = [i for i, e in enumerate(events) if e.startswith("shot")]
    assert claim < moves[0] and moves[-1] < release and shots[-1] < release
    assert release < events.index("solve")          # nothing moves while it solves
    # Every move was made as the lease's owner.
    assert all(e.endswith(f"holder={LEASE_OWNER}") for e in events if e.startswith("move"))
    # …and so was every switch of the light; the claim names the owner itself.
    assert {owner for path, _, owner in solved["posts"]
            if path in ("/light", "/control/release")} == {LEASE_OWNER}
    assert [body["owner"] for path, body, _ in solved["posts"]
            if path == "/control/claim"] == [LEASE_OWNER]
    assert solved["bench"].rig.holder is None


def test_the_photographs_are_taken_under_the_neutral_light(solved: dict[str, Any]) -> None:
    bench = solved["bench"]
    events = bench.events[:bench.events.index("solve") + 1]
    on, off = events.index('/light {"mode":"neutral"}'), events.index('/light {"mode":"off"}')
    first_move = next(i for i, e in enumerate(events) if e.startswith("move"))
    last_shot = max(i for i, e in enumerate(events) if e.startswith("shot"))
    assert on < first_move and last_shot < off < events.index("solve")
    sweep = bench.shots[:18]
    assert {s["light"] for s in sweep} == {"neutral"} and not any(s["laser"] for s in sweep)
    assert (bench.rig.light, bench.rig.laser_on) == ("off", False)


def test_every_stop_is_approached_from_the_same_side(solved: dict[str, Any]) -> None:
    bench = solved["bench"]
    stops = calibration.plan_stops("quick")
    assert len(stops) == 18 and sum(s.repeat for s in stops) == 2
    assert {s.el for s in stops} == {30.0, 55.0}
    assert all(15.0 <= s.az <= 352.5 for s in stops)      # none on the 0/360 seam
    # The move that reaches a stop always comes from a smaller azimuth and a
    # lower (or equal) elevation, with no wrap in between.
    arrivals = [i for i, m in enumerate(bench.moves)
                if any(abs(m[0] - s.az) < 1e-9 and abs(m[1] - s.el) < 1e-9 for s in stops)]
    assert len(arrivals) == 18
    for i in arrivals:
        (az0, el0), (az1, el1) = bench.moves[i - 1] if i else (0.0, 0.0), bench.moves[i]
        assert 0.0 < az1 - az0 <= 45.0 and el1 >= el0, (bench.moves[i - 1:i + 1])
    # What the encoders said at each photograph is what went to the solver.
    lines = (solved["run_dir"] / "poses.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "image,az,el" and len(lines) == 19
    assert lines[1] == "000.jpg,15.0000,30.0000"


def test_the_full_sweep_spends_its_photographs_on_elevations() -> None:
    """Six rings, each enough for an entry of the arm's correction and one of
    its stops visited twice; twelve azimuths between them."""
    stops = calibration.plan_stops("full")
    first, again = stops[:36], stops[36:]
    rings = sorted({s.el for s in stops})
    assert len(stops) == 42 and rings == [25.0, 33.0, 41.0, 49.0, 57.0, 65.0]
    assert all(sum(s.el == el for s in first) == 6 for el in rings)
    assert len({s.az for s in first}) == 12 and all(15.0 <= s.az <= 345.0 for s in stops)
    assert [s.el for s in again] == rings and all(s.repeat and s.approach for s in again)
    assert {(s.az, s.el) for s in again} <= {(s.az, s.el) for s in first}
    assert len({s.az for s in again}) >= 4            # not all the repeats at one azimuth


def test_the_run_leaves_what_the_cli_needs_to_solve_it_again(solved: dict[str, Any]) -> None:
    assert solved["files"] == sorted([f"{i:03d}.jpg" for i in range(18)]
                                     + ["map.json", "poses.csv", "report.json", "run.json"])
    saved = json.loads((solved["run_dir"] / "report.json").read_text(encoding="utf-8"))
    assert saved["rig"]["model"]["schema"] == "orbiter.rigmodel"
    tiles = mm.load_maps(solved["run_dir"] / "map.json")["platform"]
    assert tiles.ids() == [f"P{n}" for n in range(1, 8)]


def test_accuracy_is_checked_against_the_tiles(solved: dict[str, Any]) -> None:
    got = solved["accuracy"]
    assert got["located"] is True and got["delta_mm"] < 1.5 and got["delta_deg"] < 0.15
    assert "Δpos" in solved["accuracy_msg"] and "Δrot" in solved["accuracy_msg"]


def test_the_export_describes_the_tiles_where_the_board_was(solved: dict[str, Any]) -> None:
    info = solved["turntable"]
    assert "board" not in info and len(info["tiles"]) == 7
    assert info["axis_xy_mm"][0] == pytest.approx(solved["bench"].truth["cx"], abs=1.0)
    for tile in info["tiles"]:
        corners = np.asarray(tile["corners_mm"])
        sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
        assert np.allclose(sides, 67.68, atol=0.3)       # a 3x3 tile of 22.56 mm squares
    # …and they are where the true tiles are, in the world the poses live in.
    # Corner by corner — top-left, top-right, bottom-right, bottom-left as
    # printed (the tile's own frame has x to the right and y up) — so a tile
    # turned or mirrored in the export would show.
    by_id = {t["id"]: np.asarray(t["corners_mm"]) for t in info["tiles"]}
    half = 67.68 / 2.0
    outline = np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0],
                        [-half, -half, 0.0]])
    for key, (R, t) in solved["bench"].world.items():
        assert np.abs(by_id[key] - (outline @ R.T + t)).max() < 1.5, key


# ── what the run refuses ─────────────────────────────────────────────────


def test_a_degenerate_set_is_refused_with_the_solvers_reason(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One elevation ring cannot tell the arm's axis from the camera's mount.
    The run says so, changes nothing, and leaves the rig dark and free."""
    monkeypatch.setitem(calibration.PRESETS, "one_ring",
                        {"rings": (40.0,), "azimuths": 8, "repeats": 0})

    async def go() -> None:
        await esp._hydrate()
        with pytest.raises(commands.CommandError, match="one elevation") as refused:
            await commands.dispatch("calibrate_geometry", {"preset": "one_ring"})
        assert "two or more elevations" in str(refused.value)

    run(go())
    assert model.calibrated is False and model.calib_map is None
    assert model.calibration_status == "none" and model.calibration_running is False
    last = model.calib_last_run
    assert last["ok"] is False and "one elevation" in last["refused"]
    assert model.calib_progress["phase"] == "refused"
    assert (bench.rig.light, bench.rig.holder) == ("off", None)
    assert len(bench.shots) == 8       # the photographs are kept for a look
    assert len(list(Path(last["run_dir"]).glob("*.jpg"))) == 8


@pytest.mark.parametrize(("args", "says"), [
    ({"preset": "fine"}, "unknown sweep"),
    ({"preset": "normal"}, "unknown sweep"),
])
def test_an_unknown_sweep_is_refused(bench: Bench, args: dict[str, Any], says: str) -> None:
    model.update(encoder_zero_initialized=True)
    with pytest.raises(commands.CommandError, match=says):
        run(commands.dispatch("calibrate_geometry", args))
    assert bench.moves == [] and bench.rig.posts() == []


def test_nothing_moves_without_an_el_zero_a_camera_or_a_valid_map(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def go(says: str) -> None:
        with pytest.raises(commands.CommandError, match=says):
            await commands.dispatch("calibrate_geometry", {"preset": "quick"})

    model.update(encoder_zero_initialized=False)
    run(go("EL encoder zero is not set"))
    model.update(encoder_zero_initialized=True)

    async def unlocked() -> None:
        raise camera_io.ShotError("phone camera is not locked on a profile")

    monkeypatch.setattr(camera_io, "require_ready", unlocked)
    run(go("not locked"))

    async def ready() -> None:
        return None

    monkeypatch.setattr(camera_io, "require_ready", ready)
    model.update(calib_group="walls")
    run(go("no landmark group named 'walls'"))
    assert bench.moves == [] and bench.rig.posts() == [] and bench.shots == []
    # The operator reads the refusal where the report would be.
    assert model.calib_last_run["ok"] is False and model.calib_last_run["run_dir"] is None
    assert "no landmark group named 'walls'" in model.calib_last_run["refused"]
    assert model.calibration_running is False


def test_a_run_is_refused_while_the_phone_drives(bench: Bench) -> None:
    bench.rig.hold(PHONE)
    model.update(encoder_zero_initialized=True)
    with pytest.raises(EspHeld, match="EasyScanner on Pixel"):
        run(commands.dispatch("calibrate_geometry", {"preset": "quick"}))
    assert bench.moves == [] and bench.shots == []
    assert bench.rig.holder["owner"] == "phone-7f3a" and model.calibration_running is False


def test_one_lost_photograph_costs_a_stop_two_in_a_row_end_the_run(
    bench: Bench, tmp_path: Path,
) -> None:
    stops = calibration.plan_stops("quick")
    bench.fail[1] = camera_io.ShotError("wifi dropped")

    async def one_lost() -> Any:
        return await calibration._sweep(stops[:4], tmp_path)

    angles, visits, _record = run(one_lost())
    assert sorted(angles) == ["000.jpg", "002.jpg", "003.jpg"]
    assert [bool(v.get("error")) for v in visits] == [False, True, False, False]

    bench.shots.clear()
    bench.fail = {1: camera_io.ShotError("wifi"), 2: camera_io.ShotError("wifi")}
    with pytest.raises(calibration.CalibrationRefused, match="2 stops in a row"):
        run(calibration._sweep(stops[:6], tmp_path))
    assert len(bench.shots) == 3        # it did not carry on to the other stops


# ── stopped in the middle ────────────────────────────────────────────────


def test_stop_ends_a_run_and_leaves_the_rig_dark_and_free(bench: Bench) -> None:
    bench.block[2] = asyncio.Event()          # the third photograph never comes

    async def go() -> None:
        await esp._hydrate()
        running = asyncio.create_task(
            commands.dispatch("calibrate_geometry", {"preset": "quick"}))
        await until(lambda: bench.waiting == 2, running)     # the third photograph
        assert bench.rig.light == "neutral" and bench.rig.holder["owner"] == LEASE_OWNER
        assert (await commands.dispatch("stop", {}))["stopped"] == "all"
        with pytest.raises(commands.CommandError, match="stopped"):
            await running

    run(go())
    assert (bench.rig.light, bench.rig.laser_on, bench.rig.holder) == ("off", False, None)
    assert bench.rig.bodies("/stop") == [{}]
    assert model.calibration_running is False and model.calibrated is False
    assert commands._calibration_task is None and not commands._calibration_stopped.is_set()
    moves_at_stop = len(bench.moves)
    run(asyncio.sleep(0.05))
    assert len(bench.moves) == moves_at_stop       # and it starts no further move


def test_a_cancelled_run_switches_the_light_off(bench: Bench) -> None:
    bench.block[1] = asyncio.Event()

    async def go() -> None:
        await esp._hydrate()
        model.update(encoder_zero_initialized=True)
        running = asyncio.create_task(calibration.run("quick"))
        await until(lambda: bench.waiting == 1, running)     # the second photograph
        assert bench.rig.light == "neutral"
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    run(go())
    assert (bench.rig.light, bench.rig.holder) == ("off", None)
    assert model.calib_progress["phase"] == "failed"


def test_a_rig_without_lights_is_calibrated_as_it_is_lit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bench = set_up(monkeypatch, tmp_path, FakeRig(lights=False, laser=False, lease=False,
                                                  stop=False, capabilities=False))
    try:
        async def canned(*_a: Any, **_kw: Any) -> Any:
            raise calibration.CalibrationRefused("stand-in for the solve")

        monkeypatch.setattr(calibration, "solve", lambda *a, **kw: (_ for _ in ()).throw(
            calibration.CalibrationRefused("stand-in for the solve")))

        async def go() -> None:
            await esp._hydrate()
            model.update(encoder_zero_initialized=True)
            with pytest.raises(calibration.CalibrationRefused, match="stand-in"):
                await calibration.run("quick")

        run(go())
        # Swept all the same: no lease to hold, no light to switch.
        assert len(bench.shots) == 18
        assert bench.rig.posts("/light") == [] and bench.rig.posts("/control/release") == []
        assert len(bench.rig.posts("/control/claim")) == 1      # asked once, got a 404
    finally:
        tear_down()


def test_a_server_shutdown_ends_the_run_while_the_rig_can_still_be_told(bench: Bench) -> None:
    bench.block[1] = asyncio.Event()

    async def go() -> None:
        await esp._hydrate()
        running = asyncio.create_task(
            commands.dispatch("calibrate_geometry", {"preset": "quick"}))
        await until(lambda: bench.waiting == 1, running)
        assert bench.rig.light == "neutral" and bench.rig.holder["owner"] == LEASE_OWNER
        await commands.shutdown_calibration()        # what the lifespan teardown calls
        assert running.done()
        assert (bench.rig.light, bench.rig.holder) == ("off", None)
        with pytest.raises(commands.CommandError, match="stopped"):
            running.result()
        await commands.shutdown_calibration()        # nothing running: nothing to do

    run(go())
    assert model.calibration_running is False and model.calibrated is False


def test_a_take_over_during_the_sweep_ends_the_run_at_once(bench: Bench) -> None:
    bench.block[1] = asyncio.Event()

    async def go() -> None:
        await esp._hydrate()
        running = asyncio.create_task(
            commands.dispatch("calibrate_geometry", {"preset": "quick"}))
        await until(lambda: bench.waiting == 1, running)
        bench.rig.hold(PHONE)                        # the phone forces a take-over
        await esp.fetch_state()                      # …and the server hears of it
        with pytest.raises(commands.CommandError, match="taken over by EasyScanner on Pixel"):
            await running

    run(go())
    # Not at the next move: the photograph it was waiting for is the last thing it did.
    assert len(bench.shots) == 1 and bench.waiting == 1
    assert model.calibration_running is False and model.calibrated is False
    assert "taken over" in model.calib_last_run["refused"]
    assert bench.rig.holder["owner"] == "phone-7f3a"     # and it was not taken back


def test_a_stop_during_the_solve_applies_nothing(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    solving, let_go = threading.Event(), threading.Event()

    def slow_solve(*_a: Any, **_kw: Any) -> Any:
        solving.set()
        let_go.wait(10.0)
        raise calibration.CalibrationRefused("too late to matter")

    monkeypatch.setattr(calibration, "solve", slow_solve)

    async def go() -> None:
        await esp._hydrate()
        running = asyncio.create_task(
            commands.dispatch("calibrate_geometry", {"preset": "quick"}))
        await until(solving.is_set, running)
        assert (bench.rig.light, bench.rig.holder) == ("off", None)   # already given back
        await commands.dispatch("stop", {})
        with pytest.raises(commands.CommandError, match="stopped"):
            await running
        let_go.set()

    try:
        run(go())
    finally:
        let_go.set()
    assert model.calibration_running is False and model.calibrated is False
    assert model.calib_map is None and model.calib_last_run is None
    assert model.calib_progress["phase"] == "failed"


def test_a_solve_that_blows_up_is_a_refusal_with_its_reason(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_a: Any, **_kw: Any) -> Any:
        raise cv2.error("(-215:Assertion failed) in function 'somewhere'")

    monkeypatch.setattr(calibration, "solve", broken)

    async def go() -> None:
        await esp._hydrate()
        with pytest.raises(commands.CommandError, match="the solve failed"):
            await commands.dispatch("calibrate_geometry", {"preset": "quick"})

    run(go())
    assert "Assertion failed" in model.calib_last_run["refused"]
    assert model.calibrated is False and model.calibration_running is False
    assert (bench.rig.light, bench.rig.holder) == ("off", None)


def test_the_operator_cannot_move_or_shoot_into_a_sweep(bench: Bench) -> None:
    bench.block[1] = asyncio.Event()

    async def go() -> None:
        await esp._hydrate()
        running = asyncio.create_task(
            commands.dispatch("calibrate_geometry", {"preset": "quick"}))
        await until(lambda: bench.waiting == 1, running)
        moves = len(bench.moves)
        for name, args in (("move", {"az": 10.0}), ("jog", {"axis": "az", "delta_deg": 5.0}),
                           ("take_shot", {}), ("start_scan", {}),
                           ("calibrate_geometry", {"preset": "quick"})):
            with pytest.raises((commands.CommandError, RuntimeError),
                               match="geometry calibration is running"):
                await commands.dispatch(name, args)
        checked = await commands.dispatch("test_calibration_accuracy", {})
        assert checked["located"] is False and len(bench.moves) == moves
        assert bench.waiting == 1 and len(bench.shots) == 1      # no shot was slipped in
        await commands.dispatch("stop", {})
        with pytest.raises(commands.CommandError, match="stopped"):
            await running

    run(go())


# ── the camera the solve starts from ─────────────────────────────────────


def test_the_starting_camera_is_what_the_capture_node_reports() -> None:
    reported = {"fx": 2600.0, "fy": 2610.0, "cx": 2040.0, "cy": 1530.0,
                "dist": [0.05, -0.1, 0.0, 0.0, 0.0], "width": 4080, "height": 3060}
    start, info = calibration.starting_camera(
        (4080, 3060), {"id": "s", "easyscanner": {"intrinsics": reported}}, None)
    assert info["source"] == "capture_node" and "capture node reports" in info["detail"]
    assert (start.fx, start.fy, start.cx, start.cy) == (2600.0, 2610.0, 2040.0, 1530.0)
    assert start.dist == (0.05, -0.1, 0.0, 0.0, 0.0)

    # Only k1 and k2 of the distortion: the solve refines those two, and the
    # rest of a node's list may not be in OpenCV's order.
    listed = {**reported, "dist": [0.05, -0.1, 0.02, 0.003, -0.004]}
    start, _ = calibration.starting_camera(
        (4080, 3060), {"easyscanner": {"intrinsics": listed}}, None)
    assert start.dist == (0.05, -0.1, 0.0, 0.0, 0.0)

    # The same camera at half the size: scaled, pixel centres on the integers.
    half, info = calibration.starting_camera(
        (2040, 1530), {"easyscanner": {"intrinsics": reported}}, None)
    assert info["source"] == "capture_node"
    assert half.fx == pytest.approx(1300.0) and half.cx == pytest.approx(1019.75)

    # In the capabilities instead, as a K matrix.
    K = [[900.0, 0.0, 640.0], [0.0, 905.0, 360.0], [0.0, 0.0, 1.0]]
    start, info = calibration.starting_camera(
        (1280, 720), {"id": "s"}, {"intrinsics": {"K": K, "image_size": [1280, 720]}})
    assert info["source"] == "capture_node" and start.fy == 905.0 and start.dist == (0.0,) * 5


@pytest.mark.parametrize("record", [
    None, {}, {"id": "s"}, {"easyscanner": {}}, {"easyscanner": {"intrinsics": None}},
    {"easyscanner": {"intrinsics": {"fx": 1.0}}},                       # incomplete
    {"easyscanner": {"intrinsics": {"fx": "x", "fy": 1, "cx": 1, "cy": 1}}},
    {"easyscanner": {"intrinsics": {"fx": -5, "fy": 1, "cx": 1, "cy": 1}}},
    {"easyscanner": {"intrinsics": {"fx": float("nan"), "fy": 1, "cx": 1, "cy": 1}}},
    # no image size: nothing says they are for this photograph
    {"easyscanner": {"intrinsics": {"fx": 2600, "fy": 2600, "cx": 2040, "cy": 1530}}},
    {"easyscanner": {"intrinsics": {"fx": 2600, "fy": 2600, "cx": 2040, "cy": 1530,
                                    "width": 4080}}},
    # a principal point outside the image; a focal length no lens has
    {"easyscanner": {"intrinsics": {"fx": 2600, "fy": 2600, "cx": 5000, "cy": 1530,
                                    "width": 4080, "height": 3060}}},
    {"easyscanner": {"intrinsics": {"fx": 60000, "fy": 60000, "cx": 2040, "cy": 1530,
                                    "width": 4080, "height": 3060}}},
    {"easyscanner": {"intrinsics": {"fx": 400, "fy": 400, "cx": 2040, "cy": 1530,
                                    "width": 4080, "height": 3060}}},
    # solved on another crop of the sensor: not this camera
    {"easyscanner": {"intrinsics": {"fx": 1000, "fy": 1000, "cx": 960, "cy": 540,
                                    "width": 1920, "height": 1080}}},
])
def test_without_reported_intrinsics_the_start_is_a_typical_field_of_view(
    record: dict[str, Any] | None,
) -> None:
    start, info = calibration.starting_camera((4080, 3060), record, {"vendor": "easyscanner"})
    assert info["source"] == "field_of_view" and "reports no intrinsics" in info["detail"]
    assert start.fx == start.fy == pytest.approx(0.70 * 4080)
    assert (start.cx, start.cy) == (2039.5, 1529.5) and start.dist == (0.0,) * 5


def test_the_exif_focal_length_is_the_start_when_the_node_reports_none(tmp_path: Path) -> None:
    """A phone that reports no intrinsics still writes its lens into every
    photograph: the 35 mm-equivalent focal length. That is the start then —
    a few percent off, where a typical field of view can be a fifth off."""
    from PIL import Image

    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 23                # FocalLengthIn35mmFilm, mm
    Image.new("RGB", (408, 306)).save(tmp_path / "000.jpg", exif=exif)
    # 23 mm on the 43.27 mm diagonal of the 35 mm frame, on this image's 510 px.
    assert calibration.exif_focal_px(tmp_path, (408, 306)) == pytest.approx(271.09, abs=0.01)
    # The Galaxy S24's main camera at full size: the 2711 px of the first run.
    assert 23 * math.hypot(4080, 3060) / 43.27 == pytest.approx(2711, abs=1)

    start, info = calibration.starting_camera((4080, 3060), None, None, exif_focal=2711.0)
    assert info["source"] == "exif" and "EXIF" in info["detail"]
    assert (start.fx, start.fy, start.cx, start.cy) == (2711.0, 2711.0, 2039.5, 1529.5)
    assert start.dist == (0.0,) * 5

    # What the capture node reports still comes first.
    reported = {"fx": 2600.0, "fy": 2610.0, "cx": 2040.0, "cy": 1530.0,
                "width": 4080, "height": 3060}
    start, info = calibration.starting_camera(
        (4080, 3060), {"easyscanner": {"intrinsics": reported}}, None, exif_focal=2711.0)
    assert info["source"] == "capture_node" and start.fx == 2600.0
    # A focal length no lens has is not a start.
    for nonsense in (90000.0, 40.0):
        _, info = calibration.starting_camera((4080, 3060), None, None, exif_focal=nonsense)
        assert info["source"] == "field_of_view"

    # Photographs without the tag, and a folder without photographs: no start.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert calibration.exif_focal_px(plain, (408, 306)) is None
    Image.new("RGB", (408, 306)).save(plain / "000.jpg")
    assert calibration.exif_focal_px(plain, (408, 306)) is None


def test_a_result_the_gate_refuses_is_never_applied(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The solve finished and gave numbers, but the solver's own gate says
    they are not a machine (the first real run: an elevation axis 18 degrees
    out of level, an EL encoder at 45 %). Nothing is applied, the reason is
    where the operator looks, and the run's files are kept and say the same."""
    real_solve = calibration.solve
    why = "the elevation axis came out -18.4 deg out of level (limit 8)"

    def solve(*args: Any, **kw: Any) -> Any:
        cal, info = real_solve(*args, **kw)
        assert cal.accepted                           # this synthetic rig IS sound
        cal.acceptance = {**cal.acceptance, "ok": False, "reasons": [why]}
        return cal, info

    monkeypatch.setattr(calibration, "solve", solve)

    async def go() -> None:
        await esp._hydrate()
        with pytest.raises(commands.CommandError, match="not a machine") as refused:
            await commands.dispatch("calibrate_geometry", {"preset": "quick"})
        assert why in str(refused.value)

    run(go())
    assert model.calibrated is False and model.calib_map is None
    assert model.calibration_status == "none" and model.calibration_running is False
    assert model.calib_report is None
    last = model.calib_last_run
    assert last["ok"] is False and last["applied"] is False and why in last["refused"]
    assert last["acceptance"]["reasons"] == [why]
    assert model.calib_progress["phase"] == "refused"
    assert (bench.rig.light, bench.rig.holder) == ("off", None)
    saved = json.loads((Path(last["run_dir"]) / "report.json").read_text(encoding="utf-8"))
    assert saved["ok"] is False and saved["rig"]["accepted"] is False
    assert (Path(last["run_dir"]) / "map.json").is_file()


# ── a saved run, solved again ────────────────────────────────────────────


def test_a_saved_run_is_solved_again_without_a_sweep(solved: dict[str, Any]) -> None:
    """`calibrate_geometry {"run": name}`: the photographs and poses.csv a
    sweep left behind, through the same solve, gate and report — and nothing
    moves, nothing is photographed, the rig is not spoken to."""
    first, again = solved["report"], solved["resolved"]
    assert solved["resolve_was_quiet"]
    assert again["ok"] is True and again["applied"] is False
    assert again["resolved"] == {"run": solved["run_dir"].name,
                                 "stamps": "recorded by the sweep"}
    assert again["preset"] == "quick" and again["run_dir"] == first["run_dir"]
    # The same photographs, the same solver: the same machine and camera.
    for key in ("turntable_cx_mm", "rocker_tilt_deg", "el_encoder_scale"):
        assert again["machine"][key] == pytest.approx(first["machine"][key], abs=1e-6)
    for key in ("fx", "cx", "cy"):
        assert again["camera"][key] == pytest.approx(first["camera"][key], abs=1e-3)
    assert again["holdout"] == first["holdout"] and again["photos"] == first["photos"]
    assert again["warnings"] == first["warnings"]
    assert again["camera_start"]["source"] == "field_of_view"
    # A dry run changes nothing of the calibration in the model — only the
    # last run's report is the dry run's own (and the fixture's accuracy
    # check left its message in between).
    for field in set(CALIBRATION_FIELDS) - {"calib_last_run", "calib_test_msg"}:
        assert solved["model_after_resolve"][field] == solved["model"][field], field
    assert solved["model_after_resolve"]["calib_last_run"]["applied"] is False
    # What the sweep recorded for a solve that comes later.
    info = solved["run_info"]
    assert info["schema"] == "orbiter.calibration_run" and info["preset"] == "quick"
    assert info["encoder_zero"] == solved["model"]["calib_encoder_zero"]
    assert info["motor_cal"] == solved["model"]["calib_motor_cal"]
    assert info["rig_id"] == "rig-a" and info["group"] == solved["model"]["calib_landmarks"]
    assert len(info["visits"]) == 18 and sum(v["repeat"] for v in info["visits"]) == 2
    assert info["camera_start"]["source"] == "field_of_view"
    # The report and the map of the solve before are kept, not overwritten.
    names = solved["files_after_resolve"]
    assert {"report.json", "map.json", "run.json", "poses.csv"} <= set(names)
    assert len([n for n in names if n.startswith("report.") and n != "report.json"]) == 1
    assert len([n for n in names if n.startswith("map.") and n != "map.json"]) == 1
    saved = json.loads((solved["run_dir"] / "report.json").read_text(encoding="utf-8"))
    assert saved["resolved"]["run"] == solved["run_dir"].name and saved["applied"] is False


RUN = "20261115-104713"
NOT_A_MACHINE = "the elevation axis came out -18.4 deg out of level (limit 8)"


def saved_run(solved: dict[str, Any], storage: Path, record: bool = True) -> Path:
    """A copy of the fixture's swept run in this bench's storage, as a folder
    a sweep left behind — with or without the sweep's own record."""
    folder = storage / "calibrations" / RUN
    shutil.copytree(solved["run_dir"], folder, ignore=shutil.ignore_patterns(
        "report*", "map*", *([] if record else ["run.json"])))
    return folder


def solve_from_memory(solved: dict[str, Any], mp: pytest.MonkeyPatch,
                      accept: bool = True) -> list[Path]:
    """In place of the solve: what the fixture's real solve of these very
    photographs returned (the real solve of a saved folder is the fixture's
    own re-solve). Returns the folders it was asked to solve."""
    cal, info = solved["solved_once"]
    asked: list[Path] = []

    def solve(run_dir: Path, _angles: Any, start: mm.Intrinsics,
              start_info: dict[str, Any], *_rest: Any) -> Any:
        asked.append(run_dir)
        start_info.update(fx=start.fx, fy=start.fy, cx=start.cx, cy=start.cy,
                          dist=[float(v) for v in start.dist])
        if accept:
            return cal, info
        return dataclasses.replace(cal, acceptance={
            **cal.acceptance, "ok": False, "reasons": [NOT_A_MACHINE]}), info

    mp.setattr(calibration, "solve", solve)
    return asked


def rig_off() -> None:
    """The server as it is with the rig switched off: no zeros, no motor
    calibration, no EL zero known."""
    model.update(esp_online=False, encoder_zero={}, encoder_zero_initialized=False,
                 motor_cal=None)


def test_a_saved_run_is_applied_with_the_rig_switched_off(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result goes into the model as a sweep's would, stamped with the
    encoder zeros and the motor calibration the SWEEP recorded — so it is not
    called stale when the rig comes back unchanged, and is when a zero moved."""
    folder = saved_run(solved, tmp_path)
    asked = solve_from_memory(solved, monkeypatch)
    rig_off()

    async def go() -> dict[str, Any]:
        return await commands.dispatch("calibrate_geometry", {"run": RUN})

    report = run(go())
    assert asked == [folder]
    assert bench.moves == [] and bench.shots == [] and bench.rig.posts() == []
    assert report["ok"] is True and report["applied"] is True
    assert report["resolved"] == {"run": RUN, "stamps": "recorded by the sweep"}
    assert report["photos"]["planned"] == report["photos"]["taken"] == 18
    recorded = solved["run_info"]
    assert model.calibrated is True and model.calib_report == report
    assert model.calib_encoder_zero == recorded["encoder_zero"]
    assert model.calib_motor_cal == recorded["motor_cal"]
    assert model.calib_map is not None and model.calib_rig_id == "rig-a"
    assert model.calibration_status == "current"           # nothing to compare with yet
    assert model.calib_progress["phase"] == "done" and model.calibration_running is False
    assert json.loads((folder / "report.json").read_text(encoding="utf-8"))["applied"] is True
    # The rig comes back as it was: still current.
    model.update(encoder_zero=dict(recorded["encoder_zero"]),
                 motor_cal=copy.deepcopy(MOTORS))
    assert (model.calibration_status, model.calibration_stale_reason) == ("current", "")
    # ...and with the EL zero somewhere else: stale, and says which.
    moved = {**recorded["encoder_zero"],
             "el_zero_raw_deg": recorded["encoder_zero"]["el_zero_raw_deg"] + 1.0}
    model.update(encoder_zero=moved)
    assert model.calibration_status == "stale"
    assert "EL encoder zero changed" in model.calibration_stale_reason


def test_a_folder_from_before_the_record_takes_the_rigs_present_stamps(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No run.json: the encoder zeros and motor calibration the photographs
    were taken under are not known. With the rig connected its present ones
    stand in, and the report says that this is an assumption. The stops are
    what poses.csv says — encoder angles, no commanded ones."""
    folder = saved_run(solved, tmp_path, record=False)
    (folder / "003.jpg").unlink()                        # one photograph went missing
    solve_from_memory(solved, monkeypatch)
    model.update(motor_cal=copy.deepcopy(MOTORS))

    async def go() -> dict[str, Any]:
        await esp._hydrate()
        return await commands.dispatch("calibrate_geometry", {"run": RUN})

    report = run(go())
    assert report["applied"] is True and report["preset"] == "saved run"
    assert report["resolved"] == {"run": RUN, "stamps": "the rig's present ones"}
    assert "does not record the encoder zeros" in report["warnings"][0]
    assert "takes them not to have changed" in report["warnings"][0]
    assert model.calib_encoder_zero == dict(model.encoder_zero) != {}
    assert model.calib_motor_cal["el"]["steps_per_deg"] == 90.0
    photos = report["photos"]
    assert (photos["planned"], photos["taken"]) == (18, 17)
    angles = calibration.read_poses(folder)
    assert photos["lost"] == [{"az": angles["003.jpg"][0], "el": angles["003.jpg"][1],
                               "why": "the photograph is not in the run's folder"}]
    assert bench.moves == [] and bench.shots == []


def test_an_unrecorded_run_applied_with_the_rig_off_carries_no_stamp(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit, stated: nothing recorded and nothing to ask. The calibration
    is applied unstamped and says so. It is not called stale when the rig
    comes back — and it cannot be when a zero is changed afterwards either."""
    saved_run(solved, tmp_path, record=False)
    solve_from_memory(solved, monkeypatch)
    rig_off()

    async def go() -> dict[str, Any]:
        return await commands.dispatch("calibrate_geometry", {"run": RUN})

    report = run(go())
    assert report["applied"] is True and report["resolved"]["stamps"] == "none"
    note = report["warnings"][0]
    assert "carries no such stamp" in note and "will not mark it stale" in note
    assert model.calib_encoder_zero is None and model.calib_motor_cal is None
    assert model.calibration_status == "current"
    model.update(encoder_zero=dict(ZEROS), motor_cal=copy.deepcopy(MOTORS))
    assert model.calibration_status == "current"          # the rig is back, unchanged
    model.update(encoder_zero={**ZEROS, "el_zero_raw_deg": 150.0})
    assert model.calibration_status == "current"          # the limit: nothing to compare


@pytest.mark.parametrize(("damage", "lost"), [
    ({"motor_cal": {"az": {"steps_per_deg": 61.2}}}, "motor calibration"),      # no EL
    ({"motor_cal": {"az": {"steps_per_deg": "fast"}, "el": {}}}, "motor calibration"),
    ({"motor_cal": None}, "motor calibration"),
    ({"encoder_zero": None}, "encoder zeros"),
    ({"encoder_zero": "141.5", "motor_cal": [1, 2]}, "encoder zeros and motor calibration"),
])
def test_a_damaged_record_gives_no_stamp_rather_than_a_bad_one(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    damage: dict[str, Any], lost: str,
) -> None:
    """What the staleness check reads must be in the shape it reads: a stamp
    it would trip over is dropped, and the report says which one is missing.
    The rig coming back then updates the model without an error."""
    folder = saved_run(solved, tmp_path)
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    (folder / "run.json").write_text(json.dumps({**record, **damage}), encoding="utf-8")
    solve_from_memory(solved, monkeypatch)
    rig_off()

    async def go() -> dict[str, Any]:
        return await commands.dispatch("calibrate_geometry", {"run": RUN})

    report = run(go())
    assert report["applied"] is True
    assert f"the sweep recorded no usable {lost}" in report["warnings"][0]
    if "motor" in lost:
        assert model.calib_motor_cal is None
    else:
        assert model.calib_motor_cal == record["motor_cal"]
    if "encoder" in lost:
        assert model.calib_encoder_zero is None
    model.update(encoder_zero=dict(ZEROS), motor_cal=copy.deepcopy(MOTORS))
    assert model.calibration_status == "current"


def test_a_saved_run_the_gate_refuses_is_not_applied(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = saved_run(solved, tmp_path)
    solve_from_memory(solved, monkeypatch, accept=False)

    async def go() -> None:
        with pytest.raises(commands.CommandError, match="not a machine") as refused:
            await commands.dispatch("calibrate_geometry", {"run": RUN})
        assert NOT_A_MACHINE in str(refused.value)

    run(go())
    assert model.calibrated is False and model.calib_map is None and model.calib_report is None
    last = model.calib_last_run
    assert last["ok"] is False and last["applied"] is False and NOT_A_MACHINE in last["refused"]
    assert last["resolved"]["run"] == RUN
    assert model.calib_progress["phase"] == "refused" and model.calibration_running is False
    saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert saved["ok"] is False and saved["rig"]["accepted"] is False


@pytest.mark.parametrize("name", [
    "../" + RUN, "..", ".", "", "   ", "a/b", "a\\b", RUN + "/..", "C:" + RUN, "nowhere",
    "a-file", RUN + ".", RUN.replace("-", "/"), 20261115, ["x"], None,
])
def test_only_the_bare_name_of_a_saved_run_is_taken(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    name: Any,
) -> None:
    """The name comes in over the wire: no path, nothing that climbs out of
    the calibrations folder, nothing that is not a folder a sweep left."""
    saved_run(solved, tmp_path)
    (tmp_path / "calibrations" / "a-file").write_text("not a run")
    (tmp_path / RUN).mkdir()                              # a folder beside calibrations/
    asked = solve_from_memory(solved, monkeypatch)

    async def go() -> None:
        with pytest.raises(commands.CommandError, match="calibrate_geometry"):
            await commands.dispatch("calibrate_geometry", {"run": name})

    run(go())
    assert asked == [] and model.calibrated is False and model.calibration_running is False
    if isinstance(name, str):
        assert model.calib_last_run["ok"] is False and model.calib_last_run["run_dir"] is None


def test_a_saved_run_needs_its_angles_and_its_photographs(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = saved_run(solved, tmp_path)
    asked = solve_from_memory(solved, monkeypatch)
    poses = (folder / "poses.csv").read_text(encoding="utf-8")

    async def refused(says: str) -> None:
        with pytest.raises(commands.CommandError, match=says):
            await commands.dispatch("calibrate_geometry", {"run": RUN})

    (folder / "poses.csv").write_text(poses + "017.jpg,north,25\n", encoding="utf-8")
    run(refused("poses.csv line 20 is not `image,az,el`"))
    (folder / "poses.csv").write_text("image,az,el\n", encoding="utf-8")
    run(refused("poses.csv lists no photograph"))
    (folder / "poses.csv").write_text(poses + "000.jpg,15,25\n", encoding="utf-8")
    run(refused("lists 000.jpg twice"))
    (folder / "poses.csv").write_text(poses + "..,15,25\n", encoding="utf-8")
    run(refused("line 20 is not usable"))
    (folder / "poses.csv").unlink()
    run(refused("has no poses.csv"))
    (folder / "poses.csv").write_text(poses, encoding="utf-8")
    for photo in folder.glob("*.jpg"):
        photo.unlink()
    run(refused("has no photographs"))
    assert asked == [] and model.calibrated is False
    assert "has no photographs" in model.calib_last_run["refused"]


def test_a_saved_run_of_other_tiles_or_another_rig_is_refused(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = saved_run(solved, tmp_path)
    asked = solve_from_memory(solved, monkeypatch)
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))

    async def refused(says: str) -> None:
        with pytest.raises(commands.CommandError, match=says):
            await commands.dispatch("calibrate_geometry", {"run": RUN})

    (folder / "run.json").write_text(json.dumps(
        {**record, "group": {**record["group"], "square_mm": 24.0}}), encoding="utf-8")
    run(refused("photographed with other tiles"))
    (folder / "run.json").write_text(json.dumps({**record, "rig_id": "rig-b"}),
                                     encoding="utf-8")
    run(refused("photographed on rig rig-b"))
    assert asked == [] and model.calibrated is False


def test_a_saved_run_waits_its_turn_and_needs_no_el_zero(
    bench: Bench, solved: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_run(solved, tmp_path)
    asked = solve_from_memory(solved, monkeypatch)

    async def go(body: dict[str, Any]) -> Any:
        return await commands.dispatch("calibrate_geometry", body)

    for busy, says in (({"scan_running": True}, "a scan is running"),
                       ({"calibration_running": True}, "a geometry calibration is running")):
        model.update(**busy)
        with pytest.raises(commands.CommandError, match=says):
            run(go({"run": RUN}))
        model.update(**{key: False for key in busy})
    assert asked == []
    # The EL zero is the sweep's precondition, not the solve's.
    model.update(encoder_zero_initialized=False)
    with pytest.raises(commands.CommandError, match="EL encoder zero is not set"):
        run(go({"preset": "quick"}))
    report = run(go({"run": RUN, "apply": False}))
    assert report["ok"] is True and report["applied"] is False and model.calibrated is False
    assert len(asked) == 1 and bench.moves == []


# ── landmark groups ──────────────────────────────────────────────────────


def test_the_platform_tiles_are_the_documented_example() -> None:
    group = ModelState().landmark_groups[0]
    assert group == {"name": "platform", "kind": "tile", "dictionary": "DICT_5X5_100",
                     "id_first": 70, "id_last": 97, "squares": [3, 3], "square_mm": 24.0,
                     "marker_mm": 17.76, "print_scale": 0.94, "prefix": "P"}
    spec = calibration.group_spec(group)
    # Designed at 24 mm, printed at 94 %: what a ruler says.
    assert spec.square_mm == pytest.approx(22.56) and spec.marker_mm == pytest.approx(16.694, abs=1e-3)
    assert spec.keys() == [f"P{n}" for n in range(1, 8)]
    assert [spec.marker_ids(k) for k in ("P1", "P7")] == [(70, 71, 72, 73), (94, 95, 96, 97)]
    assert spec == mm.PLATFORM or (spec.square_mm, spec.name) == (mm.PLATFORM.square_mm, "platform")


def test_set_landmark_groups_stores_what_makes_a_map(bench: Bench) -> None:
    bigger = {**model.landmark_groups[0], "print_scale": 1.0}
    walls = {"name": "walls", "kind": "tile", "dictionary": "DICT_4X4_50", "id_first": 0,
             "id_last": 31, "squares": [3, 3], "square_mm": 45.0, "marker_mm": 33.3,
             "prefix": "C"}
    out = run(commands.dispatch("set_landmark_groups", {"groups": [bigger, walls]}))
    assert [g["name"] for g in model.landmark_groups] == ["platform", "walls"]
    assert model.landmark_groups[1]["print_scale"] == 1.0 and out["calib_group"] == "platform"
    assert [g.name for g in calibration.map_config().groups] == ["platform", "walls"]
    assert calibration.map_config().group("platform").square_mm == 24.0


@pytest.mark.parametrize(("groups", "says"), [
    (None, "at least one"), ([], "at least one"), (["platform"], "is an object"),
    ([{"name": "platform"}], "bad or missing field"),
    ([{"name": "p", "dictionary": "DICT_9X9_9", "id_first": 0, "id_last": 7,
       "square_mm": 20, "marker_mm": 15}], "unknown ArUco dictionary"),
    ([{"name": "p", "dictionary": "DICT_5X5_100", "id_first": 70, "id_last": 97,
       "square_mm": 15, "marker_mm": 20}], "must be larger than its"),
    ([{"name": "p", "dictionary": "DICT_5X5_100", "id_first": 70, "id_last": 97,
       "square_mm": 24, "marker_mm": 17.76, "print_scale": 0}], "is not a scale"),
    ([{"name": "a", "dictionary": "DICT_5X5_100", "id_first": 70, "id_last": 97,
       "square_mm": 24, "marker_mm": 17.76},
      {"name": "b", "dictionary": "DICT_5X5_100", "id_first": 90, "id_last": 97,
       "square_mm": 24, "marker_mm": 17.76}], "both claim ids"),
    ([{"name": "walls", "dictionary": "DICT_4X4_50", "id_first": 0, "id_last": 31,
       "square_mm": 45, "marker_mm": 33.3}], "calibrated on group 'platform'"),
])
def test_landmark_groups_that_cannot_make_a_map_are_refused(
    bench: Bench, groups: Any, says: str,
) -> None:
    before = copy.deepcopy(model.landmark_groups)
    with pytest.raises(commands.CommandError, match=says):
        run(commands.dispatch("set_landmark_groups", {"groups": groups}))
    assert model.landmark_groups == before


# ── state files, old and new ─────────────────────────────────────────────


def calibrated_on_tiles(state: ModelState) -> None:
    state.update(
        calibrated=True, calib_rig_id="rig-a", rig_id="rig-a",
        calib_extrinsic={"rvec": [0.0, 0.0, 0.0], "t": [430.0, 0.0, 0.0]},
        calib_map_world={"rvec": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        calib_map={"name": "platform", "landmarks": []},
        calib_landmarks=landmark_key(state.landmark_groups[0]))


def test_a_state_file_from_the_single_board_calibration_still_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Everything the old calibration persisted, as a rig calibrated that way
    has it on disk. It loads; the rig is reported as needing calibration; and
    scans are refused until it is calibrated on the tile map (or reset)."""
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    old = {
        "calibrated": True, "calib_rig_id": "rig-a",
        "calib_extrinsic": {"rvec": [2.2, 0.01, -2.2], "t": [292.2, 1.0, 41.0]},
        "calib_board_world": {"rvec": [0.0, 0.0, 0.1], "t": [3.0, -2.0, -40.0]},
        "calib_encoder_zero": dict(ZEROS), "calib_motor_cal": None,
        "rocker_correction": {"rvec": [0.01, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        "az_encoder_correction": [0.1, 0.2], "el_encoder_scale": 1.02,
        "turntable_axis": [3.0, 0.0], "arm_radius_mm": 292.2, "camera_offset_mm": 41.0,
        "camera_fx": 1234.0, "camera_fy": 1230.0, "camera_cx": 950.0, "camera_cy": 545.0,
        "camera_distortion": [0.1, -0.2, 0.0, 0.0, 0.0],
        "charuco_squares_x": 8, "charuco_squares_y": 8, "charuco_square_length_mm": 36.0,
        "charuco_marker_length_mm": 26.64, "aruco_dict_id": 5,
        "camera_url": "http://phone:8080", "esp_ip": "orbiter.local",
        "motion_plan": {"mode": "discrete", "discrete": {"actions": ["photo"]}},
        "encoder_zero_initialized": True, "some_field_from_the_future": 1,
    }
    (tmp_path / "orbiter_state.json").write_text(json.dumps(old), encoding="utf-8")
    state = ModelState.load()
    state.update(rig_id="rig-a", encoder_zero=dict(ZEROS))

    # What is not about the board came through untouched.
    assert state.camera_url == "http://phone:8080" and state.camera_fx == 1234.0
    assert state.encoder_zero_initialized is True and state.el_encoder_scale == 1.02
    # The board is gone from the model; the tile map has its defaults.
    for gone in ("charuco_squares_x", "aruco_dict_id", "calib_board_world"):
        assert not hasattr(state, gone)
    assert state.landmark_groups[0]["name"] == "platform" and state.calib_map is None
    # Reported as needing calibration, with the reason.
    assert state.calibration_status == "stale"
    assert "single-board calibration" in state.calibration_stale_reason
    assert "tile map" in state.calibration_stale_reason
    # Saving it again does not bring the board back.
    state.save()
    saved = json.loads((tmp_path / "orbiter_state.json").read_text(encoding="utf-8"))
    assert "calib_board_world" not in saved and "charuco_squares_x" not in saved
    assert saved["calibrated"] is True and saved["calib_map"] is None

    # Reset is the way out without calibrating.
    state.reset_calibration()
    assert state.calibration_status == "none" and state.calib_extrinsic is None
    assert state.camera_fx == 1234.0          # the camera is not part of a reset


def test_a_scan_is_refused_on_a_rig_calibrated_the_old_way(
    bench: Bench, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model.update(calibrated=True, calib_rig_id="rig-a",
                 calib_extrinsic={"rvec": [0.0, 0.0, 0.0], "t": [292.0, 0.0, 41.0]})
    assert model.calibration_status == "stale"
    with pytest.raises(commands.CommandError, match="single-board calibration"):
        run(commands.dispatch("start_scan", {}))
    assert bench.moves == [] and bench.rig.posts() == []


def test_other_tiles_make_the_calibration_stale() -> None:
    state = ModelState()
    calibrated_on_tiles(state)
    assert state.calibration_status == "current"
    # The sheet is measured again and the print scale corrected.
    state.update(landmark_groups=[{**state.landmark_groups[0], "print_scale": 0.95}])
    assert state.calibration_status == "stale"
    assert "other tiles" in state.calibration_stale_reason
    state.update(landmark_groups=ModelState().landmark_groups)
    assert state.calibration_status == "current"
    # A group that has nothing to do with the rig does not.
    state.update(landmark_groups=[*state.landmark_groups, {
        "name": "walls", "kind": "tile", "dictionary": "DICT_4X4_50", "id_first": 0,
        "id_last": 31, "squares": [3, 3], "square_mm": 45.0, "marker_mm": 33.3,
        "print_scale": 1.0, "prefix": "C"}])
    assert state.calibration_status == "current"


def test_reset_drops_everything_a_calibration_writes() -> None:
    state = ModelState()
    calibrated_on_tiles(state)
    state.update(calib_report={"ok": True}, calib_last_run={"ok": True})
    state.reset_calibration()
    fresh = ModelState()
    for name in CALIBRATION_FIELDS:
        assert getattr(state, name) == getattr(fresh, name), name
    assert state.calibration_status == "none"
    assert state.landmark_groups == fresh.landmark_groups       # the tiles are not


def test_test_accuracy_without_a_calibration_says_so(bench: Bench) -> None:
    out = run(commands.dispatch("test_calibration_accuracy", {}))
    assert out["located"] is False and "no calibration" in model.calib_test_msg
    assert bench.shots == []
