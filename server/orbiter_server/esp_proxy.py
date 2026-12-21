"""Async proxy to the ESP32 firmware — the storage-api is the sole point of
contact with the device (Viser-pattern migration).

Live state has two paths, primary + fallback:

  * **Stream** — a persistent WebSocket to the firmware's `/ws/log` consumes
    `pose` (~10 Hz), `task` and `log` frames. This is the low-latency primary
    path and the only source of firmware log lines.
  * **Poll** — `GET /state` at ~4 Hz, *dormant while the stream is fresh*.
    It activates whenever no `pose` frame has arrived within `_POSE_STALE_S`,
    so az/el/motion/motors/runner stay live even when the WS stream is
    unavailable (e.g. a firmware build whose `/ws/log` never emits).

Commands (`/move`, `/calibrate`, ...) are request/response over REST.

This server is no longer the only client: a phone app drives the same rig
directly. The firmware arbitrates with a control lease (`/control/claim`), and
this proxy is a polite client of it — it claims the lease for its own long
runs (`run_lease`), renews it, sends `X-Orbiter-Owner` while it holds it, and
reports a refusal as `EspHeld` so the UI can say who is driving. Every part of
that degrades to the old behaviour on a firmware without the lease.

See API.md (`GET /ws/log`, `GET /state`) for the contracts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Callable

import httpx
import websockets

from config import settings
from drive import axes_info, axis_calibrated
from geom.angles import EL_MAX, EL_MIN
from orbiter_model import ModelState, model

log = logging.getLogger("orbiter.esp")

_TERMINAL = {"done", "error", "timeout"}

# Firmware contract: GET /state nests the persisted encoder-zero offsets
# under this key. The firmware's `/calibrate` endpoint writes them — this
# is the on-device encoder zero, NOT the (removed) calibration-board flow.
_FW_ENCODER_ZERO_KEY = "calibration"

#: A `pose` frame older than this means the /ws/log stream isn't delivering —
#: the REST poll takes over until frames resume.
_POSE_STALE_S = 2.0
#: REST /state poll cadence while the stream is stale.
_POLL_INTERVAL_S = 0.25
#: No /ws/log frame for this long ⇒ the socket is silently dead (the ESP
#: rebooted without a TCP FIN, network dropped, …). Forces a reconnect — the
#: firmware emits `pose` at ~10 Hz, so a multi-second gap is never legitimate.
_STREAM_IDLE_TIMEOUT_S = 5.0
#: Read-only diagnostics (/health, /test/encoder) answer at once or not at all
#: (the device is rebooting) — fail fast so a UI poll stays responsive.
_DIAG_TIMEOUT_S = 3.0
#: How long a diagnostic read waits for the HTTP lock before it gives up as
#: "busy" — diagnostics must never queue up ahead of motion commands.
_DIAG_LOCK_WAIT_S = 0.5
#: POST /ota streams ~1-2 MB over the ESP's Wi-Fi, then the device verifies
#: the image before it answers.
_OTA_TIMEOUT_S = 120.0
#: A spin is open loop and the firmware does not stop it at the EL travel
#: limits (API.md, POST /spin), so the proxy does: an EL spin heading out of
#: the travel is stopped this far before the limit — at least
#: `_EL_SPIN_MARGIN_DEG`, more at speed (`_EL_SPIN_MARGIN_S` of travel).
_EL_SPIN_MARGIN_DEG = 3.0
_EL_SPIN_MARGIN_S = 0.4
#: …and stopped outright when the EL reading stops changing for this long
#: while it spins: a stalled stream, a frozen encoder read or a stalled motor
#: all blind the limit check.
_EL_SPIN_FROZEN_S = 0.6
#: After a guard stop, frames still flagging the spin are ignored this long.
_EL_GUARD_QUIET_S = 1.5

#: `light`, `laser` and `control` are in /state only, not in the pose stream,
#: so /state is also read this often while the stream is fresh (the same
#: cadence the throttled poll keeps up during a scan).
_STATE_REFRESH_S = 2.0
#: POST /light modes of a firmware that reports `light` but no capability
#: list (GET /health `capabilities.lights.modes`).
LIGHT_MODES = ("off", "cross", "parallel", "neutral")

#: This server's identity on the rig's control lease. Stable across restarts,
#: so a restarted server renews the lease it held instead of being refused.
LEASE_OWNER = "orbiter-server"
LEASE_LABEL = "Orbiter server"
#: A run's lease: claimed for this long, renewed this often. Three renewals
#: fit in one term, so a couple of lost requests do not drop the lease — and
#: a server that dies mid-run frees the rig within the term.
_LEASE_TTL_S = 30
_LEASE_RENEW_S = 10.0
#: A take-over from the UI: one long term, renewed by the UI while its page
#: is open (commands.take_control), so it ends with the operator, not a timer
#: in this process.
TAKEOVER_TTL_S = 120
#: After a motor calibration is started, /state may still say it is not
#: running for a moment; do not release its lease on that.
_HOLD_GRACE_S = 3.0
#: How long an unanswered GET /health (capabilities) is left alone.
_CAPS_RETRY_S = 10.0
#: Requests that start motion. One of these still waiting for the HTTP
#: channel when `stop_all` runs is dropped instead of being sent after it.
_MOTION_PATHS = frozenset({"/move", "/spin", "/motor/calibrate"})

LogCallback = Callable[[dict[str, Any]], None]


class EspError(RuntimeError):
    """A firmware command was rejected or the device is unreachable."""

    #: The firmware's HTTP status when it answered; None when it did not.
    status: int | None = None


class EspHeld(EspError):
    """The rig's control lease is held by someone else (firmware 409 `held`).
    `holder` is who: `{owner, label, expires_in_s}`."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.status = 409
        self.holder = {
            "owner": str(data.get("owner") or ""),
            "label": str(data.get("label") or data.get("owner") or "another client"),
            "expires_in_s": _seconds(data.get("expires_in_s")),
        }
        super().__init__(
            f"the rig is controlled by {self.holder['label']} "
            f"({self.holder['expires_in_s']:.0f} s left on its lease)")


def _seconds(value: Any) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


class EspBusy(EspError):
    """A diagnostic read gave way to commands holding the HTTP channel."""


class EspProxy:
    """Owns the HTTP command client, the /ws/log stream, the /state poll
    fallback, and the command wrappers."""

    def __init__(self, state: ModelState, esp_ip: str) -> None:
        self.model = state
        self._fallback_ip = esp_ip
        self.base_url = f"http://{esp_ip}"
        self._ws_url = f"ws://{esp_ip}/ws/log"
        #: Called with each firmware log frame. Wired to the WS hub in app.py.
        self.on_log: LogCallback | None = None
        self._client: httpx.AsyncClient | None = None
        self._stream_task: asyncio.Task[None] | None = None
        self._poll_task: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        #: monotonic ts of the last `pose` frame — drives the poll fallback.
        self._last_pose_at = 0.0
        #: one-shot guard so the "degraded to REST poll" notice fires once.
        self._degraded_logged = False
        self._hydrate_task: asyncio.Task[None] | None = None
        #: True once a /state answer from the current device was applied —
        #: until then `model.motor_cal` is unknown, not "not reported".
        self._state_seen = False
        #: EL spin guard state (see `_guard_el_spin`): last reading, when it
        #: last changed, the margin for the running spin, the watchdog and
        #: the pending stop.
        self._last_el: float | None = None
        self._el_changed_at = 0.0
        self._el_spin_margin_deg = _EL_SPIN_MARGIN_DEG
        self._el_guard_quiet_until = 0.0
        self._el_watchdog: asyncio.Task[None] | None = None
        self._el_stop_task: asyncio.Task[None] | None = None
        #: monotonic ts of the last /state answer applied.
        self._last_state_at = 0.0
        #: GET /health `capabilities` of the current device: a dict once read,
        #: {} when its firmware reports none, None while unknown.
        self._caps: dict[str, Any] | None = None
        #: Which of light / laser / control the last /state carried.
        self._state_keys: frozenset[str] = frozenset()
        #: Control lease: monotonic deadline until which this server holds it
        #: (0 = not held), the renewal task of a run, what to call when the
        #: lease is taken away, and the task that releases it when a
        #: firmware-side run ends.
        self._lease_until = 0.0
        self._lease_renew: asyncio.Task[None] | None = None
        self._on_lease_lost: Callable[[], None] | None = None
        self._lease_hold: asyncio.Task[None] | None = None
        #: True from the moment a run of this server starts taking the rig
        #: until its `release` — one run at a time (`acquire_run_lease`).
        self._run_active = False
        #: Counts `stop_all` calls. A motion request notes it when it is made
        #: and is dropped if it changed by the time the request could be sent.
        self._stop_seq = 0
        #: Not before this monotonic time is GET /health asked again after it
        #: failed to answer.
        self._caps_retry_at = 0.0

    # ── lifecycle ───────────────────────────────────────────────────────────

    def _set_endpoints(self, ip: str) -> None:
        self.base_url = f"http://{ip}"
        self._ws_url = f"ws://{ip}/ws/log"

    async def start(self) -> None:
        # Prefer the persisted/discovered IP over the settings default —
        # `model.esp_ip` is loaded from orbiter_state.json (or set by the UI /
        # mDNS discovery before lifespan finished). Falls back to whatever
        # was passed at construction (settings.esp_ip from .env).
        self._set_endpoints(self.model.esp_ip or self._fallback_ip)
        # Keep keep-alive enabled (forcing fresh TCP per request triggered
        # `httpcore.ReadError` storms — the firmware can't accept new
        # sockets fast enough). The `_http_lock` below + retry-on-transient
        # errors in `_post` handles the rare WS-into-HTTP cross-talk we
        # logged ("illegal status line: \\x81m...HTTP/1.1 200 OK") without
        # hammering ESP with reconnects.
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=8.0,
            limits=httpx.Limits(max_connections=4),
        )
        # Serialise outgoing HTTP so the /state poll never overlaps with a
        # command (/move, ...) — same firmware-multiplexing concern,
        # mitigated by sequencing rather than reconnecting.
        self._http_lock = asyncio.Lock()
        self._stopping.clear()
        self._stream_task = asyncio.create_task(self._stream_loop())
        self._poll_task = asyncio.create_task(self._poll_loop())
        # React to UI / discovery flipping the device address mid-run.
        self.model.subscribe(self._on_model_update)
        log.info("ESP proxy started — stream %s + /state poll fallback",
                 self._ws_url)

    def _on_model_update(self, patch: dict[str, Any]) -> None:
        """Re-target the proxy when `model.esp_ip` changes (UI / mDNS).
        Subscribers run synchronously inside `model.update()`; the actual
        client + stream swap is async, so we schedule it on the loop."""
        new_ip = patch.get("esp_ip")
        if not new_ip or f"http://{new_ip}" == self.base_url:
            return
        log.info("esp_ip changed → re-targeting %s", new_ip)
        asyncio.get_running_loop().create_task(self._retarget(new_ip))

    async def _retarget(self, new_ip: str) -> None:
        self._set_endpoints(new_ip)
        self._state_seen = False
        # Another device: what the old one could do, and a lease on it, mean
        # nothing here.
        self._caps = None
        self._caps_retry_at = 0.0
        self._state_keys = frozenset()
        self._publish_features()
        self._drop_lease()
        old_client = self._client
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=8.0,
            limits=httpx.Limits(max_connections=4),
        )
        if old_client is not None:
            await old_client.aclose()
        # Restart the /ws/log loop so it dials the new host. The poll loop
        # reads `self._client` each tick and picks up the new base_url
        # without a restart.
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stream_task
        if not self._stopping.is_set():
            self._stream_task = asyncio.create_task(self._stream_loop())
        # Force a fresh liveness verdict — the next stream pose or poll
        # /state will flip it back to True.
        self.model.update(esp_online=False)

    async def stop(self) -> None:
        self._stopping.set()
        # Hand the rig back before going: a lease left behind would lock the
        # phone out until it ran out.
        with contextlib.suppress(Exception):
            await self.release()
        for task in (self._stream_task, self._poll_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if self._client is not None:
            await self._client.aclose()
        log.info("ESP proxy stopped")

    # ── /ws/log stream (primary) ────────────────────────────────────────────

    async def _stream_loop(self) -> None:
        """Hold a WebSocket to the firmware's /ws/log; reconnect with backoff.
        Liveness (`esp_online`) is owned by the poll loop / `pose` frames, so a
        dropped stream does not by itself mark the device offline.

        We disable websockets' own keepalive (`ping_interval=None`), so a
        half-open socket — e.g. the ESP rebooted without sending a TCP FIN —
        would leave `recv()` blocked forever and the stream would never
        reconnect. The per-frame `_STREAM_IDLE_TIMEOUT_S` read timeout detects
        that: the firmware streams `pose` at ~10 Hz, so any multi-second gap
        means the connection is dead and we should reconnect."""
        backoff = 1.0
        while not self._stopping.is_set():
            connected = False
            try:
                async with websockets.connect(
                    self._ws_url,
                    ping_interval=None,   # firmware pings us; we just pong
                    open_timeout=8,
                    close_timeout=4,
                ) as ws:
                    connected = True
                    backoff = 1.0
                    self._hydrate_task = asyncio.create_task(self._hydrate())
                    if self._degraded_logged:
                        # Stream is back after a spell of REST-poll fallback.
                        self._degraded_logged = False
                        log.info("ESP /ws/log reconnected — stream restored")
                        self._emit_log("I", "esp",
                                        "firmware /ws/log stream restored")
                    else:
                        log.info("ESP /ws/log connected")
                    while not self._stopping.is_set():
                        try:
                            raw = await asyncio.wait_for(
                                ws.recv(), timeout=_STREAM_IDLE_TIMEOUT_S)
                        except asyncio.TimeoutError:
                            log.warning(
                                "ESP /ws/log silent >%.0fs — reconnecting",
                                _STREAM_IDLE_TIMEOUT_S)
                            break  # drop the dead socket, reconnect below
                        self._handle_frame(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if connected:
                    log.warning("ESP /ws/log lost: %s", exc)
            if self._stopping.is_set():
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.7, 8.0)

    def _handle_frame(self, raw: str | bytes) -> None:
        """Dispatch one /ws/log frame: pose / task / log."""
        try:
            frame = json.loads(raw)
        except (ValueError, TypeError):
            return
        kind = frame.get("kind")

        if kind == "pose":
            self._last_pose_at = time.monotonic()
            patch: dict[str, Any] = {
                "esp_online": True,
                "motion_state": frame.get("st", "unknown"),
                "motors_on": bool(frame.get("motors", False)),
                "spinning_az": bool(frame.get("sp_az", False)),
                "spinning_el": bool(frame.get("sp_el", False)),
            }
            if "az" in frame:
                patch["az"] = float(frame["az"])
            if "el" in frame:
                patch["el"] = float(frame["el"])
            self.model.update(**patch)
            if "el" in patch:
                self._guard_el_spin(patch["el"])

        elif kind == "task":
            self.model.update(runner={
                "id": frame.get("task_id"),
                "status": frame.get("status"),
                "result": frame.get("result"),
            })
            result = frame.get("result")
            if isinstance(result, dict) and "steps_per_deg" in result:
                # A motor calibration ended: its new result is only in /state.
                self._hydrate_task = asyncio.create_task(self._hydrate())

        elif kind == "log":
            cb = self.on_log
            if cb is not None:
                cb({
                    "level": frame.get("lvl", "I"),
                    "source": "fw",
                    "tag": frame.get("tag", ""),
                    "msg": frame.get("msg", ""),
                    "ts": frame.get("ts_ms"),
                    "seq": frame.get("seq"),
                })

    # ── /state poll (fallback) ──────────────────────────────────────────────

    async def fetch_state(self) -> dict[str, Any]:
        """One-shot `GET /state` + apply to model. Useful when a caller
        needs a field the WS pose stream doesn't carry (encoder_zero,
        runner) and the /state poll has been dormant because the stream
        is fresh."""
        async with self._http_lock:
            resp = await self._client.get("/state")  # type: ignore[union-attr]
        resp.raise_for_status()
        data = resp.json()
        self._apply_state(data)
        return data

    async def _hydrate(self) -> None:
        """One `GET /state` each time the stream (re)connects. The encoder
        zeros are not in the pose frames, and the /state poll stays dormant
        while the stream is fresh — without this the UI would never see them."""
        self._caps = None   # a (re)connect may be a reboot into other firmware
        self._caps_retry_at = 0.0
        for attempt in range(3):
            try:
                await self.fetch_state()
                break
            except Exception as exc:  # noqa: BLE001 — retried, then the next connect
                log.debug("ESP /state hydrate failed (%d/3): %s", attempt + 1, exc)
                await asyncio.sleep(1.0)
        await self._read_capabilities()

    async def _read_capabilities(self) -> None:
        """GET /health once per device connection, for its `capabilities`.
        A firmware from before the field answers without it: that is `{}`,
        "reports none", and is not asked again. An unanswered request leaves
        it unknown; it is asked again after `_CAPS_RETRY_S`, not on every
        /state poll — when the stream is down that poll is all that keeps
        `wait_for_task` informed, and it must not queue behind a dead /health."""
        if self._caps is not None or time.monotonic() < self._caps_retry_at:
            return
        try:
            health = await self.get_json("/health")
        except EspError as exc:
            log.debug("ESP /health (capabilities) failed: %s", exc)
            self._caps_retry_at = time.monotonic() + _CAPS_RETRY_S
            return
        caps = health.get("capabilities") if isinstance(health, dict) else None
        self._caps = caps if isinstance(caps, dict) else {}
        self._publish_features()

    def has_pose_log(self) -> bool | None:
        """Whether the rig announces its pose log (`GET /health` →
        `capabilities.poses`, docs/SWEEP.md); None while its capabilities
        are not known."""
        return None if self._caps is None else bool(self._caps.get("poses"))

    def _publish_features(self) -> None:
        """`model.rig_features` from the capability list and, for a firmware
        that has an output but no list yet, from the fields /state carries."""
        caps = self._caps or {}
        lights = caps.get("lights")
        modes = lights.get("modes") if isinstance(lights, dict) else None
        if not (isinstance(modes, list) and modes):
            modes = list(LIGHT_MODES) if "light" in self._state_keys else None
        self.model.update(rig_features={
            "lights": [str(m) for m in modes] if modes else None,
            "laser": caps.get("laser") is True or "laser" in self._state_keys,
            "stop": bool(caps.get("stop")),
            "control_lease": bool(caps.get("control_lease")) or "control" in self._state_keys,
        })

    async def _poll_loop(self) -> None:
        """REST `/state` fallback. Dormant while the /ws/log `pose` stream is
        fresh; polls when no pose frame has arrived within `_POSE_STALE_S` so
        the model stays live even if the firmware WS stream never emits."""
        while not self._stopping.is_set():
            await asyncio.sleep(
                # ~2 s while throttled (sweep/scan in flight), ~0.25 s otherwise.
                2.0 if self._poll_throttled else _POLL_INTERVAL_S,
            )
            now = time.monotonic()
            fresh = now - self._last_pose_at < _POSE_STALE_S
            if (
                not self._poll_throttled
                and fresh
                and now - self._last_state_at < _STATE_REFRESH_S
            ):
                # Stream is delivering — stay out of the way, except for the
                # slow refresh of what only /state carries (light, laser,
                # who holds control).
                continue
            self._last_state_at = now   # the attempt counts, whatever comes of it
            # Under throttle we ALWAYS poll (even if WS log is fresh) so
            # `wait_for_task` has a guaranteed runner.status refresh
            # within ~2 s even if the WS log frame is delayed/dropped.
            try:
                async with self._http_lock:
                    # Same lock as _post — never let /state and /move
                    # race onto the firmware's HTTP server simultaneously.
                    resp = await self._client.get("/state")  # type: ignore[union-attr]
                resp.raise_for_status()
                self._apply_state(resp.json())
                await self._read_capabilities()
                if fresh:
                    continue   # a refresh beside a live stream: nothing degraded
                if not self._degraded_logged:
                    self._degraded_logged = True
                    log.warning("ESP /ws/log stream silent — using /state poll")
                    self._emit_log("W", "esp",
                                   "firmware /ws/log stream silent — "
                                   "live state via REST /state poll")
            except asyncio.CancelledError:
                raise
            except self._RETRY_EXC as exc:
                # Transient firmware/WS-multiplex hiccup — poll fires every
                # 250 ms, so just skip this tick. We don't flip esp_online
                # off because the device is almost certainly fine; the next
                # tick (or the WS stream) will refresh state.
                log.debug("ESP /state poll transient %s: %s",
                          type(exc).__name__, exc)
            except Exception as exc:  # noqa: BLE001
                if fresh:
                    # The stream says the device is there; one failed refresh
                    # beside it is not "offline".
                    log.debug("ESP /state refresh failed: %s", exc)
                    continue
                if self.model.esp_online:
                    log.warning("ESP /state poll failed: %s", exc)
                self._caps = None   # it may come back as other firmware
                self.model.update(esp_online=False, runner=None)

    def _apply_state(self, data: dict[str, Any]) -> None:
        """Map a `GET /state` response onto the model (same fields the `pose`
        stream would set, plus encoder-zero / runner)."""
        patch: dict[str, Any] = {"esp_online": True}
        if data.get("state") is not None:
            patch["motion_state"] = data["state"]
        if "motors_enabled" in data:
            patch["motors_on"] = bool(data["motors_enabled"])
        for key in ("spinning_az", "spinning_el"):
            if key in data:
                patch[key] = bool(data[key])
        az = data.get("azimuth")
        if isinstance(az, dict) and "angle_deg" in az:
            patch["az"] = float(az["angle_deg"])
        el = data.get("elevation")
        if isinstance(el, dict) and "angle_deg" in el:
            patch["el"] = float(el["angle_deg"])
        # Firmware returns its persisted encoder-zero offsets under the
        # legacy key kept in `_FW_ENCODER_ZERO_KEY`; we expose it as
        # `encoder_zero` on the server-side model.
        enc = data.get(_FW_ENCODER_ZERO_KEY)
        if isinstance(enc, dict) and enc:
            patch["encoder_zero"] = enc
        motor_cal = data.get("motor_cal")
        if isinstance(motor_cal, dict):
            patch.update(self._motor_cal_patch(
                bool(motor_cal.get("active")), motor_cal.get("az"), motor_cal.get("el")))
        # Lights, laser and the control lease: None for a firmware whose
        # /state does not carry the field, so the UI can leave the control out.
        light, laser, control = data.get("light"), data.get("laser"), data.get("control")
        patch["light"] = light if isinstance(light, str) else None
        patch["laser"] = laser if isinstance(laser, bool) else None
        patch["control"] = self._control(control) if isinstance(control, dict) else None
        keys = frozenset(k for k in ("light", "laser", "control") if patch[k] is not None)
        self._state_seen = True
        self._last_state_at = time.monotonic()
        runner = data.get("runner")
        if isinstance(runner, dict) and runner.get("id"):
            patch["runner"] = {
                "id": runner.get("id"),
                "status": runner.get("status"),
                "result": runner.get("result"),
            }
        self.model.update(**patch)
        if keys != self._state_keys:
            self._state_keys = keys
            self._publish_features()
        self._sync_lease(patch["control"])
        if "el" in patch:
            self._guard_el_spin(patch["el"])

    @staticmethod
    def _control(control: dict[str, Any]) -> dict[str, Any]:
        """/state `control` as the model carries it."""
        owner = control.get("owner")
        if not owner:
            return {"owner": None}
        return {
            "owner": str(owner),
            "label": str(control.get("label") or owner),
            "expires_in_s": _seconds(control.get("expires_in_s")),
            "mine": owner == LEASE_OWNER,
        }

    def _motor_cal_patch(self, active: bool, az: Any, el: Any) -> dict[str, Any]:
        """`motor_cal` + the `axes` derived from it, from either /state or
        GET /motor/calibration (which carries more per axis). `compensation`
        is only in the latter, so the last known value is kept."""
        known = self.model.motor_cal or {}

        def summary(name: str, axis: Any) -> dict[str, Any]:
            axis = axis if isinstance(axis, dict) else {}
            out = {key: axis.get(key) for key in
                   ("valid", "steps_per_deg", "max_speed_dps", "dir_sign")}
            out["compensation"] = axis.get(
                "compensation", (known.get(name) or {}).get("compensation"))
            return out

        motor_cal = {"active": active, "az": summary("az", az), "el": summary("el", el)}
        return {"motor_cal": motor_cal, "axes": axes_info(motor_cal)}

    def apply_motor_calibration(self, report: dict[str, Any]) -> None:
        """Mirror a `GET /motor/calibration` report into the model."""
        run = report.get("run") if isinstance(report.get("run"), dict) else {}
        self.model.update(**self._motor_cal_patch(
            bool(run.get("active")), report.get("az"), report.get("el")))

    def _check_motor_cal(self, axes: list[str]) -> None:
        """Refuse a closed-loop move the firmware cannot drive yet. Until an
        axis is motor-calibrated the firmware assumes a direction that the
        bench measured wrong on both axes: the move runs away from its target
        until it times out (on EL, toward the cross rail)."""
        mc = self.model.motor_cal
        if not mc:
            return  # /state was read: a firmware without motor calibration
        if mc.get("active"):
            raise EspError("a motor calibration is running — wait for it or cancel it")
        missing = [a.upper() for a in axes if not axis_calibrated(mc, a)]
        if missing:
            raise EspError(
                f"{' and '.join(missing)} not motor-calibrated — a closed-loop move "
                "would run away from its target. Calibrate the motor first "
                "(Machine config → Step 1)."
            )

    def _guard_el_spin(self, el: float) -> None:
        """Stop an EL spin that is heading out of the travel. Direction comes
        from the reading trend — which way cw/ccw turns the arm is wiring."""
        now = time.monotonic()
        prev, self._last_el = self._last_el, el
        if prev is None or el != prev:
            self._el_changed_at = now
        if not self.model.spinning_el:
            return
        if (self._el_watchdog is None or self._el_watchdog.done()) \
                and now >= self._el_guard_quiet_until:
            # A spin this proxy did not start, or whose /spin answer was lost:
            # its speed is unknown, so assume the fastest the band allows.
            el_axis = self.model.axes["el"]
            fastest = el_axis["hz_max"] / el_axis["steps_per_deg"]
            self._el_spin_margin_deg = max(
                self._el_spin_margin_deg, _EL_SPIN_MARGIN_S * fastest)
            self._el_watchdog = asyncio.get_running_loop().create_task(self._watch_el_spin())
        if prev is None:
            return
        margin = self._el_spin_margin_deg
        if el < prev and el <= EL_MIN + margin:
            self._stop_el_spin_now(f"at {el:.1f}° — {EL_MIN:+g}° travel limit ahead")
        elif el > prev and el >= EL_MAX - margin:
            self._stop_el_spin_now(f"at {el:.1f}° — {EL_MAX:+g}° travel limit ahead")

    def _stop_el_spin_now(self, why: str) -> None:
        if time.monotonic() < self._el_guard_quiet_until:
            return
        if self._el_stop_task is not None and not self._el_stop_task.done():
            return
        self._el_guard_quiet_until = time.monotonic() + _EL_GUARD_QUIET_S
        msg = f"EL spin stopped {why}"
        log.warning(msg)
        self._emit_log("W", "esp", msg)
        self._el_stop_task = asyncio.get_running_loop().create_task(self._stop_el_spin())

    async def _stop_el_spin(self) -> None:
        """POST /spin/stop for EL on a client of its own, so it does not
        wait behind a request holding the shared channel; the shared, retried
        path is the fallback."""
        try:
            async with self._stop_client() as c:
                resp = await c.post("/spin/stop", json={"axis": "el"})
            resp.raise_for_status()
            return
        except httpx.HTTPError as exc:
            log.warning("EL spin guard: direct /spin/stop failed (%s) — retrying", exc)
        try:
            await self.spin_stop("el")
        except EspError as exc:
            log.error("EL spin guard: /spin/stop failed: %s", exc)
            self._emit_log("E", "esp", f"EL spin guard could not stop the axis: {exc}")

    def _stop_client(self) -> httpx.AsyncClient:
        """A one-off client for the guard's stop, outside the shared one."""
        return httpx.AsyncClient(base_url=self.base_url, timeout=2.0)

    async def _watch_el_spin(self) -> None:
        """While EL spins, stop it when its reading freezes — the limit check
        runs on readings, so without them the arm would spin on blind."""
        self._el_changed_at = time.monotonic()
        seen = False
        while True:
            await asyncio.sleep(0.1)
            now = time.monotonic()
            if self.model.spinning_el:
                seen = True
            elif seen:
                return  # stopped; spin_stop also cancels this task
            if now - self._el_changed_at > _EL_SPIN_FROZEN_S:
                self._stop_el_spin_now(
                    f"— no new EL reading for {now - self._el_changed_at:.1f} s")
                return

    def _emit_log(self, level: str, tag: str, msg: str) -> None:
        cb = self.on_log
        if cb is not None:
            cb({"level": level, "source": "api", "tag": tag, "msg": msg})

    # ── HTTP helpers ────────────────────────────────────────────────────────

    #: Transient HTTP errors that warrant a retry — the firmware
    #: occasionally a) leaks WS frames into an HTTP response (caught as
    #: RemoteProtocolError), b) drops the TCP socket mid-response
    #: (ReadError / WriteError), c) is too busy to answer in time
    #: (ReadTimeout), d) refuses a new TCP connect briefly while it
    #: services the WS stream (ConnectError). Up to `_POST_RETRIES` total
    #: attempts with a tiny back-off in between.
    _RETRY_EXC: tuple[type[Exception], ...] = (
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.ReadTimeout,
        httpx.ConnectError,
        httpx.PoolTimeout,
    )
    _POST_RETRIES = 3
    _POST_RETRY_BACKOFF_S = 0.15
    # `_poll_throttled` — scan jobs flip this true so the /state
    # poll loop runs at a much slower cadence for their duration. The
    # firmware tips over when /state pounds it at 4 Hz alongside /move,
    # but we CAN'T fully suspend the poll: `wait_for_task` relies
    # on poll/WS to refresh `model.runner.status`, and if the WS log
    # channel hiccups (it does under load) wait_for_task hangs for the
    # full 37-s timeout. Throttling to 0.5 Hz keeps a safety net without
    # the contention storm.
    _poll_throttled: bool = False

    #: Retry-on-409 settings. The firmware returns 409 (`{"status":"busy"}`)
    #: when a previous /move task is still flagged `s_busy=true` in
    #: motion_runner. Even though our `wait_for_task` returned (driven by
    #: the WS-stream `task.done`), the firmware's HTTP server can hold
    #: `s_busy` for ~10-50 ms after the runner reports done; the next
    #: /move in a tight sweep loop hits this window. Retry with a
    #: gentler backoff than the TCP-error path because the firmware
    #: clears `s_busy` quickly once it's freed.
    _BUSY_RETRIES = 10
    _BUSY_BACKOFF_S = 0.2
    # After a /move task reports done via WS, leave the firmware this much
    # quiet time before sending the next command. The runner's `s_busy`
    # bit clears ~10-50 ms AFTER the `done` frame goes out — our 409 retry
    # covers the gap, but a sleep here saves a network round-trip and is
    # what keeps long sweeps reliable. Cheap relative to the move itself.
    _MOVE_SETTLE_S = 0.12

    async def _post(self, path: str, body: dict[str, Any], *,
                    _adopted: bool = False) -> dict[str, Any]:
        if self._client is None:
            raise EspError("ESP proxy not started")
        stop_seq = self._stop_seq
        async with self._http_lock:
            if path in _MOTION_PATHS and stop_seq != self._stop_seq:
                # Stop was pressed while this waited for the channel.
                raise EspError(f"{path}: not sent — the rig was stopped")
            last_exc: Exception | None = None
            resp = None
            # While this server holds the control lease its requests carry
            # its owner id — without it the firmware answers 409 `held`.
            headers = {"X-Orbiter-Owner": LEASE_OWNER} if self.holds_lease else None
            for attempt in range(self._POST_RETRIES):
                try:
                    resp = await self._client.post(path, json=body, headers=headers)
                    last_exc = None
                    break
                except self._RETRY_EXC as exc:
                    last_exc = exc
                    if attempt + 1 < self._POST_RETRIES:
                        log.warning(
                            "ESP %s: %s (attempt %d/%d) — retrying",
                            path, type(exc).__name__, attempt + 1,
                            self._POST_RETRIES,
                        )
                        await asyncio.sleep(self._POST_RETRY_BACKOFF_S)
                        continue
                except httpx.HTTPError as exc:
                    # Include the exception TYPE in the message — many
                    # httpx errors (especially around abrupt TCP closes)
                    # carry an empty `args`, and `str(exc)` is "". Without
                    # the type name the operator sees a useless "/move: "
                    # in the sweep log. Same trick in the busy-retry
                    # branch and the final last_exc raise below.
                    raise EspError(f"{path}: {type(exc).__name__}: {exc}") from exc
            if last_exc is not None or resp is None:
                raise EspError(
                    f"{path}: {type(last_exc).__name__}: {last_exc}"
                ) from last_exc
            # 409 retry — firmware still flagged busy from the previous
            # task. Re-post with a tiny backoff; the runner clears
            # `s_busy` within ~10-50 ms.
            for busy_attempt in range(self._BUSY_RETRIES):
                if resp.status_code != 409 or _held(resp) is not None:
                    break   # `held` is someone else's lease, not a busy runner
                if busy_attempt + 1 >= self._BUSY_RETRIES:
                    break
                log.debug(
                    "ESP %s: HTTP 409 busy (attempt %d/%d) — retrying",
                    path, busy_attempt + 1, self._BUSY_RETRIES,
                )
                await asyncio.sleep(self._BUSY_BACKOFF_S)
                try:
                    resp = await self._client.post(path, json=body, headers=headers)
                except self._RETRY_EXC as exc:
                    raise EspError(
                        f"{path}: {type(exc).__name__}: {exc}",
                    ) from exc
                except httpx.HTTPError as exc:
                    raise EspError(
                        f"{path}: {type(exc).__name__}: {exc}",
                    ) from exc
        held = _held(resp)
        if held is not None:
            if held.get("owner") == LEASE_OWNER and headers is None and not _adopted:
                # Refused by a lease that is this server's own, sent without
                # the owner id: it was claimed before a restart, or the answer
                # to a claim was lost. Take it up and send again as its owner.
                self._lease_until = time.monotonic() + (
                    _seconds(held.get("expires_in_s")) or 1.0)
                return await self._post(path, body, _adopted=True)
            if self._lease_until:
                self._lease_lost(held)   # we believed we held it
            raise EspHeld(held)
        try:
            data = resp.json() if resp.content else {}
        except ValueError:   # a 404 page from a firmware without the route
            data = {}
        if not isinstance(data, dict):
            data = {}
        if resp.status_code >= 400:
            exc = EspError(data.get("message") or f"{path}: HTTP {resp.status_code}")
            exc.status = resp.status_code
            raise exc
        return data

    async def get_json(self, path: str) -> dict[str, Any]:
        """A read-only firmware GET (`/health`, `/test/encoder`) with a short
        timeout. Raises EspError when the device does not answer."""
        if self._client is None:
            raise EspError("ESP proxy not started")
        try:
            await asyncio.wait_for(self._http_lock.acquire(), _DIAG_LOCK_WAIT_S)
        except asyncio.TimeoutError:
            raise EspBusy(f"{path}: the firmware link is busy with commands") from None
        try:
            resp = await self._client.get(path, timeout=_DIAG_TIMEOUT_S)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EspError(f"{path}: {type(exc).__name__}: {exc}") from exc
        finally:
            self._http_lock.release()

    async def ota(self, image: bytes) -> tuple[int, dict[str, Any]]:
        """Stream a firmware image to `POST /ota`. Returns the firmware's
        status code and JSON as they are — 200 means written, verified and
        rebooting; 400/409/413/500 carry its reason. Raises EspError only when
        the device cannot be reached."""
        if self._client is None:
            raise EspError("ESP proxy not started")
        try:
            async with self._http_lock:
                headers = {"Content-Type": "application/octet-stream"}
                if self.holds_lease:
                    headers["X-Orbiter-Owner"] = LEASE_OWNER
                resp = await self._client.post(
                    "/ota", content=image, timeout=_OTA_TIMEOUT_S, headers=headers,
                )
        except httpx.HTTPError as exc:
            raise EspError(f"/ota: {type(exc).__name__}: {exc}") from exc
        try:
            data = resp.json() if resp.content else {}
        except ValueError:
            data = {"status": "error", "message": resp.text[:200]}
        return resp.status_code, data

    async def wait_for_task(self, task_id: int, timeout_s: float) -> dict[str, Any]:
        """Wait until the task reaches a terminal status. `model.runner` is kept
        fresh by the /ws/log `task` frames or the /state poll fallback."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            r = self.model.runner
            if isinstance(r, dict) and r.get("id") is not None:
                rid = int(r["id"])
                if rid == task_id and r.get("status") in _TERMINAL:
                    return r
                if rid > task_id:
                    # Runner moved on — our task finished by construction.
                    return {"id": task_id, "status": "done", "result": r.get("result")}
            await asyncio.sleep(0.1)
        raise EspError(f"task {task_id} did not finish within {timeout_s:.0f}s")

    @staticmethod
    def _task_id(ack: dict[str, Any], what: str) -> int:
        if ack.get("status") != "accepted" or ack.get("task_id") is None:
            raise EspError(f"{what} not accepted: {ack.get('status')}")
        return int(ack["task_id"])

    # ── command wrappers ────────────────────────────────────────────────────

    async def move(
        self,
        azimuth_deg: float | None = None,
        elevation_deg: float | None = None,
        timeout_ms: int = 30_000,
    ) -> dict[str, Any]:
        """Submit a /move (202 + task_id). Does not wait — see `move_and_await`."""
        if not self._state_seen:
            # Whether the axes are motor-calibrated is unknown until /state
            # was read — never assume they are.
            try:
                await self.fetch_state()
            except Exception as exc:  # noqa: BLE001
                raise EspError(
                    f"firmware state unknown (GET /state failed: {exc}) — not moving"
                ) from exc
        self._check_motor_cal(
            [a for a, v in (("az", azimuth_deg), ("el", elevation_deg)) if v is not None])
        body: dict[str, Any] = {"timeout_ms": timeout_ms}
        if azimuth_deg is not None:
            body["azimuth_deg"] = azimuth_deg
        if elevation_deg is not None:
            body["elevation_deg"] = elevation_deg
        # Per-axis top step rate from the operator speed knobs (model state).
        # The firmware reads 0/absent as "use the compiled default cap", so
        # only forward positive values. Sent on every move so the device never
        # drifts from the model — no separate push/reconnect handshake.
        az_hz = int(getattr(self.model, "move_hz_max_az", 0) or 0)
        el_hz = int(getattr(self.model, "move_hz_max_el", 0) or 0)
        if az_hz > 0:
            body["az_hz_max"] = az_hz
        if el_hz > 0:
            body["el_hz_max"] = el_hz
        return await self._post("/move", body)

    async def move_and_await(
        self,
        azimuth_deg: float | None = None,
        elevation_deg: float | None = None,
        timeout_ms: int = 30_000,
    ) -> dict[str, Any]:
        """Submit a /move and block until the runner finishes."""
        tgt_az = self.model.az if azimuth_deg is None else float(azimuth_deg)
        tgt_el = self.model.el if elevation_deg is None else float(elevation_deg)
        self.model.update(move_target_az=tgt_az, move_target_el=tgt_el)
        try:
            ack = await self.move(azimuth_deg, elevation_deg, timeout_ms)
            task_id = self._task_id(ack, "/move")
            result = await self.wait_for_task(task_id, timeout_ms / 1000.0 + 7.0)
            # Brief settle — see `_MOVE_SETTLE_S`. Without it the very next
            # /move (sweep loop) races the firmware clearing s_busy and we
            # eat at least one 409 retry per cell.
            await asyncio.sleep(self._MOVE_SETTLE_S)
            return result
        finally:
            self.model.update(move_target_az=None, move_target_el=None)

    def throttle_poll(self) -> None:
        """Slow the /state poll to ~0.5 Hz — used by long-running
        sweep/scan jobs to ease HTTP contention on the firmware. We
        DON'T fully suspend it: `wait_for_task` polls model.runner and
        the WS log channel isn't reliable enough under load to be the
        sole source of `task.done` events. 0.5 Hz still detects a
        terminal status within 2 s of it happening, well under the
        37-s wait_for_task timeout."""
        self._poll_throttled = True

    def resume_poll(self) -> None:
        self._poll_throttled = False

    # Backwards-compat shim — older callers said `suspend_poll`. Kept so
    # we don't have to grep every job file when we rename the concept.
    def suspend_poll(self) -> None:
        self.throttle_poll()

    async def calibrate(
        self,
        axis: str,
        mode: str = "current",
        az_raw_deg: float | None = None,
        el_raw_deg: float | None = None,
    ) -> dict[str, Any]:
        """Set the firmware encoder zero. Hits the firmware's `/calibrate`
        REST endpoint — kept verbatim to match the API.md contract."""
        body: dict[str, Any] = {"axis": axis, "mode": mode}
        if az_raw_deg is not None:
            body["az_raw_deg"] = az_raw_deg
        if el_raw_deg is not None:
            body["el_raw_deg"] = el_raw_deg
        result = await self._post("/calibrate", body)
        # The zero offsets are not in the pose stream — refresh them from the
        # command response so the model stays in sync.
        if "az_zero_raw_deg" in result and "el_zero_raw_deg" in result:
            self.model.update(encoder_zero={
                "az_zero_raw_deg": result["az_zero_raw_deg"],
                "el_zero_raw_deg": result["el_zero_raw_deg"],
            })
        return result

    async def motors(self, enabled: bool) -> dict[str, Any]:
        return await self._post("/motors", {"enabled": enabled})

    async def light(self, mode: str) -> dict[str, Any]:
        """Switch the flash LEDs: one of the rig's light modes, `off` included."""
        result = await self._optional("/light", {"mode": mode}, "light control")
        self.model.update(light=str(result.get("mode", mode)))
        return result

    async def laser(self, enabled: bool) -> dict[str, Any]:
        """Switch the line laser."""
        result = await self._optional("/laser", {"enabled": enabled}, "laser output")
        self.model.update(laser=bool(result.get("enabled", enabled)))
        return result

    async def _optional(self, path: str, body: dict[str, Any], what: str) -> dict[str, Any]:
        """POST to a route an older firmware does not have, saying so."""
        try:
            return await self._post(path, body)
        except EspError as exc:
            if exc.status in (404, 405):
                missing = EspError(f"this rig's firmware has no {what} (POST {path})")
                missing.status = exc.status
                raise missing from None
            raise

    async def stop_all(self) -> dict[str, Any]:
        """Stop everything that moves: `POST /stop` aborts a move, a spin and
        a motor calibration, and the firmware takes it from anyone, whoever
        holds control. Sent on a client of its own so it never waits behind a
        request holding the shared channel. A motion request of this server
        that was still waiting for that channel is dropped, not sent after
        the stop (`_stop_seq`).

        (Not `stop`: that is this proxy's own shutdown.)

        A firmware without `/stop` (it answers 404, or lists no `stop`
        capability) gets what it does have: the spinning axes stopped and a
        motor calibration cancelled. It has no way to abort a closed-loop move.
        """
        self._stop_seq += 1
        if self._caps is None or self._caps.get("stop"):
            try:
                async with self._stop_client() as c:
                    resp = await c.post("/stop", json={})
            except httpx.HTTPError as exc:
                raise EspError(f"/stop: {type(exc).__name__}: {exc}") from exc
            if resp.status_code < 400:
                if self._el_watchdog is not None:
                    self._el_watchdog.cancel()   # a deliberate stop, as in spin_stop
                return {"status": "ok", "stopped": "all"}
            if resp.status_code not in (404, 405):
                raise EspError(f"/stop: HTTP {resp.status_code}")
        stopped: list[str] = []
        # Only axes reported spinning: this firmware's /spin/stop with nothing
        # spinning releases the motion mutex a running move holds.
        spinning = [a for a in ("az", "el") if getattr(self.model, f"spinning_{a}")]
        if spinning:
            await self.spin_stop("both" if len(spinning) == 2 else spinning[0])
            stopped.append("spin")
        if (self.model.motor_cal or {}).get("active"):
            await self.motor_calibrate_cancel()
            stopped.append("motor calibration")
        return {
            "status": "ok", "stopped": stopped,
            "message": "this firmware has no /stop: spins and a motor calibration "
                       "are stopped, a move in flight runs to its end",
        }

    # ── control lease ───────────────────────────────────────────────────────

    @property
    def holds_lease(self) -> bool:
        """Whether this server holds the rig's control lease right now."""
        return time.monotonic() < self._lease_until

    @property
    def run_holds_lease(self) -> bool:
        """Whether a run of this server (not a UI take-over) holds the lease."""
        return self._lease_renew is not None and not self._lease_renew.done()

    async def claim(self, *, force: bool = False, ttl_s: int = _LEASE_TTL_S) -> bool:
        """Claim or renew the control lease for this server.

        True when it is held. False when the firmware has no lease (it answers
        404): there is nothing to hold and nobody to ask, so callers carry on
        as before the lease existed. `EspHeld` when someone else holds it and
        `force` is not set; with `force` the firmware hands it over.
        """
        try:
            data = await self._post("/control/claim", {
                "owner": LEASE_OWNER, "label": LEASE_LABEL,
                "ttl_s": ttl_s, "force": force})
        except EspHeld:
            raise
        except EspError as exc:
            if exc.status in (404, 405):
                return False
            raise
        expires = _seconds(data.get("expires_in_s")) or float(ttl_s)
        self._lease_until = time.monotonic() + expires
        self.model.update(control={
            "owner": LEASE_OWNER, "label": LEASE_LABEL,
            "expires_in_s": expires, "mine": True})
        return True

    def _drop_lease(self) -> None:
        """Forget the lease on this side — tasks, callback, deadline, the
        run flag — without telling the firmware."""
        for task in (self._lease_renew, self._lease_hold):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        self._lease_renew = self._lease_hold = None
        self._on_lease_lost = None
        self._run_active = False
        self._lease_until = 0.0

    async def release(self) -> None:
        """Give the lease back, if this server holds one, and end the run it
        was taken for. Never raises: it runs in `finally` blocks, and a lease
        that could not be released runs out on its own.

        Only a lease still in its term is released. One that has run out is
        not ours any more — the rig may be someone else's by now, and a
        release must never be able to touch theirs.
        """
        held = self.holds_lease
        # The deadline stays until the request is out, so it carries the owner.
        until, self._lease_until = self._lease_until, 0.0
        self._drop_lease()
        if not held:
            return
        self._lease_until = until
        try:
            await self._post("/control/release", {"owner": LEASE_OWNER})
            self.model.update(control={"owner": None})
        except EspError as exc:
            log.warning("could not release the control lease: %s", exc)
        finally:
            self._lease_until = 0.0

    async def acquire_run_lease(self, on_lost: Callable[[], None] | None = None) -> None:
        """Take the lease for a run of this server and keep it renewed until
        `release`. `EspHeld` when someone else is driving — the run must not
        start. `on_lost` is called if the lease is taken away mid-run.

        One run at a time, with or without a lease on the firmware: a second
        run starting while the first is still being set up would leave two
        renewal tasks behind one handle, and the rig locked for good.
        """
        if self._run_active:
            raise EspError("another run of this server is already using the rig")
        self._run_active = True          # before the first await: see above
        try:
            leased = await self.claim()
        except BaseException:
            self._run_active = False
            raise
        if leased:
            self._on_lease_lost = on_lost
            self._lease_renew = asyncio.create_task(self._renew_lease())

    @contextlib.asynccontextmanager
    async def run_lease(self, on_lost: Callable[[], None] | None = None) -> AsyncIterator[None]:
        """Hold the control lease around a run: claimed on entry, renewed
        while inside, released on the way out — on failure and on cancellation
        too."""
        await self.acquire_run_lease(on_lost)
        try:
            yield
        finally:
            await asyncio.shield(self.release())

    def release_when(self, done: Callable[[], bool]) -> None:
        """End the run (and release its lease) once `done()` says so — for a
        run that lives in the firmware (a motor calibration) rather than in a
        task of this server."""
        self._lease_hold = asyncio.create_task(self._hold_lease(done, self.run_holds_lease))

    async def _hold_lease(self, done: Callable[[], bool], leased: bool) -> None:
        try:
            await asyncio.sleep(_HOLD_GRACE_S)
            # Until the firmware is done — or, with a lease, until it is lost.
            while not done() and (self.holds_lease or not leased):
                await asyncio.sleep(0.5)
        finally:
            # However this watch ends, cancelled included, the run flag must
            # not outlive it: nothing else would ever clear it.
            self._run_active = False
        await self.release()

    async def _renew_lease(self) -> None:
        while True:
            await asyncio.sleep(_LEASE_RENEW_S)
            try:
                if not await self.claim():
                    return   # the firmware stopped offering a lease (re-flashed)
            except EspHeld:
                return       # `_post` already reported the loss
            except EspError as exc:
                log.warning("control lease renewal failed: %s", exc)
                if not self.holds_lease:
                    self._lease_lost(None)   # ran out unrenewed
                    return

    def _sync_lease(self, holder: dict[str, Any] | None) -> None:
        """Square what this proxy believes about the lease with what /state
        just reported (`model.control`)."""
        if holder is None:
            return                       # a firmware without a lease
        if holder["owner"] is None:
            # Free. A run re-claims at its next renewal; anything else of
            # ours (a take-over) is simply over.
            if not self.run_holds_lease:
                self._lease_until = 0.0
        elif holder["mine"]:
            # Ours — also when this process never claimed it: a lease the
            # server took before it was restarted is still the server's, and
            # without taking it up here it would be refused by its own lease
            # and unable to release it.
            self._lease_until = time.monotonic() + holder["expires_in_s"]
        elif self._lease_until:
            self._lease_lost(holder)     # someone else holds what we thought was ours

    def _lease_lost(self, holder: dict[str, Any] | None) -> None:
        """The lease this server held is gone: taken over, or run out."""
        expired = not self.holds_lease   # a take-over that simply ran out
        in_run = self.run_holds_lease
        self._lease_until = 0.0
        callback, self._on_lease_lost = self._on_lease_lost, None
        if expired and not in_run:
            return
        who = (holder or {}).get("label") or (holder or {}).get("owner")
        msg = (f"control of the rig was taken over by {who}" if who
               else "the control lease ran out and could not be renewed")
        if in_run:
            msg += " — the server's run stops"
        log.warning(msg)
        self._emit_log("W", "esp", msg)
        if callback is not None:
            callback()

    async def spin(self, axis: str, direction: str, step_hz: int) -> dict[str, Any]:
        """Continuous rotation of one axis at a driver step rate (open loop).
        An EL spin is stopped short of the travel by `_guard_el_spin` and when
        its reading freezes by `_watch_el_spin`."""
        if axis == "el":
            # Before the request: a lost answer must not leave the margin of
            # an earlier, slower spin in force.
            steps_per_deg = float(self.model.axes["el"]["steps_per_deg"])
            self._el_spin_margin_deg = max(
                _EL_SPIN_MARGIN_DEG, _EL_SPIN_MARGIN_S * step_hz / steps_per_deg)
            self._el_guard_quiet_until = 0.0
        result = await self._post("/spin", {"axis": axis, "dir": direction, "step_hz": step_hz})
        if axis == "el" and (self._el_watchdog is None or self._el_watchdog.done()):
            self._el_watchdog = asyncio.create_task(self._watch_el_spin())
        return result

    async def spin_stop(self, axis: str = "both") -> dict[str, Any]:
        if axis in ("el", "both") and self._el_watchdog is not None:
            self._el_watchdog.cancel()  # a deliberate stop is not a frozen reading
        return await self._post("/spin/stop", {"axis": axis})

    async def motor_calibrate(self, axis: str, arm_removed: bool) -> dict[str, Any]:
        """Start the firmware's motor self-calibration of one axis (202 +
        task_id; ~2-4 min, progress on GET /motor/calibration). Every phase
        turns the axis full circle."""
        result = await self._post("/motor/calibrate", {"axis": axis, "arm_removed": arm_removed})
        # Busy from now on, not only once the next /state read says so.
        mc = dict(self.model.motor_cal or {"az": {}, "el": {}})
        mc["active"] = True
        self.model.update(motor_cal=mc, axes=axes_info(mc))
        return result

    async def motor_calibrate_cancel(self) -> dict[str, Any]:
        return await self._post("/motor/calibrate/cancel", {})

    async def motor_compensation(self, axis: str, enabled: bool) -> dict[str, Any]:
        """Apply (or not) the axis' measured angle-deviation profile."""
        return await self._post("/motor/compensation", {"axis": axis, "enabled": enabled})

    async def reboot(self) -> dict[str, Any]:
        """Ask the firmware to restart. The device acks 200 then reboots
        ~500 ms later, so `esp_online` flips false shortly after this
        returns and back to true once the firmware is up again."""
        return await self._post("/reboot", {})


def _held(resp: httpx.Response) -> dict[str, Any] | None:
    """The holder from a firmware 409 `{"status":"held",...}`, else None."""
    if resp.status_code != 409 or not resp.content:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) and data.get("status") == "held" else None


# Process-wide singleton sharing the model singleton.
esp = EspProxy(model, settings.esp_ip)
