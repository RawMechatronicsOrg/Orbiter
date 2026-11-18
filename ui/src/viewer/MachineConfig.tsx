/**
 * Machine Config — rig parameters reachable from the UI.
 *
 *  - **Status** — green when the geometry calibration matches the rig it was
 *    solved on, amber when it does not (other mechanics, moved zeros, other
 *    tiles, or solved by the retired single-board calibration; with *Reset
 *    calibration*), and an amber "not calibrated" warning when there is none.
 *  - **Step 1 · Motor calibration** — the firmware measures each axis (steps
 *    per degree, direction, top speed); moves wait for it (MotorCalibration).
 *  - **Step 2 · Zero encoders** — the firmware's encoder zero offsets. The EL
 *    zero gates the calibration sweep (`encoder_zero_initialized`).
 *  - **Step 3 · Tile map** — the ChArUco tiles glued to the platform
 *    (dictionary, ids, layout, designed sizes, print scale), the only
 *    geometry input entered by hand (GeometryCalibration).
 *  - **Step 4 · Calibration** — the server sweeps the rig over the empty
 *    platform, photographs the tiles and solves machine and camera together;
 *    progress and the solver's report are shown (GeometryCalibration).
 *  - **Motion speed** — per-axis top step rate (Hz) with the output °/s,
 *    both from the drive facts the server publishes (`model.axes`).
 *  - **Geometry** (arm_radius_mm, camera_offset_mm, camera_tilt_deg,
 *    camera_pan_deg) — solved by the calibration; until then the rig is
 *    drawn from the CAD model.
 *  - **Connections** — ESP host (with mDNS auto-discovery) and camera URL.
 */

import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands } from './commands';
import { axisInfo, calibrationStatus, degPerS, num, type AxisInfo } from './ui';
import { Button } from '../components/ui/button';
import { Input } from '../components/ui/input';
import { Card, CardContent, CardTitle } from '../components/ui/card';
import { GeometryStateModal } from './GeometryStateModal';
import { MotorCalibration } from './MotorCalibration';
import { CalibrationRun, TileMapCard, useCalibrationRun } from './GeometryCalibration';
import { CameraConnectionNotes } from './CameraConnection';

const SubLabel = ({ children }: { children: string }) => (
  <div className="mb-1 mt-3 text-[11px] uppercase tracking-[0.14em] text-inkdim">
    {children}
  </div>
);

/** Progressive-disclosure section: a clickable header that reveals its body.
 *  Secondary panels (derived geometry, connections, advanced) start collapsed
 *  so a new operator sees the primary Step 1 → Step 4 flow first. */
function Collapsible({
  title,
  children,
  defaultOpen = false,
}: {
  title: string;
  children: ReactNode;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="mt-3 border-t border-cardline/50 pt-2">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between text-[11px] uppercase
                   tracking-[0.14em] text-inkdim hover:text-zinc-200"
      >
        <span>{title}</span>
        <span className="text-inkmute">{open ? '▾' : '▸'}</span>
      </button>
      {open && <div>{children}</div>}
    </div>
  );
}

const ReadOnlyRow = ({ label, value }: { label: string; value: string }) => (
  <div className="flex items-baseline justify-between gap-3 py-0.5">
    <span className="text-[12px] text-inkdim">{label}</span>
    <span className="font-mono text-[13px] text-ink">{value}</span>
  </div>
);

/** Slider step per axis (Hz). The band itself comes from the server
 *  (`model.axes`, drive.py) — the same numbers it clamps to. */
const KNOB_STEP = { az: 50, el: 25 } as const;

/** A motion-speed slider with a live Hz + output °/s readout. Smooth while
 *  dragging (local draft), debounced commit to the server, and re-syncs from
 *  the model when the field is "clean" (not being dragged). */
function SpeedKnob({
  label,
  hint,
  value,
  axis,
  step,
  onCommit,
}: {
  label: string;
  hint: string;
  value: number;
  axis: AxisInfo;
  step: number;
  onCommit: (v: number) => void;
}) {
  const [draft, setDraft] = useState<number>(value);
  const [dirty, setDirty] = useState<boolean>(false);
  const timer = useRef<number | null>(null);

  // Re-sync from the model while the user isn't actively dragging (handles
  // late hydration + the server's clamped echo).
  useEffect(() => {
    if (!dirty) setDraft(value);
  }, [value, dirty]);

  // Flush any pending debounce on unmount.
  useEffect(
    () => () => {
      if (timer.current) window.clearTimeout(timer.current);
    },
    [],
  );

  const onSlide = (v: number) => {
    setDraft(v);
    setDirty(true);
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      onCommit(v);
      setDirty(false);
    }, 160);
  };

  return (
    <div className="mb-2">
      <div className="flex items-baseline justify-between">
        <span className="text-[13px] text-inkdim">{label}</span>
        <span
          className="font-mono text-[13px] text-ink"
          title={
            `${axis.steps_per_deg.toFixed(2)} µsteps/° (${axis.steps_per_deg_source}); ` +
            `nominal ${axis.steps_per_deg_nominal.toFixed(1)}`
          }
        >
          {draft} Hz <span className="text-inkdim">≈ {degPerS(draft, axis)}</span>
        </span>
      </div>
      <input
        type="range"
        min={axis.hz_min}
        max={axis.hz_max}
        step={step}
        value={draft}
        onChange={(e) => onSlide(Number(e.target.value))}
        className="w-full cursor-pointer accent-accent"
      />
      {axis.max_speed_dps != null && draft / axis.steps_per_deg > axis.max_speed_dps && (
        <div className="text-[11px] text-amber-300">
          Above the measured top speed ({axis.max_speed_dps.toFixed(1)} °/s) — the
          motor may stall.
        </div>
      )}
      <div className="text-[11px] text-inkmute">{hint}</div>
    </div>
  );
}

export function MachineConfig({ commands }: { commands: Commands }) {
  // Reactive bindings to the model so the inputs and the resolved-IP line
  // update as soon as the server pushes a hydration patch — initial render
  // happens before the WS `model` message arrives, so a one-shot snapshot
  // (the previous pattern) left the fields empty even though the values
  // are persisted server-side.
  const modelEspIp = useViewerStore((s) =>
    typeof s.model.esp_ip === 'string' ? (s.model.esp_ip as string) : '',
  );
  const modelCameraUrl = useViewerStore((s) =>
    typeof s.model.camera_url === 'string' ? (s.model.camera_url as string) : '',
  );
  const modelAutoEsp = useViewerStore((s) =>
    typeof s.model.esp_autodiscover === 'boolean'
      ? (s.model.esp_autodiscover as boolean)
      : true,
  );

  const [espIp, setEspIp] = useState<string>(modelEspIp);
  const [cameraUrl, setCameraUrl] = useState<string>(modelCameraUrl);
  const [autoEsp, setAutoEsp] = useState<boolean>(modelAutoEsp);
  // Track whether the user has typed into the inputs themselves. While
  // they're "clean" we mirror server state into them (handles late
  // hydration + mDNS-discovered IP showing up). After the user starts
  // editing we stop overwriting their draft until Apply is pressed.
  const [espDirty, setEspDirty] = useState<boolean>(false);
  const [camDirty, setCamDirty] = useState<boolean>(false);
  useEffect(() => {
    if (!espDirty) setEspIp(modelEspIp);
  }, [modelEspIp, espDirty]);
  useEffect(() => {
    if (!camDirty) setCameraUrl(modelCameraUrl);
  }, [modelCameraUrl, camDirty]);
  useEffect(() => {
    setAutoEsp(modelAutoEsp);
  }, [modelAutoEsp]);

  const run = useCalibrationRun(commands);
  const calibrating = run.calibrating;

  const [geomOpen, setGeomOpen] = useState<boolean>(false);

  // Reactive — re-renders when these model fields change (e.g. when the
  // server applies a calibration result).
  const calState = useViewerStore((s) => calibrationStatus(s.model));
  const staleReason = useViewerStore((s) =>
    typeof s.model.calibration_stale_reason === 'string'
      ? s.model.calibration_stale_reason
      : '',
  );
  const armRadius  = useViewerStore((s) => num(s.model, 'arm_radius_mm', 0));
  const camOffset  = useViewerStore((s) => num(s.model, 'camera_offset_mm', 80));
  const camTilt    = useViewerStore((s) => num(s.model, 'camera_tilt_deg', 0));
  const camPan     = useViewerStore((s) => num(s.model, 'camera_pan_deg', 0));

  // Per-axis closed-loop top step rate (Hz) — the speed knobs — and the drive
  // facts (band, steps/°) they are drawn with. Both arrive with the model.
  const azAxis = useViewerStore((s) => axisInfo(s.model, 'az'));
  const elAxis = useViewerStore((s) => axisInfo(s.model, 'el'));
  const moveHzAz = useViewerStore((s) => num(s.model, 'move_hz_max_az', 0));
  const moveHzEl = useViewerStore((s) => num(s.model, 'move_hz_max_el', 0));

  // Step 2 · encoder zero: the live angles (what is about to become 0), the
  // raw zero offsets the firmware holds, and whether the EL zero is set —
  // the calibration sweep needs it (the server refuses without it).
  const liveAz = useViewerStore((s) => num(s.model, 'az', 0));
  const liveEl = useViewerStore((s) => num(s.model, 'el', 0));
  const encZero = useViewerStore((s) =>
    s.model.encoder_zero && typeof s.model.encoder_zero === 'object'
      ? (s.model.encoder_zero as Record<string, unknown>)
      : null,
  );
  const zeroReady = useViewerStore((s) => s.model.encoder_zero_initialized === true);
  const espOnline = useViewerStore((s) => s.model.esp_online === true);
  const rawZero = (k: string) =>
    typeof encZero?.[k] === 'number' ? `${(encZero[k] as number).toFixed(2)}°` : '—';
  const calibrateBlocked = calibrating || !zeroReady;
  const calibrateTitle = zeroReady ? undefined : 'Zero the EL encoder first (Step 2)';

  const resetCalibration = () => {
    if (
      window.confirm(
        'Reset the geometry calibration? The solved mount, axis corrections ' +
          'and arm geometry are dropped; the rig falls back to the CAD model. ' +
          'Camera intrinsics are kept.',
      )
    ) {
      commands.resetCalibration();
    }
  };

  return (
    <Card>
      <CardTitle className="mb-2">Machine config</CardTitle>

      {/* ── Status — the first thing you see ── */}
      {calState === 'current' ? (
        <div className="mb-3 rounded-md border border-emerald-500/50 bg-emerald-500/10 px-3 py-2 text-[12px] text-emerald-300">
          ✓ Calibrated on the tile map — camera poses are solved. Re-run
          Step 4 if you change the tiles or the rig.
        </div>
      ) : calState === 'stale' ? (
        <div className="mb-3 rounded-md border-2 border-amber-500 bg-amber-500/10 px-3 py-2.5">
          <div className="text-[12px] font-bold uppercase tracking-[0.08em] text-amber-300">
            ⚠ Calibration no longer matches the rig
          </div>
          <div className="mt-1 text-[12px] text-amber-100/90">
            It was {staleReason || 'solved on another setup'}. Its mount and
            corrections still drive the camera poses, and scans are refused
            until you recalibrate (Step 4) or reset it.
          </div>
          <div className="mt-2 flex gap-2">
            <Button
              size="sm"
              variant="secondary"
              disabled={calibrating}
              onClick={resetCalibration}
            >
              Reset calibration
            </Button>
          </div>
        </div>
      ) : (
        <div className="mb-3 rounded-md border-2 border-amber-500 bg-amber-500/10 px-3 py-2.5">
          <div className="text-[12px] font-bold uppercase tracking-[0.08em] text-amber-300">
            ⚠ Not calibrated
          </div>
          <div className="mt-1 text-[12px] text-amber-100/90">
            The rig can't compute accurate camera poses yet. Check the tiles
            (Step 3), clear the platform, then calibrate (Step 4):
          </div>
          <div className="mt-2">
            <Button
              size="sm"
              disabled={calibrateBlocked}
              title={calibrateTitle}
              onClick={run.start}
            >
              {calibrating ? 'Calibrating…' : `Calibrate now (${run.preset})`}
            </Button>
            {!zeroReady && (
              <div className="mt-1 text-[11px] text-amber-100/80">
                Zero the EL encoder first (Step 2 below).
              </div>
            )}
          </div>
        </div>
      )}

      <MotorCalibration commands={commands} />

      {/* ── Step 2 · encoder zero — before anything moves to absolute poses ── */}
      <Card className="my-3 border-cardline/80 bg-black/20">
        <CardTitle className="mb-2">Step 2 · Zero encoders</CardTitle>
        <CardContent>
          <div className="text-[12px] text-inkdim">
            Level the arm and press <b>Zero EL</b>: the firmware takes the
            current elevation as 0. <b>Zero AZ</b> makes the current platform
            heading 0°. Nothing moves; the zeros are kept in the firmware.
          </div>
          <div className="rounded-md border border-cardline bg-black/20 px-2.5 py-1.5 font-mono text-[12px]">
            <div className="flex justify-between">
              <span className="text-inkmute">az / el (now)</span>
              <span className="text-zinc-100">
                {liveAz.toFixed(1)}° / {liveEl.toFixed(1)}°
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-inkmute">raw zero az / el</span>
              <span className="text-zinc-100">
                {rawZero('az_zero_raw_deg')} / {rawZero('el_zero_raw_deg')}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-inkmute">EL zero</span>
              <span className={zeroReady ? 'text-emerald-300' : 'text-amber-300'}>
                {zeroReady ? 'set' : 'not set'}
              </span>
            </div>
          </div>
          <div className="flex gap-2">
            <Button
              disabled={!espOnline}
              onClick={() => commands.zeroEncoder('el', 'current')}
              title="Record the current elevation as 0"
            >
              Zero EL
            </Button>
            <Button
              variant="secondary"
              disabled={!espOnline}
              onClick={() => commands.zeroEncoder('az', 'current')}
              title="Record the current platform heading as 0"
            >
              Zero AZ
            </Button>
            <Button
              variant="secondary"
              disabled={!espOnline}
              onClick={() => {
                if (
                  window.confirm(
                    'Reset both encoder zeros to the firmware defaults? The ' +
                      'angles then read against the factory offsets, and the ' +
                      'calibration sweep is blocked until EL is zeroed again.',
                  )
                ) {
                  commands.zeroEncoder('both', 'reset');
                }
              }}
              title="Both zeros back to the firmware defaults"
            >
              Reset
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* ── Step 3 · the tiles (the ONLY manual geometry input) ── */}
      <TileMapCard commands={commands} locked={calibrating} />

      {/* ── Step 4 · calibration on the tile map ── */}
      <SubLabel>Step 4 · Calibration</SubLabel>
      <CalibrationRun
        commands={commands}
        run={run}
        blocked={calibrateBlocked}
        blockedTitle={calibrateTitle}
      />

      {/* ── motion speed — the per-axis closed-loop top step rate knobs ── */}
      <Collapsible title="Motion speed" defaultOpen>
        <CardContent>
          {azAxis && (
            <SpeedKnob
              label="AZ max"
              hint="Azimuth (turntable) — light axis, runs fast."
              value={moveHzAz}
              axis={azAxis}
              step={KNOB_STEP.az}
              onCommit={(v) => commands.setMoveSpeed(v, undefined)}
            />
          )}
          {elAxis && (
            <SpeedKnob
              label="EL max"
              hint="Elevation (arm) — carries the whole arm; keep moderate to avoid over-shoot."
              value={moveHzEl}
              axis={elAxis}
              step={KNOB_STEP.el}
              onCommit={(v) => commands.setMoveSpeed(undefined, v)}
            />
          )}
          <div className="mt-1 text-[11px] text-inkmute">
            Closed-loop top step rate capping every move — manual jog,
            calibration sweep, and scan. The firmware takes driver step rates
            (Hz, 1/16 microsteps); °/s is derived from the steps per degree
            the server holds (hover a value for its source).
          </div>
        </CardContent>
      </Collapsible>

      {/* ── derived geometry — collapsed (read-only result of Step 4) ── */}
      <Collapsible title="Geometry (derived)">
        <CardContent>
          <ReadOnlyRow
            label="arm radius"
            value={armRadius > 0 ? `${armRadius.toFixed(1)} mm` : 'CAD arm'}
          />
          <ReadOnlyRow label="camera offset" value={`${camOffset.toFixed(1)} mm`} />
          <ReadOnlyRow label="camera tilt"   value={`${camTilt.toFixed(2)}°`} />
          <ReadOnlyRow label="camera pan"    value={`${camPan.toFixed(2)}°`} />
          <div className="mt-2 text-[11px] text-inkmute">
            Solved by the tile-map calibration (Step 4); until then
            the rig is drawn from the CAD model. Overrides: Advanced →
            Geometry state.
          </div>
        </CardContent>
      </Collapsible>

      {/* ── connections — collapsed ── */}
      <Collapsible title="Connections">
        <CardContent>
          <label className="flex items-center gap-2">
            <span className="w-24 shrink-0 text-[13px] text-inkdim">ESP IP</span>
            <Input
              value={espIp}
              placeholder={autoEsp ? 'auto (mDNS)' : 'orbiter.local'}
              onChange={(e) => {
                setEspIp(e.target.value);
                setEspDirty(true);
              }}
            />
          </label>
          <div className="pl-[6.5rem] text-[11px] text-inkmute">
            resolved:{' '}
            <span className="font-mono text-inkdim">
              {modelEspIp || '—'}
            </span>
          </div>
          <label className="flex cursor-pointer items-center gap-2 pl-[6.5rem] text-[12px] text-inkdim">
            <input
              type="checkbox"
              checked={autoEsp}
              onChange={(e) => {
                const v = e.target.checked;
                setAutoEsp(v);
                commands.raw('set_endpoints', { esp_autodiscover: v });
              }}
              className="h-3.5 w-3.5 cursor-pointer"
            />
            <span>Auto-discover via mDNS (orbiter.local)</span>
          </label>
          <label className="flex items-center gap-2">
            <span className="w-24 shrink-0 text-[13px] text-inkdim">camera URL</span>
            <Input
              value={cameraUrl}
              placeholder="http://phone-cam:8080"
              onChange={(e) => {
                setCameraUrl(e.target.value);
                setCamDirty(true);
              }}
            />
          </label>
          <CameraConnectionNotes cameraUrl={cameraUrl} espIp={espIp} />
          <Button
            onClick={() => {
              commands.raw('set_endpoints', {
                esp_ip: espIp.trim(),
                camera_url: cameraUrl.trim(),
                esp_autodiscover: autoEsp,
              });
              setEspDirty(false);
              setCamDirty(false);
            }}
          >
            Apply endpoints
          </Button>
        </CardContent>
      </Collapsible>

      {/* ── advanced — collapsed ── */}
      <Collapsible title="Advanced">
        <CardContent>
          <Button variant="secondary" onClick={() => setGeomOpen(true)}>
            Geometry state…
          </Button>
        </CardContent>
      </Collapsible>

      <GeometryStateModal
        open={geomOpen}
        onClose={() => setGeomOpen(false)}
        commands={commands}
      />
    </Card>
  );
}
