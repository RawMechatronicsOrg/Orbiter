/**
 * Position overlay — navball as a passive pose indicator, a readout tile on
 * the left, and a plain control column on the right: Motors toggle, degree
 * jog (arrow cross around the step field), absolute move. Under the Motors
 * toggle sit the flash-LED selector and the laser switch — only on a rig
 * whose firmware reports those outputs (`model.rig_features`).
 *
 * Jog is in **degrees** (no step-Hz) — arrows add a signed `step` to the
 * live pose and send a one-axis `move`.
 *
 * The phone-IMU elevation estimate comes ready-made from the server
 * (`model.phone_el_deg`, single mount convention shared with the encoder
 * auto-zero) — do NOT re-derive it here. Both phone apps (IP Webcam, the
 * capture node) serve the IMU; without a live IMU source the phone-el row and
 * the marker toggle are not shown at all.
 */

import { useState } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands } from './commands';
import { NavBall } from './NavBall';
import { cls, elTravel, motorBlock, num, parseNum, rigFeatures, travelText } from './ui';
import { Button } from '../components/ui/button';
import { Input } from '../components/ui/input';

/** One row of the readout tile: small uppercase label, monospaced value. */
function ReadoutRow({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: string;
}) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-0.5">
      <span className="text-[10px] uppercase tracking-[0.14em] text-inkmute">
        {label}
      </span>
      <span
        className="font-mono text-[13px] tabular-nums text-zinc-100"
        style={accent ? { color: accent } : undefined}
      >
        {value}
      </span>
    </div>
  );
}

export function PositionOverlay({ commands }: { commands: Commands }) {
  const model = useViewerStore((s) => s.model);
  const [az, setAz] = useState('0');
  const [el, setEl] = useState('0');
  const [step, setStep] = useState('5');
  // Show/hide the purple phone-IMU marker on the navball.
  const [showPhoneMarker, setShowPhoneMarker] = useState(true);

  const stepN = () => {
    const v = parseNum(step);
    return v != null && v > 0 ? v : 5;
  };
  // EL travel published by the server (model.axes.el). Jog stops at it, the
  // absolute move refuses outside it — the firmware would answer 400.
  const travel = elTravel(model);
  const liveEl = num(model, 'el');
  const atElMax = travel != null && liveEl >= travel.max - 0.05;
  const atElMin = travel != null && liveEl <= travel.min + 0.05;
  // Until an axis is motor-calibrated the firmware drives it the wrong way;
  // the server refuses such moves, so the controls do too and say why.
  const azBlock = motorBlock(model, 'az');
  const elBlock = motorBlock(model, 'el');
  const moveAz = parseNum(az);
  const moveEl = parseNum(el);
  const moveError =
    azBlock ?? elBlock ??
    (moveAz == null || moveEl == null
      ? 'enter az and el in degrees'
      : travel && (moveEl < travel.min || moveEl > travel.max)
        ? `el outside ${travelText(travel)}`
        : null);
  const motorsOn = model.motors_on === true;
  const features = rigFeatures(model);
  const light = typeof model.light === 'string' ? model.light : null;
  const laserOn = model.laser === true;
  const targetAz = model.move_target_az as number | null | undefined;
  const targetEl = model.move_target_el as number | null | undefined;
  const hasTarget = targetAz != null && targetEl != null;
  // Phone IMU — surfaced by the server's phone_sensor poll. Offline while the
  // camera URL is empty or the phone's /sensors.json does not answer.
  const phoneOnline = model.phone_sensor_online === true;
  const phoneEl = phoneOnline
    ? (model.phone_el_deg as number | null | undefined) ?? null
    : null;

  // Degree-jog: the server adds the signed step to the live reading, stops
  // EL at the travel limit and refuses a jog from a reading far outside it
  // (an unzeroed encoder) — clamping here would turn that into a long move.
  const jogAz = (dir: 1 | -1) => commands.jog('az', dir * stepN());
  const jogEl = (dir: 1 | -1) => commands.jog('el', dir * stepN());

  return (
    <div
      className="absolute bottom-5 left-1/2 flex -translate-x-1/2 items-stretch gap-5
                 rounded-2xl border border-cardline bg-[#131c2e]/90 px-5 py-4
                 backdrop-blur-sm"
    >
      {/* left column — pose readout + phone-marker toggle (IMU only) */}
      <div className="flex w-[150px] flex-col justify-center gap-2 self-stretch">
        <div className="rounded-lg border border-cardline bg-black/25 px-3 py-2">
          <ReadoutRow label="az" value={`${num(model, 'az').toFixed(1)}°`} />
          <ReadoutRow label="el" value={`${num(model, 'el').toFixed(1)}°`} />
          {hasTarget && (
            <ReadoutRow
              label="target"
              value={`${targetAz.toFixed(1)}° · ${targetEl.toFixed(1)}°`}
              accent="#7dd3fc"
            />
          )}
          {phoneEl != null && (
            <ReadoutRow
              label="phone el"
              value={`${phoneEl.toFixed(1)}°`}
              accent="#c084fc"
            />
          )}
        </div>
        {phoneOnline && (
          <label className="flex cursor-pointer items-center gap-2 text-[12px] text-inkmute">
            <input
              type="checkbox"
              className={cls.check}
              checked={showPhoneMarker}
              onChange={(e) => setShowPhoneMarker(e.target.checked)}
            />
            <span>phone marker</span>
          </label>
        )}
      </div>

      {/* navball — pure indicator, no controls on it */}
      <div className="flex flex-col items-center justify-center">
        <NavBall
          az={num(model, 'az')}
          el={num(model, 'el')}
          elMin={travel?.min}
          targetAz={hasTarget ? targetAz : null}
          targetEl={hasTarget ? targetEl : null}
          phoneEl={showPhoneMarker ? phoneEl : null}
          size={264}
        />
      </div>

      {/* control column — Motors, jog cross, absolute move */}
      <div className="flex w-[180px] flex-col gap-3 self-stretch border-l border-cardline pl-5">
        <Button
          variant={motorsOn ? 'success' : 'secondary'}
          onClick={() => commands.motors(!motorsOn)}
        >
          Motors {motorsOn ? 'ON' : 'off'}
        </Button>

        {/* flash LEDs — one lit at a time; the lit one is filled */}
        {features.lights && (
          <div className="flex flex-col gap-1">
            <span className="text-[10px] uppercase tracking-[0.14em] text-inkmute">
              light
            </span>
            <div className="grid grid-cols-2 gap-1">
              {features.lights.map((mode) => {
                const lit = mode === light;
                return (
                  <Button
                    key={mode}
                    size="xs"
                    variant={lit ? (mode === 'off' ? 'secondary' : 'default') : 'outline'}
                    aria-pressed={lit}
                    onClick={() => commands.light(mode)}
                    title={mode === 'off' ? 'all LEDs off' : `light the ${mode} LED`}
                    className={lit && mode !== 'off' ? 'bg-amber-500/90 border-amber-300 text-black hover:bg-amber-400' : ''}
                  >
                    {mode}
                  </Button>
                );
              })}
            </div>
          </div>
        )}

        {/* line laser — unmistakable when it is on */}
        {features.laser && (
          <Button
            variant={laserOn ? 'destructive' : 'secondary'}
            aria-pressed={laserOn}
            onClick={() => commands.laser(!laserOn)}
            title={laserOn ? 'switch the laser off' : 'switch the line laser on'}
            className={
              laserOn
                ? 'border-red-400 bg-red-600 font-bold tracking-wide text-white hover:bg-red-500'
                : ''
            }
          >
            {laserOn && (
              <span className="mr-2 inline-block h-2 w-2 animate-pulse rounded-full bg-white" />
            )}
            {laserOn ? 'LASER ON' : 'Laser off'}
          </Button>
        )}

        {/* jog cross: 4 directions around the step field (degrees) */}
        <div className="grid grid-cols-3 items-center justify-items-center gap-1
                        rounded-xl border border-cardline bg-black/20 p-2">
          <div />
          <Button variant="secondary" size="icon" onClick={() => jogEl(+1)}
                  disabled={atElMax || elBlock != null}
                  title={elBlock ?? (atElMax ? 'EL at its upper limit' : `+${stepN()}° EL`)}>
            ▲
          </Button>
          <div />

          <Button variant="secondary" size="icon" onClick={() => jogAz(-1)}
                  disabled={azBlock != null}
                  title={azBlock ?? `−${stepN()}° AZ`}>
            ◀
          </Button>
          <Input
            className="h-9 text-center font-mono text-[12px] tabular-nums"
            style={{ width: 48, padding: '0 4px' }}
            value={step}
            onChange={(e) => setStep(e.target.value)}
            title="degrees per jog"
          />
          <Button variant="secondary" size="icon" onClick={() => jogAz(+1)}
                  disabled={azBlock != null}
                  title={azBlock ?? `+${stepN()}° AZ`}>
            ▶
          </Button>

          <div />
          <Button variant="secondary" size="icon" onClick={() => jogEl(-1)}
                  disabled={atElMin || elBlock != null}
                  title={elBlock ?? (atElMin ? 'EL at its lower limit' : `−${stepN()}° EL`)}>
            ▼
          </Button>
          <div />
        </div>

        {/* absolute move */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center gap-2">
            <span className="w-6 text-[10px] uppercase tracking-[0.14em] text-inkmute">
              az
            </span>
            <Input className="h-8 font-mono text-[12px] tabular-nums" value={az}
                   onChange={(e) => setAz(e.target.value)} />
          </div>
          <div className="flex items-center gap-2">
            <span className="w-6 text-[10px] uppercase tracking-[0.14em] text-inkmute">
              el
            </span>
            <Input className="h-8 font-mono text-[12px] tabular-nums" value={el}
                   aria-invalid={moveError != null}
                   onChange={(e) => setEl(e.target.value)} />
          </div>
          {travel && (
            <div className="text-[10px] text-inkmute">EL {travelText(travel)}</div>
          )}
          {(azBlock ?? elBlock) && (
            <div className="text-[10px] text-amber-300">{azBlock ?? elBlock}</div>
          )}
          <Button
            size="sm"
            disabled={moveError != null}
            title={moveError ?? undefined}
            onClick={() => {
              if (moveAz != null && moveEl != null) commands.move(moveAz, moveEl);
            }}
          >
            Move
          </Button>
        </div>
      </div>
    </div>
  );
}
