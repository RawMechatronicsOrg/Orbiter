/**
 * The two-beam arm's adjustments (server `geom/arm.py`): where the cross
 * clamp sits on the orbit arm, the laser and phone clamps on the tube, and the
 * phone's tilt. Values are the Fusion joint values; an empty field means "as
 * in the CAD model". Until a calibration they place the camera; a calibration
 * fits the cross clamp, phone clamp and tilt to the solved camera and shows
 * what the CAD chain leaves unexplained.
 */

import { useEffect, useRef, useState } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands } from './commands';
import { Button } from '../components/ui/button';
import { Input } from '../components/ui/input';

interface ArmModel {
  settings: Record<string, number>;
  limits: Record<string, [number, number]>;
  el_model_deg: number;
}

interface ArmFit {
  settings: Record<string, number>;
  position_mm: number;
  axis_deg: number;
  roll_deg: number;
  at_limit: string[];
  /** Absent in fits stored before the quality gate. */
  applied?: boolean;
  problems?: string[];
}

const ROWS: ReadonlyArray<readonly [string, string, string]> = [
  ['cross_slide_mm', 'cross clamp', 'mm'],
  ['phone_slide_mm', 'phone clamp', 'mm'],
  ['phone_tilt_deg', 'phone tilt', '°'],
  ['laser_slide_mm', 'laser clamp', 'mm'],
];

const fmt = (v: number, unit: string) => `${v.toFixed(1)} ${unit}`;

function ArmRow({
  label,
  unit,
  value,
  cad,
  limits,
  onCommit,
}: {
  label: string;
  unit: string;
  value: number | null;
  cad: number;
  limits: [number, number];
  onCommit: (v: number | null) => void;
}) {
  const shown = value === null ? '' : String(Number(value.toFixed(2)));
  const [draft, setDraft] = useState<string>(shown);
  // The server's echo replaces the draft; a value it refuses never echoes,
  // so a committed draft falls back to the model's value after a moment.
  const shownRef = useRef(shown);
  const revert = useRef<number | null>(null);
  useEffect(() => {
    shownRef.current = shown;
    if (revert.current) window.clearTimeout(revert.current);
    setDraft(shown);
  }, [shown]);
  useEffect(() => () => {
    if (revert.current) window.clearTimeout(revert.current);
  }, []);

  const commit = () => {
    const raw = draft.trim();
    const v = Number(raw);
    if (raw !== '' && (!Number.isFinite(v) || v < limits[0] || v > limits[1])) {
      setDraft(shown);
      return;
    }
    const next = raw === '' ? null : v;
    if (next === value) return;
    onCommit(next);
    revert.current = window.setTimeout(() => setDraft(shownRef.current), 1500);
  };

  return (
    <label className="flex items-center gap-2 py-0.5">
      <span className="w-24 shrink-0 text-[13px] text-inkdim">{label}</span>
      <Input
        type="number"
        inputMode="decimal"
        step={unit === '°' ? '0.5' : '1'}
        min={limits[0]}
        max={limits[1]}
        placeholder={`CAD ${fmt(cad, unit)}`}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
        }}
      />
      <span
        className="w-28 shrink-0 text-right font-mono text-[11px] text-inkmute"
        title="Joint range in Fusion"
      >
        {limits[0].toFixed(0)} … {limits[1].toFixed(0)} {unit}
      </span>
    </label>
  );
}

export function ArmSettings({ commands }: { commands: Commands }) {
  const arm = useViewerStore((s) => (s.model.arm_model as ArmModel | null | undefined) ?? null);
  const fit = useViewerStore((s) => (s.model.calib_arm_fit as ArmFit | null | undefined) ?? null);
  const setting = (k: string) => (s: { model: Record<string, unknown> }) =>
    typeof s.model[`arm_${k}`] === 'number' ? (s.model[`arm_${k}`] as number) : null;
  const values = [
    useViewerStore(setting('cross_slide_mm')),
    useViewerStore(setting('phone_slide_mm')),
    useViewerStore(setting('phone_tilt_deg')),
    useViewerStore(setting('laser_slide_mm')),
  ];

  if (!arm) {
    return <div className="text-[12px] text-inkmute">The server has no arm model (no v4 GLB).</div>;
  }
  const anySet = values.some((v) => v !== null);
  return (
    <div>
      {ROWS.map(([key, label, unit], i) => (
        <ArmRow
          key={key}
          label={label}
          unit={unit}
          value={values[i]}
          cad={arm.settings[key]}
          limits={arm.limits[key]}
          onCommit={(v) => commands.setMachineConfig({ [`arm_${key}`]: v })}
        />
      ))}
      {anySet && (
        <Button
          className="mt-1"
          onClick={() =>
            commands.setMachineConfig(Object.fromEntries(ROWS.map(([k]) => [`arm_${k}`, null])))
          }
        >
          Back to the CAD model
        </Button>
      )}
      {fit && (
        <div className="mt-2 rounded-md border border-cardline/60 px-2 py-1.5 text-[12px] text-inkdim">
          Last calibration: the CAD arm explains the solved camera to{' '}
          <span className="font-mono text-ink">{fit.position_mm.toFixed(1)} mm</span> and{' '}
          <span className="font-mono text-ink">{fit.axis_deg.toFixed(2)}°</span> (roll about the
          lens {fit.roll_deg.toFixed(1)}°, not fitted).
          {fit.applied === false ? (
            <span className="text-amber-300">
              {' '}
              Not written to the arm settings: {(fit.problems ?? []).join('; ')}.
            </span>
          ) : (
            fit.at_limit.length > 0 && (
              <span className="text-amber-300"> At a joint limit: {fit.at_limit.join(', ')}.</span>
            )
          )}
        </div>
      )}
      <div className="mt-2 text-[11px] text-inkmute">
        Fusion joint values; empty = as in the CAD model. They place the laser,
        and the camera until a calibration solved on this rig does; that
        calibration fits the cross clamp, phone clamp and tilt to the solved
        camera when the CAD arm explains it (the laser clamp stays as set).
      </div>
    </div>
  );
}
