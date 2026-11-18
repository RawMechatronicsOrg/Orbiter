/** Shared Tailwind class strings + the model-field helper for the viewer bars. */

/** Read a numeric field from the mirrored server model. */
export const num = (m: Record<string, unknown>, k: string, d = 0): number => {
  const v = m[k];
  return typeof v === 'number' ? v : d;
};

/** What the rig can do (`model.rig_features`, from the firmware's capability
 *  list): the light modes it accepts (null = no lights), whether it has a
 *  laser output, a universal `POST /stop`, a control lease. A control is
 *  shown only when its entry says the rig has it. */
export interface RigFeatures {
  lights: string[] | null;
  laser: boolean;
  stop: boolean;
  control_lease: boolean;
}

export function rigFeatures(m: Record<string, unknown>): RigFeatures {
  const f = (m.rig_features ?? {}) as Partial<RigFeatures>;
  return {
    lights: Array.isArray(f.lights) && f.lights.length > 0 ? f.lights : null,
    laser: f.laser === true,
    stop: f.stop === true,
    control_lease: f.control_lease === true,
  };
}

/** The scan loop's capture actions (`models.CaptureAction` on the server):
 *  key, label in the plan editor, tooltip, and what the rig must have for it
 *  — a light mode of `rig_features.lights`, `laser`, or nothing. */
export interface CaptureActionDef {
  key: string;
  label: string;
  title: string;
  needs: { light: string } | { laser: true } | null;
  /** What lights the photo, for "now shooting under …" (null = as it is). */
  lighting: string | null;
}

export const CAPTURE_ACTIONS: ReadonlyArray<CaptureActionDef> = [
  {
    key: 'photo', label: 'plain photo', needs: null, lighting: null,
    title:
      'one photo at each point; the rig lights are left as they are — in a ' +
      'plan that also has lit actions the scan starts by switching the rig ' +
      'lights and laser off, so this is then a photo without the rig lights',
  },
  {
    key: 'photo_flash', label: 'photo + flash', needs: null, lighting: 'phone flash',
    title:
      'one photo with the phone LED on — the torch is switched on and settled ' +
      'before the shot and off after it; exposure stays as locked',
  },
  {
    key: 'photo_cross', label: 'photo · cross light', needs: { light: 'cross' },
    lighting: 'cross-polarised light',
    title:
      'one photo under the rig LED cross-polarised to the camera filter (no ' +
      'specular glare); the LED is switched on for the shot and off after it',
  },
  {
    key: 'photo_parallel', label: 'photo · parallel light', needs: { light: 'parallel' },
    lighting: 'parallel-polarised light',
    title:
      'one photo under the rig LED polarised parallel to the camera filter; ' +
      'the LED is switched on for the shot and off after it',
  },
  {
    key: 'photo_neutral', label: 'photo · neutral light', needs: { light: 'neutral' },
    lighting: 'neutral light',
    title:
      'one photo under the rig LED without a polariser; the LED is switched ' +
      'on for the shot and off after it',
  },
  {
    key: 'photo_laser', label: 'photo · laser line', needs: { laser: true },
    lighting: 'laser line',
    title:
      'one photo with the line laser on and the rig lights off; the laser is ' +
      'switched off again after the shot',
  },
];

/** Whether the rig can carry out a capture action (the server refuses a
 *  scan whose plan it cannot light, before anything moves). */
export function actionSupported(a: CaptureActionDef, f: RigFeatures): boolean {
  if (a.needs == null) return true;
  if ('laser' in a.needs) return f.laser;
  return f.lights != null && f.lights.includes(a.needs.light);
}

/** What lights the photo of the action under way (`model.scan_action`), or
 *  null when none is, or it is a plain photo. `sweep`: a laser sweep between
 *  two points of a scan with sweeps. */
export function actionLighting(action: unknown): string | null {
  if (action === 'sweep') return 'laser sweep';
  return CAPTURE_ACTIONS.find((a) => a.key === action)?.lighting ?? null;
}

/** What a stored capture says lit it (`light`, `laser`): `cross light`,
 *  `laser line`, `rig lights off`, or `—` when it does not say (an older
 *  capture, or a rig without lights). */
export function lightingText(c: { light?: string | null; laser?: boolean | null }): string {
  if (c.laser === true) return 'laser line';
  if (c.light == null) return '—';
  return c.light === 'off' ? 'rig lights off' : `${c.light} light`;
}

/** Who holds the rig's control lease (`model.control`): null when nobody
 *  does or the firmware has no lease. `mine` = this server holds it. */
export interface ControlHolder {
  owner: string;
  label: string;
  expires_in_s: number;
  mine: boolean;
}

export function controlHolder(m: Record<string, unknown>): ControlHolder | null {
  const c = m.control as Partial<ControlHolder> | null | undefined;
  if (!c || typeof c.owner !== 'string' || c.owner === '') return null;
  return {
    owner: c.owner,
    label: typeof c.label === 'string' && c.label !== '' ? c.label : c.owner,
    expires_in_s: typeof c.expires_in_s === 'number' ? c.expires_in_s : 0,
    mine: c.mine === true,
  };
}

/** Per-axis drive facts the server publishes as `model.axes` (drive.py):
 *  steps per degree for °/s readouts (measured by the firmware's motor
 *  calibration when the axis has one), the speed-knob band (Hz), and for EL
 *  the travel limits. */
export interface AxisInfo {
  steps_per_deg: number;
  steps_per_deg_nominal: number;
  steps_per_deg_source: string;
  /** null = the firmware reports no motor calibration at all. */
  motor_calibrated: boolean | null;
  /** Measured top speed (°/s), when motor-calibrated. */
  max_speed_dps: number | null;
  hz_min: number;
  hz_max: number;
  hz_default: number;
  min_deg?: number;
  max_deg?: number;
}

/** Why closed-loop moves on `axis` are refused right now (the server's
 *  esp_proxy.move rule), or null when they are allowed. */
export function motorBlock(m: Record<string, unknown>, axis: 'az' | 'el'): string | null {
  if ((m.motor_cal as { active?: boolean } | null | undefined)?.active === true) {
    return 'a motor calibration is running';
  }
  return axisInfo(m, axis)?.motor_calibrated === false
    ? `${axis.toUpperCase()} is not motor-calibrated (Machine config → Step 1)`
    : null;
}

/** `model.axes[axis]`, or null before the server has sent it. */
export function axisInfo(m: Record<string, unknown>, axis: 'az' | 'el'): AxisInfo | null {
  const axes = m.axes as Record<string, AxisInfo> | undefined;
  const a = axes?.[axis];
  return a && typeof a.steps_per_deg === 'number' ? a : null;
}

/** EL travel from `model.axes.el` (the firmware's limits, geom/angles.py),
 *  or null before the server has sent it. AZ turns without limit. */
export function elTravel(m: Record<string, unknown>): { min: number; max: number } | null {
  const el = axisInfo(m, 'el');
  return el && typeof el.min_deg === 'number' && typeof el.max_deg === 'number'
    ? { min: el.min_deg, max: el.max_deg }
    : null;
}

/** `−25…+90°` — a travel range with typographic signs. */
export function travelText(t: { min: number; max: number }): string {
  const s = (v: number) => (v < 0 ? `−${-v}` : `+${v}`);
  return `${s(t.min)}…${s(t.max)}°`;
}

/** Strict parse of a numeric text field: blank or junk → null (never NaN). */
export function parseNum(s: string): number | null {
  const t = s.trim().replace('−', '-');
  if (t === '') return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : null;
}

/** Output speed for a driver step rate, e.g. `34.4 °/s`. */
export function degPerS(hz: number, a: AxisInfo): string {
  const v = hz / a.steps_per_deg;
  return `${v < 10 ? v.toFixed(2) : v.toFixed(1)} °/s`;
}

/** Geometry-calibration state, derived by the server
 *  (`model.calibration_status`, reason in `calibration_stale_reason`):
 *  `stale` = solved on other mechanics (another rig GLB), before calibrations
 *  were stamped, or with other encoder zeros. */
export type CalibrationStatus = 'none' | 'current' | 'stale';

export function calibrationStatus(m: Record<string, unknown>): CalibrationStatus {
  const s = m.calibration_status;
  return s === 'current' || s === 'stale' ? s : 'none';
}

/** Tailwind class strings for the recurring viewer UI pieces.
 *  Buttons live in `components/ui/button.tsx` now — keep this file to shared
 *  bar / card / field utilities. */
export const cls = {
  // Width is now set by callers (LeftBar = fixed, RightBar = resizable),
  // so the sidebar template stops imposing one. Keep the flex/scroll bits.
  bar: 'shrink-0 h-full overflow-y-auto p-3 bg-stage flex flex-col gap-2.5',
  topbar:
    'h-10 shrink-0 flex items-center gap-4 px-4 bg-app border-b border-barline ' +
    'text-[13px] text-inkdim',
  card: 'bg-card border border-cardline rounded-lg px-3.5 py-3',
  label:
    'text-[11px] uppercase tracking-[0.18em] text-inkmute font-semibold mb-2',
  col: 'flex flex-col gap-2',
  row: 'flex gap-2 items-center',
  fieldName: 'shrink-0 w-24 text-[12px] text-inkmute',
  input:
    'w-full bg-field border border-fieldline rounded-md px-2.5 py-1 ' +
    'text-[13px] text-zinc-100 font-mono ' +
    'focus:outline-1 focus:outline-accent focus:border-accent/40',
  check: 'accent-accent',
} as const;
