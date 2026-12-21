/**
 * Geometry calibration on the tile map — Machine config, Steps 3 and 4.
 *
 *  - **Step 3 · Tile map** (`TileMapCard`) — the landmark group glued to the
 *    platform: ArUco dictionary, marker id range, tile layout, the sizes as
 *    designed and the print scale. The server works with their product, the
 *    size on the paper, which the card shows. Stored with
 *    `set_landmark_groups`; the server refuses what cannot make a map and
 *    says why (log panel).
 *  - **Step 4 · Calibration** (`CalibrationRun`) — the server drives the rig
 *    through the stops on the EMPTY platform, photographs the tiles at each,
 *    and solves the machine and the camera together. Progress comes from
 *    `model.calib_progress`; the solver's own account of the result from
 *    `model.calib_last_run` (this server session's last run, also a refused
 *    one) or `model.calib_report` (the calibration in use).
 *
 * Nothing here computes anything about the rig: every number shown is the
 * server's.
 */

import { useEffect, useRef, useState, type ReactNode } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands, LandmarkGroup } from './commands';
import { Button } from '../components/ui/button';
import { Input } from '../components/ui/input';
import { Card, CardContent, CardTitle } from '../components/ui/card';

export type CalPreset = 'full' | 'quick';

/** The sweeps the server knows (`calibration.PRESETS`). */
const CAL_PRESETS: ReadonlyArray<readonly [CalPreset, string, string]> = [
  [
    'full',
    'Full',
    '6 elevation rings (25° to 65°) × 6 azimuths, then a stop of each ring again — ' +
      '42 photos. The calibration to keep.',
  ],
  [
    'quick',
    'Quick',
    '2 rings (30° / 55°) × 8 azimuths, then 2 stops again — 18 photos. A check that ' +
      'everything works; less to hold the result against, and the arm is corrected at ' +
      'two elevations instead of six.',
  ],
];

/** Dictionaries offered in the select; one the model already holds is added. */
const DICTIONARIES = [
  'DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250',
  'DICT_5X5_50', 'DICT_5X5_100', 'DICT_5X5_250',
  'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250',
  'DICT_APRILTAG_36h11',
];

type Obj = Record<string, unknown>;

const obj = (v: unknown): Obj | null =>
  v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Obj) : null;
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const fixed = (v: unknown, digits: number, unit = ''): string =>
  typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(digits)}${unit}` : '—';

// ── the run: one state for the banner's button and the Step 4 panel ──────

// The server flags a running sweep (`model.calibration_running`); the local
// flag only bridges the moment between the click and that flag arriving, and
// gives up after this long if the command was refused (the log says why).
const CALIBRATION_START_TIMEOUT_MS = 5_000;

export interface CalibrationRunState {
  calibrating: boolean;
  preset: CalPreset;
  setPreset: (p: CalPreset) => void;
  start: () => void;
}

export function useCalibrationRun(commands: Commands): CalibrationRunState {
  const [clicked, setClicked] = useState(false);
  const [preset, setPreset] = useState<CalPreset>('full');
  const running = useViewerStore((s) => s.model.calibration_running === true);
  const timer = useRef<number | null>(null);
  useEffect(() => {
    if (running) setClicked(false);
  }, [running]);
  useEffect(
    () => () => {
      if (timer.current) window.clearTimeout(timer.current);
    },
    [],
  );
  return {
    calibrating: clicked || running,
    preset,
    setPreset,
    start: () => {
      setClicked(true);
      commands.calibrateGeometry(preset);
      if (timer.current) window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setClicked(false), CALIBRATION_START_TIMEOUT_MS);
    },
  };
}

// ── Step 3 · the tiles ───────────────────────────────────────────────────

const FieldRow = ({
  label,
  title,
  children,
}: {
  label: string;
  title?: string;
  children: ReactNode;
}) => (
  <label className="flex items-center gap-2" title={title}>
    <span className="w-28 shrink-0 text-[13px] text-inkdim">{label}</span>
    {children}
  </label>
);

const NumberInput = ({
  value,
  onChange,
  step,
}: {
  value: string;
  onChange: (v: string) => void;
  step?: string;
}) => (
  <Input
    type="number"
    inputMode="decimal"
    step={step}
    value={value}
    onChange={(e) => onChange(e.target.value)}
  />
);

interface Draft {
  dictionary: string;
  idFirst: string;
  idLast: string;
  cols: string;
  rows: string;
  squareMm: string;
  markerMm: string;
  printScale: string;
}

const draftOf = (g: LandmarkGroup | undefined): Draft => ({
  dictionary: g?.dictionary ?? 'DICT_5X5_100',
  idFirst: String(g?.id_first ?? 0),
  idLast: String(g?.id_last ?? 0),
  cols: String(g?.squares?.[0] ?? 3),
  rows: String(g?.squares?.[1] ?? 3),
  squareMm: String(g?.square_mm ?? 0),
  markerMm: String(g?.marker_mm ?? 0),
  printScale: String(g?.print_scale ?? 1),
});

/** Markers on one landmark: a ChArUco tile carries one in every other
 *  square, a bare tag is one marker. */
const markersPerLandmark = (kind: string, cols: number, rows: number): number =>
  kind === 'tile' ? Math.floor((cols * rows) / 2) : 1;

export function TileMapCard({ commands, locked }: { commands: Commands; locked: boolean }) {
  const rawGroups = useViewerStore((s) => s.model.landmark_groups);
  const calibName = useViewerStore((s) =>
    typeof s.model.calib_group === 'string' ? s.model.calib_group : 'platform',
  );
  const groups = (Array.isArray(rawGroups) ? rawGroups : []) as LandmarkGroup[];
  const active = groups.find((g) => g.name === calibName) ?? groups[0];

  const [draft, setDraft] = useState<Draft>(() => draftOf(active));
  const [dirty, setDirty] = useState(false);
  // Mirror the server while the fields are untouched (late hydration); keep
  // the operator's typing otherwise.
  useEffect(() => {
    if (!dirty) setDraft(draftOf(active));
  }, [active, dirty]);
  // The fields are clean again when the server's group changes — the echo of
  // an accepted Apply. A refused one changes nothing there, so what was typed
  // stays in the fields to be corrected (the reason is in the log panel).
  useEffect(() => {
    setDirty(false);
  }, [active]);
  const edit = (patch: Partial<Draft>) => {
    setDraft((d) => ({ ...d, ...patch }));
    setDirty(true);
  };

  const value = {
    idFirst: Number(draft.idFirst),
    idLast: Number(draft.idLast),
    cols: Number(draft.cols),
    rows: Number(draft.rows),
    squareMm: Number(draft.squareMm),
    markerMm: Number(draft.markerMm),
    printScale: Number(draft.printScale),
  };
  const complete =
    Object.entries(draft).every(([, v]) => v.trim() !== '') &&
    Object.values(value).every(Number.isFinite);
  const kind = active?.kind ?? 'tile';
  const prefix = active?.prefix ?? '';
  const per = markersPerLandmark(kind, value.cols, value.rows);
  const markers = value.idLast - value.idFirst + 1;
  const landmarks = per > 0 ? markers / per : 0;
  const whole = Number.isInteger(landmarks) && landmarks > 0;

  const apply = () => {
    if (!active || !complete) return;
    const edited: LandmarkGroup = {
      ...active,
      dictionary: draft.dictionary,
      id_first: Math.round(value.idFirst),
      id_last: Math.round(value.idLast),
      squares: [Math.round(value.cols), Math.round(value.rows)],
      square_mm: value.squareMm,
      marker_mm: value.markerMm,
      print_scale: value.printScale,
    };
    commands.setLandmarkGroups(
      groups.map((g) => (g.name === active.name ? edited : g)),
      calibName,
    );
  };

  const dictionaries = DICTIONARIES.includes(draft.dictionary)
    ? DICTIONARIES
    : [draft.dictionary, ...DICTIONARIES];
  const others = groups.filter((g) => g.name !== active?.name);

  return (
    <Card className="my-3 border-cardline/80 bg-black/20">
      <CardTitle className="mb-2">Step 3 · Tile map</CardTitle>
      <CardContent>
        <div className="text-[12px] text-inkdim">
          The ChArUco tiles glued to the platform — group{' '}
          <span className="font-mono text-zinc-100">{active?.name ?? calibName}</span>. Enter the
          sheet as designed and how the printer scaled it; the solver works with the size on the
          paper.
        </div>
        {/* What the solver will take as true — say it before anything moves. */}
        <div className="rounded-md border border-accent/40 bg-accent/5 px-2.5 py-1.5 text-[12px]">
          <div>
            <span className="text-inkmute">on the paper: </span>
            <span className="font-mono text-zinc-100">
              square {fixed(value.squareMm * value.printScale, 2)} mm · marker{' '}
              {fixed(value.markerMm * value.printScale, 3)} mm
            </span>
          </div>
          <div>
            <span className="text-inkmute">landmarks: </span>
            {whole ? (
              <span className="font-mono text-zinc-100">
                {landmarks} × {kind === 'tile' ? `${draft.cols}×${draft.rows} tile` : 'tag'} (
                {prefix}1…{prefix}
                {landmarks}), {per} marker{per === 1 ? '' : 's'} each
              </span>
            ) : (
              <span className="text-amber-300">
                ids {draft.idFirst}–{draft.idLast} are not a whole number of landmarks of {per}{' '}
                markers
              </span>
            )}
          </div>
        </div>
        <FieldRow label="dictionary">
          <select
            value={draft.dictionary}
            onChange={(e) => edit({ dictionary: e.target.value })}
            className="w-full rounded-md border border-fieldline bg-field px-2.5 py-1 font-mono text-[13px] text-zinc-100 focus:border-accent/40 focus:outline-1 focus:outline-accent"
          >
            {dictionaries.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </FieldRow>
        <FieldRow label="marker ids" title="First and last marker id of the group">
          <NumberInput value={draft.idFirst} onChange={(v) => edit({ idFirst: v })} step="1" />
          <span className="text-inkmute">–</span>
          <NumberInput value={draft.idLast} onChange={(v) => edit({ idLast: v })} step="1" />
        </FieldRow>
        {kind === 'tile' && (
          <FieldRow label="tile squares" title="Squares across and down one tile">
            <NumberInput value={draft.cols} onChange={(v) => edit({ cols: v })} step="1" />
            <span className="text-inkmute">×</span>
            <NumberInput value={draft.rows} onChange={(v) => edit({ rows: v })} step="1" />
          </FieldRow>
        )}
        {kind === 'tile' && (
          <FieldRow label="square (mm)" title="One chessboard square, as designed">
            <NumberInput value={draft.squareMm} onChange={(v) => edit({ squareMm: v })} step="0.1" />
          </FieldRow>
        )}
        <FieldRow label="marker (mm)" title="One ArUco marker's side, as designed">
          <NumberInput value={draft.markerMm} onChange={(v) => edit({ markerMm: v })} step="0.01" />
        </FieldRow>
        <FieldRow
          label="print scale"
          title="Printed size ÷ designed size. Measure the sheet's 100 mm bar: 94 mm is 0.94."
        >
          <NumberInput value={draft.printScale} onChange={(v) => edit({ printScale: v })} step="0.001" />
        </FieldRow>
        <Button onClick={apply} disabled={!dirty || !complete || locked}>
          Apply tiles
        </Button>
        <div className="mt-1 text-[11px] text-inkmute">
          Print scale = printed ÷ designed (1 = printed at the designed size). A wrong size
          scales every distance the rig reports. Changing the tiles makes the current
          calibration stale; a refusal is in the log panel.
        </div>
        {others.length > 0 && (
          <div className="mt-1 text-[11px] text-inkmute">
            Other groups kept as they are:{' '}
            {others
              .map((g) => `${g.name} (${g.dictionary}, ids ${g.id_first}–${g.id_last})`)
              .join('; ')}
            .
          </div>
        )}
      </CardContent>
    </Card>
  );
}

// ── Step 4 · the run and its report ──────────────────────────────────────

const Row = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="flex items-baseline justify-between gap-3 py-0.5">
    <span className="shrink-0 text-[12px] text-inkdim">{label}</span>
    <span className="text-right font-mono text-[12px] text-ink">{children}</span>
  </div>
);

const Heading = ({ children }: { children: string }) => (
  <div className="mb-0.5 mt-2 text-[11px] uppercase tracking-[0.1em] text-inkdim">{children}</div>
);

/** How the arm really stands at each calibrated elevation, against the one
 *  hinge of the machine above: the table every camera pose is corrected by. */
function ArmCorrection({ table }: { table: Obj | null }) {
  const els = arr(table?.el_deg);
  if (els.length === 0) return <Row label="arm correction">none carried</Row>;
  const triple = (v: unknown) => arr(v).map((x) => fixed(x, 2)).join('  ');
  return (
    <>
      <div className="mt-1 text-[11px] text-inkmute">
        Arm correction by elevation, x y z (out along the arm, along the elevation axis, up)
      </div>
      <table className="w-full font-mono text-[11px]">
        <thead>
          <tr className="text-left text-inkmute">
            <th className="font-normal">el</th>
            <th className="font-normal">turn °</th>
            <th className="font-normal">shift mm</th>
          </tr>
        </thead>
        <tbody>
          {els.map((el, i) => (
            <tr key={String(el)} className="whitespace-pre text-ink">
              <td className="pr-2">{fixed(el, 1)}°</td>
              <td className="pr-2">{triple(arr(table?.rot_deg)[i])}</td>
              <td>{triple(arr(table?.shift_mm)[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function Progress({ progress }: { progress: Obj | null }) {
  if (!progress) return null;
  const phase = String(progress.phase ?? '');
  const done = typeof progress.done === 'number' ? progress.done : 0;
  const total = typeof progress.total === 'number' ? progress.total : 0;
  const solving = phase === 'solving';
  return (
    <div className="mt-1">
      <div className="h-1.5 overflow-hidden rounded bg-field">
        <div
          className={`h-full bg-accent ${solving ? 'animate-pulse' : ''}`}
          style={{ width: `${solving || total === 0 ? 100 : (100 * done) / total}%` }}
        />
      </div>
      <div className="mt-1 text-[12px] text-inkdim">
        {solving
          ? 'Solving — nothing moves now; this can take a minute or two.'
          : `Stop ${Math.min(done + 1, total)} of ${total}`}
        {progress.message ? ` · ${String(progress.message)}` : ''}
      </div>
    </div>
  );
}

function HeldOut({ holdout }: { holdout: Obj | null }) {
  const overall = obj(holdout?.overall);
  if (!overall) {
    return (
      <div className="text-[12px] text-amber-300">
        No held-out check: too few photographs to set any aside.
      </div>
    );
  }
  const rings = Object.entries(obj(holdout?.rings) ?? {})
    .map(([el, row]) => [Number(el), obj(row)] as const)
    .sort((a, b) => a[0] - b[0]);
  return (
    <>
      <Row label={`camera predicted for ${String(overall.n)} photos the solve never saw`}>
        {fixed(overall.pos_rms_mm, 2)} mm · {fixed(overall.rot_rms_deg, 3)}°
      </Row>
      <table className="w-full font-mono text-[12px]">
        <thead>
          <tr className="text-left text-inkmute">
            <th className="font-normal">ring</th>
            <th className="font-normal">photos</th>
            <th className="font-normal">mm rms (max)</th>
            <th className="font-normal">° rms (max)</th>
          </tr>
        </thead>
        <tbody>
          {rings.map(([el, row]) => (
            <tr key={el} className="text-ink">
              <td>{el}°</td>
              <td>{String(row?.n ?? '—')}</td>
              <td>
                {fixed(row?.pos_rms_mm, 2)} ({fixed(row?.pos_max_mm, 2)})
              </td>
              <td>
                {fixed(row?.rot_rms_deg, 3)} ({fixed(row?.rot_max_deg, 3)})
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

/** The solver's account of one solved run, in the order of "can I trust
 *  it": prediction error first, then what it was made from, then what it
 *  found. */
function Report({ report }: { report: Obj }) {
  const photos = obj(report.photos);
  const tiles = obj(report.tiles);
  const camera = obj(report.camera);
  const start = obj(report.camera_start);
  const machine = obj(report.machine);
  const warps = obj(report.frame_warps);
  const again = obj(report.repeatability);
  const lost = arr(photos?.lost).map(obj);
  const notUsed = arr(photos?.not_used).map(obj);
  const unconnected = arr(tiles?.unconnected).map(String);
  const suspect = arr(tiles?.suspect).map(String);
  const warnings = arr(report.warnings).map(String);
  const size = arr(camera?.image_size);
  const guessed = start?.source !== 'capture_node';
  const harmonics = arr(machine?.az_harmonics_deg);

  return (
    <div className="rounded-md border border-cardline bg-black/20 px-2.5 py-1.5">
      <Heading>Held-out prediction</Heading>
      <HeldOut holdout={obj(report.holdout)} />
      <Row label="reprojection, machine model / free poses">
        {fixed(report.rms_model_px, 2)} px / {fixed(report.rms_free_px, 2)} px
      </Row>
      {again && (
        <Row label={`${arr(again.stops).length} stops visited twice`}>
          {fixed(again.pos_rms_mm, 2)} mm · {fixed(again.rot_rms_deg, 3)}°
        </Row>
      )}

      <Heading>Per-frame warp check</Heading>
      <div className="text-[12px] text-ink">{String(warps?.verdict ?? '—')}</div>
      {typeof warps?.excess_median === 'number' && (
        <Row label={`${String(warps.frames_tested)} photos · excess median / 90 %`}>
          {fixed(warps.excess_median, 2)} / {fixed(warps.excess_p90, 2)} ·{' '}
          {String(warps.frames_over_3)} over 3
        </Row>
      )}

      <Heading>Photographs and tiles</Heading>
      <Row label="planned / taken / used">
        {String(photos?.planned ?? '—')} / {String(photos?.taken ?? '—')} /{' '}
        {String(photos?.used ?? '—')}
      </Row>
      <Row label="tiles in the map">{arr(tiles?.mapped).map(String).join(' ') || '—'}</Row>
      {arr(tiles?.spans).length > 0 && (
        <Row label="centre to centre — check with a ruler">
          {arr(tiles?.spans)
            .map(obj)
            .map((sp) => `${String(sp?.a)}–${String(sp?.b)} ${fixed(sp?.mm, 1)} mm`)
            .join(' · ')}
        </Row>
      )}
      {lost.map((l, i) => (
        <div key={`lost${i}`} className="text-[12px] text-amber-300">
          no photo at az {fixed(l?.az, 0)}° el {fixed(l?.el, 0)}°: {String(l?.why ?? '')}
        </div>
      ))}
      {notUsed.length > 0 && (
        <div className="text-[12px] text-amber-300">
          too few tiles in: {notUsed.map((f) => `${String(f?.name)} (${String(f?.tiles)})`).join(', ')}
        </div>
      )}
      {unconnected.length > 0 && (
        <div className="text-[12px] text-amber-300">
          never seen together with the others: {unconnected.join(' ')}
        </div>
      )}
      {suspect.length > 0 && (
        <div className="text-[12px] text-amber-300">suspect tiles: {suspect.join(' ')}</div>
      )}

      <Heading>Camera</Heading>
      <div className={`text-[12px] ${guessed ? 'text-amber-200' : 'text-emerald-300'}`}>
        {guessed ? 'Solve started from a guess' : 'Solve started from the capture node’s intrinsics'}
        {start?.detail ? `: ${String(start.detail)}` : ''}
      </div>
      <Row label="started at fx / fy">
        {fixed(start?.fx, 1)} / {fixed(start?.fy, 1)} px
      </Row>
      <Row label="solved fx / fy">
        {fixed(camera?.fx, 1)} / {fixed(camera?.fy, 1)} px
      </Row>
      <Row label="solved cx / cy">
        {fixed(camera?.cx, 1)} / {fixed(camera?.cy, 1)} px
      </Row>
      <Row label="image">{size.length === 2 ? `${String(size[0])} × ${String(size[1])}` : '—'}</Row>

      <Heading>Machine</Heading>
      <Row label="terms solved">{arr(machine?.terms).map(String).join(', ') || 'none'}</Row>
      <Row label="turntable axis offset (x)">{fixed(machine?.turntable_cx_mm, 2)} mm</Row>
      <Row label="rocker tilt">{fixed(machine?.rocker_tilt_deg, 3)}°</Row>
      <Row label="EL encoder scale">{fixed(machine?.el_encoder_scale, 5)}</Row>
      <Row label="AZ harmonics">
        {harmonics.length > 0 ? harmonics.map((v) => fixed(v, 3)).join(' ') + ' °' : 'not solved'}
      </Row>
      <ArmCorrection table={obj(machine?.arm_correction)} />
      {arr(report.ladder).length > 0 && (
        <div className="mt-1 text-[11px] text-inkmute">
          Held-out error with each set of terms:
          {arr(report.ladder)
            .map(obj)
            .map((row, i) => (
              <div key={`rung${i}`}>
                {arr(row?.terms).map(String).join(' + ') || 'bare rig'}: {fixed(row?.pos_rms_mm, 2)} mm
              </div>
            ))}
        </div>
      )}

      {warnings.length > 0 && <Heading>Solver warnings</Heading>}
      {warnings.map((w, i) => (
        <div key={`warn${i}`} className="text-[12px] text-amber-300">
          {w}
        </div>
      ))}
      <div className="mt-2 break-all text-[11px] text-inkmute">
        Photographs, poses.csv, map.json and report.json: {String(report.run_dir ?? '—')}
      </div>
    </div>
  );
}

export function CalibrationRun({
  commands,
  run,
  blocked,
  blockedTitle,
}: {
  commands: Commands;
  run: CalibrationRunState;
  blocked: boolean;
  blockedTitle?: string;
}) {
  const running = useViewerStore((s) => s.model.calibration_running === true);
  const progress = useViewerStore((s) => obj(s.model.calib_progress));
  const lastRun = useViewerStore((s) => obj(s.model.calib_last_run));
  const stored = useViewerStore((s) => obj(s.model.calib_report));
  const neutral = useViewerStore((s) => {
    const lights = obj(s.model.rig_features)?.lights;
    return Array.isArray(lights) && lights.includes('neutral');
  });
  // Result of "Test accuracy" — a line the server writes after it photographs
  // the tiles where the rig stands and compares with what the encoders say.
  const testMsg = useViewerStore((s) =>
    typeof s.model.calib_test_msg === 'string' ? s.model.calib_test_msg : null,
  );
  const [testing, setTesting] = useState(false);
  useEffect(() => {
    setTesting(false);
  }, [testMsg]);
  // The same line twice in a row is no change to see: give the button back.
  useEffect(() => {
    if (!testing) return;
    const timer = window.setTimeout(() => setTesting(false), 20_000);
    return () => window.clearTimeout(timer);
  }, [testing]);

  const refused = lastRun && lastRun.ok === false ? lastRun : null;
  const solved = lastRun && lastRun.ok === true ? lastRun : null;
  // A refused run changes nothing: the calibration in use is still the stored one.
  const shown = solved ?? stored;
  const shownIs = solved
    ? solved.applied === false
      ? 'this run — solved, not applied'
      : 'this run — applied'
    : 'the calibration in use';

  return (
    <CardContent>
      <div className="text-[12px] text-inkdim">
        Empty platform — nothing on it but the tiles. Phone camera connected and locked on a
        profile. The rig stops at each position, always arriving from the same side
        {neutral ? ', photographs under the neutral light' : ''}, then repeats a few stops and
        solves the machine and the camera together.
      </div>
      <div className="flex gap-1">
        {CAL_PRESETS.map(([p, label, hint]) => (
          <button
            key={p}
            type="button"
            disabled={run.calibrating}
            onClick={() => run.setPreset(p)}
            title={hint}
            className={`flex-1 rounded-md border px-2 py-1 text-[12px] transition disabled:opacity-50 ${
              run.preset === p
                ? 'border-accent bg-accent/15 text-zinc-100'
                : 'border-fieldline bg-field text-inkdim hover:text-zinc-200'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="text-[11px] text-inkmute">
        {CAL_PRESETS.find(([p]) => p === run.preset)?.[2]}
      </div>
      <div className="flex gap-2">
        <Button disabled={blocked || run.calibrating} title={blockedTitle} onClick={run.start}>
          {run.calibrating ? 'Calibrating…' : 'Calibrate on the tiles'}
        </Button>
        {running && (
          <Button variant="secondary" onClick={() => commands.stop()}>
            Stop
          </Button>
        )}
      </div>
      {running && <Progress progress={progress} />}

      {!running && refused && (
        <div className="mt-2 rounded-md border border-red-500/60 bg-red-500/10 px-2.5 py-1.5 text-[12px] text-red-200">
          <div className="font-bold uppercase tracking-[0.08em]">Refused — nothing changed</div>
          <div className="mt-0.5">{String(refused.refused ?? '')}</div>
          {typeof refused.run_dir === 'string' && (
            <div className="mt-1 break-all text-[11px] text-red-200/70">
              The photographs are kept: {refused.run_dir}
            </div>
          )}
        </div>
      )}
      {!running && shown && (
        <div className="mt-2">
          <div className="mb-1 text-[11px] uppercase tracking-[0.1em] text-inkdim">
            Report · {shownIs}
            {shown.when ? ` · ${String(shown.when)}` : ''}
          </div>
          <Report report={shown} />
        </div>
      )}

      <Button
        variant="secondary"
        disabled={run.calibrating || testing}
        onClick={() => {
          setTesting(true);
          commands.raw('test_calibration_accuracy');
        }}
        title="Photograph the tiles where the rig stands and compare with the calibration"
      >
        {testing ? 'Testing…' : 'Test accuracy'}
      </Button>
      {testMsg && <div className="mt-1 font-mono text-[12px] text-inkdim">{testMsg}</div>}
    </CardContent>
  );
}
