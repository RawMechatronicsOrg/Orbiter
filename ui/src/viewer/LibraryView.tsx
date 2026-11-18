/**
 * Library tab — a browser over stored scans, and a monitor of the sessions a
 * phone uploads through the host API.
 *
 *   Each scan row exposes "Export SfM priors" (POST /scans/{sid}/sfm_priors);
 *   the per-scan archive download bundles those priors in too. Photo preview is
 *   a Radix Dialog. The scan-list supports sort, flags empty / suspicious
 *   entries and offers per-entity deletion + downloads. (The machine-config
 *   JSON readout used to live here as a second tab — removed; config lives in
 *   the right bar.)
 *
 *   The list rows, the photo grid and the photo dialog live in LibraryParts
 *   and are shared with the Phone sessions monitor (HostSessions).
 */

import { useMemo, useState } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands } from './commands';
import { cls, lightingText } from './ui';
import { Button } from '../components/ui/button';
import { API_BASE, del, postJson } from './api';
import { HostSessionsSection } from './HostSessions';
import {
  EntityRow,
  LABEL,
  LIB_BAR,
  PhotoModal,
  PhotoTile,
  SortSelect,
  formatTime,
} from './LibraryParts';

// ── scans ───────────────────────────────────────────────────────────────────

interface ScanSummary {
  scan_id: string;
  created: string;
  captures_count: number;
  archived?: boolean;
}

interface LoadedCapture {
  capture_id: string;
  thumb_small_url?: string;
  thumb_url?: string;
  full_url?: string;
  az_deg?: number;
  el_deg?: number;
  index?: number;
  timestamp?: string;
  camera_preset?: string;
  stored_width?: number;
  stored_height?: number;
  /** What the rig lit the scene with (older captures do not say). */
  light?: string | null;
  laser?: boolean | null;
}

/** What the photo dialog says about one capture of a stored scan.
 *
 *  v0.1 SCOPE: a SAVED scan has no per-frame delete — delete the WHOLE scan
 *  from the list instead. (Per-frame delete exists only for the ACTIVE
 *  recording session, via the in-scene `CaptureModal` → WS `delete_capture`,
 *  which mutates `model.captures`. These are LOADED captures from a stored
 *  manifest — a separate path — so per-frame delete here is intentionally
 *  left out of v0.1.) */
function captureMeta(capture: LoadedCapture): ReadonlyArray<readonly [string, string]> {
  return [
    ['index', String(capture.index ?? '—')],
    [
      'az / el',
      `${(capture.az_deg ?? 0).toFixed(1)}° / ${(capture.el_deg ?? 0).toFixed(1)}°`,
    ],
    ['timestamp', formatTime(capture.timestamp)],
    ['lighting', lightingText(capture)],
    ['camera', String(capture.camera_preset ?? '—')],
    [
      'stored size',
      capture.stored_width && capture.stored_height
        ? `${capture.stored_width} × ${capture.stored_height}`
        : '—',
    ],
    ['capture id', capture.capture_id],
  ];
}

/** Which photos "Export SfM priors" stages for COLMAP: all of them, or only
 *  those taken under one rig light (POST …/sfm_priors?light=…). */
const PRIORS_LIGHTS = [
  ['', 'all photos'],
  ['cross', 'cross light only'],
  ['parallel', 'parallel light only'],
  ['neutral', 'neutral light only'],
  ['off', 'rig lights off only'],
] as const;

const SCAN_SORTS = [
  ['new', 'newest'],
  ['old', 'oldest'],
  ['shots-hi', 'most shots'],
  ['shots-lo', 'fewest shots'],
  ['id', 'name'],
] as const;

function scanCmp(key: string): (a: ScanSummary, b: ScanSummary) => number {
  return (a, b) => {
    switch (key) {
      case 'old':
        return a.created.localeCompare(b.created);
      case 'shots-hi':
        return b.captures_count - a.captures_count;
      case 'shots-lo':
        return a.captures_count - b.captures_count;
      case 'id':
        return a.scan_id.localeCompare(b.scan_id);
      default:
        return b.created.localeCompare(a.created);
    }
  };
}

/** Server response from POST /scans/{sid}/sfm_priors. Shape mirrors what
 *  the storage-api returns; we only surface `path` to the operator. */
interface SfmPriorsResp {
  path?: string;
  photos_ready?: number;
  /** The light the export was restricted to; null = all photos. */
  light?: string | null;
  /** Set when the scan's COLMAP workspace was built from another selection. */
  warning?: string | null;
  ok?: boolean;
  detail?: string;
}

function ScansSection({ commands }: { commands: Commands }) {
  const model = useViewerStore((s) => s.model);
  const scans = (Array.isArray(model.scans) ? model.scans : []) as ScanSummary[];
  const loadedId =
    typeof model.loaded_scan_id === 'string' ? model.loaded_scan_id : null;
  const captures = (
    Array.isArray(model.loaded_captures) ? model.loaded_captures : []
  ) as LoadedCapture[];

  const [sort, setSort] = useState('new');
  const [modal, setModal] = useState<LoadedCapture | null>(null);
  // Last SfM-priors export per scan_id — surfaces the path the server wrote
  // to so the operator can find / copy it.
  const [priorsBusy, setPriorsBusy] = useState<string | null>(null);
  const [priorsResult, setPriorsResult] = useState<Record<string, string>>({});
  const [priorsLight, setPriorsLight] = useState('');
  const [priorsWarning, setPriorsWarning] = useState<Record<string, string>>({});

  const shown = useMemo(() => [...scans].sort(scanCmp(sort)), [scans, sort]);

  const onDelete = (id: string) => {
    if (!window.confirm(`Delete scan ${id}? The manifest is removed (photos kept).`)) {
      return;
    }
    del(`/scans/${id}`)
      .then(() => {
        if (id === loadedId) {
          commands.raw('set_active_session', { scan_id: null });
        }
      })
      .catch((e) => window.alert(String(e)));
  };

  const onExportPriors = (id: string) => {
    setPriorsBusy(id);
    const query = priorsLight ? `?light=${encodeURIComponent(priorsLight)}` : '';
    postJson<SfmPriorsResp>(`/scans/${id}/sfm_priors${query}`, {})
      .then((r) => {
        const path = r.path ?? 'priors written';
        // Say which selection was staged: the select applies to whichever
        // scan is exported next, and a wrong one should be seen at once.
        const what = r.light ? `${r.light} light only` : 'all photos';
        const staged = r.photos_ready != null ? ` (${r.photos_ready} photos, ${what})` : '';
        setPriorsResult((prev) => ({ ...prev, [id]: path + staged }));
        setPriorsWarning((prev) => ({ ...prev, [id]: r.warning ?? '' }));
      })
      .catch((e) => window.alert(String(e)))
      .finally(() => setPriorsBusy(null));
  };

  return (
    <>
      <div className={LIB_BAR}>
        <div className={cls.card}>
          <div className="mb-2 flex items-center gap-2">
            <span className={`${LABEL} flex-1`}>Scans · {scans.length}</span>
            <span title="which photos Export SfM priors stages for COLMAP">
              <SortSelect sort={priorsLight} onSort={setPriorsLight} sorts={PRIORS_LIGHTS} />
            </span>
            <SortSelect sort={sort} onSort={setSort} sorts={SCAN_SORTS} />
          </div>
          <div className="flex flex-col gap-1.5">
            {shown.length === 0 ? (
              <span className="text-[13px] text-inkmute">no scans</span>
            ) : (
              shown.map((s) => (
                <div key={s.scan_id} className="flex flex-col gap-1">
                  <EntityRow
                    id={s.scan_id}
                    selected={s.scan_id === loadedId}
                    suspicious={s.captures_count === 0}
                    onSelect={() =>
                      // Toggle: click a loaded scan again to UNLOAD it (clears
                      // the yellow review frustums from the 3D scene).
                      commands.raw('set_active_session', {
                        scan_id: s.scan_id === loadedId ? null : s.scan_id,
                      })
                    }
                    onDelete={() => onDelete(s.scan_id)}
                    sub={
                      `${formatTime(s.created)} · ${s.captures_count} shots` +
                      (s.archived ? ' · archived' : '')
                    }
                  />
                  {/* Pipeline buttons — surface the path on success so the
                      operator can copy/paste it into their COLMAP CLI. */}
                  <div className="flex items-center gap-2 pl-2">
                    <Button
                      variant="outline"
                      size="xs"
                      className="shrink-0 whitespace-nowrap"
                      disabled={priorsBusy === s.scan_id || s.captures_count === 0}
                      onClick={() => onExportPriors(s.scan_id)}
                      title="POST /scans/{sid}/sfm_priors — writes a JSON sidecar with per-capture poses for COLMAP"
                    >
                      {priorsBusy === s.scan_id ? 'Exporting…' : 'Export SfM priors'}
                    </Button>
                    {priorsResult[s.scan_id] && (
                      <span
                        className="truncate font-mono text-[11px] text-emerald-300"
                        title={priorsResult[s.scan_id]}
                      >
                        → {priorsResult[s.scan_id]}
                      </span>
                    )}
                  </div>
                  {priorsWarning[s.scan_id] && (
                    <div className="pl-2 text-[11px] text-amber-300">
                      ⚠ {priorsWarning[s.scan_id]}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      <div className="min-w-0 flex-1 overflow-y-auto bg-stage p-3">
        <div className={cls.card}>
          <div className="mb-3 flex items-center justify-between">
            <span className={LABEL}>
              {loadedId ? `Captures · ${loadedId}` : 'Captures'}
            </span>
            {loadedId && (
              <div className="flex gap-2">
                <Button variant="outline" size="xs" asChild>
                  <a href={`${API_BASE}/scans/${loadedId}/download`}>
                    Download archive (+SfM)
                  </a>
                </Button>
                <Button
                  variant="outline"
                  size="xs"
                  onClick={() =>
                    commands.raw('set_active_session', { scan_id: null })
                  }
                >
                  Unload
                </Button>
              </div>
            )}
          </div>
          {!loadedId ? (
            <span className="text-[13px] text-inkmute">
              select a scan to load its captures
            </span>
          ) : captures.length === 0 ? (
            <span className="text-[13px] text-amber-300">
              ⚠ this scan has no captures
            </span>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
              {captures.map((c) => {
                const thumb = c.thumb_url ?? c.thumb_small_url;
                return (
                  <PhotoTile
                    key={c.capture_id}
                    src={thumb ? API_BASE + thumb : null}
                    alt={c.capture_id}
                    caption={
                      `az ${(c.az_deg ?? 0).toFixed(0)}° · ` +
                      `el ${(c.el_deg ?? 0).toFixed(0)}°`
                    }
                    onOpen={() => setModal(c)}
                  />
                );
              })}
            </div>
          )}
        </div>
      </div>

      {modal && (
        <PhotoModal
          open
          onClose={() => setModal(null)}
          title="Capture"
          src={API_BASE + (modal.full_url ?? modal.thumb_url ?? '')}
          alt={modal.capture_id}
          meta={captureMeta(modal)}
          downloadName={`${modal.capture_id}.jpg`}
        />
      )}
    </>
  );
}

// ── shell ───────────────────────────────────────────────────────────────────

/** The Library's two sections: scans this server took itself, and sessions
 *  a phone took and uploaded. */
type Section = 'scans' | 'phone';

const SECTIONS: ReadonlyArray<readonly [Section, string]> = [
  ['scans', 'Scans'],
  ['phone', 'Phone sessions'],
];

export function LibraryView({ commands }: { commands: Commands }) {
  const [section, setSection] = useState<Section>('scans');
  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      <div className="flex shrink-0 gap-1 border-b border-barline bg-stage px-3 py-1.5">
        {SECTIONS.map(([key, label]) => (
          <Button
            key={key}
            variant="tab"
            size="sm"
            data-state={section === key ? 'active' : 'inactive'}
            onClick={() => setSection(key)}
          >
            {label}
          </Button>
        ))}
      </div>
      <div className="flex min-h-0 min-w-0 flex-1">
        {section === 'scans' ? (
          <ScansSection commands={commands} />
        ) : (
          <HostSessionsSection />
        )}
      </div>
    </div>
  );
}
