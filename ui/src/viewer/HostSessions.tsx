/**
 * Phone sessions — a monitor of what a phone uploads through the host API
 * (docs/HOST_API.md): the sessions on this server, and one of them as it
 * grows, photograph by photograph.
 *
 * Read-only. The phone is the master of these sessions; this view only
 * follows `GET /host/sessions` and `GET /host/sessions/{id}/rows?after=N`,
 * asking each time only for the rows it does not hold yet.
 *
 * A row is what the phone wrote for one photograph. Its fields beyond the
 * file name are the phone's own and may grow, so nothing here depends on
 * them: the tile shows light mode and angles when a row has them, and the
 * dialog lists every field the row carries.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import {
  API_BASE,
  HostAuthError,
  hostBlob,
  hostJson,
  hostToken,
  setHostToken,
} from './api';
import { usePoll } from './usePoll';
import { cls } from './ui';
import { Button } from '../components/ui/button';
import { Input } from '../components/ui/input';
import {
  EntityRow,
  LABEL,
  LIB_BAR,
  PhotoModal,
  PhotoTile,
  SortSelect,
  formatTime,
} from './LibraryParts';

interface HostSession {
  session_id: string;
  started_utc: string | null;
  photos: number;
  finished: boolean;
}

/** One `photos.jsonl` row. Only `file` is relied on. */
type Row = Record<string, unknown> & { file?: string };

interface RowsResp {
  total: number;
  rows: Row[];
  finished: boolean;
}

const LIST_POLL_MS = 3000;
const ROWS_POLL_MS = 2000;
/** A finished session cannot grow; it is still looked at now and then, in
 *  case the directory was replaced under the same id. */
const FINISHED_POLL_MS = 15000;

const PHOTO_SORTS = [
  ['new', 'newest first'],
  ['old', 'oldest first'],
] as const;

// ── what a row says ──────────────────────────────────────────────────────────

/** The first of `keys` the row has as a finite number. */
function rowNum(row: Row, keys: readonly string[]): number | null {
  for (const k of keys) {
    const v = row[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return null;
}

/** The first of `keys` the row has as a non-empty string. */
function rowStr(row: Row, keys: readonly string[]): string | null {
  for (const k of keys) {
    const v = row[k];
    if (typeof v === 'string' && v !== '') return v;
  }
  return null;
}

// The phone's per-photo fields are still settling; these are the spellings
// looked for. A row with none of them simply shows less.
const LIGHT_KEYS = ['light_mode', 'light'] as const;
const TABLE_KEYS = ['table_deg', 'table_az_deg', 'az_deg', 'azimuth_deg'] as const;
const ARM_KEYS = ['arm_deg', 'arm_el_deg', 'el_deg', 'elevation_deg'] as const;

const fileName = (row: Row): string => String(row.file ?? '').split('/').pop() ?? '';

function tileCaption(row: Row): string {
  const parts = [`#${typeof row.n === 'number' ? row.n : '?'}`];
  const light = rowStr(row, LIGHT_KEYS);
  if (light) parts.push(light);
  const table = rowNum(row, TABLE_KEYS);
  const arm = rowNum(row, ARM_KEYS);
  if (table != null) parts.push(`az ${table.toFixed(0)}°`);
  if (arm != null) parts.push(`el ${arm.toFixed(0)}°`);
  return parts.join(' · ');
}

/** One field's value as the dialog prints it. */
function show(v: unknown): string {
  if (v == null) return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3);
  if (typeof v === 'string') return v;
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  const text = JSON.stringify(v);
  return text.length > 160 ? `${text.slice(0, 160)}…` : text;
}

/** The dialog's table: the fields an operator looks for first, then every
 *  other field of the row, whatever the phone put there. */
function rowMeta(row: Row): ReadonlyArray<readonly [string, string]> {
  const table = rowNum(row, TABLE_KEYS);
  const arm = rowNum(row, ARM_KEYS);
  const wh = Array.isArray(row.wh) ? row.wh.join(' × ') : null;
  const head: Array<readonly [string, string]> = [
    ['file', String(row.file ?? '—')],
    ['light', rowStr(row, LIGHT_KEYS) ?? '—'],
    ['pose source', rowStr(row, ['pose_source']) ?? '—'],
    ['table / arm', table != null || arm != null
      ? `${table != null ? `${table.toFixed(1)}°` : '—'} / ${arm != null ? `${arm.toFixed(1)}°` : '—'}`
      : '—'],
    ['size', wh ?? '—'],
  ];
  const shown = new Set<string>([
    'file', 'wh', 'pose_source', ...LIGHT_KEYS, ...TABLE_KEYS, ...ARM_KEYS,
  ]);
  const rest = Object.keys(row)
    .filter((k) => !shown.has(k))
    .map((k) => [k, show(row[k])] as const);
  return [...head, ...rest];
}

// ── images behind the optional token ─────────────────────────────────────────

/** A URL an `<img>` can show for a host API path. Without a token that is
 *  the path itself (the browser loads it lazily and caches it). With one, an
 *  `<img>` cannot send the header, so the bytes are fetched here and handed
 *  over as an object URL; null until they arrive. */
function useHostImage(path: string | null): string | null {
  const token = hostToken();
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!path || !token) return undefined;
    let url: string | null = null;
    let gone = false;
    hostBlob(path)
      .then((blob) => {
        if (gone) return;
        url = URL.createObjectURL(blob);
        setBlobUrl(url);
      })
      .catch(() => undefined);
    return () => {
      gone = true;
      if (url) URL.revokeObjectURL(url);
      setBlobUrl(null);
    };
  }, [path, token]);
  if (!path) return null;
  return token ? blobUrl : API_BASE + path;
}

function HostTile({
  session,
  row,
  onOpen,
}: {
  session: string;
  row: Row;
  onOpen: () => void;
}) {
  const name = fileName(row);
  const src = useHostImage(`/host/sessions/${session}/photos/${name}/thumb`);
  return <PhotoTile src={src} alt={name} caption={tileCaption(row)} onOpen={onOpen} />;
}

function HostPhotoModal({
  session,
  row,
  onClose,
}: {
  session: string;
  row: Row;
  onClose: () => void;
}) {
  const name = fileName(row);
  const src = useHostImage(`/host/sessions/${session}/photos/${name}`);
  return (
    <PhotoModal
      open
      onClose={onClose}
      title="Photograph"
      src={src}
      alt={name}
      meta={rowMeta(row)}
      downloadName={`${session}_${name}`}
    />
  );
}

// ── one session, followed ────────────────────────────────────────────────────

/** The photographs of one session, growing. Mounted with `key={session}`, so
 *  picking another session — or the same one again — starts a new instance
 *  with nothing held: an answer still on its way for the old one lands in a
 *  component that is gone, and cannot be mixed into the new one's rows. */
function SessionPhotos({
  session,
  listed,
  onFailed,
}: {
  session: string;
  /** Rows the session list reports, when it has this session. */
  listed: number | null;
  onFailed: (e: unknown) => void;
}) {
  const [rows, setRows] = useState<Row[]>([]);
  const [finished, setFinished] = useState(false);
  const [sort, setSort] = useState('new');
  const [modal, setModal] = useState<Row | null>(null);
  // The rows held, as the poll that is running sees them (state is a render
  // behind inside an async callback).
  const held = useRef<Row[]>([]);

  usePoll(async () => {
    const have = held.current.length;
    try {
      const r = await hostJson<RowsResp>(`/host/sessions/${session}/rows?after=${have}`);
      // Fewer rows than held: the host cut a damaged manifest back (or the
      // session was replaced). Start over; the next poll reads it whole.
      const next = r.total < have ? [] : [...held.current, ...r.rows];
      if (r.rows.length > 0 || r.total < have) {
        held.current = next;
        setRows(next);
      }
      setFinished(r.finished);
    } catch (e) {
      onFailed(e);
    }
  }, finished ? FINISHED_POLL_MS : ROWS_POLL_MS);

  const shown = useMemo(
    () => (sort === 'new' ? [...rows].reverse() : rows),
    [rows, sort],
  );

  return (
    <>
      <div className={cls.card}>
        <div className="mb-3 flex items-center gap-3">
          <span className={`${LABEL} flex-1`}>
            Photos · {session} · {rows.length}
          </span>
          <span
            className={'text-[12px] ' + (finished ? 'text-emerald-300' : 'text-sky-300')}
          >
            {finished ? 'finished' : 'uploading…'}
            {listed != null && listed !== rows.length ? ` (${listed} listed)` : ''}
          </span>
          <SortSelect sort={sort} onSort={setSort} sorts={PHOTO_SORTS} />
        </div>
        {rows.length === 0 ? (
          <span className="text-[13px] text-inkmute">
            {finished ? 'this session has no photographs' : 'no photographs yet'}
          </span>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
            {shown.map((row) => (
              <HostTile
                key={String(row.file)}
                session={session}
                row={row}
                onOpen={() => setModal(row)}
              />
            ))}
          </div>
        )}
      </div>
      {modal && (
        <HostPhotoModal session={session} row={modal} onClose={() => setModal(null)} />
      )}
    </>
  );
}

// ── the section ──────────────────────────────────────────────────────────────

export function HostSessionsSection() {
  const [sessions, setSessions] = useState<HostSession[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  // Bumped on every pick, so picking the session already shown restarts it.
  const [pick, setPick] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [needToken, setNeedToken] = useState(false);
  const [tokenDraft, setTokenDraft] = useState('');
  const picked = useRef(false);

  const select = (id: string | null) => {
    setSelected(id);
    setPick((n) => n + 1);
  };

  const failed = (e: unknown) => {
    if (e instanceof HostAuthError) setNeedToken(true);
    else setError(String(e instanceof Error ? e.message : e));
  };

  usePoll(async () => {
    try {
      const list = await hostJson<HostSession[]>('/host/sessions');
      setSessions(list);
      setNeedToken(false);
      setError(null);
      // Open on the upload in progress, once: that is what a monitor is for.
      if (!picked.current) {
        picked.current = true;
        const live = list.find((s) => !s.finished);
        if (live) select(live.session_id);
      }
    } catch (e) {
      failed(e);
    }
  }, LIST_POLL_MS, !needToken);

  const current = sessions.find((s) => s.session_id === selected);

  return (
    <>
      <div className={LIB_BAR}>
        <div className={cls.card}>
          <div className="mb-2 flex items-center gap-2">
            <span className={`${LABEL} flex-1`}>Phone sessions · {sessions.length}</span>
          </div>
          {needToken && (
            <form
              className="mb-2 flex items-center gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                setHostToken(tokenDraft.trim());
                setTokenDraft('');
                setNeedToken(false);     // the polls start again and say if it is wrong
              }}
            >
              <Input
                type="password"
                className="h-8 flex-1 font-mono text-[12px]"
                placeholder="host API token"
                value={tokenDraft}
                onChange={(e) => setTokenDraft(e.target.value)}
              />
              <Button size="sm" type="submit">
                Use token
              </Button>
            </form>
          )}
          {needToken && (
            <div className="mb-2 text-[12px] text-amber-300">
              This server asks for a token on the host API (ORBITER_HOST_TOKEN).
            </div>
          )}
          {error && <div className="mb-2 text-[12px] text-red-300">{error}</div>}
          <div className="flex flex-col gap-1.5">
            {sessions.length === 0 && !needToken ? (
              <span className="text-[13px] text-inkmute">
                no sessions uploaded yet
              </span>
            ) : (
              sessions.map((s) => (
                <EntityRow
                  key={s.session_id}
                  id={s.session_id}
                  selected={s.session_id === selected}
                  suspicious={false}
                  onSelect={() => select(s.session_id === selected ? null : s.session_id)}
                  sub={
                    `${formatTime(s.started_utc)} · ${s.photos} photos · ` +
                    (s.finished ? 'finished' : 'uploading')
                  }
                />
              ))
            )}
          </div>
        </div>
      </div>

      <div className="min-w-0 flex-1 overflow-y-auto bg-stage p-3">
        {selected && !needToken ? (
          <SessionPhotos
            key={`${selected}#${pick}`}
            session={selected}
            listed={current ? current.photos : null}
            onFailed={failed}
          />
        ) : (
          <div className={cls.card}>
            <div className="mb-3">
              <span className={LABEL}>Photos</span>
            </div>
            <span className="text-[13px] text-inkmute">
              select a session to follow its photographs
            </span>
          </div>
        )}
      </div>
    </>
  );
}
