/**
 * The pieces the Library's sections share: the list rail and its rows, the
 * sort select, the photo tile and the full-size photo dialog. The Scans
 * browser and the Phone sessions monitor are built from the same ones.
 */

import type { ReactNode } from 'react';
import { Button } from '../components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogTitle,
} from '../components/ui/dialog';

export const LABEL = 'text-[13px] uppercase tracking-[0.14em] text-ink font-semibold';
const SORT_SEL =
  'shrink-0 bg-field border border-fieldline rounded-md px-1.5 py-1 ' +
  'text-[12px] text-inkdim focus:outline-2 focus:outline-accent';
/** Library list rail — twice the width of the Scaner bars, so rows fit on
 *  a single compact line. */
export const LIB_BAR =
  'w-[540px] shrink-0 h-full overflow-y-auto p-3 bg-stage flex flex-col gap-3';

/** Save a blob to disk under `filename` via a transient <a download>. */
function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/** Fetch a file and save it (cross-origin friendly — controls the filename). */
export async function downloadFile(url: string, filename: string): Promise<void> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`download: HTTP ${r.status}`);
  triggerDownload(await r.blob(), filename);
}

/** Server timestamps are UTC ISO-8601. Render uniformly in local time. */
export function formatTime(iso: unknown): string {
  if (typeof iso !== 'string' || !iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, '0');
  return (
    `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ` +
    `${p(d.getHours())}:${p(d.getMinutes())}`
  );
}

/** Sort `<select>` shared by the list sections. */
export function SortSelect({
  sort,
  onSort,
  sorts,
}: {
  sort: string;
  onSort: (s: string) => void;
  sorts: ReadonlyArray<readonly [string, string]>;
}) {
  return (
    <select
      value={sort}
      onChange={(e) => onSort(e.target.value)}
      className={SORT_SEL}
    >
      {sorts.map(([k, l]) => (
        <option key={k} value={k}>
          {l}
        </option>
      ))}
    </select>
  );
}

/** One compact, single-line list row — selectable, deletable when `onDelete`
 *  is given, with an amber flag for empty / suspicious entries. */
export function EntityRow({
  id,
  sub,
  selected,
  suspicious,
  onSelect,
  onDelete,
}: {
  id: string;
  sub: string;
  selected: boolean;
  suspicious: boolean;
  onSelect: () => void;
  onDelete?: () => void;
}) {
  const border = selected
    ? 'border-accent bg-accent/15'
    : suspicious
      ? 'border-amber-500/80 bg-amber-500/10'
      : 'border-cardline bg-field hover:border-[#3a4862]';
  return (
    <div
      className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 transition-colors ${border}`}
    >
      {suspicious && (
        <span title="empty" className="shrink-0 text-[13px] text-amber-400">
          ⚠
        </span>
      )}
      <button
        onClick={onSelect}
        className="flex min-w-0 flex-1 items-baseline gap-2.5 text-left"
      >
        <span
          className={
            'shrink-0 font-mono text-[13px] ' +
            (selected ? 'text-sky-100' : 'text-inkdim')
          }
        >
          {id}
        </span>
        <span className="truncate text-[12px] text-inkmute">{sub}</span>
      </button>
      {onDelete && (
        <Button
          variant="ghost"
          size="icon"
          onClick={onDelete}
          title="delete"
          className="h-6 w-6 hover:text-red-300"
        >
          ×
        </Button>
      )}
    </div>
  );
}

/** One square tile of a photo grid: thumbnail over a one-line caption. `src`
 *  null renders the empty square (no thumbnail yet, or it failed to load). */
export function PhotoTile({
  src,
  alt,
  caption,
  onOpen,
}: {
  src: string | null;
  alt: string;
  caption: ReactNode;
  onOpen: () => void;
}) {
  return (
    <button
      onClick={onOpen}
      className="overflow-hidden rounded-lg border border-cardline bg-field text-left transition-colors hover:border-accent"
    >
      {src ? (
        <img
          src={src}
          alt={alt}
          loading="lazy"
          decoding="async"
          className="block aspect-square w-full bg-app object-cover"
        />
      ) : (
        <div className="aspect-square w-full bg-app" />
      )}
      <div className="truncate px-2 py-1.5 font-mono text-[12px] text-inkdim">
        {caption}
      </div>
    </button>
  );
}

/** Full-size photo preview: the image, a table of what is known about it,
 *  and "download original". `src` null shows the table without the image
 *  (still loading). */
export function PhotoModal({
  open,
  onClose,
  title,
  src,
  alt,
  meta,
  downloadName,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  src: string | null;
  alt: string;
  meta: ReadonlyArray<readonly [string, string]>;
  downloadName: string;
}) {
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="flex max-h-[88vh] max-w-none p-0">
        <div className="flex min-h-[200px] min-w-[200px] items-center justify-center bg-app p-3">
          {src && (
            <img
              src={src}
              alt={alt}
              className="max-h-[84vh] max-w-[66vw] object-contain"
            />
          )}
        </div>
        <div className="flex w-[300px] shrink-0 flex-col gap-3 overflow-y-auto p-4">
          <DialogTitle>{title}</DialogTitle>
          <div className="flex flex-col gap-1.5">
            {meta.map(([k, v]) => (
              <div key={k} className="flex gap-2 text-[13px]">
                <span className="w-28 shrink-0 text-inkmute">{k}</span>
                <span className="break-all font-mono text-inkdim">{v}</span>
              </div>
            ))}
          </div>
          <div className="mt-auto flex gap-2 pt-2">
            <Button
              disabled={!src}
              onClick={() => {
                if (!src) return;
                downloadFile(src, downloadName).catch((e) => window.alert(String(e)));
              }}
            >
              Download original
            </Button>
            <Button variant="secondary" size="sm" onClick={onClose}>
              Close
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
