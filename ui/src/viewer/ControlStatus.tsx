/**
 * Who is driving the rig, and the two controls that go with sharing it.
 *
 * Another client (a script, a second server, a phone app) may talk to the
 * rig's ESP32 directly, beside this server. The firmware arbitrates with a
 * control lease; the server mirrors the holder
 * into `model.control` and marks a command the firmware refused as `held`.
 *
 *   ControlStatus (top bar) — STOP, always there: the firmware takes a stop
 *     from anyone. A red badge while the laser is on, whatever tab is open.
 *     And the holder of the lease with the time left on it, with "Take over"
 *     when it is someone else and "Release" when it is this server.
 *   HeldDialog — opens when a command comes back refused as `held`: says who
 *     holds the rig instead of a generic error, and offers the take-over.
 *
 * A take-over is a forced claim, so it is always behind a confirmation. Once
 * taken, this page renews the lease while it stays open; close it and the
 * lease runs out on the rig, which then switches laser and lights off.
 */

import { useEffect, useRef } from 'react';
import { useViewerStore } from './modelStore';
import type { Commands } from './commands';
import { controlHolder, rigFeatures } from './ui';
import { Button } from '../components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from '../components/ui/dialog';

/** How often the page renews a lease it took over. The server claims it for
 *  120 s at a time, so two renewals may be lost before it lapses. */
const RENEW_MS = 40_000;

/** Ask, then take the rig away from `label`. */
function takeOver(commands: Commands, label: string): void {
  if (
    window.confirm(
      `Take control of the rig away from ${label}?\n\n` +
        'Whatever it is doing with the rig is interrupted.',
    )
  ) {
    commands.takeControl(true);
  }
}

const seconds = (s: number): string => {
  const n = Math.max(0, Math.round(s));
  return n >= 60 ? `${Math.floor(n / 60)}:${String(n % 60).padStart(2, '0')}` : `${n} s`;
};

export function ControlStatus({ commands }: { commands: Commands }) {
  const model = useViewerStore((s) => s.model);
  const connected = useViewerStore((s) => s.connected);
  const holding = useViewerStore((s) => s.holdingControl);
  const setHolding = useViewerStore((s) => s.setHoldingControl);
  const holder = controlHolder(model);
  const features = rigFeatures(model);
  const mine = holder?.mine === true;
  // A scan, a calibration sweep or a motor calibration of the server holds
  // the lease itself and gives it back when it ends — not ours to release.
  const serverRun =
    model.scan_running === true ||
    model.calibration_running === true ||
    (model.motor_cal as { active?: boolean } | null | undefined)?.active === true;

  // Keep a take-over alive while this page is open. It stops by itself the
  // moment the lease is no longer the server's (released, lost or lapsed).
  //
  // The take_control result arrives BEFORE the model patch that shows the
  // lease as the server's (the hub sends results at once and model patches on
  // its own paced loop). So "not mine" right after the take-over means "not
  // yet", and only a lease that was seen as mine and then stopped being so
  // ends the keep-alive.
  const sawMine = useRef(false);
  useEffect(() => {
    if (!holding) {
      sawMine.current = false;
      return undefined;
    }
    if (!mine) {
      if (sawMine.current) setHolding(false);
      return undefined;
    }
    sawMine.current = true;
    const timer = window.setInterval(() => commands.takeControl(false), RENEW_MS);
    return () => window.clearInterval(timer);
  }, [holding, mine, commands, setHolding]);

  return (
    <>
      <Button
        variant="destructive"
        size="xs"
        disabled={!connected}
        onClick={() => commands.stop()}
        title={
          features.stop
            ? 'Stop every move, spin and calibration now — works whoever is driving'
            : 'Stop spins, a motor calibration and the server\'s runs (this firmware cannot abort a move)'
        }
        className="border-red-500 bg-red-700 px-3 font-bold tracking-[0.12em] text-white hover:bg-red-600"
      >
        STOP
      </Button>
      {model.laser === true && (
        <span
          className="rounded border border-red-400 bg-red-600 px-2 py-0.5 text-[11px] font-bold tracking-[0.1em] text-white"
          title="the line laser is on"
        >
          <span className="mr-1.5 inline-block h-1.5 w-1.5 animate-pulse rounded-full bg-white" />
          LASER ON
        </span>
      )}
      {holder && (
        <span
          className={
            'flex items-center gap-2 rounded border px-2 py-0.5 ' +
            (mine
              ? 'border-emerald-800 bg-emerald-950/60 text-emerald-200'
              : 'border-amber-600 bg-amber-950/60 text-amber-200')
          }
          title={`control lease held by ${holder.owner}`}
        >
          <span>
            controlled by {mine ? 'this server' : holder.label}
            <span className="ml-1.5 font-mono tabular-nums opacity-80">
              {seconds(holder.expires_in_s)}
            </span>
          </span>
          {!mine && (
            <Button
              variant="outline"
              size="xs"
              className="h-5 border-amber-500 text-amber-100 hover:bg-amber-900"
              onClick={() => takeOver(commands, holder.label)}
            >
              Take over
            </Button>
          )}
          {mine && !serverRun && (
            <Button
              variant="outline"
              size="xs"
              className="h-5"
              onClick={() => commands.releaseControl()}
              title="give the rig back"
            >
              Release
            </Button>
          )}
        </span>
      )}
    </>
  );
}

export function HeldDialog({ commands }: { commands: Commands }) {
  const notice = useViewerStore((s) => s.heldNotice);
  const dismiss = () => useViewerStore.getState().setHeldNotice(null);
  // The live holder if the rig still reports one — the refusal is a moment
  // old, and the time left on the lease keeps running. (Derived here, not in
  // the selector: a selector must return the same object for the same state.)
  const model = useViewerStore((s) => s.model);
  const live = controlHolder(model);
  // The rig became the server's (the take-over went through): nothing left
  // to offer. Closed from here, by what the rig reports — not from the
  // command result, which also comes back for every keep-alive renewal.
  const taken = notice != null && live?.mine === true;
  useEffect(() => {
    if (taken) useViewerStore.getState().setHeldNotice(null);
  }, [taken]);
  if (!notice || taken) return null;
  const holder = live && !live.mine ? live : notice.holder;
  return (
    <Dialog open onOpenChange={(open) => !open && dismiss()}>
      <DialogContent className="flex w-[440px] flex-col gap-3 p-5">
        <DialogTitle>The rig is in use</DialogTitle>
        <DialogDescription className="text-inkdim">
          <span className="font-mono text-ink">{notice.command}</span> was not
          carried out: the rig is controlled by{' '}
          <span className="font-semibold text-amber-200">{holder.label}</span>
          {holder.expires_in_s > 0 && (
            <> (its lease has {seconds(holder.expires_in_s)} left and is renewed while it works)</>
          )}
          .
        </DialogDescription>
        <DialogDescription>
          Stop still works for everyone. To drive the rig from here, take
          control over — that interrupts what {holder.label} is doing.
        </DialogDescription>
        <div className="flex justify-end gap-2 pt-1">
          <Button variant="secondary" size="sm" onClick={dismiss}>
            Close
          </Button>
          <Button
            variant="destructive"
            size="sm"
            onClick={() => takeOver(commands, holder.label)}
          >
            Take over…
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
