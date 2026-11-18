# Orbiter UI

Slim Vite + React + three.js front-end for the Orbiter photogrammetry rig.
This is the kit slice — only the two tabs the operator needs to drive a
camera-only photogrammetry pass:

- **Scaner** — live 3D view of the rig, motion controls (jog, absolute
  move, navball), motion-planner (discrete/continuous AZ-EL sweep), scan
  session controls (new / save / take shot / start scan / stop). The
  planner's actions per point include a photo under each rig light (cross,
  parallel, neutral) and one with the laser line, on a rig that reports
  those outputs; a running scan says which light the current photo uses.
- **Library** — list of saved scans with their captured photos, plus
  per-scan "Export SfM priors" (POST `/scans/{sid}/sfm_priors`) and a
  disabled "Run COLMAP" button reserved for a future release. Its second
  section, **Phone sessions**, is a read-only monitor of what a phone
  uploads through the host API (`docs/HOST_API.md`): the sessions, and one
  of them as its photographs arrive.

The rig can be driven by a phone app at the same time. The top bar says who
holds the rig's control lease and for how long, offers a confirmed "Take
over", and always has **STOP**. Next to the Motors toggle sit the flash-LED
selector and the laser switch, on a rig whose firmware reports those
outputs. A command the firmware refuses because someone else is driving
comes back as a dialog naming the holder, not as a generic error.

What was intentionally removed from the upstream `ui/` codebase: the live
laser-scan panel, the laser-scans Library section, and the laser-points
overlay. The geometry calibration runs on the map of ChArUco tiles glued to
the platform (Machine config panel → Step 3 · Tile map, Step 4 · Calibrate
on the tiles): the panel shows the sweep's progress and the solver's
report — held-out prediction error per elevation ring, the per-frame warp
check, what was refused and why, and which camera model the solve started
from.

## How it talks to the server

One persistent WebSocket to the storage-api (`ws://server:8000/ws/scene`)
drives everything in the Scaner tab: server pushes `scene_snapshot` +
`scene_update` diffs (rendered by `nodeRegistry.ts`) and model state;
browser pushes `command` messages (one channel for mutating state). The
Library tab is REST: `GET /scans`, `GET /config`,
`POST /scans/{sid}/sfm_priors`, `DELETE /scans/{sid}`.

In dev (`npm run dev`) Vite proxies `/ws`, `/scans`, `/captures`, `/config`,
`/host` to `http://127.0.0.1:8000` so the browser sees a same-origin API. In
production the bundle hits `http://<host>:8000` directly — same-origin
deployments are best done with an nginx reverse proxy in front of both.

## Development

```bash
npm install
npm run dev
# open http://localhost:5173
```

The storage-api must be running on `localhost:8000` for the proxy to
resolve. See `../server/README.md` (owned by the server agent).

Type-check the tree without building:

```bash
npx tsc --noEmit
```

## Production build (Docker)

```bash
docker build -t orbiter-ui .
docker run --rm -p 8080:80 orbiter-ui
# open http://localhost:8080
```

Two-stage `Dockerfile`: `node:20-alpine` runs `npm ci` + `npm run build`,
then `nginx:alpine` serves the static `dist/` on port 80. The default
nginx config is enough — no custom routing needed for the SPA.

## COLMAP integration

Not in the kit yet. Each scan row in the Library tab has a placeholder "Run
COLMAP" button that's disabled with a tooltip pointing to a future release. The
adjacent "Export SfM priors" button does work — it POSTs to
`/scans/{sid}/sfm_priors` on the storage-api, which writes a JSON sidecar
of per-capture poses suitable for feeding into COLMAP's exhaustive
matcher / point triangulator as known camera extrinsics.

The plan is: invoke `colmap` from a sibling Docker service
against a loaded scan + its priors, stream progress over the same
WebSocket, and surface the resulting sparse / dense reconstruction back
into the scene as a `point_cloud` node.
