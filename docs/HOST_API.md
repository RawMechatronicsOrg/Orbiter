# Host API

The host API takes in scan sessions that a phone recorded on its own. It is
written for two readers: the author of the phone app, who calls it, and
whoever implements the same contract somewhere else (a cloud service in front
of a GPU farm is the planned second implementation).

The division of work is fixed. The phone is the master: it drives the rig,
takes the photographs and stores the whole session on its own storage first.
Uploading happens afterwards or alongside, in the background, and the phone
always connects out to the host; the host never calls the phone. Links drop,
apps get killed and phones go to sleep, so every call in this API can be
repeated without harm and the host can always say what it already holds.

The self-hosted host is the Orbiter server. The routes live in
`server/orbiter_server/routes/host.py`, the storage rules in
`server/orbiter_server/session_store.py`, the tests in
`server/orbiter_server/test_host_sessions.py` and `test_host_sweep.py`.

Reconstruction is not part of this API yet. See
[Planned: reconstruction](#planned-reconstruction) at the end.

**Status: dormant.** EasyScanner, the phone app this API was written for, no
longer pushes its sessions here: it keeps them on the phone (and copies them
to the phone's Download folder), in a format of its own
(`easyscanner.scan.v1`, which the workbench's `views.load_session` reads
through `native/orbiter_native/importers/easyscanner.py`). The routes and their tests stay, unchanged, for another client that
wants to push a session; nothing in the scan flow calls them.

## What a session is

A session is a directory in the format `orbiter.native.photo_session.v1`, the
one the Orbiter desktop workbench writes and reads
(`native/orbiter_native/photos.py`, `views.py::load_session`). The host stores
an uploaded session as exactly such a directory:

```
{ORBITER_STORAGE_DIR}/sessions/<session_id>/
    session.json              the phone's file, byte for byte
    photos.jsonl              one JSON object per line, one line per photograph
    photos/left_0001.jpg      the photographs, byte for byte
    photos/left_0002.jpg
    laser.ply                 optional point cloud snapshot
    scan.ply                  optional point cloud snapshot
    sweep/video_0001.mp4      optional laser sweep: video chunks, their frame
    sweep/video_0001.json       sidecars, the rig's log segments and run.json,
    sweep/rig_0001.jsonl        byte for byte (see SWEEP.md)
    sweep/run.json
    finished.json             written by the host when the phone finishes
```

Everything except `finished.json` is the phone's own data. A finished session
can be opened by the native reader as it is. A session may hold photographs, a
sweep ([SWEEP.md](SWEEP.md)), or both; a pure sweep has no `photos.jsonl`.

This is not the format of the Orbiter server's own scans
(`scans/<id>/manifest.json`, uploaded through `POST /scans/{id}/photos`).
The two do not mix and neither route accepts the other's data.

## Conventions

All routes are under `/host/sessions`. The examples assume the server at
`http://orbiter.local:8000`.

**Authentication.** If the host has a token configured
(`ORBITER_HOST_TOKEN`), every route requires the header
`Authorization: Bearer <token>` and answers `401` with
`WWW-Authenticate: Bearer` without it. If no token is configured, no header is
needed and one that is sent is ignored. The token is checked before any body
is read. The server speaks plain HTTP, so on anything but a trusted network
put it behind a TLS proxy; the token is otherwise readable on the wire.

**Errors.** Every error is JSON of the form `{"detail": "<what went wrong>"}`
with one of these status codes:

| Code | Meaning |
|------|---------|
| `400` | The request is malformed: invalid JSON, wrong schema, an invalid session id or file name, a file that is not a JPEG or a PLY, a sweep file that is not what its name says, a missing multipart part. Do not retry unchanged. |
| `401` | Missing or wrong bearer token. |
| `404` | No session with this id. Create it first. |
| `409` | The request disagrees with what the host already holds: same name, different content; or the session is finished. Do not retry unchanged. |
| `411` | A photo or sweep file upload without a `Content-Length` header. |
| `413` | A body over the size limit. The host may close the connection without reading the rest. |
| `415` | Wrong `Content-Type`. |

`400`, `409`, `413` and `415` mean the request itself is wrong and will fail
again; a network error, a timeout or a `5xx` means try again. A `5xx` is a
fault on the host (a full disk, a file held open by another program) and its
body is not guaranteed to be JSON.

**Session ids.** 1 to 64 characters from `a-z 0-9 _ -`, the first one a letter
or digit. No uppercase, no dots, no slashes; the names `nul`, `con`, `prn`,
`aux`, `com1`–`com9` and `lpt1`–`lpt9` are refused. Uppercase is excluded so
that an id means the same session on every host, whether or not its
filesystem distinguishes case. The workbench's own ids look like
`20261115-101500`.

**JSON.** Every JSON body (`session.json`, a row, the finish body) is UTF-8
without a byte-order mark. Other encodings are refused with `400`.

**Size limits.** Defaults: 1 MiB for `session.json`, for one row and for the
finish body; 32 MiB for one photograph; 512 MiB for one point cloud and for
one sweep video chunk; 16 MiB for any other sweep file. All are settings, see
[Settings](#settings).

## Routes

### Create a session

`POST /host/sessions`

Request: `Content-Type: application/json`, the body is the content of the
phone's `session.json`. Two fields are read:

- `schema` must be the string `orbiter.native.photo_session.v1`. Anything else
  is refused with `400`.
- `session_id` must be a valid session id (above). It names the session in
  every later call.

Everything else in the document is stored and not looked at. The file on the
host is the request body, byte for byte.

Responses:

- `201` — created: `{"session_id": "20261115-101500", "created": true}`
- `200` — a session with this id and the same content already exists; nothing
  changed: `{"session_id": "20261115-101500", "created": false}`. "The same
  content" means the same JSON value; key order and whitespace do not matter.
- `409` — a session with this id exists and its `session.json` differs. A
  session's `session.json` cannot be changed after it is created.
- `400`, `413`, `415` as above.

### Add a photograph

`POST /host/sessions/{session_id}/photos`

Request: `Content-Type: multipart/form-data` with a `Content-Length` header
and no `Transfer-Encoding` (the host bounds the upload by its declared length;
a chunked body answers `411`), and exactly two parts:

- `file` — the JPEG, as a file part (it must carry a `filename`; its value is
  ignored) with `Content-Type: image/jpeg`. The bytes must begin with the JPEG
  signature `FF D8 FF`.
- `row` — a text part holding the JSON object the phone wrote for this
  photograph in its own `photos.jsonl`.

The host reads three fields of the row, only to decide where the photograph
goes:

- `file` must be `photos/<side>_<number>.jpg`, where `<side>` is `left` or
  `right` and `<number>` is `n` written with at least four digits
  (`photos/left_0001.jpg`, `photos/left_12345.jpg`; at most six digits).
- `side` must be the same side as in `file`.
- `n` must be a JSON integer and the same number as in `file`.

Every other field is stored and not looked at: fields this document has never
heard of (light mode, table and arm angles, pose source, anything added later)
come back out of `photos.jsonl` with the same keys, values and key order. The
host writes each row as one line of compact ASCII JSON, so the bytes of the
line may differ from what was sent (whitespace, `\uXXXX` escapes, number
spelling such as `1e3` → `1000.0`); the JSON value does not.

The host writes the JPEG to a temporary file, renames it into `photos/`, and
only then appends the row. A row in `photos.jsonl` therefore always has its
file.

Responses:

- `201` — stored:
  `{"file": "photos/left_0001.jpg", "size": 284113, "stored": true}`
- `200` — this photograph was already here with the same bytes and the same
  row; nothing changed. Same body with `"stored": false`.
- `409` — a photograph with this name is already stored with different bytes,
  or already listed with a different row; or the session is finished and this
  photograph is not in it.
- `404`, `400`, `411`, `413`, `415` as above. A row larger than the JSON limit
  is refused by the multipart parser with `400`.

Photographs may be sent in any order and several at once. Lines in
`photos.jsonl` are in order of arrival, which with parallel uploads is not the
order of `n`; readers must not depend on line order.

### Put a point cloud

`PUT /host/sessions/{session_id}/clouds/{name}`

`{name}` is `laser.ply` or `scan.ply`; any other name is refused with `400`.

Request: `Content-Type: application/octet-stream`, the body is the PLY file.
It must begin with the PLY signature (`ply` followed by a line break).

A cloud is a snapshot. Each upload replaces the previous one atomically: a
reader sees the old file or the new one, never a mixture, and a failed upload
leaves the old one in place. There is no "same content" check; sending it
again simply replaces it with itself.

Responses:

- `200` — `{"file": "laser.ply", "size": 18734211}`
- `409` — the session is finished.
- `404`, `400`, `413`, `415` as above.

### Sweep files

`PUT /host/sessions/{session_id}/sweep/{name}`

A laser sweep ([SWEEP.md](SWEEP.md)) is filmed in chunks of a few seconds, and
the phone uploads each chunk and each rig log segment as soon as it is closed,
while it is still filming. Each call stores one file of the session's `sweep/`
directory.

`{name}` is one of

- `video_<number>.mp4` — a chunk of film;
- `video_<number>.json` — the frame sidecar of that chunk;
- `rig_<number>.jsonl` — a segment of the rig's log;
- `run.json` — what the sweep did, written once at its end.

`<number>` is written with at least four digits and at most six, the way the
phone names its files (`video_0001.mp4`, `rig_12345.jsonl`): `0001` and
`12345` are names, `1`, `00001` and `1234567` are not. Any other name, a
different case included, is refused with `400`.

Request: `Content-Type: application/octet-stream`, the body is the file, with
a `Content-Length` header and no `Transfer-Encoding` (a chunked body answers
`411`, as for photographs). A video chunk may be up to 512 MiB; a sidecar, a
rig log segment or `run.json` up to 16 MiB, because the host reads it whole to
check it (a 5 s sidecar at 30 fps is about 20 KB, a rig segment at 200 Hz
about 100 KB). A body declared over its limit is refused with `413` before any
of it is read. The host checks only that the bytes are what the name says:

- `.mp4`: the bytes 4 to 8 are `ftyp` (an MP4 opens with its `ftyp` box).
- `.json`: one JSON object, UTF-8 without a byte-order mark.
- `.jsonl`: UTF-8 without a byte-order mark, every line that is not empty is
  one JSON object, and the file ends with a line break (a file with no lines
  at all is an empty log and is taken).

Anything else is refused with `400`. Nothing in the files is read beyond that;
they are stored byte for byte.

The host writes the body to a temporary file, flushes it to disk (`fsync`),
renames it into `sweep/` and, where the operating system allows it (not on
Windows), flushes the directory too; the answer comes after that. A sweep file
follows the rules of a photograph, not of a cloud: it is never replaced. A
re-send of a file the host holds is compared with the stored file (size and
SHA-256 of the received body) and answered from it.

Responses:

- `201` — stored:
  `{"file": "sweep/video_0001.mp4", "size": 52428800, "stored": true}`
- `200` — a file with this name and the same bytes is already stored; nothing
  changed. Same body with `"stored": false`.
- `409` — a file with this name is already stored with different bytes; or
  the session is finished and does not hold this file. What the host holds
  stays as it was.
- `404`, `400`, `411`, `413`, `415` as above.

Sweep files may be sent in any order and several at once, and alongside
photographs. The phone sends what is closed and comes back for the rest; the
session stays open until it is finished.

The session status lists the sweep files the host holds (see
[Session status](#session-status)), finish takes the phone's count of them
(see [Finish a session](#finish-a-session)), and a stored file can be read
back (see [A sweep file](#a-sweep-file)).

### Finish a session

`POST /host/sessions/{session_id}/finish`

Request: either no body, or a JSON object `{"photos": N, "sweep": M}`, each
field optional. `N` is the number of photographs (rows) the phone holds for
this session, `M` the number of files in its `sweep/` directory, each a JSON
integer. Send them: they are the only end-to-end check that nothing is
missing, and a finished session cannot be added to. A pure sweep sends
`{"photos": 0, "sweep": M}` or just `{"sweep": M}`; a session without a sweep
may leave `sweep` out.

The host checks that every row in `photos.jsonl` has its file and, when `N` is
given, that it holds exactly `N` rows; when `M` is given, that it holds
exactly `M` sweep files. If so it writes `finished.json` and returns it:

```json
{
  "schema": "orbiter.host.finished.v1",
  "session_id": "20261115-101500",
  "finished_utc": "2026-11-15T10:42:07Z",
  "photos": 120,
  "photos_by_side": {"left": 120},
  "photo_bytes": 34093560,
  "unlisted_files": 0,
  "clouds": {"laser.ply": 18734211},
  "sweep": 266,
  "sweep_bytes": 6924451840
}
```

`unlisted_files` counts JPEGs in `photos/` that no row mentions (the remains
of an upload that was interrupted and never repeated). They are harmless and
readers ignore them. `sweep` is the number of sweep files, `sweep_bytes` their
total size; both are `0` for a session without a sweep. A session finished by
a host older than sweep files has neither field and counts as `0`.

Responses:

- `200` — the session is finished; the body is `finished.json`. Finishing a
  session that is already finished returns the same document again.
- `409` — a row has no file, or `N` does not match the number of rows the
  host holds, or `M` the number of sweep files. Nothing is sealed; ask for the
  status, send what is missing, finish again. Also `409` when the session is
  already finished and `N` or `M` differs from the count it was sealed with.
- `404`, `400` (the body is not a JSON object, or `photos` or `sweep` is
  present and not an integer — `null` included), `413` as above.

After a session is finished, adding a new photograph or sweep file, or putting
a cloud, answers `409`. Re-sending a photograph or sweep file that is already
in the session with the same bytes still answers `200`.

### Session status

`GET /host/sessions/{session_id}`

What the host holds for one session. This is the call to make before
resuming.

```json
{
  "session_id": "20261115-101500",
  "finished": false,
  "finish": null,
  "photos": [
    {"file": "photos/left_0001.jpg", "side": "left", "n": 1, "size": 284113},
    {"file": "photos/left_0002.jpg", "side": "left", "n": 2, "size": 279950}
  ],
  "missing": [],
  "unlisted": [],
  "clouds": {"laser.ply": 18734211},
  "sweep": {
    "rig_0001.jsonl": 151203,
    "video_0001.json": 31877,
    "video_0001.mp4": 52428800
  }
}
```

- `photos` — one entry per row in `photos.jsonl`, in file order, with the size
  of its JPEG in bytes. A photograph listed here has arrived completely and
  need not be sent again.
- `clouds` — the clouds present and their sizes in bytes.
- `sweep` — the sweep files present, by name (without the `sweep/` prefix,
  sorted), with their sizes in bytes; `{}` for a session without a sweep. A
  file listed here has arrived completely and need not be sent again.
- `finished` — whether the session is sealed; `finish` is then the content of
  `finished.json`, otherwise `null`.
- `missing` — rows whose JPEG is not on disk (`size` is `null` for them). This
  cannot result from an upload, only from files being removed on the host;
  re-send those photographs.
- `unlisted` — JPEGs on disk that no row mentions. Informational.

Responses: `200`, `404`, `400` (invalid id).

### List sessions

`GET /host/sessions`

```json
[
  {"session_id": "20261115-101500", "started_utc": "2026-11-15T10:15:00Z",
   "photos": 120, "sweep": 266, "finished": true}
]
```

Every session on the host, sorted by id, highest first. `started_utc` is taken
from the session's `session.json` (`null` if it has none); `photos` is the
number of rows; `sweep` the number of sweep files.

## Reading a session back

Four read-only routes let a viewer follow a session while it is being
uploaded. The Orbiter web UI uses them for its capture monitor (Library →
Phone sessions); the phone does not need them. They take the same optional
token as every other route and validate names the same way.

### Rows

`GET /host/sessions/{session_id}/rows?after=N`

The rows of `photos.jsonl` from number `N` on (default `0`, all of them), in
file order.

```json
{
  "session_id": "20261115-101500",
  "total": 3,
  "after": 2,
  "rows": [
    {"n": 3, "side": "left", "file": "photos/left_0003.jpg", "light_mode": "cross"}
  ],
  "finished": false
}
```

Each row is the object the phone sent, every field included. A viewer that
holds `K` rows asks with `after=K` and appends what comes back. If `total` is
smaller than `K` the host has cut a damaged manifest back (see
[Resuming](#resuming)); the viewer then starts again from `after=0`.

A row stored with a bare `NaN` or `Infinity` in it is served with `null` in
that place, because a JSON response cannot carry one.

Responses: `200`; `404`; `400` (invalid session id); `422` when `after` is
not a non-negative integer.

### A photograph

`GET /host/sessions/{session_id}/photos/{name}`

The stored JPEG, byte for byte. `{name}` is the file name without the
`photos/` prefix (`left_0003.jpg`) and must have the same shape an upload
requires; anything else is a `400`.

Responses: `200` (`image/jpeg`); `404` when the session or the photograph is
not there; `400`.

### A thumbnail

`GET /host/sessions/{session_id}/photos/{name}/thumb`

A small JPEG of the photograph: longest edge 320 pixels, turned upright
according to the photograph's EXIF orientation. It is made when asked for and
kept in memory; nothing is added to the session directory.

Responses: `200` (`image/jpeg`); `404`; `400` when the name is invalid or the
stored file cannot be decoded as a JPEG (the upload check looks only at the
signature).

### A sweep file

`GET /host/sessions/{session_id}/sweep/{name}`

The stored sweep file, byte for byte. `{name}` is the file name without the
`sweep/` prefix (`video_0001.mp4`) and must have the same shape an upload
requires; anything else is a `400`.

Responses: `200` (`video/mp4`, `application/json` or `application/x-ndjson`,
by the extension); `404` when the session or the file is not there; `400`.

## Resuming

The rules that make an interrupted upload safe to continue:

1. Every call is idempotent. If the phone did not receive an answer, it sends
   the same request again. The host answers `200` or `201`; both mean "this is
   stored". A photograph is stored once no matter how often it is sent.
2. The host never overwrites. The same session id, photograph name or sweep
   file name with different content is a `409`, and what the host holds stays
   as it was. A `409` on a re-send means the phone's copy changed after the
   first upload, which is a bug on the phone, not something to retry.
3. Clouds are the exception: they are snapshots, and a `PUT` always replaces.
4. The host is the authority on what has arrived. After a break, or on app
   start with an unfinished upload, the phone calls
   `GET /host/sessions/{id}`:
   - `404`: the session was never created. Create it and send everything.
   - otherwise send every photograph whose `file` is not in `photos` and every
     sweep file whose name is not in `sweep`, put the clouds again if their
     size differs from the phone's or they changed, and finish.
5. Finish with the counts. A `200` from finish with the phone's own `N` (and
   `M`, for a sweep) is the confirmation that the whole session is on the
   host; only then may the phone consider the upload done.

A photograph is acknowledged (`2xx`) only after the host has written its JPEG
and its row and asked the operating system to flush both files (`fsync`). A
sweep file is acknowledged only after it has been flushed and renamed into
`sweep/`, and the directory flushed where the system allows. Finish clears
away temporary files of uploads that died, but only ones untouched for ten
minutes, so an upload still in flight is not cut off.

During a sweep the session is open while the phone films: the phone sends each
closed chunk and segment at once, and a status call shows which have arrived.
Rule 4 holds at any point of it, not only at the end. The phone sends only
files that have their final name: one still being written is not yet a sweep
file, and once sent a file must not change.

If the host itself crashes mid-upload, `photos.jsonl` can be left with a
half-written or unreadable line. The host treats the manifest as good up to
that line: the photographs after it disappear from `photos` in the status
(their JPEGs show up under `unlisted`), and re-sending them, which rule 4
already does, puts their rows back. Finish removes such a damaged tail before
sealing, so a finished session never contains one.

## Settings

Environment variables of the Orbiter server (prefix `ORBITER_`, also read
from `.env`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `ORBITER_STORAGE_DIR` | `./data` | Storage root. Sessions are stored under `sessions/` inside it. |
| `ORBITER_HOST_TOKEN` | empty | Bearer token for every `/host` route. Empty means no authentication. |
| `ORBITER_HOST_MAX_PHOTO_BYTES` | `33554432` (32 MiB) | Largest accepted JPEG. |
| `ORBITER_HOST_MAX_CLOUD_BYTES` | `536870912` (512 MiB) | Largest accepted point cloud. |
| `ORBITER_HOST_MAX_SWEEP_BYTES` | `536870912` (512 MiB) | Largest accepted sweep video chunk (`video_<number>.mp4`). |
| `ORBITER_HOST_MAX_SWEEP_JSON_BYTES` | `16777216` (16 MiB) | Largest accepted sweep sidecar, rig log segment or `run.json`; these are read whole to be checked. |
| `ORBITER_HOST_MAX_JSON_BYTES` | `1048576` (1 MiB) | Largest accepted `session.json`, row, and finish body. |

The native tools take a session directory, so an uploaded session is used by
passing them `{ORBITER_STORAGE_DIR}/sessions/<session_id>`.

## Example

A whole session with curl. Drop the `Authorization` header if the host has no
token.

```bash
HOST=http://orbiter.local:8000
AUTH="Authorization: Bearer s3cret"
SID=20261115-101500
cd /path/to/session/$SID

# 1. create the session from its session.json
curl -H "$AUTH" -H "Content-Type: application/json" \
     --data-binary @session.json $HOST/host/sessions

# 2. send each photograph with its row (line 1 of photos.jsonl here)
curl -H "$AUTH" \
     -F "file=@photos/left_0001.jpg;type=image/jpeg" \
     --form-string "row=$(sed -n 1p photos.jsonl)" \
     $HOST/host/sessions/$SID/photos

# 3. put the cloud
curl -H "$AUTH" -H "Content-Type: application/octet-stream" \
     -X PUT --data-binary @laser.ply $HOST/host/sessions/$SID/clouds/laser.ply

# 3b. a sweep: each file of sweep/ as it is closed (curl sends the length)
curl -H "$AUTH" -H "Content-Type: application/octet-stream" \
     -X PUT --data-binary @sweep/video_0001.mp4 \
     $HOST/host/sessions/$SID/sweep/video_0001.mp4

# after a break: ask what arrived
curl -H "$AUTH" $HOST/host/sessions/$SID

# 4. finish, stating how many photographs and sweep files the phone holds
curl -H "$AUTH" -H "Content-Type: application/json" \
     -d '{"photos": 120, "sweep": 266}' $HOST/host/sessions/$SID/finish
```

The row goes in with `--form-string`, not `-F`: `-F` gives `;`, `@` and `<`
in a value a meaning of their own.

## What the host does not do

- It does not validate rows beyond `file`, `side` and `n`. In particular it
  does not check the pose. The native reader refuses a row whose
  `pose.convention` is not `board->camera, world=board` or that has no
  `pose.q_wxyz` / `pose.t_mm`; a session with such rows uploads fine and fails
  when it is opened.
- It does not take the laser-stripe sidecars (`stripe/<side>_<NNNN>.npz`) that
  the desktop workbench writes next to each photograph. A row's `stripe` field
  is kept, but no file stands behind it on the host.
- It does not read a sweep beyond the checks of
  [Sweep files](#sweep-files). It does not decode the video, match a chunk to
  its sidecar or a sidecar's frames to the MP4, check that the rig segments
  are complete, or compare `run.json`'s counts with the files it holds; the
  count given to finish is the only completeness check. Turning a sweep into
  points is processing's work ([SWEEP.md](SWEEP.md)).
- It has no route to change or delete a session, a photograph or a sweep
  file, and none to download a whole session or a point cloud. Sessions are
  removed by deleting their directory on the host.
- The Orbiter web UI shows uploaded sessions and their photographs (Library →
  Phone sessions), read-only. It does not show sweep files and does not load
  anything into the 3D view.
- It limits each request, not the total: there is no quota on the number of
  sessions, photographs or sweep files, no limit on simultaneous cloud or
  sweep uploads and no check of free disk space. On a network that is not
  trusted, set the token.
- It serialises writes inside one server process. Run the Orbiter server as a
  single process (its default); several workers sharing one storage directory
  would need a file lock this implementation does not have.

## Planned: reconstruction

Not implemented. This is the intended next step, described so the phone app
can leave room for it; names and shapes may still change.

Once a session is finished, the phone (or anyone holding the token) will be
able to ask the host to reconstruct it:

- **Start a job** for a finished session, e.g.
  `POST /host/sessions/{session_id}/jobs` with the reconstruction mode. The
  host answers with a job id. Starting a job on an unfinished session is
  refused. On the self-hosted host the job runs the existing offline chain
  (`native/orbiter_native/recon.py`) on the local GPU; a cloud host queues it
  on its farm.
- **Poll the job**, e.g. `GET /host/jobs/{job_id}`: queued, running with a
  step name and progress, done, or failed with a reason. The phone polls; the
  host does not push.
- **Fetch the result**, e.g. `GET /host/jobs/{job_id}/result`: the textured
  mesh or fused cloud as a download, with range requests so a broken download
  can be continued.

The upload contract above is designed to stay unchanged when this arrives.
