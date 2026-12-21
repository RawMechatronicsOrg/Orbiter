# Firmware

ESP-IDF v6 project. Builds on Windows / Linux / macOS.

## Prerequisites

Install **ESP-IDF v6.0** following [the official instructions](https://docs.espressif.com/projects/esp-idf/en/v6.0/esp32/get-started/index.html).
On Windows the easiest path is the **ESP-IDF Tools Installer** — it sets up
the toolchain, Python, and a `idf.py` shortcut in your start menu.

Test:
```bash
idf.py --version
```

## Build & flash

From [`firmware/`](../firmware/):

```bash
idf.py set-target esp32        # or esp32s3, etc.
idf.py menuconfig              # board wiring, optionally Wi-Fi credentials — see below
idf.py -p COM3 flash monitor   # COM3 / /dev/ttyUSB0 / whatever your board enumerates as
```

The first flash of a board goes over USB, as above. After that, update over
Wi-Fi — see [Updating over Wi-Fi](#updating-over-wi-fi).

After boot you should see:

```
I (xxxx) wifi_mgr: joined "HomeNet" — IP 192.168.1.42
I (xxxx) encoder: init — AS5600(AZ) SDA=22 SCL=23 | AS5600(EL) SDA=4 SCL=16
I (xxxx) calibration loaded: az_zero=0.000° el_zero=138.296°
I (xxxx) orbiter: HTTP server ready on port 80 (+ /ws/log)
I (xxxx) orbiter: Orbiter ready (station)
```

The device answers at `orbiter.local` (mDNS); write down the IP if your
network does not resolve that. Without a network it can join, the
`wifi_mgr` line reads `access point "Orbiter-XXXX" up` instead — see
[Wi-Fi](#wi-fi).

## Updating over Wi-Fi

`POST /ota` replaces the firmware without a cable. Build, then send the raw
app image as the request body:

```bash
idf.py build
curl --data-binary @build/orbiter.bin http://<esp-ip>/ota
```

What to know:

- **Two OTA slots.** The 4 MB flash holds two app slots of 1.875 MiB each
  ([`partitions.csv`](../firmware/partitions.csv)); the update goes into the
  one that is not running. `nvs` stays at `0x9000` (size `0x6000`) as in the
  old single-app layout, so the stored calibration survives.
- **What it refuses.** An image from another project (`400`), an empty body
  (`400`), an image larger than the slot (`413`), and any request while the
  axes are moving (`409`). Full list: [API.md](API.md#post-ota).
- **Motors.** They are disabled while the image is written. On success the
  device reboots into the new image.
- **Rollback.** A new image confirms itself once it is reachable: its HTTP
  server is up and it has joined the Wi-Fi network, or it has answered a
  request. If neither happens within 120 s of boot, the bootloader boots the
  previous image. So a build that cannot join Wi-Fi still leaves the device
  on the image that could.
- **Updating over the access point.** A rig on its own access point
  ([Wi-Fi](#wi-fi)) takes the update at `http://192.168.4.1/ota`. Raising the
  access point is not proof that anyone can reach it, so there the new image
  is confirmed by the first request it answers: join the access point again
  after the reboot and make a request (`GET /health`) within 120 s of the
  reboot. The access point can take up to 30 s of that to reappear, while
  the rig first tries the network it has credentials for. Miss it and the
  rig is back on the previous image, on the same access point — send the
  update again.
- **The first flash must be over USB.** A board that still has the old
  single-app partition table has no second slot: flash it once with
  `idf.py -p COM3 flash`.

> **Dev-board clones and download mode.** Some ESP32 dev boards do not enter
> download mode by themselves: `esptool` stops with
> `Wrong boot mode detected (0x17)`. Hold the **BOOT** button while `esptool`
> prints `Connecting...`. Once the board is flashed this way, use `/ota`.

## `menuconfig` settings

Open `idf.py menuconfig` → **Orbiter Configuration**:

| Symbol | Purpose | Default |
|--------|---------|---------|
| **Board wiring** (choice) | Which stepper pins the firmware drives: `ORBITER_BOARD_WIRED` — the jumper-wire bench; `ORBITER_BOARD_SIMPLE` — the Orbiter-Simple carrier. Pins for both are in [`HARDWARE.md`](HARDWARE.md#steppers-a4988). The encoder pins are the same on both. | `ORBITER_BOARD_WIRED` |
| `ORBITER_WIFI_SSID` | Build-time Wi-Fi SSID (2.4 GHz), up to 32 bytes. Used while no network is stored on the device. Empty: the image has no network of its own and is set up from a phone. | empty |
| `ORBITER_WIFI_PASSWORD` | Build-time Wi-Fi password, 8 to 63 characters; empty for an open network | empty |
| `ORBITER_WIFI_MAX_RETRY` | Quick retries after a failed join before the device raises its access point | 10 |
| `ORBITER_AP_PASSWORD` | WPA2 password of the device's own access point, 8 to 63 characters | `orbiter-setup` |
| `ORBITER_EL_MIN_DEG` | Lower limit on EL | -25 |
| `ORBITER_EL_MAX_DEG` | Upper limit on EL | 90 |
| `ORBITER_POSE_LOG_HZ` | How often the pose log samples both encoders for [`GET /poses`](API.md#get-poses), 10 to 400 Hz | 200 |
| `ORBITER_POSE_LOG_LEN` | Samples the pose log keeps, 256 to 2048, 24 bytes of RAM each | 1024 |
| `ORBITER_AS5600_I2C_TRACE` | Log every I2C register read of both AS5600 sensors at INFO, with retries and error codes. Verbose; rebuild after changing. | off |

## Wi-Fi

The device joins a Wi-Fi network as a station. Which one, in this order:

1. **The network stored on the device** — written to NVS by
   [`POST /wifi`](API.md#post-wifi). It survives reboots and firmware
   updates; [`POST /wifi/forget`](API.md#post-wififorget) erases it.
2. **The build-time credentials** from `menuconfig`, if nothing is stored.
   A device flashed with them behaves as it always did — the credentials
   are no longer the only way in, though, and a stored network overrides
   them.
3. **Neither** — the device has no network to join and goes straight to its
   access point.

`GET /wifi` reports which of the three is in use (`credentials`), never the
password.

### The access point

When the station cannot get an address — at boot, or after losing the
network later — the device raises its own access point:

| | |
|---|---|
| Name | `Orbiter-XXXX`, the last two bytes of the MAC (`mac` in `/health`) |
| Security | WPA2, password `ORBITER_AP_PASSWORD` (default `orbiter-setup`) |
| Address | `http://192.168.4.1`, also `orbiter.local` |
| API | The same HTTP API and mDNS records as on a network |

"Cannot get an address" means the first attempt and
`ORBITER_WIFI_MAX_RETRY` quick retries (10 by default) have failed, or 30 s
have passed without an address — whichever comes first. With the access
point up, the station is tried again every 30 s — each try takes the radio
off the access point for a couple of seconds, so it is skipped while a
device is connected to the access point. Once the station has joined, the
access point goes down.

So a router that is slow to boot, or drops out for a minute, makes
`Orbiter-XXXX` appear for a while; it goes away by itself. A rig can also be
driven over its access point for a whole session, away from any network —
and a device left connected to the access point keeps the rig there, even
when the network is back.

The access point answers one question only: did the rig get an address. A
network that gives it one but keeps clients apart (a guest network with
client isolation) leaves the rig joined and out of reach, with no access
point. Take it off that network by making the network unavailable to it —
out of range, or switched off — and the access point comes up.

> **Whoever joins the access point has the whole API** — motors, laser,
> firmware update — as does anyone on your Wi-Fi network: the API has no
> authentication. The default access point password is in this document, so
> set your own `ORBITER_AP_PASSWORD` on a rig that leaves the bench.

### Setting up from a phone

For a rig whose owner has no computer — or a rig moved to another network:

1. Power the rig. With no network it can join, `Orbiter-XXXX` appears in
   about half a minute (at once on an image built without credentials).
2. Join `Orbiter-XXXX` from the phone with the access point password. The
   network has no internet: tell the phone to stay connected (an Android app
   must bind its requests to that network, or they leave over mobile data).
3. `GET http://192.168.4.1/health` — the rig answers; `wifi_mode` is `ap`.
4. `POST http://192.168.4.1/wifi` with `{"ssid": "...", "password": "..."}`.
   The rig stores the network, answers `200` and reboots; the access point
   disappears.
5. Put the phone back on that network and find the rig by mDNS
   (`_orbiter._tcp`, `orbiter.local`). `GET /wifi` shows `mode: "station"`.
6. If the rig does not show up within a minute, the network was wrong:
   `Orbiter-XXXX` is back. Join it and repeat from step 4.

A rig that is already on a network moves to another one the same way,
without the access point: `POST /wifi` over the current network.

The stored network sits in NVS in plain text, as the build-time one sits in
the image; flash encryption is not enabled in this kit.

> **2.4 GHz only.** The ESP32 radio doesn't support 5 GHz. If your router
> exposes both bands under split SSIDs (`<name>` and `5G-<name>`), pick the
> 2.4 GHz one — otherwise `idf.py monitor` shows
> `wifi_mgr: join retry 10/10` and then the access point, even though the
> password is correct.

> **Don't put Wi-Fi credentials into source control.** Set them via
> `menuconfig` (which writes `sdkconfig`, gitignored by default), pass them
> on the build command line (`idf.py -DCONFIG_ORBITER_WIFI_SSID=... build`),
> or leave them out of the build and send them with `POST /wifi`.

## First-run encoder calibration

Out of the box, encoder zeros are:

- `az_zero_raw = 0.0°` — wherever the AS5600 happens to land at power-up.
- `el_zero_raw = 138.296°` — a placeholder from the original prototype.

Both are almost certainly wrong for your build. To fix:

1. Manually move the elevation arm to horizontal (use a spirit level if you
   want to be careful). The arm should point along `+X` in the world frame
   (i.e. away from the user).
2. From a terminal:
   ```bash
   curl -X POST http://<device-ip>/calibrate -H 'Content-Type: application/json' \
        -d '{"axis":"el","mode":"current"}'
   ```
3. Repeat for AZ with the platform facing forward.
4. `GET /state` should now report `el ≈ 0.0°` and `az ≈ 0.0°`.

The values are persisted to NVS and survive reboot.

After swapping a sensor, calibrate that axis again. For EL also check the
sign on the rig: raise the arm and `el` in `GET /state` must increase. The
firmware expects the EL sensor's raw reading to *decrease* as the arm rises
and negates it; an AS5600 reverses with its DIR strap and the magnet side
(see `el_user_from_raw` in [`motion.c`](../firmware/main/motion.c)).

## What is on after boot

Nothing. The first thing `app_main` does, before NVS, Wi-Fi or anything
else, is switch off everything that can draw power or point a beam:

1. **Stepper drivers** — the shared ENABLE pin (active LOW) is driven to its
   inactive level, HIGH, on both board wirings. The level is written to the
   output latch before the pad is made an output, so the pin goes from
   floating straight to HIGH and is never driven LOW on the way.
2. **Carrier outputs** (Orbiter-Simple only) — OUT A–D and the DSLR remote
   lines are driven low.
3. **Lights and laser** — all four outputs are driven low.

They stay that way through the Wi-Fi join (up to 30 s) and until a client
asks: the drivers when it enables the motors or starts any motion (a move, a
spin, a jog, a motor calibration), the lights and the laser on `POST /light`
and `POST /laser`. The steppers are free to turn by hand until then.

What the firmware cannot cover is the time before it runs: from reset until
`app_main` the ESP32 pins float, and an A4988 carrier with ENABLE left
unconnected is enabled. If the motors must not hold even for that moment,
fit a pull-up on ENABLE — see [HARDWARE.md](HARDWARE.md#steppers-a4988).

## Two clients at once

A phone app and the server can both talk to the rig. Three things keep that
orderly, all described in [API.md](API.md#control-lease):

- **The control lease.** One client claims it and renews it every few
  seconds; while it is held, requests that move, switch on, store or reboot
  must carry its owner in the `X-Orbiter-Owner` header. A client that does
  not use the lease at all sees no difference while nobody holds it.
- **Stopping is never refused.** `POST /stop` halts a move, both spins, a
  jog and a motor calibration, from any client, lease or not. Switching the
  lights, the laser and the motors off is never refused either.
- **A dead holder is noticed.** If the lease is not renewed in time, the
  firmware stops both spins and switches the lights and the laser off. A
  move in flight is left to finish.

## The pose log

A laser sweep films the table while it turns and needs, for every video
frame, where the table and the arm were when the frame was exposed. The
phone cannot ask at that moment, so the rig keeps a record: a sampler task
([`main/pose_sampler.c`](../firmware/main/pose_sampler.c)) reads both
encoders `ORBITER_POSE_LOG_HZ` times a second (200) into a ring of
`ORBITER_POSE_LOG_LEN` samples (1024, about 5 s), each stamped with the ESP
time in the middle of its two reads. The rig's events — laser, light, spins
— are kept beside it with the microsecond their output switched. The phone
collects both with [`GET /poses`](API.md#get-poses) about every 100 ms;
[SWEEP.md](SWEEP.md) has the contract and how the two clocks are tied
together.

The sampler shares the encoder bus with the pose stream, closed-loop moves
and `/state`, and keeps to the rules that came out of the incident described
above `pose_tick_task` in [`motion.c`](../firmware/main/motion.c), where a pose
task holding the bus starved the HTTP handlers:

- **It never waits long for the bus.** One scheduler tick at most; if the bus
  is still busy, that sample is skipped, never made up. Its own time stamp
  makes the gap harmless.
- **It never catches up.** A GPTimer ticks it (the 100 Hz scheduler tick
  cannot time 5 ms), and a tick that arrives while a sample is being taken is
  dropped, so a sampler that falls behind loses rate instead of reading back
  to back.
- **It reads little.** One register read per axis, not the median of three
  that `/state`, the moves and the pose stream use: about 47 bus clocks
  (118 µs at 400 kHz) plus the driver's own time, 0.3 to 1.3 ms for the pair.
  The first rig run with the median — six transactions a pair, often over
  4 ms — got 48 samples/s standing still and far fewer while spinning.
- **It holds itself to half of the bus.** A kept pair costs no rest,
  however slow (up to 12 ms is kept); what kept pairs hold beyond half
  of the tick period is a debt, and only when it passes 25 ms does the
  sampler rest until it is paid off.
- **It rests after a reading that was no use** — a read failed, or the pair
  took longer than 12 ms: ten times as long as that reading held the bus,
  and from the second in a row at least a backoff doubling from 10 ms to 1 s.
  The AS5600 driver retries each transaction three times with a 30 ms
  timeout, so one reading can hold the bus 90 ms and still succeed or fail;
  the rest keeps the moves and `/state`, which wait for the bus without a
  timeout, from stalling behind it.

It runs at priority 6, above httpd and the motion runner (5): every I2C
transaction blocks it, and at a lower priority it would resume only when
httpd let go of the CPU, stretching the time between the AZ and the EL read
that the one stamp has to cover. A sample whose reads took longer than 12 ms
is dropped. At 200 Hz the sampler holds the bus 6 to 26 % of the time.

Every reply also carries `stats` — readings by outcome since boot, the last
and the longest recent bus hold, the time spent resting — because the
sampler's warnings only reach the serial console.

Every reply carries a `boot` id, a random number drawn when the sampler
starts, so a client can tell a restarted rig from the one it was following
even when the new log has already counted past where it was.

The ring costs 24 bytes a sample in static RAM (24 KB at the default), the
task 4 KB of stack.

### Timers: no ISR-dispatched esp_timer, ever

In ESP-IDF v6.0.1 an esp_timer with `ESP_TIMER_ISR` dispatch starves every
task-dispatched esp_timer in the system while it ticks: `timer_alarm_handler`
(`components/esp_timer/src/esp_timer.c`) clears the alarm of the list the
interrupt was due for and wakes the esp_timer task only if no ISR timer ran
in the same interrupt, so a task-list alarm that coincides with an ISR timer
is lost until that list's head changes. The steppers' step generators were
ISR-dispatched esp_timers until 2026-11-19, and while a stepper ran the pose
log fell from 204 samples/s to 13 (188 step_hz) and 0 (525 step_hz). The
IDF's own timers starved the same way — the Wi-Fi driver's, mDNS — and after
spin tests `/ws/log` sent broken frames, an OTA hung and the rig fell off
the network until a power cycle.

So:

- The **steppers** generate their edges on GPTimers, one per axis
  ([`main/stepper.c`](../firmware/main/stepper.c)), at 1 MHz — the same
  whole-microsecond periods as before, 10 µs at the least. A retune resets
  the running timer's count and sets the new alarm, so the next edge comes
  one new period later with the edge state machine untouched; a stop, from
  any task, stops the timer under the axis's spinlock, and an alarm already
  pending then makes no edge. The interrupt runs while the flash cache is off
  (`CONFIG_GPTIMER_ISR_CACHE_SAFE`, `CONFIG_GPTIMER_CTRL_FUNC_IN_IRAM`), as
  the esp_timer interrupt did, so NVS and OTA writes do not pause the steps.
- The **pose log** ticks on a third GPTimer; the ESP32 has four.
- The **lease expiry** runs on a task of its own, the **OTA rollback** in
  `app_main`'s loop, the **Wi-Fi tick** on a FreeRTOS software timer: none
  on an esp_timer.
- `CONFIG_ESP_TIMER_SUPPORTS_ISR_DISPATCH_METHOD` is off in
  `sdkconfig.defaults`, so `ESP_TIMER_ISR` does not compile. Keep it off.

## Host tests

The control lease's state machine ([`main/lease.c`](../firmware/main/lease.c))
and the pose log's ring ([`main/pose_log.c`](../firmware/main/pose_log.c)) are
plain C with the time passed in, so they run on the build machine:

```bash
cd firmware/main/host_tests
gcc -fsanitize=address,undefined -I.. lease_test.c ../lease.c -o lease_test && ./lease_test
gcc -fsanitize=address,undefined -I.. pose_log_test.c ../pose_log.c -o pose_log_test && ./pose_log_test
python route_policy.py
```

(`cl /fsanitize=address /I.. lease_test.c ..\lease.c` with MSVC, and the same
for `pose_log_test.c`.) `lease_test` covers claim, renewal, conflict, forced
takeover, release, expiry and the owner check; `pose_log_test` covers the pose
log's ring ([`main/pose_log.c`](../firmware/main/pose_log.c)): sequence numbers
across the wrap, the `after`/`max` query and the reply's JSON, piece by piece
and put together in chunks; `route_policy.py` reads the route table and the
handlers and checks that every route is behind the lease exactly as
[API.md](API.md#the-x-orbiter-owner-header) lists it, and that no stop or
switch-off path can be refused. None of them is part of the firmware build.

## Building without a board

The project builds headless — useful for CI. If you don't have ESP-IDF set
up locally:

```bash
docker run --rm -v $PWD:/project -w /project \
    espressif/idf:release-v6.0 \
    idf.py build
```

(Flashing from inside a container is fiddly — easier to do that on a host
that sees the USB device.)

## Pin map

See [`HARDWARE.md`](HARDWARE.md). The stepper wiring is the **Board wiring**
choice in `menuconfig` (above). The encoder pins are fixed in
`main/encoder.c` and the stepper pins in `main/stepper.c`; to change them,
edit the source and rebuild.

Each AS5600 needs its own I2C bus (its address is fixed at 0x36), and its
own `DIR` pin, on the sensor board, must be strapped to GND — a floating
`DIR` makes the angle jump.

## What the firmware *doesn't* do

- No closed-loop trajectory tracking — only position control with a P-loop
  in velocity mode. Good to ~1° at modest speeds; jitter at high speeds.
- No homing routine — the encoders are absolute, no homing needed.
- No SD card / no on-device storage of photos. The server holds the data.
- No on-device web UI. The server provides that.

- No authentication. Anyone who can reach the HTTP API can drive the rig;
  the [control lease](API.md#control-lease) keeps two cooperating clients
  out of each other's way, it does not keep a stranger out.

If any of these matter for your application, the source is small enough
(about 7 000 lines of C) that bolting them on is reasonable.
