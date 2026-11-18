# Orbiter Firmware

ESP-IDF v6 project. Exposes an ESP32 as a **2-axis IP actuator with
absolute encoder feedback** over HTTP + WebSocket.

The firmware doesn't know it's a turntable. The host (`server/`) interprets
the axes as azimuth and elevation, but you can talk to this firmware
directly to drive anything that needs two motors and a known position — a
phone app does exactly that.

## Build

```bash
cd firmware
idf.py set-target esp32              # the pin maps are for the classic ESP32
idf.py menuconfig                    # board wiring + axis limits; Wi-Fi credentials are optional
idf.py -p COM3 flash monitor         # first flash only — over USB
```

After the first flash, update over Wi-Fi with the raw app image as the body
of `POST /ota`:

```bash
idf.py build
curl --data-binary @build/orbiter.bin http://<esp-ip>/ota
```

The flash holds two OTA slots ([`partitions.csv`](partitions.csv)); a new
image that is not reachable within 120 s — on the Wi-Fi network, or by a
client on its own access point — is rolled back.
See [`../docs/FIRMWARE.md`](../docs/FIRMWARE.md) for prerequisites, the
first-time setup steps and OTA details (including the download-mode quirk
of some dev-board clones).

## What's in here

| File | What it does |
|------|--------------|
| `main/orbiter_main.c` | App entry. Switches drivers, lights and laser off, then brings up NVS, Wi-Fi, mDNS, motion and the HTTP server (the route table lives here); confirms a new OTA image once it is reachable (rolls back after 120 s otherwise). |
| `main/wifi_mgr.c/.h` | Wi-Fi — joins the stored or build-time network; raises the rig's own access point when it cannot. |
| `main/motion.c/.h` | Motion controller — closed-loop position via a P-loop in velocity mode using the encoder feedback. |
| `main/motion_runner.c/.h` | Background task that owns the active move, jog or motor calibration, and cancels it on `POST /stop`. |
| `main/motorcal.c/.h` | Motor calibration — steps per degree, speed ceiling, direction and deviation profile of an axis. |
| `main/stepper.c/.h` | Low-level stepper driver — STEP/DIR/EN pulse generation. Pins follow the **Board wiring** choice (wired bench or Orbiter-Simple). |
| `main/encoder.c/.h` | Encoder dispatcher — one AS5600 per axis, each on its own I2C bus (AZ: SDA 22 / SCL 23, EL: SDA 4 / SCL 16); median-filtered reads. |
| `main/enc_as5600.c/.h` | AS5600 I2C driver (address 0x36, 12-bit), used for both axes. |
| `main/lights.c/.h` | The three flash LEDs and the line laser. |
| `main/lease.c/.h` | Control lease state machine — which client may change the rig's state. Plain C, tested on the host. |
| `main/control.c/.h` | The rig's one lease: lock, clock, and lights and laser off when its holder goes silent. |
| `main/http_handlers.c/.h` | REST handlers — `/health`, `/state`, `/move`, `/spin`, `/stop`, `/light`, `/laser`, `/calibrate`, `/control/*`, `/wifi`, `/reboot`, `/ota` and the rest. |
| `main/log_bus.c/.h` | The `/ws/log` WebSocket: pose and task frames to its clients. Log lines go to the serial console. |
| `main/host_tests/` | Tests that run on the build machine, not in the firmware: the lease state machine, and a check of which routes the lease guards. |
| `main/Kconfig.projbuild` | `menuconfig` options (board wiring, Wi-Fi credentials, access point password, axis limits, verbose AS5600 I2C tracing). |
| `partitions.csv` | Partition table — two OTA slots on the 4 MB flash, `nvs` kept at its old offset. |
| `sdkconfig.defaults` | Sensible defaults — bumps LWIP socket count for parallel polling; 4 MB flash, custom partition table, app rollback. |

## API

The HTTP / WebSocket contract is documented in [`../docs/API.md`](../docs/API.md).

## What's *not* here

- No SD card storage / no photo handling on-device.
- No on-device web UI.
- No closed-loop trajectory tracking — point-to-point only.
- No homing routine — encoders are absolute, no need.
- No firmware-side scan logic — that lives on the server or in the phone app.
- No authentication on the HTTP API.

If you need any of those, the source is small (about 7 000 lines of C).
Fork and bolt them on.

## Memory footprint

| Region | Approx |
|--------|--------|
| App image (`build/orbiter.bin`) | ~950 KB |
| RAM (free heap at idle) | ~210 KB |

About half of one of the two 1.875 MiB OTA slots of
[`partitions.csv`](partitions.csv) on an ESP32 with 4 MB flash.

## Wi-Fi credentials

Three sources, in this order:

1. **A network stored on the device** — sent with `POST /wifi`, kept in NVS,
   erased with `POST /wifi/forget`.
2. **Build-time credentials** from `menuconfig`, used while nothing is
   stored:

   ```
   Orbiter Configuration
     └─ WiFi SSID:     "<your network>"
     └─ WiFi password: "<your password>"
   ```

   `sdkconfig` is gitignored by default — your creds won't end up in version
   control.
3. **None** — leave both empty and the image has no network of its own.

When the device cannot get onto a network it raises its own WPA2 access
point, `Orbiter-XXXX` (password: `Access point password` in `menuconfig`,
default `orbiter-setup`), and serves the same API at `http://192.168.4.1`.
Join it from a phone and send `POST /wifi`: that is the whole provisioning
flow, no computer needed. Details in
[`../docs/FIRMWARE.md`](../docs/FIRMWARE.md#wi-fi).
