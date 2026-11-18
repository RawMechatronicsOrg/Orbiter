# Hardware

This is what *we* used. None of it is precious. Where there's an obvious
substitution, it's called out.

## Bill of materials

The mechanics are the second generation (v2): the full parts list with
quantities, printed parts and CAD is in [`cad/v2`](../cad/v2/README.md).
The electronics side is below.

| Group | Part | What we used | Sensible alternatives |
|-------|------|--------------|-----------------------|
| MCU | ESP32 dev board | ESP32-D0WD-V3 (rev 3.1), 4 MB flash | Any ESP32 with Wi-Fi (ESP32-WROOM, ESP32-S3 — pin map will shift) |
| Motor driver × 2 | A4988 stepper driver carrier | Generic Pololu-style clone | DRV8825 (same footprint, swap microstep table). TMC2208/2209 if you want quiet — wire the same `STEP/DIR/EN`, ignore UART for now. |
| Stepper × 2 | NEMA-17, 24 mm body | 1.8°/step (200 steps/rev) | Any NEMA-17 that fits the motor mounts; another step angle changes only the step rate per output degree (see [Motion math](#motion-math)). |
| Encoder × 2 | AS5600 magnetic angle sensor module | 12-bit, I2C @ 0x36 | AS5048B (I2C, 14-bit) for more resolution — it would need a driver; the firmware talks to the AS5600 only. |
| Encoder magnets × 2 | Diametrically magnetised disc | — | Anything diametric. It sits in a printed `HexPlug` in the end of the azimuth spindle and of the elevation shaft, facing the sensor. |
| Belts | GT2 closed loop, 6 mm wide | 280 mm on azimuth | Elevation: the model does not name a length; at the modelled centre distance (69.6 mm) the loop is about 347 mm. |
| Pulleys | GT2 16-tooth on the motors; printed 112-tooth (AZ) and 160-tooth (EL) | 7 : 1 on azimuth, 10 : 1 on elevation | The printed pulleys sit on splines, so another tooth count is a reprint (`ReplacablePulley` on EL). |
| Bearings × 4 | 6008 (40 × 68 × 15 mm) | Two per axis | 6008-2Z / -2RS. |
| Frame | 25 × 25 mm aluminium tube | 3 × 253 mm, 1 × 93 mm | Any 25 × 25 square tube; the printed caps and clamps take the rest. |
| Power supply | 12 V, ≥ 2 A | Lab bench supply during dev | A 12 V / 3 A "LED strip" brick is fine for headless deployment. |
| Camera | Android phone with [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam) | Anything that exposes MJPEG over HTTP | A Raspberry Pi with a CSI camera + `mjpg-streamer`. A USB webcam through `motion`. Anything with a URL that returns JPEGs. |
| Printed parts | PLA | 25 files, 32 pieces, see [`cad/v2`](../cad/v2/README.md#printed-parts) | PETG or ABS if you live somewhere hot. |

## Mechanics

The geometry the software uses comes from the v2 CAD
([`cad/v2/assembly/Orbiter.glb`](../cad/v2/assembly), exported from the
Fusion model, version 225). The world frame is millimetres, Z up, the
machine standing on z = 0, the azimuth axis on the Z axis.

| Quantity | Value | Where it comes from |
|----------|-------|---------------------|
| Azimuth axis | vertical, x = y = 0 | `ORB_ROTOR_base` in the GLB: centre of the two 6008 inner rings |
| Elevation axis | along X, at y = 0, z = 127.18 mm | `ORB_ROTOR_elevation` in the GLB: centre of the 6008 inner rings |
| Axes crossing | yes — the elevation axis passes through the azimuth axis | both rotors at y = 0 |
| Platform | 120 mm disc, top at z = 118.64 mm (8.5 mm under the elevation axis) | `BasePlatformInsert Taper` |
| Orbit arm | 25 × 25 mm tube along +Y at el = 0; tip 225.0 mm from the elevation axis, centred at x = 179 mm | `OrbitArm` |
| Elevation travel | −25° … +90° (0 = arm horizontal) | the arm meets the cross rail at −28.8° in the model; nothing stops it upward. `ORBITER_EL_MIN_DEG` / `_MAX_DEG` in firmware menuconfig |

In the model the arm rests 0.84° below horizontal. Where the camera sits on
the arm is not part of the model: the server takes it from the hand-eye
calibration, and before that from the arm radius and camera offset in the
UI (an unset arm radius defaults to the arm's 225 mm reach).

## Pin assignment (ESP32-D0WD-V3 dev board)

Numbers are GPIO numbers (not silkscreen).

### Steppers (A4988)

The firmware drives one of two stepper wirings, chosen at build time in
`idf.py menuconfig` → Orbiter Configuration → **Board wiring**:

- `ORBITER_BOARD_WIRED` (default) — the jumper-wire bench: A4988 carriers
  on jumper wires.
- `ORBITER_BOARD_SIMPLE` — the Orbiter-Simple carrier PCB.

| Signal | `ORBITER_BOARD_WIRED` | `ORBITER_BOARD_SIMPLE` | Notes |
|--------|----------------------:|-----------------------:|-------|
| Stepper 1 STEP (AZ) | 25 | 26 | |
| Stepper 1 DIR (AZ) | 26 | 25 | |
| Stepper 2 STEP (EL) | 27 | 18 | |
| Stepper 2 DIR (EL) | 33 | 19 | On the wired bench it was originally 14 — moved off JTAG MTMS pin (floated to ~0.9 V at boot and clocked phantom steps). Keep clear of strapping/JTAG pins on your dev board. |
| ENABLE (shared) | 32 | 27 | Active LOW. Wire to both drivers in parallel. |

The firmware does not drive MS1 / MS2 / MS3. On the wired bench they are
tied to 3.3 V for 1/16 microstepping on both drivers (pull-up to VCC).

ENABLE is driven HIGH (drivers off) as the first thing the firmware does,
and stays there until a client enables the motors. Between reset and that
moment the ESP32 pin floats, and an A4988 carrier whose ENABLE is left
unconnected is enabled: the drivers are on for that short time. A 10 kΩ resistor from
ENABLE to 3.3 V closes the gap — it holds the drivers off whenever the ESP32
is not driving the pin, and the firmware's LOW overrides it when the motors
are wanted.

On `ORBITER_BOARD_SIMPLE` the carrier's load outputs OUT A–D (GPIO 12, 2, 5,
17) and the DSLR remote FOCUS / SHUTTER (GPIO 32, 33) are driven low at
boot, right after the stepper ENABLE, so a floating input cannot switch a 12 V load
or trip the camera. OUT A–D carry the lights and the laser (below); FOCUS /
SHUTTER are not used otherwise. On the wired bench GPIO 32 / 33 are ENABLE
and EL DIR, so this is not done there.

### Lights and laser

Four low-side switched loads, active HIGH, off after boot: three flash LEDs
(cross-polarised to the camera's filter, polarised parallel to it, and a
neutral one without a polariser) and the line laser. The firmware lights one
LED at a time (`POST /light`) and switches the laser separately
(`POST /laser`) — see [API.md](API.md#post-light).

| Signal | `ORBITER_BOARD_WIRED` | `ORBITER_BOARD_SIMPLE` | Notes |
|--------|----------------------:|-----------------------:|-------|
| LED, cross-polarised | 18 | 12 (OUT A) | |
| LED, parallel-polarised | 5 | 2 (OUT B) | |
| LED, neutral | 17 | 5 (OUT C) | |
| Laser | 19 | 17 (OUT D) | |

GPIO5 is a strapping pin the ROM toggles at reset, so the LED on it can
blink once at power-up. The laser is kept off that pin on both boards.

On the wired bench each output needs its own low-side switch: GPIO → base
resistor → NPN transistor, emitter to GND, load between its supply and the
collector, and 10 kΩ from the GPIO to GND so the load stays off while the
pin floats during boot. The ESP32 GND and the load supply's negative must
be common. A 12 V / 1.2 A flash needs a Darlington or a logic-level MOSFET;
a 5 V laser module runs from a small-signal NPN.

### Encoders

The v2 mechanics carry an AS5600 on both axes, and the firmware reads both.
The AS5600's I2C address is fixed at 0x36, so each sensor sits on its own
I2C bus. The pins are the same on both stepper wirings. Both sensors are
12-bit (4096 counts per turn, 0.088° per count).

**AZ — AS5600 (I2C @ 400 kHz, address 0x36 fixed)**

| Signal | GPIO | Notes |
|--------|------|-------|
| SDA | 22 | 4.7 kΩ pull-up to 3.3 V (often already on breakout). |
| SCL | 23 | 4.7 kΩ pull-up to 3.3 V. |
| DIR | GND | On the sensor board, not an ESP32 pin. Strap it to GND — a floating DIR makes the angle jump. |

**EL — AS5600 (I2C @ 400 kHz, address 0x36 fixed, second bus)**

| Signal | GPIO | Notes |
|--------|------|-------|
| SDA | 4 | 4.7 kΩ pull-up to 3.3 V (often already on breakout). |
| SCL | 16 | 4.7 kΩ pull-up to 3.3 V. |
| DIR | GND | Same as on AZ: strap it to GND. |

After swapping the EL sensor, re-calibrate the EL zero and check the EL
sign on the rig (see [Firmware](FIRMWARE.md#first-run-encoder-calibration)).

## Motion math

| Parameter | Azimuth | Elevation | Where it comes from |
|-----------|---------|-----------|---------------------|
| Motor step angle | 1.8° (200 steps/rev) | 1.8° (200 steps/rev) | Motor datasheet |
| Microstepping | 1/16 | 1/16 | A4988 with MS1/MS2/MS3 high |
| Belt reduction | 7 : 1 | 10 : 1 | GT2 16-tooth motor pulley → 112 / 160-tooth output pulley |
| Microsteps / output rev | 22 400 | 32 000 | 200 × 16 × 7, 200 × 16 × 10 |
| Microsteps / output degree | 62.2 | 88.9 | |
| Degrees / microstep at output | 0.0161° | 0.01125° | |
| Encoder step | 0.088° | 0.088° (AS5600) | 360 / 4096 |

The firmware never uses these numbers: it closes the loop on the encoders
(below), so a different motor or pulley needs no firmware change. Its speed
limits are step rates, though — `CL_HZ_MAX_AZ` = 2100 Hz is about 33.8 °/s
at the platform and `CL_HZ_MAX_EL` = 350 Hz about 3.9 °/s at the arm, and
the UI speed knobs are in the same Hz. With 1.2° motors they would be 1.5×
slower.

> **Open-loop micro-step accuracy is a fiction at low currents.** The
> A4988 micro-step table assumes balanced phase currents — real ones drift.
> That's why we use the magnetic encoders as the actual source of truth and
> the firmware runs a P-loop in velocity mode rather than counting steps.
> If you skip the encoders the firmware will still drive open-loop but you
> shouldn't trust the reported angle.

## Wiring sketch

```
       12 V supply ─────┬──────┬──────────────────
                        │      │
                      A4988  A4988
                       AZ     EL
                  STEP─25     STEP─27
                   DIR─26      DIR─33
                  ENA─┴────────┴──32  (ESP32)
                        │      │
                    motor1   motor2

       AS5600 (AZ)      AS5600 (EL)
        SDA─22           SDA─4
        SCL─23           SCL─16
        DIR─GND          DIR─GND

       USB ── ESP32 ── Wi-Fi to your network
```

The stepper pins above are `ORBITER_BOARD_WIRED`; for the Orbiter-Simple
carrier use the table in [Steppers](#steppers-a4988).

The ESP32 board can be powered over USB during bench tests. For headless
running, feed `Vin` from the same 12 V rail through a small step-down
(MP1584 / LM2596 / your favourite).

## Connecting a camera

Install [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam)
on an Android phone. Start the server, note the URL (e.g.
`http://192.168.1.42:8080/`). Enter that URL in the server config. The
server fetches still JPEGs from `/shot.jpg` for each capture.

> If you want something other than IP Webcam, the server uses a
> [`CameraAdapter`](../server/orbiter_server/camera_adapter.py) interface —
> implement `take_photo() -> bytes` and you're done.

## Mounting the encoders

Magnets are diametrically magnetised. In v2 each one sits in a `HexPlug`
pressed into the end of the azimuth spindle and of the elevation shaft, so
it is concentric with the axis by construction. The sensors sit on a printed
`BaseSensorRing` under the spindle and on the three-legged
`AngleSensorMount Ribbed` on the elevation housing, about 1 mm from the
plug.

If the AS5600 reports unstable angles, check the gap and the centring. The
`MD/ML/MH` register will tell you if the magnet field is in spec. Also check
that the sensor's own `DIR` pin is strapped to GND: left floating, the angle
register jumps erratically.
