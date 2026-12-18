# CAD v4: the v3 machine with a new arm (alpha)

The Orbiter mechanics of release v0.6 as open files: STL for the slicer, STEP for exact geometry, a FreeCAD assembly
with working joints, the GLB the 3D viewers read, and renders. Everything here was exported from one Fusion
document, `Orbiter` version 270 (exported 2026-12-18).

v4 is [v3](../v3/README.md) with a new arm. The frame, both drives, the electronics box and the wiring are the v3
ones; only what the elevation shaft carries is new: the 25 × 25 orbit arm now holds a **two-beam arm**, a round
D25 tube across it with the line laser on one clamp and the phone on another.

![v4, the camera side](images/hero.jpg)

> **Status: alpha.** The arm is new and has not been through a long scanning session yet.
>
> - **The control board is a draft**, as in v3: the Factory F0.7 board in the box (`Electronics Box`) has not been
>   built or tested. Its 3D model shows the size, the connectors and where the cables leave; do not order it from
>   these files.
> - **The software reads this GLB** (`assembly/Orbiter.glb`) and the joints in `freecad/build_report.json`: the
>   server's camera model is the v4 arm (`server/orbiter_server/geom/arm.py`), with the cross clamp, the laser
>   clamp, the phone clamp and its tilt as settings. It has not been run on the rig yet.
> - **The wiring is schematic**, and the laser cable is not drawn on the new arm yet.

## What changed from v3

Only the arm. Everything else is the v3 machine, part for part.

| | v3 ([`../v3/`](../v3/README.md)) | v4 (this folder) |
|---|---|---|
| Orbit arm | the 25 × 25 tube with a seal and a lock knob in its open end, a 20 × 20 **gliding tube** sliding in it as a piston | the same 25 × 25 tube, 253 mm; its end is closed by a plug (the vertical bar's top cap with a nut wedge and an M5 × 16). The gliding tube, the piston and the seal are gone |
| Arm end | a 160 mm **swing arm** on two printed hinges with hand knobs | a printed **cross clamp** (`Cross Clamp 25sq-D25`, 78 × 81 × 61 mm, six M5 × 35 with nuts) that slides along the orbit arm and holds a **D25 × 1.5 round tube** across it. Swing arm and hinges are gone |
| Laser | a 12 × 30 line laser on a ball mount clipped to the phone clamp's 16 × 13 profile | the same ball, nut and laser clamp, now in a printed **collet mount** (four M5 × 20) on a **tube base clamp**, a split clamp with two M5 × 25 pinch screws that slides along the D25 tube |
| Phone | a phone clamp with a yaw hinge block and a tilt pivot at the end of the swing arm | the phone clamp on a second tube base clamp, held by an M5 × 25 centre screw: it slides along the tube and **tilts ±15°** around it. The lower jaw is new (it runs on rails), the sliding jaw is new and gets a printed bushing on the clamp screw; the screw halves and the knurled head are the v3 ones |
| Adjustments | gliding tube (about 200 mm), swing arm hinge, clamp hinge, tilt | cross clamp along the orbit arm (68 mm in Fusion), laser clamp along the tube, phone clamp along the tube and its tilt |
| FreeCAD | seven links: frame, two rotors, gliding arm, swing arm, clamp hinge block, phone clamp and laser | six links: frame, azimuth rotor, elevation rotor with the orbit arm, cross clamp with the tube, laser mount, phone clamp; two sliders and a cylindrical joint on the arm |
| Printed parts | 47 files, 61 pieces, about 1.17 kg | 40 files, 51 pieces, about 1.33 kg (the cross clamp alone is 157 g) |

Gone with the old arm: `Clamp Hinge Block`, `Hinge Female 20 Body`, `Hinge Knob HandNutM5`, `Hinge Male 20 Body`,
`Hinge Wedge`, `Laser Mount Clip`, `OrbitArm Seal`, `Piston Cap`, `Piston Wedge`, `Pivot Knob`, `Seal Lock Knob`.

| The two-beam arm | Phone clamp and laser | Orbit arm |
|---|---|---|
| ![two-beam arm](images/two_beam_arm.jpg) | ![phone clamp and laser](images/phone_laser_head.jpg) | ![orbit arm](images/orbit_arm.jpg) |

![The electronics box side](images/hero_box_side.jpg)

## Files

| Path | Contents |
|---|---|
| [`stl/printed/<colour>/`](stl/printed) | 40 printed parts, STL in mm, mesh tolerance 0.005 mm, ready for a slicer |
| [`step/printed/<colour>/`](step/printed) | the same parts as STEP, exact B-rep geometry from Fusion, one solid per file |
| [`stl/purchased/<category>/`](stl/purchased) | bought parts as STL: tubes, bearings, belts, motors, pulleys, fasteners, heat-set inserts, AS5600 modules, the laser, the phone dummy, cables |
| [`freecad/Orbiter_assembly.FCStd`](freecad) | the whole machine as a FreeCAD 1.0 Assembly with joints (below) |
| [`freecad/parts/`](freecad/parts) | every part as its own `.FCStd` (the control board's own parts are only in the assembly) |
| [`freecad/build_report.json`](freecad/build_report.json) | per-part check of the FreeCAD files against Fusion: volume, validity, closed shells; the links and joints of the assembly |
| [`assembly/Orbiter.glb`](assembly) | the assembly as glTF 2.0: metres, Y up, the azimuth axis on the origin, the rotor nodes `ORB_ROTOR_base` and `ORB_ROTOR_elevation`. `Orbiter.json` next to it is the export report |
| [`parts.csv`](parts.csv) | every component: category, colour, quantity, material, volume, role, file paths |
| [`printed_parts.csv`](printed_parts.csv), [`printed_parts.json`](printed_parts.json) | the printed-parts manifest: filament, quantity, mass, size, threads, faces and what they mate with, joints, interference |
| [`print_plan.json`](print_plan.json) | a print direction for every printed part, picked by slicing the candidates (PrusaSlicer): the face down, support volume, filament, time |
| [`images/`](images) | photoreal renders (Blender, Cycles) |
| [`screenshots/`](screenshots) | technical previews in the style of v1 to v3: the assembly from four sides and every printed part |

The colour folder is the filament spool a part is printed from: `dark_green`, `light_green`, `red`, `pink`. The
same colours are on the bodies in Fusion, in FreeCAD and in the manifest. The renders use their own palette
(pink renders white, red renders orange). The new arm parts are dark green, like the v3 phone clamp.

## The FreeCAD assembly

`freecad/Orbiter_assembly.FCStd` opens in FreeCAD 1.0 or later in the Assembly workbench. Under the `Orbiter`
assembly every moving link is an `App::Part` holding an `App::Link` per part:

| Link | What is in it |
|---|---|
| Frame and drives | rails, caps, both drive housings, motors, bearings' outer rings and balls, the electronics box and its cables; **grounded** |
| Azimuth rotor | spindle, pulley, platform insert, inner rings, clamp nut, magnet plug |
| Elevation rotor and orbit arm | shaft, pulley, bar insert, the 25 × 25 orbit arm with its end plug |
| Cross clamp and tube | the cross clamp with its six M5 × 35 and nuts, the D25 tube |
| Laser mount | a tube base clamp, the collet mount, the ball, nut and laser clamp, the line laser |
| Phone clamp | the other tube base clamp, the centre screw, both jaws, the bushing, the clamp screw and its head, the phone |

The joints: `Base spindle` and `Elevation shaft` (revolute, the two drive axes), `Cross clamp on OrbitArm` (slider
along the orbit arm), `Laser clamp on tube` (slider along the tube) and `Phone clamp on tube` (cylindrical: along
the tube and the tilt around it). They are the joints of the Fusion model. Drag a link in the Assembly workbench and
the rest follows. The joints have no limits in FreeCAD; the ranges set in Fusion are below, and `build_report.json`
gives them from the pose the assembly is in.

| Joint | Range in Fusion |
|---|---|
| Elevation shaft | no limit in Fusion; the arm stops where it meets the frame or the floor |
| Cross clamp on OrbitArm | 68 mm along the orbit arm (−8 … +60 mm, the model sits at +38) |
| Laser clamp on tube | 374 mm along the tube (both clamps share the tube) |
| Phone clamp on tube | 374 mm along the tube |
| Phone clamp tilt | ±15° (the model sits at −15°) |

The tube in the model is 500 mm long (its Fusion body is named `L180`); cut it to the length your setup needs.

## Printed parts

51 pieces from 40 files, about 1.33 kg of PLA at 100 % infill (a real print is lighter).
2 of the files are tools, not machine parts. At the print profile the parts were sliced with (12 perimeters,
so almost every part prints solid) the machine is about 86 hours of printing. **new** marks the parts that
v3 did not have, **changed** a part that v3 had in another shape; the others are the v3 parts.

| Part | Colour | Qty | Thread | Mass each, g | Down | Role |
|---|---|---|---|---|---|---|
| [`AngleSensorMount Ribbed`](stl/printed/pink/AngleSensorMount%20Ribbed.stl) | pink | 1 |  | 25 | +X | three-legged AS5600 sensor mount on the elevation housing |
| [`BarMountInsert`](stl/printed/light_green/BarMountInsert.stl) | light_green | 1 | M10x0.75 | 48 | +X | elevation insert: 1:5 taper into the shaft, clamp for the 25x25 orbit arm, M10x0.75 for the extractor |
| [`BaseExtractor M10x0.75`](stl/printed/red/BaseExtractor%20M10x0.75.stl) | red | 2 | M10x0.75 | 2 | −Y | **tool**: taper extractor: M10x0.75 plug with a hex socket |
| [`BaseFootPlug M75x2`](stl/printed/light_green/BaseFootPlug%20M75x2.stl) | light_green | 1 | M75x2 | 70 | +Y | foot plug of the base housing, external M75x2, hexagon for a 32 mm socket |
| [`BaseOuterRingSpacer`](stl/printed/light_green/BaseOuterRingSpacer.stl) | light_green | 1 |  | 19 | +Y | spacer between the bearing outer rings inside the base housing |
| [`BasePlatformInsert Taper`](stl/printed/light_green/BasePlatformInsert%20Taper.stl) | light_green | 1 | M10x0.75 | 56 | +Y | base insert: 1:5 taper into the spindle, 120 mm platform disc, M10x0.75 for the extractor |
| [`BasePulley GT2 112T`](stl/printed/light_green/BasePulley%20GT2%20112T.stl) | light_green | 1 |  | 25 | +X | base GT2 112-tooth pulley on the spindle splines |
| [`BaseSensorRing`](stl/printed/red/BaseSensorRing.stl) | red | 1 |  | 12 | −Y | disc holding the base AS5600 sensor under the spindle |
| [`BaseSpindle`](stl/printed/pink/BaseSpindle.stl) | pink | 1 | M32x1 | 53 | +X | base spindle (vertical axis): collar, splines for the pulley, M32x1, taper socket on top |
| [`BearingSpacer`](stl/printed/red/BearingSpacer.stl) | red | 2 |  | 4 | +X | spacer between the bearing inner rings |
| [`BottomHousin`](stl/printed/dark_green/BottomHousin.stl) | dark_green | 1 |  | 114 | +X | elevation drive housing on the vertical bar: bearing seats, motor mount |
| [`BottomHousin(Mirror)`](stl/printed/pink/BottomHousin%28Mirror%29.stl) | pink | 1 | M75x2 | 149 | −X | base drive housing on the main rail, mirrored sibling of the elevation housing, internal M75x2 at the bottom |
| [`ClampNut M32x1`](stl/printed/red/ClampNut%20M32x1.stl) | red | 2 | M32x1 | 14 | −X | M32x1 nut that clamps the bearing stack on the shaft and on the spindle |
| [`ClampNut Wrench AF32`](stl/printed/pink/ClampNut%20Wrench%20AF32.stl) | pink | 1 |  | 34 | +X | **tool**: wrench for the clamp nut |
| [`Cross Clamp 25sq-D25`](stl/printed/dark_green/Cross%20Clamp%2025sq-D25.stl) **new** | dark_green | 1 |  | 157 | −Z | cross clamp of the two-beam arm: slides on the 25x25 orbit arm, holds the D25 tube across it, six M5x35 with nuts |
| [`CrossRail foot cap`](stl/printed/dark_green/CrossRail%20foot%20cap.stl) | dark_green | 2 |  | 14 | +Z | foot cap on each end of the cross rail |
| [`CrossRail load spreader`](stl/printed/pink/CrossRail%20load%20spreader.stl) | pink | 1 |  | 14 | +Y | load spreader under the head of the main stack bolt, inside the cross rail |
| [`Electronics Box Clamp Bar`](stl/printed/pink/Electronics%20Box%20Clamp%20Bar.stl) | pink | 2 |  | 13 | +Z | U-shaped bracket around the main rail holding the electronics box, M5 into heat-set inserts |
| [`Electronics Box Lid`](stl/printed/dark_green/Electronics%20Box%20Lid.stl) | dark_green | 1 |  | 31 | −Z | lid of the electronics box, vents over the A4988 drivers |
| [`Electronics Box Shell`](stl/printed/dark_green/Electronics%20Box%20Shell.stl) | dark_green | 1 |  | 92 | +Z | box of the Factory F0.7 board on the outer side of the main rail: standoffs, cable notches, USB-C cut-outs |
| [`ElevationShaft`](stl/printed/pink/ElevationShaft.stl) | pink | 1 | M32x1 | 53 | −X | elevation shaft: splines for the pulley, M32x1 for the clamp nut, 1:5 taper socket for the insert |
| [`HexPlug`](stl/printed/dark_green/HexPlug.stl) | dark_green | 2 |  | 2 | +X | plug holding the AS5600 magnet in the end of the shaft and of the spindle |
| [`Laser Ball Collet Mount`](stl/printed/dark_green/Laser%20Ball%20Collet%20Mount.stl) **new** | dark_green | 1 |  | 23 | −Y | collet mount of the laser ball joint, four M5x20 into a tube base clamp |
| [`Laser Clamp`](stl/printed/dark_green/Laser%20Clamp.stl) | dark_green | 1 |  | 4 | −Y | cross clamp holding the 12x30 line laser on the ball |
| [`Laser Mount Ball`](stl/printed/light_green/Laser%20Mount%20Ball.stl) | light_green | 1 |  | 5 | +Y | ball of the laser ball joint, in the collet mount |
| [`Laser Mount Nut`](stl/printed/pink/Laser%20Mount%20Nut.stl) | pink | 1 |  | 7 | −Y | nut clamping the laser ball in the collet mount |
| [`MainRail tie cap`](stl/printed/red/MainRail%20tie%20cap.stl) | red | 1 |  | 14 | −Y | H-shaped cap tying the main rail to the cross rail at 90 degrees, walls along the cross rail |
| [`MainRail tie wedge`](stl/printed/dark_green/MainRail%20tie%20wedge.stl) | dark_green | 1 |  | 1 | +Z | nut wedge inside the tie cap |
| [`Phone Clamp Bushing`](stl/printed/dark_green/Phone%20Clamp%20Bushing.stl) **new** | dark_green | 1 |  | 9 | +Z (8° off) | bushing of the phone clamp sliding jaw on the clamp screw |
| [`Phone Clamp Knurled Head`](stl/printed/pink/Phone%20Clamp%20Knurled%20Head.stl) | pink | 1 |  | 3 | −X | knurled head on the clamp screw, snapped into the lower jaw |
| [`Phone Clamp Lower`](stl/printed/dark_green/Phone%20Clamp%20Lower.stl) **changed** | dark_green | 1 |  | 18 | +Z (8° off) | phone clamp jaw on rails, held on a tube base clamp by the M5x25 centre screw |
| [`Phone Clamp Screw Bottom`](stl/printed/pink/Phone%20Clamp%20Screw%20Bottom.stl) | pink | 1 |  | 1 | −Z (8° off) | lower half of the clamp screw (printed split at its axis, pinned to the upper half) |
| [`Phone Clamp Screw Top`](stl/printed/pink/Phone%20Clamp%20Screw%20Top.stl) | pink | 1 |  | 1 | +Z (8° off) | upper half of the clamp screw |
| [`Phone Clamp Upper`](stl/printed/dark_green/Phone%20Clamp%20Upper.stl) **changed** | dark_green | 1 |  | 22 | +Z (8° off) | phone clamp sliding jaw: dovetail bar in the lower jaw, nut thread on the clamp screw |
| [`Rail cap wedge`](stl/printed/light_green/Rail%20cap%20wedge.stl) | light_green | 4 |  | 2 | +Z | M5 nut wedge inside the rail caps and the orbit arm end cap |
| [`ReplacablePulley`](stl/printed/light_green/ReplacablePulley.stl) | light_green | 1 |  | 43 | +X | elevation GT2 pulley on the shaft splines |
| [`Stack clamp jaws`](stl/printed/pink/Stack%20clamp%20jaws.stl) | pink | 1 |  | 10 | −X | jaws clamping the vertical bar to the rails (main M5x70 bolt) |
| [`Stack clamp wedge`](stl/printed/dark_green/Stack%20clamp%20wedge.stl) | dark_green | 1 |  | 6 | +Z | nut wedge of the main stack bolt |
| [`Tube Base Clamp D25`](stl/printed/dark_green/Tube%20Base%20Clamp%20D25.stl) **new** | dark_green | 2 |  | 48 | −X | split clamp on the D25 tube, two M5x25 pinch screws; carries the laser collet mount on one and the phone clamp on the other |
| [`VertivalBar top cap`](stl/printed/red/VertivalBar%20top%20cap.stl) | red | 2 |  | 6 | +Z | top cap of the vertical bar; the same cap closes the orbit arm end |

"Down" is the axis of the part's own (STL) frame that faces the bed in the picked print direction; the details are
in [`print_plan.json`](print_plan.json). The phone clamp parts are modelled tilted by 8° in their own frame, so their
bed face is 8° off the axis. File names are the Fusion component names, typos included, so that they match the
manifests; where Fusion added a copy suffix (` (1)`, ` (rails)`, ` (collet mount)`) it is left out. The sliding jaw
and its bushing are two bodies of one Fusion component and come as two files.

| Colour | Pieces | g at 100 % |
|---|---|---|
| dark_green | 17 | 604 |
| light_green | 11 | 275 |
| red | 10 | 77 |
| pink | 13 | 377 |

## Bought parts

The full list with quantities is [`parts.csv`](parts.csv) (rows without a colour). Against v3:

- New: a D25 × 1.5 mm round tube (500 mm in the model); 6 × M5 × 35 with nuts for the cross clamp; per tube base
  clamp 2 × M5 × 25, 6 × M5 nuts and an M5 × 7 heat-set insert (two clamps); 4 × M5 × 20 for the collet mount;
  an M5 × 25 centre screw for the phone clamp.
- No longer needed: the 20 × 20 tubes (gliding tube and swing arm), the 16 × 13 U profile, the M5 × 45 hinge bolts,
  the pivot bolt and its thin nut, and some of the M5 screws, nuts and heat-set inserts of the old arm.
- Unchanged: the 12 × 30 line laser, the phone (the model has a Galaxy S24 dummy), the Factory F0.7 control board
  (draft), and everything in the frame and the drives.

The model gives the round tube the material `Steel`; aluminium works as well.

## The assembly GLB

`assembly/Orbiter.glb` is made by [`export_glb.py`](export_glb.py) from the Blender master scene of the model:
everything that turns with the platform is under `ORB_ROTOR_base`, everything that turns with the elevation shaft
(the orbit arm and the whole two-beam arm with the phone and the laser) under `ORB_ROTOR_elevation`, with the
origins on the axes. The parts are named after their Fusion occurrences. The export decimates meshes over 4000
faces; the report is [`assembly/Orbiter.json`](assembly/Orbiter.json). The elevation axis is where it was in v3.

## Regenerating

The STL, STEP, manifests, FreeCAD files and renders are produced by the export pipeline in the private hardware tree
(the Fusion exporter, the Blender project and the FreeCAD builder). [`export_glb.py`](export_glb.py) and
[`render_screenshots.py`](render_screenshots.py) are the two steps that run on files from this folder and the
master scene:

```bash
blender -b master.blend -P export_glb.py -- assembly/Orbiter.glb
blender -b master.blend -P render_screenshots.py -- screenshots-png stl/printed
```

`render_screenshots.py` renders on the card whose name contains `ORB_GPU` (default `5060`). The new arm was modelled
in Fusion directly, so unlike v3 there are no CadQuery sources here.

## License

[CERN-OHL-S-2.0](../LICENSE), like the rest of `cad/`.
