# CAD

3D model files for the Orbiter turntable.

This folder holds the **v1 rig**, the first generation, for reference.
The current mechanics are in [`v4/`](v4/README.md) (alpha): the v3 machine
with a new arm, a cross clamp on the orbit arm and a round tube that carries
the phone clamp and the line laser, as STL, STEP, a FreeCAD assembly with
joints, a GLB and renders. [`v3/`](v3/README.md) is the same frame, drives and
electronics box with the previous arm (a telescoping tube, a swing arm and a
phone and laser head). The second generation (aluminium tube frame, taper inserts, AS5600
on both axes) is in [`v2/`](v2/README.md), with the assembly GLB
(`v2/assembly/Orbiter.glb`) that the server and the 3D viewer still read.

## Files

| File | Format | Use |
|------|--------|-----|
| [`assembly/Orbiter.glb`](assembly/Orbiter.glb) | glTF 2.0 binary | Open in Blender, three.js, any modern 3D viewer. The full hierarchical assembly with named parts. |
| [`assembly/Orbiter.fbx`](assembly/Orbiter.fbx) | FBX | Same as above, in case your toolchain prefers FBX. |
| [`assembly/Orbiter.obj`](assembly/Orbiter.obj) | Wavefront OBJ | Flat opensource format — works in FreeCAD, MeshLab, anything. (Generated from the .glb; see `tools/`.) |
| [`parts/*.stl`](parts/) | STL | Individual 3D-printable parts — drop straight into your slicer. |
| [`screenshots/`](screenshots/) | PNG | Rendered previews of the assembly and each part. |

## Printable parts

| Part | Quantity | Material | Notes |
|------|----------|----------|-------|
| `AxisFrame.stl` | 1 | PLA, 30 % infill | The arm pivot frame. |
| `OrbitFrame.stl` | 1 | PLA, 30 % infill | Main vertical structure. |
| `TableSupportFrame.stl` | 1 | PLA, 25 % infill | Base under the platform. |
| `PlatformInsert.stl` | 1 | PLA, 25 % infill | Top surface for the object. |
| `BarHolderInsert.stl` | 2 | PLA, 30 % infill | Captures the camera arm. |
| `GT2 Pulley.stl` | 2 | PLA, 40 % infill, 0.15 mm layer | 100-tooth output pulley. |
| `Hall Sensor Mount.stl` | 2 | PLA, 25 % infill | Holds the encoder breakouts above the magnets. |

See [`docs/ASSEMBLY.md`](../docs/ASSEMBLY.md) for orientation, infill, and
the order in which the pieces go together.

## Previews

![Assembly — 3/4 iso](screenshots/assembly_iso.png)

| Front | Side | Top |
|-------|------|-----|
| ![front](screenshots/assembly_front.png) | ![side](screenshots/assembly_side.png) | ![top](screenshots/assembly_top.png) |

Per-part renders are in [`screenshots/`](screenshots/) (`part_*.png`, one
per printable STL).

## Editing the CAD

The model started as a parametric FreeCAD project, then got exported to
FBX for use in the UI's 3D viewer. The `.glb` / `.fbx` / `.obj` files in
this repo are the **distribution format**, not the source.

If you want to modify dimensions:

- For small tweaks (slot widths, screw-hole diameters), edit the STLs in
  Blender or Meshmixer — fine for printable parts.
- For structural changes (arm length, gear ratio), you'll want to
  re-derive in a parametric tool. Import `Orbiter.obj` into FreeCAD as a
  reference mesh, model alongside it, then re-export.

The v1 FreeCAD source is not published. For now, the printable geometry is
here in formats that anyone can open. v2 ships its STEP and FreeCAD files in
[`v2/`](v2/).

## Regenerating previews & OBJ

The [`render_screenshots.py`](render_screenshots.py) script renders all
of the above and also exports the assembly to OBJ. Run it headless:

```bash
blender --background --python render_screenshots.py
```

It uses Blender's **Workbench** engine (deterministic, no exposure tuning
needed) with `STUDIO` lighting and a neutral grey background. Output goes
to `screenshots/` and `assembly/Orbiter.obj`.
