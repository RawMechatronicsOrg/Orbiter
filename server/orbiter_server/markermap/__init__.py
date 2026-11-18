"""The marker map: ChArUco tiles as landmarks, the camera's pose from them, and
the rig's geometry calibration.

One algorithm for everything that needs a camera pose from printed targets:

  * `core`  — detection, the map of a group of landmarks, localisation of one
    image, the turntable axis, and `calibrate_rig`: the machine model, the
    tile map and the camera's intrinsics solved together from photographs of
    the empty platform and the encoder angles of each. numpy, scipy and
    OpenCV only; nothing of the server's state.
  * `synth` — a renderer and a synthetic rig, for tests.

The server's calibration run (`calibration.py`) drives the rig and calls
`core.calibrate_rig`. The native workbench reaches the same code through
`orbiter_native/markermapcli.py`; the algorithm lives here because `native`
depends on the server package and not the other way round. User documentation:
`native/docs/MARKERMAP.md`.

Import the algorithm as `from markermap import core as mm`.
"""
