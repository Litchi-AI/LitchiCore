# Noodle shaving

A Panda makes successive strokes with a curved shaving knife over a
continuous dough loaf on an inclined support. The strips fall into a dry
basin. The arm lifts clear and returns to `knife.park_y_m` after the last
stroke. The underside of the loaf is fixed by the support. All material
above it uses Newton VBD tetrahedral elasticity.
[Datong knife-shaved noodles](https://www.dt.gov.cn/dtszf/bumdtc/202502/876623c1c40a4b618d02f28318861845/files/aaed7dbcd3524e3bb4b9c716c0235308.pdf)
The curved knife follows the
[Yunzhou district description of the technique](https://www.yunzhou.gov.cn/yzqrmzfz/sqglmzzj/202007/e806464524534484962843b6f738a2f3.shtml).

The finite cutting edge uses the same Panda forward kinematics as the
rendered knife. An approximate local inverse deformation maps each sweep
into material coordinates. The sweep breaks only the neighbouring cell
interfaces it crosses. The geometry starts with one material component and
has no prepared slice surfaces. An open cut can leave a connected root.
At each topology update, vertices are duplicated only where intact material
paths cease to connect their incident cells. The tetrahedra retain their
reference volumes, and the new nodes inherit position and velocity.

Cut history persists after tool withdrawal. Opposing cut faces exchange
compressive contact and bounded friction. Material connections stay broken
when the faces meet again. The blade applies a local normal force and
friction to a detached strip. A contact correction also accounts for
translation and rotation about the strip's mass centre, helping the strip
clear the stepped cut. Between strokes, a larger VBD self-contact search
allows separated pieces to gain speed under gravity. The strip continues
in the same volumetric solver in flight and in the basin. The default
12 substeps per 10 ms and 4.8 mm flight search gap resolve the landing. The basin
is centred under the flight path so the leading end clears the far rim.

At each recorded observation the verifier checks the signed volume of
every tetrahedron and compares strip corners inside the rim with the
curved basin floor. More than 2 mm of vertical penetration fails the
episode even if the strip later returns above the floor.

An optional `bowl.water_height_m` enables a fixed water level with buoyancy
and velocity-dependent drag. Recorded surface crossings drive the rendered
ripples on the refractive OVRTX surface.

The cut surface follows existing cell faces. The render rounds the opened
edges slightly. The prototype uses prescribed arm motion, approximate blade
contact and illustrative dough parameters.
[Newton VBD](https://newton-physics.github.io/newton/1.9.0/solvers/vbd.html)

```bash
uv run --locked litchisim demo assets noodle-shaving --fetch
uv run --locked litchisim run noodle-shaving --headless
uv run --locked python -m demos.food.noodle_shaving.render_ovrtx \
  --out outputs/noodle_shaving/new_run \
  --python .venv-ovrtx/bin/python
```

The capture records blade poses, material positions and velocities,
interface failures and solver rebuilds. OVRTX replays the solved surfaces
and articulation in `render/noodle-shaving.mp4`.

The render command builds a noodle-shop kitchen and its procedural maps in
the output directory. The presentation camera opens on the knife and pulls
back as the first strip falls. It keeps moving slowly so the later strokes and
the basin stay in view. Use `--source-camera` to keep the recorded camera pose
and intrinsics. Neither view changes the native recording.

For a widescreen film, pass `--width 1920 --height 1080` at capture time.
Use `--capture-only` for the first command below. The second command uses
that same capture, including its frame rate and resolution.

```bash
litchisim demo render noodle-shaving --out runs/shaving --width 1920 --height 1080 --capture-only
litchisim demo render noodle-shaving --out runs/shaving --render-only
```

The capture checks the run before it exports the animation. If a check fails,
the command stops with an error and writes no `capture.json` or animation, so
`--render-only` has nothing to replay. The solver record (`states.npz`,
`observations.json`, `cut_events.json` and the bundle trajectory) is still
saved for inspection.

## Solver scope

The candidate here is the full [cut and connectivity update](volume.py). Swept face
tests, [exposed face contact and blade support](physics.py) contribute to that
response. Test separation under a prescribed blade path on another grid before
counting it independently. Buoyancy and drag are optional bowl loads, inactive
without `bowl.water_height_m`.
