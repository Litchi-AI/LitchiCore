# Marker unbundling

[Watch both arms and the fingertips](../../../media/demos/marker-unbundling.mp4)

In EgoDex excerpt N0381 the operator holds a purple and a yellow marker,
stretches the band around 2.4 s, clears the caps near 3.5 s and releases
the loop near 5.45 s. N0436 shows the pickup and placement on a wider
work surface. These clips are local references. Here the left hand lifts
both markers and the right thumb and middle finger pull the band over
the caps. Success requires retaining the loop after it clears both pens.

## Solver scope

The [runner](run.py) reads [the default configuration](../../../configs/marker_unbundling.yaml) and calls
[simulate](scene.py) with Newton's SolverMuJoCo on CUDA. The [FR3 and Sharpa
assembly](../../industrial/insole_trimming/geometry.py) provides both
robots. Newton handles gravity, joint limits, inertia, contact, friction
and collision of the 1D flex. Both markers have free bases. The loop's
28 nodes translate independently. There are no grasp constraints.

The loop reuses [fiber_forces](../../../src/litchisim/engine/backend/custom/fibers.py)
for axial elasticity and damping at each step. The scene adds a bending
force from squared second differences around the loop. The flex supplies
contact while the material forces are computed outside MuJoCo, which
explains the compiler warning about missing native passive forces. Test
the axial term on a regular ring at 2% extension. Each node should feel
an inward force of `2 EA × 0.02 × sin(π / 28)` with zero net force.
The controller and loop discretization are local to this task. This demo
adds no new solver ID.

The controller drives the arms and fingers through joint torques. After
pickup it measures the axial offset of the loop relative to the barrels
from simulator state and adjusts the right wrist target over 260 ms.
Offsets below 0.25 mm are ignored. This assumes access to object state.
It does not model visual estimation. The 191 × 28 × 26 mm markers weigh
32 g each. The 1.4 g band has a rest length of 120 mm and a 2 mm radius.
Dimensions, stiffness, damping and contact properties are estimates.
The axial law is linear even at large stretch.

## Run and verify

Use a fresh output directory for each recording. Compare the same initial
1 mm offset with and without the wrist correction.

```bash
uv run --locked litchisim demo assets marker-unbundling --fetch --verify
out=$(mktemp -d) || exit 1
uv run --locked litchisim run marker-unbundling --headless --record "$out/trial"
uv run --locked python -m demos.household.marker_unbundling.verify "$out/trial"
uv run --locked litchisim run marker-unbundling --headless --shift-m 0.001 --record "$out/aligned"
uv run --locked litchisim run marker-unbundling --headless --shift-m 0.001 --control fixed-aim --record "$out/missed"
uv run --locked python -m demos.household.marker_unbundling.verify "$out/missed" --expect-failure
```

The [verifier](verify.py) checks the initial winding around both markers,
pickup, tension under pinch, at least 250 continuous milliseconds held
clear of both caps, recoil, separate table support and arm clearance.
Inspect `simulation.json` and the 100 Hz states in `record.npz`.
Compare `--control no-pinch`, `--control open-left` and `--hz 10000`.
A 2 mm shift towards the caps can leave a folded loop on the table.

Render the [OVRTX](../../../README.md#render-a-demo) film from one run.
The FR3 meshes require the Collada reader.

```bash
uv run --locked --with pycollada==0.9.3 litchisim demo render marker-unbundling \
    --out "$out/render" --renderer-python "$PWD/.venv-ovrtx/bin/python"
```

`$out/render/film/demo.mp4` replays the recorded states on a furnished
[working desk](desk.py) with one [moving camera](film.py). It shows every
second state of the 100 Hz record at 50 fps, so the 5.5 s action keeps its
native speed without interpolated frames. All props, lights and
[procedural maps](textures.py) are visual only and stay clear of the
moving bodies. Linear frames are kept in `film/frames/<id>`, where the id
covers the code, record, maps and settings that made them. After an
interruption, `visual.movie(folder, "desk", python)` fills in only the
missing frames with the same id. Each run keeps its maps, stages and raw
pictures in a new `film/work_*`, and a finished `demo.mp4` is never
replaced. Nothing is deleted automatically.

The plain views remain available. `--view paired` shows the full arms on
the left and the contact view on the right. Select either camera with
`--view wide` or `--view contact`.
