# Trash-bag drawstring cinching

The [thin-film VBD backend](../../../src/litchisim/engine/backend/custom/thin_film_vbd/) owns the adaptive initial guess, normal air drag and membrane Hessian. The demo supplies the film mesh, gripping hands and drawstring hem.

Newton VBD simulates a 19 µm LDPE bag as two Panda arms with Sharpa Wave hands pull its
drawstrings. The default scene generates the bin, contents and initial film in
code. OVRTX renders the simulated film and the robot motion from a
self-contained USD stage.

In the default GPU film benchmark, the [Panda and Sharpa assembly](../../../src/litchisim/engine/robot/sharpa_wave.py)
supplies the two seven-axis arms, five-finger hands, visual meshes and joint
limits. [The grasp controller](dual_arm.py) retargets the source FR3 pinch
paths to that workcell. The thumb and index finger close on each exposed
loop. Forward kinematics supplies the midpoint
and gap of the opposed distal surfaces throughout closure. Setup checks the
joint limits, speeds, final gap and path error.

The [CUDA drawstring model](device_drawstring.py) evaluates each grip at
every film substep. A hand must close around a free loop. Pad compression
sets the available friction, and an overloaded loop slips free. Each
extended leg pulls on the channel, with the fold and knot drag from
[the motor model](drawstring.py). Mean branch tension works against
channel drag to gather the hem along [Route B](hem.py).

The vertical cord reactions accelerate the hem against gravity, drape
stiffness and damping. The contents have a separate mass and velocity.
They rest on a unilateral support until the bag takes up the slack and
can carry their weight. Newton sees the resulting hem pins and contents
pose and velocity before each contact solve. A full run also checks that
both grips held and the contents left support.

## Motor-driven drawstring preview

Use `robot.dynamic: true` for a single offline workcell.

```bash
uv run --locked litchisim run trash-bag --headless --set robot.dynamic=true
uv run --locked --group ovrtx --python 3.12 litchisim demo render trash-bag \
  --dynamic --out outputs/trash_bag/loops
```

The [shared robot controller](../../../src/litchisim/engine/robot/panda_sharpa_pair.py)
tracks joint targets with 58 effort-limited MuJoCo motors. Each folded end
has a free 8 mm knot. The thumb and index finger must acquire and retain
it through friction. [The drawstring model](drawstring.py) computes the
two branches' unilateral tension and the fold's bending resistance from
the knots and hem lips. Length conservation sets the gather from measured
knot positions. The vertical reaction lifts an effective load against
gravity and film resistance. The contents proxy follows after 30 mm of
slack. A missed pinch or a lost knot invalidates the episode.

This is a reduced model. The CPU workcell solve at setup supplies the
hem and contents targets to the subsequent GPU film solve. The membrane
does not feed forces back to the hands. The cord branches are straight in the
model and lack distributed inertia and self-contact.
The resistance, mass and contact parameters are illustrative. The
record includes `film_qpos` (joints and knots at every film frame), `robot_q`,
`knot_xyz`, `pad_normal_n`, `cord_load_n` and
`loop_lift_m` in SI units. Keep `robot.dynamic: false` for the independent
GPU film benchmark.

## Reproduce

### Simulate

From the `LitchiSim/` directory, use the locked Newton 1.9.0 and Warp 1.20.1
environment on CUDA. Fetch the [motion plan](../../../data/runtime/trash_bag/kin_p24.json)
and the Panda and Sharpa robot assets together.

```bash
uv run --locked litchisim demo assets trash-bag --fetch
uv run --locked litchisim run trash-bag --headless --duration 1
uv run --locked litchisim run trash-bag --headless
```

The short run exercises startup and stepping. The full run covers 216 frames
at 24 fps. It checks for film particles inside a collider, the bottom's
clearance above the bin floor, edge strain p99 ≤ 0.08, and a mouth of at most
110 × 55 mm from frame 180 onward. The thresholds and solver settings live in
[`configs/trash_bag.yaml`](../../../configs/trash_bag.yaml).

### Render with OVRTX

Use the locked Python 3.12 [OVRTX environment](../../../README.md#render-a-demo)
and an empty output directory.

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render trash-bag \
  --out outputs/trash_bag/run_001 --width 960
```

The command runs the same physics, checks the subdivided film for penetration and
crossings, and writes `bag.npz`, `simulation.json`, `metrics.json`, `replay.usdc`
and `render/demo.mp4` at 30 fps. The film is read at the solver substep nearest to
each frame (within 0.9 ms). With `--dynamic` the arms and knots are read at exact motor
ticks; by default the prescribed joints and pinches are interpolated linearly between
the 24 fps shot frames. Both modes use the recorded contents trajectory. The
default run also records the grip mask, pinch or free fold endpoints,
unloaded leg length, gather, hem lift and vertical forces for replay and
verification. Lengths are in metres and forces in newtons.
Use `--no-render` to stop after scoring, `--frames N` for a shorter run, or
`--record path/to/bag.npz` with the original configuration to re-score and render an
existing film record. The film of this demo was rendered with `--dynamic`. With a
separate OVRTX environment, run the module with the simulation interpreter and pass
`--python /path/to/ovrtx/python`.

### What the film adds to the simulation

- The kitchen, [`kitchen.usdc`](../../../data/runtime/trash_bag/set/), is a render-only
  layer built by `build_set.py`; `build_textures.py` draws its maps. Its floor is the
  plane under the bin, and steel plates carry the arms.
- The solver's film has 12 mm cells and shortens where real film would fold.
  [`look.py`](look.py) puts the missing length into pleats along the hem and the
  missing area into creased plates, at most 7 mm high. They sit at fixed film
  coordinates and follow the recorded compression.
- The hem is drawn as two layers with the red tape between them, and the free legs of
  the drawstring as a tape bunched between the hem and the recorded pinch point.
- The bin's 96 flat sections are drawn round. The arms' bases and wrists use the visual
  shells of the same robot, with the maker's lettering painted over.
- `render.cut` edits two cameras together, and `render.grade` adds a lens falloff, a
  midtone lift and grain.

## Solver scope

The shared thin-sheet dynamics cover membrane strain, bending, normal air
drag, contact and self-contact. The drawstring is a reduced boundary model
specific to this demo. A table indexed by gather and pull angle describes
the symmetric hem shapes, lip positions and remaining cord length. The
channel resists reopening. It has no twisting degree of freedom. The legs
stretch in tension only. Their inertia and self-contact are omitted.

In the default mode the hands follow prescribed joint paths. The film and
contents interact through moving colliders, with a vertical sling constraint
representing the bag's support of the payload. The detailed VBD reactions
do not feed back to the hand controller or the reduced load. Model
coefficients are illustrative. The [two-world check](../../../benchmarks/check_gpu_demos.py)
compares lifted loads, misses both loops in one bin, holds the other pair
of hands still under load and checks static force balance after settling.

## Implementation

- [`native_geometry.py`](native_geometry.py) defines the closed collision
  meshes and places the film over the rim. Newton pre-rolls the film for
  24 frames before recording.
- [`bag.py`](bag.py) builds the welded film grid, Newton model, colliders and
  CUDA graph. Instance-specific VBD extensions give compressed springs 5% of
  their tensile stiffness, correct the membrane Hessian and omit the closely
  packed hem band from self-contact.
- [`hem.py`](hem.py) computes the family of channel shapes and pin weights.
  The drawstring line is pinned every 2 cm. Springs pull the surrounding
  band toward the solved channel. The offline motor mode uses its own
  measured load history and length-conserving gather.
- [`render_mesh.py`](render_mesh.py) subdivides and smooths the film and projects
  render vertices out of colliders. [`look.py`](look.py) adds the folds below
  the solver's cell size, and [`export_replay.py`](export_replay.py) writes the
  film, the workcell poses and the tape to USD.

The historical authored shot and its `shot_geometry.npz` are catalogued for
reference. The default run does not require either file. Researchers with an
existing geometry export can set `inputs.geometry` in a separate config to
reuse its colliders and initial film without a geometry export step.
See [`SOURCE.md`](SOURCE.md) for attribution and asset terms.

### CUDA execution

`sim.num_envs` replicates independent bins, contents bodies, films and hem
springs on `sim.device`. The hem exclusion is evaluated in the particle
numbering of each bin. Each world has independent pinch samples, grasp
state, gather, masses and velocities. The default GPU benchmark increases
`colliders.contents_mass_kg` by up to 10% and reduces `hem.grip_friction`
by up to 10%. The viewer and recorder display world zero. Verification
uses each world's recorded collider poses. A legacy `contents_lift_m`
setting issues a warning and has no effect.

The [recording driver](../../../src/litchisim/engine/backend/custom/thin_film_vbd/driver.py)
queues VBD substeps and retains every solved frame in device memory.
Verification scores all bins against the configured thresholds. The
separate OVRTX mesh checks apply to the displayed film. Use synchronized
benchmark windows for step timings. Per-frame wall timing is absent for
asynchronous runs. Reset, then run the original preroll before a new shot.

#### Contact storage and preroll

The two recorded films share [the CUDA frame driver](../../../src/litchisim/engine/backend/custom/thin_film_vbd/driver.py).
The first frame prepares Newton buffers. Subsequent preroll frames and
moving frames reuse the same graph, resetting the clock after each held
frame. Contact search still considers the full configured geometry.
Each world retains the original 64 vertex and 128 edge records
per primitive. Batches with more than 8192 point/shape candidates
per world share a pool with space for 8192 active records per world. `contact_peaks()` checks the entire interval
including preroll for exhausted capacity at verification. Any overflow
invalidates the episode. History still stores every frame on the GPU.
The solver rejects arrays outside signed 32-bit indexing before building
replicas. Measure the actual batch with `python benchmarks/gpu_demos.py trash-bag
--num-envs 64 --output RUN_DIR/film.json`. The two-world regression in
`python -m benchmarks.check_film` also injects excess counts and verifies
that a reset discards the rejected episode's peaks.

#### Live GPU batches

Use [StreamingBags](streaming.py) for rollouts that need the current state
without the movie. The full film, adaptive velocity history and drawstring
state persist per world on CUDA. Groups reuse the same contact buffers.
The width must divide the world count when it is smaller than the batch.
All groups advance one frame on a shared clock. A reset clears all worlds
together and retains the controls, payload masses and grip friction.

```python
from pathlib import Path
import yaml
from demos.laboratory.trash_bag.streaming import StreamingBags

cfg = yaml.safe_load(Path("configs/trash_bag.yaml").read_text())
cfg["sim"].update(num_envs=64, device="cuda:0")
live = StreamingBags(cfg, width=16)
for _ in range(live.preroll_frames):
    live.step(preroll=True)
for _ in range(live.frames - 1):
    live.step()
peaks = live.validate()
```

A policy can update upcoming `controls[world, frame, side]` entries on the
device with the measured pinch centre in bin coordinates and gap in
metres. Read `q` and `v` in blocks of `stride` particles per bin and
`loads` by world. The offline motor replay is a separate mode.
`validate()` checks finite state and peak contact use.
Success still requires checking the actual grip and film.

Run `python -m benchmarks.check_streaming_bags --episode` for a small
batch with an external history and the original task checks. Run
`python -m benchmarks.check_streaming_bags --num-envs 4096 --width 16`
to check two frames, CUDA state transfers at every group boundary and reset.
This measures capacity before the grasp. Contact ordering can change the
folds across repeated VBD solves. The transfer check compares the inputs
and outputs of the same solve on both sides of each copy.
