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
loop. The midpoint of the opposed distal surfaces, evaluated with forward
kinematics, drives the hem. The arm and hand joint limits, velocity limits,
pinch gap and path error are checked during setup.

Drawstring length conservation sets the hem targets. The visible string
legs follow those targets and the pinch points. Newton solves film contact
and self-contact. Joint motion and contents lift are prescribed. The grasp
is a no-slip boundary condition after closure. The model omits the
dynamics of the cords and the friction needed to hold them.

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
the 24 fps shot frames. The lift of the contents and the free length of the drawstring
are interpolated that way in both modes.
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

The shared thin-sheet dynamics cover the membrane and its normal air drag. The
[hem calculation](hem.py) uses hand positions and a prescribed family of shapes to
enforce the drawstring length. Treat it as a task boundary and check the length
residual separately.

## Implementation

- [`native_geometry.py`](native_geometry.py) defines the closed collision
  meshes and places the film over the rim. Newton pre-rolls the film for
  24 frames before recording.
- [`bag.py`](bag.py) builds the welded film grid, Newton model, colliders and
  CUDA graph. Instance-specific VBD extensions give compressed springs 5% of
  their tensile stiffness, correct the membrane Hessian and omit the closely
  packed hem band from self-contact.
- [`hem.py`](hem.py) computes the gather state from the loop endpoints
  and the drawstring length. The drawstring line is pinned every 2 cm, and
  springs pull the surrounding band toward kinematic targets.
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
numbering of each bin. The lift controller reads a per-world `lift_scale`
array with a default multiplier of one. The viewer and recorder display
world zero. Keep its lift scale at one for matching render geometry.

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
