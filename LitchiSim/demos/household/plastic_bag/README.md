# Plastic bag

Two overhead grippers gather the integral handles of a translucent produce bag,
lift three loose mandarins, carry them across a maple counter and lower the
bag. At the end the grippers spread apart and keep holding the handles.
The six-second shot starts with the fruit already inside. The load settles
under gravity during an unrecorded preroll.

## Run

Use the repository's locked Newton 1.9.0 and Warp 1.20.1 environment on CUDA.
The pattern, produce, print and set are procedural and need no asset download.

```bash
litchisim run plastic-bag --headless
litchisim run plastic-bag --frontend rerun --out-path plastic-bag.rrd
litchisim demo render plastic-bag --out outputs/plastic-shot --python "$OVRTX_PYTHON"
```

Pass a fresh directory to each render. Set `OVRTX_PYTHON` to the Python
executable with OVRTX installed, or omit `--python` when using that interpreter.
On a shared host, restrict the command to one GPU with `CUDA_VISIBLE_DEVICES`
and use its local index `cuda:0`. The dedicated renderer uses the same setup,
warmup, steps and checks as the runner.

* `--no-render` records `bag.npz` and `metrics.json` only.
* `--record outputs/plastic-shot/bag.npz` renders a recorded solve without
  running Newton again. Keep the record for identical playback because GPU
  contact ordering can change folds and the final distribution of fruit.
* `--frames 24` runs the first second. A complete run uses 144 frames at 24 fps.
* The renderer writes `carry.usdc`, three texture maps, `lights.usda`,
  `surface_checks.json` and `render/demo.mp4`. Keep the maps beside the USD.
  The camera follows part of the gripper displacement.
* Edit [the configuration](../../../configs/plastic_bag.yaml) for the film,
  self-contact, load or jaw trajectory. `produce.mass_kg` is per fruit.
  The verification limits apply to the supplied motion.

## Mechanics

[pattern.py](pattern.py) constructs a 240 by 128 mm base, a 216 mm body
and two 48 mm straps with open cutouts and shared vertices at the welds.
Each strap runs from front to back over a welded crown. The flat triangle
corners determine the material's reference metric. Small initial creases
and extra handle length let the film buckle under compression.

* [physics.py](physics.py) uses the trash bag's `BagSpec` and the shared
  [thin film backend](../../../src/litchisim/engine/backend/custom/thin_film_vbd/).
  `sheet.add_film` builds the flat-rest membrane and stretch springs.
  `driver.PinnedFilm` drives only ten crown nodes with the default grid.
  It advances Newton's VBD solve with soft compression, drag, triangle
  self-contact, table contact and a captured substep loop. The trash bag
  uses the same driver with a separate hook for its bin contents.
* Each mandarin is a free, slightly oblate Newton tetrahedral mesh. The
  [courier bag](../courier_bag/bag.py) supplies mixed graph coloring and
  velocity damping. Contact transfers the load to the sheet. The motion
  track contains only jaw targets. A drawstring, tear seam or granular
  continuum would give different boundary conditions for this carrier.
* [scene.py](scene.py) checks the gripper error, floor clearance, edge
  strain percentile and load displacement. [checks.py](checks.py) tests
  edges against triangles in both directions using the trash bag's
  `metrics.crossings` kernel. [replay.py](replay.py) repeats this test
  after one Loop subdivision using the same demo's mesh and USD helpers.

## Solver scope

The [bag](physics.py) uses the shared thin-film model with
[shopping bag parameters](../../../configs/plastic_bag.yaml). The membrane and
normal air drag contribute to a single prediction of film motion. Changing the
handles and payload preserves that identity.

## Scope

The film has the nominal areal mass and in-plane stiffness of a 22 micrometre
PE sheet. Bending, dissipation, contact distances and optical opacity are
effective simulation parameters. Fine creases use a material-space normal map.
The jaws start closed around the handles. Static friction limits tangential
traction from the membrane, crossing springs and patch weight. Overload
or opening releases the material at its last jaw velocity. This approximation
omits bending and damping contributions to the holding force, sliding before
loss, recapture, tearing, permanent yield and trapped air. Fruit is modeled as a
homogeneous elastic solid. The visible crate and wall are static scenery.
Intersection checks cover fruit against film at the sampled frames and do
not certify continuous collision freedom or load capacity.

### GPU batches and validation

Set `sim.num_envs` to replicate the full model on `sim.device`. Each
Newton world contains the carrier, three tetrahedral fruits and counter.
The scene uses the asynchronous `PinnedFilm.enqueue()` path. It retains
the solved particle positions for every frame on the GPU. The first
observation or verification consumes pending records for the selected
world and runs both intersection queries on every recorded frame. A
complete batch check validates every world, including load transfer.

The device trace costs 12 bytes per particle per frame. Newton's fixed
contact buffers and signed array dimensions can bind before the trace
does. The demo rejects oversized contact arrays before host replication.
Reset before rerunning the physical preroll. The step loop does not time
individual frames. Use synchronized windows in the benchmark driver.

#### Contact storage and preroll

The two recorded films share [the CUDA frame driver](../../../src/litchisim/engine/backend/custom/thin_film_vbd/driver.py).
The first frame prepares Newton buffers. Subsequent preroll frames and
moving frames reuse the same graph, resetting the clock after each held
frame. Contact search still considers the full configured geometry.
This carrier reserves 128 vertex and 192 edge records per primitive. Batches with more than 8192 point/shape candidates
per world share a pool with space for 8192 active records per world. `contact_peaks()` checks the entire interval
including preroll for exhausted capacity at verification. Any overflow
invalidates the episode. History still stores every frame on the GPU.
The solver rejects arrays outside signed 32-bit indexing before building
replicas. Measure the actual batch with `python benchmarks/gpu_demos.py plastic-bag
--num-envs 64 --output RUN_DIR/film.json`. A full reset discards latched peak counts. The live carrier checks below
exercise the carrier's larger contact buffers.

### CUDA policy input

In the runner, supply `grip_normal_n` as a flat float32 CUDA array, two
opposing-pad force sums in newtons per environment. The commands persist
until replaced. A dropped handle stays free for the rest of the episode.

For training without a trajectory buffer, create
`ShoppingBag(cfg, 144, record=False)` from [physics.py](physics.py).
Run the configured number of `preroll_frame()` calls. Use
`apply(grip_normal_n=force, jaw_velocity_m_s=velocity)` followed by `step()`.
Supply velocity as one CUDA `wp.vec3` per handle in the same order as force.
Speed is limited by `motion.max_jaw_speed_m_s`. Velocity control replaces the
reference trajectory until `reset()`. Inspect `state[0].particle_q`,
`grip.demand` and `grip.released` directly on device. The full recorded
runner remains necessary for the per-frame intersection and transfer grade.
Run `python -m benchmarks.check_patch_grip --case plastic_bag` to compare
held and released handles.

### Grouped CUDA rollouts

Use [StreamingShoppingBags](streaming.py) to train more bags than fit in
one Newton collision workspace. The constructor takes the same configuration
as the recorded scene. It builds a bounded group of complete carriers and
tetrahedral fruit, then allocates separate persistent CUDA state for every
world. Each step reuses that workspace across groups. Newton rebuilds its
self-contact BVH from the current positions at the start of every group.
The final partial group pads its spare lanes with an independent copy
of the final real world and discards their outputs.

```python
from pathlib import Path
import warp as wp
import yaml
from demos.household.plastic_bag.streaming import StreamingShoppingBags

cfg = yaml.safe_load(Path("configs/plastic_bag.yaml").read_text())
cfg["sim"]["num_envs"] = 8
batch = StreamingShoppingBags(cfg, width=3)
for _ in range(batch.preroll_frames):
    batch.preroll_frame()
force = wp.full(16, 32.0, dtype=float, device=batch.device)
velocity = wp.full(16, wp.vec3(0., 0., .03), dtype=wp.vec3, device=batch.device)
batch.apply(grip_normal_n=force, jaw_velocity_m_s=velocity)
batch.step()
positions = batch.state.q
loads = batch.state.demand
```

Positions, velocities, previous adaptive velocities and activity flags
are flat arrays with `batch.stride` entries per world. Force, velocity
and load arrays use two consecutive entries per world. The grip check
and jaw speed limit are identical to the direct driver. With no velocity
override, the original interpolated jaw targets run on each world's own
clock. Preroll advances real physics with the reference clock reset to
zero after each frame. The live solver retains the release status,
command, measured demand and peak of both grips, and each pin's last
jaw velocity. No per-frame positions are retained.

`batch.reset()` restores the initial placement and clears global contact
peaks. Pass a flat CUDA `wp.bool` mask of length `batch.num_envs` to
restore just those worlds to their initial unsolved placement. Their
velocity commands, clocks and irreversible handle-release state reset
together. Masked reset leaves the shared overflow check latched. Preroll
is explicit and batch-wide. `batch.validate()` is a synchronized check for
nonfinite state and contact capacity. A complete task score still requires
the original verifier over every frame, including both intersection tests.

```bash
python -m benchmarks.check_streaming_plastic_bag --controls --num-envs 8 --width 3
python -m benchmarks.check_streaming_plastic_bag --episode --num-envs 4 --width 2
python -m benchmarks.check_streaming_plastic_bag --steps 1 --num-envs 4096 --width 16
```

The controls check compares a fresh native solve at the same group width,
audits exact transfers, opens one jaw and checks a selective reset. The
episode check allocates a separate recording only for the small validation
batch and calls the original grader. The last command measures an initial
live frame including graph setup. All three use the configured mesh,
substeps, contact distances, elastic coefficients and iteration count.
