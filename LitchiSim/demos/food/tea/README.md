# Tea brewing

Two robot arms finish seating a cotton strainer, release its edge, pour tea leaves and close the lid.

## Implementation

Newton VBD solves the cloth and emitted tea-leaf membranes in one particle
model. Each leaf uses a flexible four-node patch with bounded edge stretch;
the source leaf silhouette follows that patch with the configured thickness.
Four nearby cuff vertices initially follow the index finger. A finite
friction limit can release them early. The rest of the mouth remains free. Free cloth motion,
leaf contact and pot/lid contact are solved during the episode.

The workcell is quarter scale. The [strainer](liner.py) starts threaded
through the pot mouth. Its turned cuff rests on the rim and hangs lower
between the handles. The sewn profile supplies the rest angles. Rim contact
and friction support the released bag. The pinch starts acquired.
Placement from an empty pot and force closure of this pinch
are outside the task. The fitted bent panels approximate real stitched cloth.

The original CAD pivots can lie far from the fittings. Recentering each
link at its mesh centroid preserves the keyed poses and avoids spurious
motion between them. The same transforms drive contacts and the renderer.

The pour controls run more slowly to accommodate finite-size leaves. Robot
and camera controls share that timing, while emission waits for insertion
clearance. Source pot and lid meshes supply full-surface SDF contact. The task
checks final leaf and cloth containment against the fitted source cavity,
release and the fraction of the turned hem remaining outside the rim.

Rigid meshes, source materials, camera calibration and robot controls
are loaded from [`data/runtime/tea/`](../../../data/runtime/tea/).
The pack retains its source checksums and conversion provenance. The filter mesh and textile pattern are built at setup. Newton advances
the deformable surfaces during simulation. Blender is not required.
The task uses [`scene.py`](scene.py) and [`configs/tea.yaml`](../../../configs/tea.yaml).

## Solver scope

The [GPU step](gpu.py) calls
[`DeviceEdgeProjection.project`](../../../src/litchisim/engine/backend/custom/strain_batch.py)
to limit edge stretch on the cloth and leaves. The two materials share one strain
projection. Free ends move in proportion to their live inverse masses.
Using the same relaxation at both ends of an edge preserves the linear
momentum of free pairs. Newton VBD provides integration and contact.

## Reproduce

### Simulate

From the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets tea --fetch
uv run --locked litchisim run tea --headless
```

Use `--duration 1` for a short solve. The shared runner invokes the task's
verification callback after stepping; the complete episode also checks task
completion. See [asset management](../../../data/README.md#fetch-and-verify-a-pack) for
selective downloads and checksum verification.

### Render with OVRTX

Use the [OVRTX environment](../../../README.md#render-a-demo), then run:

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render tea \
  --out outputs/tea/run_001
```

LitchiSim runs the task, verifies the result and exports the measured surface
samples to `bundle/episode.usdc`. The calibrated `camera_source` remains in
that file for comparisons. The default film uses six views on
`/World/ReleaseCamera` in `bundle/presentation.usda`, with separate window and
work lights in `bundle/daylight.usda`. The set, finishes and texture maps are
built from the tea pack and procedural patterns. The film uses the measured
cloth and leaf surfaces at the original 25 Hz.

OVRTX writes `render/demo.mp4` at 1920 × 1080 with 32 samples per pixel
and spatial OptiX denoising by default. Higher sample counts can stall
progressive accumulation on moving surfaces in OVRTX 0.4. The run also
contains `verification.json` and the resolved configuration. Use a fresh output
directory. `--capture-only` exports the solved episode and presentation without
rendering. Use `--render-device` and `--python` to select a separate OVRTX GPU
or interpreter.

### CUDA execution

Set `sim.num_envs` for independent cloth, rigid boundary and leaf states
on the selected CUDA device. Boundary poses and centre-of-mass velocities
come from the prescribed source trajectory. The [device controller](gpu.py)
releases the pins, checks the occupied leaf boxes in birth order and
activates accepted leaves in both Newton state buffers. Blocked births
retry on the next step. The edge limiter accumulates in float64 and
updates float32 Newton positions and velocities. The recorded speed,
contact, strain and grip extrema are read at observation and verification
boundaries. Verification checks every world's leaf and cloth retention.
Newton exposes a vertex tuple for every point, edge and face contact.
Count by its first vertex and check every participating vertex and the
rigid shape against the same world. Check the surface, body and per-feature
capacities after each substep. A frame-end count by itself would miss
transient overflows. Verification reports the recorded peaks and rejects
saturated or truncated episodes. Reset clears those peaks. Contact storage
in batched worlds is bounded independently from the full candidate set.
The group shares 16,384 surface records per world. A loaded strainer can
exceed 11,000 contacts even if the opening pose fits in 8,192. Both native
and grouped worlds reserve 32 vertex and 64 edge contact slots per feature.
The constructor also rejects arrays beyond signed 32-bit indexing.

Run `python -m benchmarks.check_gpu_demos --case tea` for the multi-world
surface accounting, pin release and reset checks. Run
`python benchmarks/gpu_demos.py tea --num-envs 64 --output outputs/tea/batch.json`
to measure a complete episode and inspect the capacity and retention report.

### Grasp control

The input `grip_normal_n` is a flat CUDA float32 array with one combined
pad compression in newtons per world. Supply the value on every step to
override the command to open at `grip.open_source_time_s`. The patch loses
its hold if the elastic traction exceeds the available friction. Its
material masses and inverse masses are restored before integration. Each
world keeps its own release flag until reset.

The [grip model](../../../src/litchisim/engine/backend/custom/patch_grip.py)
charges the entire membrane resultant against the friction budget because
the pad normal is unknown. It omits bending moments, viscous grip loads,
rolling and recapture. Use `python -m benchmarks.check_patch_grip --case tea`
to compare a strong grasp and a weak grasp at the same time.

### Streaming full-resolution training worlds

`StreamingTea(cfg, width=32)` in [streaming.py](streaming.py) retains sheet
and leaf positions, velocities, live masses, emission records, grip state
and diagnostics for every world on the selected GPU. It reuses a Newton
collision and integration workspace across groups. The configured number
of worlds must be divisible by the workspace width when the batch exceeds
one group. Each group advances all eight native substeps. The mesh,
per-feature contact capacities, material and verifier are unchanged.

```python
from demos.food.tea.streaming import StreamingTea

cfg["sim"]["num_envs"] = 4096
sim = StreamingTea(cfg, width=32)
try:
    for _ in range(sim.steps):
        sim.step()  # or pass one CUDA float32 normal force per world
    result = sim.verify()
finally:
    sim.close()
```

All worlds share the motion clock. Each group receives the same preceding
boundary poses for Newton's relative contact velocities. `reset()` restarts
the batch. After reset, configure per-world leaf velocity offsets with
`sim.state.offset`. Read
`sim.state.q` and `sim.state.released` for observations. The native workspace
contains only the most recent group. Rendering still uses the standard
scene. Capacity checks aggregate the maximum over every step and group.

Run `python -m benchmarks.check_tea_stream --num-envs 4096 --width 32 --steps 1`
to check capacity, mixed hand commands and the transfer of live state.
The test reports the error between repeated native trials separately from
the error introduced by grouping. A single step cannot verify a complete
pour or show sustained training speed.

### Policy rollouts with live controls

Use [`TrainingBatch`](training.py) for headless policy learning on CUDA.
The default `litchisim run tea` scene, grader and full-resolution streaming
path keep their original resolution and motion controls. Both paths require
the native tea pack. Run the following from the LitchiSim source root.

```python
from demos.food.tea.training import TrainingBatch

batch = TrainingBatch(64, "cuda:0", seed=0)
try:
    batch.reset(None)
    for _ in range(batch.horizon):
        observation = batch.observe()
        action = batch.nominal_actions()  # replace with a policy(observation)
        reward, success, failure = batch.step(action)
        batch.reset(success | failure | (batch.clock >= batch.horizon))
finally:
    batch.close()
```

Each policy step covers 0.1 s in twenty 5 ms substeps. The horizon is
202 steps. The caller owns termination, timeouts and reset. An omitted
mask resets all rows. A CUDA boolean mask of shape `[N]` resets only the
selected rows, including packet contents, pinch state, accounting and local
clocks. Physics continues if the caller keeps stepping a completed row.
The local clock selects nominal actions only. A policy may start or stop
flow at any point. The seed selects a repeatable set of outlet samples
shared as immutable input by all worlds.

Pass a CUDA float32 tensor of shape `[N, 5]`. Commands are clipped to
`[-1, 1]`. Nonpositive grip commands open the jaw. Nonpositive flow
commands stop discharge.

| Index | Action | Physical range |
| --- | --- | --- |
| 0 | Combined pinch normal force | Positive part times 36 N. Opening or exceeding the friction budget releases the patch until reset. |
| 1 | Pad height relative to the initial pinch | ±40 mm, with 0.2 m/s travel limit |
| 2 | Packet outlet | Positive part times 20 parcels/s. An obstructed mouth stalls discharge. |
| 3, 4 | Horizontal discharge velocity in pot x and y | Each adds ±1.2 m/s to the source velocity |

Observations are independent CUDA float32 snapshots of shape `[N, 24]`.
Heights use the pot rim as origin. The third return value from `step`
is a failure flag. Both flags are boolean tensors of shape `[N]`.

| Columns | Quantities in order |
| --- | --- |
| 0–3 | Held flag, pinch height / 40 mm, required traction in N, mean crown height / 40 mm |
| 4–7 | Mean base clearance over pot floor / 20 mm, mean absolute base speed in m/s, mean inward draw / 20 mm, vertical contact load in N |
| 8–11 | Fraction of seated panels, fraction of hem outside, cloth containment estimate, fractional outlet charge |
| 12–15 | Emitted, currently retained, settled and spilled mass as fractions of the full packet |
| 16–21 | Mean position of emitted parcels divided by 0.118 m and mean velocity in m/s, both in xyz order |
| 22–23 | Peak current parcel speed in m/s, fraction of packet in transit |

Reward is the change in `seated + 2 * cloth_inside + 10 * retained +
6 * settled - 20 * spilled`, using the measured fractions. There is no
time or completion term. Success requires an open grip, seated and outside
hem fractions of at least 95%, at least 80% cloth containment, the whole
charge discharged, no unresolved flight, a positive contact load and at
least 90% of the packet inside, below the upper 100 mm of the pot and
moving slower than 35 mm/s. More than 10% lost outside the pot 60 mm below
the rim, a slipped hem, invalid state or excessive parcel speed fails the
world. A closed outlet alone can never finish.

#### Reduced mechanics and limits

The model samples 16 meridians of the [sewn liner](liner.py). Each has a
crown mass, a base mass and a coordinate for material sliding over the
rim. The masses sum to the area times the configured cotton density.
Tension uses an implicit axial spring with slack in compression. Neighboring
panels resist shear. The rim and floor provide unilateral support.
The drawn length follows a capstan friction bound and viscous slip.
The grip starts acquired and compares the required vertical reaction
with the available pad friction. Constrained hoop radii and vertical-only
pin motion omit folds, finger surface contact after release, self-contact,
lid closure and robot dynamics. Use the native run for fine deformation,
absolute grip loads and final scene verification.

Fifty equal-mass spherical parcels of radius 11 mm represent the 500
source leaves. Each carries ten leaf membranes' mass. A metered outlet
checks clearance before admitting each parcel. After discharge, gravity,
pair impulses and frictional collisions with the moving liner, rim and
table determine the trajectories. Contact reactions act on adjacent
panels, so the load changes the support height. The cavity test uses
the source profile and current parcel centers. Cloth containment samples
the projected inner surface with the native ring and floor proportions
and counts the outside cuff as exterior. This discretization resolves
neither individual leaf shape nor fine packing.

Run `python -m benchmarks.check_tea_training --device cuda:0` to compare
strong, weak, held, closed-outlet and deflected pours, check loaded support
against packet weight and verify partial reset and replay.
