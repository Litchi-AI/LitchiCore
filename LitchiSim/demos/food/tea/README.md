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
samples to `bundle/episode.usdc`. OVRTX writes `render/demo.mp4`; the run also
contains `verification.json` and the resolved configuration. Use a fresh output
directory. `--capture-only` exports the solved episode without rendering;
`--render-device` and `--python` can select a separate OVRTX GPU or interpreter.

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
