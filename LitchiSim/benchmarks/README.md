# Custom solver benchmarks

Use a fresh absolute `RUN_ROOT` under the ignored Harness output tree. Run
from the project root in the maintained Python environment. The Python
scripts use the checkout selected by `PYTHONPATH`. Set the project root too
when comparing checkouts that share an environment.

## Measurement protocol

A benchmark may exercise several mechanisms or isolate one stage of a
larger solve. Apply the [solver identity and reuse rules](../src/litchisim/engine/backend/custom/README.md#solver-identity-and-reuse)
before using a benchmark result as evidence for a separate solver.

Use this protocol to verify the integrated solver candidate. During development,
start with a small representative case and expand when a result can change the
decision. Keep exploratory measurements separate from final performance claims.

1. Define an environment step, physical timestep, spatial resolution,
   substeps, precision, controls and outputs. Keep them fixed between
   versions. Use distinct controls or initial states and allocate a full
   mutable state per world. Share only invariant data.
2. Measure 1 and 4096 environments, with 64 and 512 as useful intermediate
   points. Use the same device, CPU thread settings and inputs for paired
   results. Label any change in device or precision. Record software and
   source revisions, hardware, commands and observed contention.
3. Run each size in a fresh process. Report setup, compilation and warmup
   separately from steady state. Synchronize the device before and after
   each timing window. Count all required solver work, including the
   ordinary state updates and device-side diagnostics. Record actual peak
   memory with its scope and allocator. Document any size or memory limit.
4. Report the median and spread of `worlds * steps / wall_seconds` across
   repeated windows, and the wall time per batch step. Lengthen windows
   for very short kernels, keeping the physical workload representative.
   Never count an invalid, skipped or duplicated result as a step.
5. Validate against an independent reference or the previous implementation.
   Check invariants, finite values, tolerances, independent inputs, reset
   and any supported partial resets. Exercise the consuming demo separately
   with its real controller, inputs and feedback. State which costs are
   excluded from each timing.

## Native GPU scenes

Use the same environment as the demos. Fetch the robot assets used by the selected tasks. For paired
video review, run the full native capture and OVRTX replay from each checkout
using the instructions in the task README. Keep the original movies, physics
records and matching frame times alongside the synchronized comparison.
Check the results against the [review requirements](../AGENTS.md#parallel-solver-performance).

```bash
export PYTHONPATH="$PWD/src:$PWD" LITCHISIM_PROJECT_ROOT="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
litchisim demo assets mopping --fetch
python benchmarks/check_gpu_demos.py --device cuda:0
for task in tote-braking pipette-transfer mopping balloon-pump noodle-pulling
do
  for n in 1 64 512 4096
  do
    python benchmarks/gpu_demos.py "$task" --device cuda:0 --num-envs "$n" \
      --output "$RUN_ROOT/$task-$n.json"
  done
done
```

The driver builds the configured scene, runs its real step callback and
validates the batch after the last window. On a complete default experiment,
`complete_episode` includes the number of worlds passing the task check and
the minimum, median and maximum of a scene-specific metric. It is null for
partial windows. World zero keeps its nominal inputs.
Larger runs vary the brake coefficient, bulb compression or initial
finger position. Use `--nominal` for a separate repeat with identical inputs
and independent states. Keep both runs when diagnosing contact sensitivity.
Final verification failures leave timings and the reason at `--output` and
exit nonzero without a throughput claim. Full mop failures also record the
zero-based world indices missing either the removal or contact target.

The five windows are consecutive, with one environment step
covering every configured substep. The windows exclude setup, warmup, rendering,
observation readback and final verification. Reported memory is the Warp pool
high-water mark and excludes other allocators such as PyTorch.

The default mop windows sample loaded contact after 320 warmup steps. To
include the full cleaning task, use `--warmup 320 --steps 320 --repeats 20`
with the default task duration. The first 320 steps still count toward the
episode and are excluded from steady-state rates. Short runs cannot establish
final cleaning success. Keep single-world before/after results separate from
the multi-world throughput curve.

### Additional native cases

- `balloon-pump` varies pump efficiency from 100% to 90%. The measurement
  includes the hose solve, pressure feedback, inflation and vent.
- `noodle-pulling` uses eight repeating stiffness levels. The last contact
  windows cost more than the first pull. Preserve all five window timings.
  The gripper can miss for nearby material parameters. Use the same
  coefficients and report failures when testing a different distribution.
- `trash-bag` increases payload mass by up to 10% and decreases pad
  friction by up to 10%. The drawstring and sling solve determines the
  lift. Run 215 advances after the 24-frame preroll. The batch
  check covers the whole simulated film history of each bin. Render mesh
  scoring is performed separately on the observed world.
- `plastic-bag` counts 143 advances and the settled initial frame. The
  initial fruit speeds vary from zero to 5 mm/s before preroll. Time includes
  retaining each frame on device. Verification includes the deferred
  per-frame surface checks and is outside the timed windows.
- `tea` varies horizontal launch speed by up to 1 mm/s. It includes the
  coupled Newton solve, pin release, birth checks and strain projection.

For the three Newton particle cases, run the same size sweep independently.
If contact buffers exceed the supported index range or device memory,
keep the allocation failure and test smaller batches. Count a complete
episode only if every world passes. Short windows before a scheduled
birth or release provide no evidence about those events.

### Full paper pickup

Follow the [paper pickup setup](../demos/household/pick_up_a_sheet_of_paper/README.md).
Point `RUN` at an isolated Harness output directory. Verify each size before increasing it.

```bash
mkdir -p "$RUN/reports"
python -m benchmarks.check_paper --device cuda:0
for n in 1 64 512 4096
do
  python -m benchmarks.paper --device cuda:0 --num-envs "$n" \
    --output "$RUN/reports/paper-$n.json" || break
done
```

The paper test offsets the initial sheet along the desk by up to 0.5 mm.
The controller measures its edge after the slide and replans the pinch.
Check the final height of every sheet and the substep contact maximum.
Use the sibling `-record` directory to render the first world's actual
motion. Keep the sheet and hand contact traces for comparison.

The driver accepts `--nominal` for a matched-input control. Use a new
output path for this run. Compare the control with the perturbed batch
and keep failed IDs and raw synchronized windows from each. Only accept
a run with a successful exit, no recorded overflow and all worlds valid.
The initial placement, rendering and final batch diagnostics are outside
the timed windows.

### Coupled scenes and component measurements

Run the following checks with the corresponding task assets. Pair the
results with both complete scene captures. A component rate excludes other
stages of its scene and cannot establish full-episode throughput.

| Coupled task | Component checks in `benchmarks` | Inspect in both complete captures |
| --- | --- | --- |
| [Layered fruit](../demos/food/lychee/README.md) | `check_layered_solver` | Surface positions, damage and coarse-to-fine transition |
| [Wax apple](../demos/food/wax_apple_cut/README.md) | `check_voxel`, `check_wax_contact`, `check_wax_control` | Hand support, initial damage, separation and fragment motion |
| [Scissors](../demos/industrial/scissors_cutting/README.md) | `check_sheet`, `check_sweep` | Closing work, actual removed area, detachment and grip |
| [Wet joint](../demos/industrial/glue_two_boards/README.md) | `check_glue`, `check_glue_link`, `check_glue_exchange`, `check_reynolds`, `check_wet_lift` | Delivered volume, film and outlet balance, wet and dry lift, unmet acceptance conditions |
| [Two-cup robot](../demos/laboratory/thermal_partial_pour/README.md) | `check_pour_robot`, `check_pour_accounting` | Mesh transforms, temperature, spill, retained mass and continuous hold |

When auditing device residency, report host-dependent steps such as
topology reconstruction, rigid integration or iterative decisions
separately from setup, recording and offline checks. Array method counters
only cover the instrumented APIs. Include data-dependent tensor indexing
and scalar conversions when investigating synchronization.

### Particle heat transport

Check conservation, isolation and capacity on the particle heat solver.

```bash
python benchmarks/check_gpu_demos.py --case thermal --device cuda:0
```

Use a native [pour capture](../demos/food/newton_mpm_pour/README.md)
to measure the heat solver separately. This test freezes the geometry at
one saved frame. World offsets spatially isolate the grid reference.
The dense path receives identical input arrays and also isolates by ID.
The two paths advance temperature over consecutive captured CUDA launches.
The output includes the worst mean temperature drift over all worlds.

```bash
for n in 1 64 512 4096
do
  steps=8
  if [ "$n" -eq 1 ]; then steps=256; elif [ "$n" -eq 64 ]; then steps=32; fi
  python benchmarks/thermal_transport.py --capture "$CAPTURE" --num-envs "$n" --steps "$steps" \
    --reference --output "$RUN_ROOT/grid-$n.json"
  python benchmarks/thermal_transport.py --capture "$CAPTURE" --num-envs "$n" --steps "$steps" \
    --output "$RUN_ROOT/dense-$n.json"
  python benchmarks/thermal_transport.py --capture "$CAPTURE" --num-envs "$n" --steps "$steps" \
    --stream --output "$RUN_ROOT/stream-$n.json"
done
```

The streaming mode groups particles by world, builds a spatial grid and
visits neighbors directly. The reference stores explicit neighbor lists.
The dense mode checks every pair within a world. Compare them on identical
particle positions, temperatures and steps. Validate any deployment on a
moving fluid with a complete [dynamic pour](../demos/food/newton_mpm_pour/README.md).

For a high-resolution Newton pour capture, use its `state.h5` and adjacent
`config.yaml`. Keep the mechanical substep and all thermal integration
substeps from the capture. A one-world reference provides a complete
temperature field for the same number of updates. Run the independent
copies at overlapping coordinates to exercise their isolation.

```bash
args=(--capture "$POUR_CAPTURE" --warmup 3 --repeats 5 --steps 2 --overlap)
python benchmarks/thermal_transport.py "${args[@]}" --num-envs 1 --reference \
  --save-world "$RUN_ROOT/field.npy" --output "$RUN_ROOT/pour-reference.json"
for n in 1 64 512 4096
do
  python benchmarks/thermal_transport.py "${args[@]}" --num-envs "$n" --stream \
    --check-world "$RUN_ROOT/field.npy" --output "$RUN_ROOT/pour-stream-$n.json"
done
```

The reported rate counts one heat update per mechanical substep on frozen
positions. It excludes MPM mechanics, rigid body motion and rendering.

### Contact and loading controls

Run `python -m benchmarks.check_material_feedback --worlds 4096` to test
overlapping grain workspaces, unequal-mass cloth, blade speed under load
and irreversible snow damage. These are small CUDA kernel fixtures.
Run `python -m benchmarks.check_patch_grip --case tea` and
`python -m benchmarks.check_patch_grip --case plastic_bag` for mixed grasp
commands in two native environments, followed by release and reset.

Run `python -m benchmarks.check_snow_drive` to build two full-resolution
snow patches, advance them with opposed commands, reset one world, swap
commands and check native history and full reset. The probe intercepts
Python-visible Warp array reads during steps and the masked reset. The
solver checks sparse capacity at the observation boundary. Run the
headless `shovel-snow` demo separately for complete throw acceptance.

### Granular bag feed

Run `python -m benchmarks.check_granular_feed --device cuda:0` to check the
native two-way coupling with early grain arrivals. The check covers blocked
outlets, simultaneous births, device-resident stepping, material masks
and a unilateral grip release.
The [complete fill and lift](../demos/laboratory/granular_bag/README.md)
uses the original schedule. Verify the full episode separately, including
emitted mass, wall motion and contact feedback. A single coupled grid does
not establish multi-world throughput.

### Finding consumers and host calls

```bash
python benchmarks/custom_consumers.py --output "$RUN_ROOT/consumers.json"
python benchmarks/custom_consumers.py --case tote-braking --start 0 --steps 2 \
  --output "$RUN_ROOT/tote-start.json"
python benchmarks/custom_consumers.py --case balloon-pump --start 500 --steps 12 \
  --output "$RUN_ROOT/pump-window.json"
```

The inventory distinguishes explicit import paths from the registered
entry point and other imports in the demo package. Optional imports and
shared visual helpers can introduce false positives. Dynamic loaders can
hide dependencies. The window probe runs in a separate process with the
normal preroll and a Python profiler. It reports observed Warp host calls,
dispatches and selected host physics functions. It cannot see individual
kernels in a captured graph or prove device residency. Run task-owned
workflows such as `granular-bag` with their own CLI.

Trace from step zero and again after warmup. `warp_copy_calls` records the
source and destination of Python-visible Warp copies. `warp_host_calls`
also lists their CPU call sites, array reads and explicit synchronization.
The counts describe API calls. A graph may record a copy once and replay it
many times. Third-party kernels and lower-level CUDA traffic may be invisible
to this probe. Collect throughput in a separate run without profiling.

Check the first integrated tick, the first tick after reset, and the
steady-state graph separately. An iterative CUDA solve invoked outside a
graph can synchronize on a pinned host flag even with zero NumPy reads.
When the first tick sets up a different sequence of kernels, capture
initialization and steady state separately. Replaying the first tick for
the entire episode can repeat contact assembly that later ticks reuse.
`benchmarks.check_hand_fixtures` rejects host copies during the step
and reset. It checks failure isolation, restored state and the first 12
steps after reset. The rigid backend captures the forward solve during
reset separately so it can recompute derived quantities on the device.

## Running the two fixtures

The beam benchmark uses the [standalone load fixture](beam_fixture.yaml)
and a CUDA build of PyTorch. The mop benchmark uses a measured contact trace.

```bash
export PYTHONPATH="$PWD/src:$PWD" LITCHISIM_PROJECT_ROOT="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/check_custom_solvers.py --device cuda:0
litchisim demo assets mopping --fetch
python benchmarks/custom_solvers.py capture --output "$RUN_ROOT/contacts.npz"
```

Use the same capture for every comparison. The following example compares
the scalar and batched paths in one checkout. To measure a previous version
that predates the benchmark, use this script by absolute path with the old
checkout as working directory, project root and import path for the serial
runs. Set `LITCHISIM_REVISION` to the source commit when using an archive.

```bash
for n in 1 64 512 4096
do
  for task in flexure mopping
  do
    ref="$RUN_ROOT/serial-$task-$n.json"
    python benchmarks/custom_solvers.py "$task" --num-envs "$n" --mode serial \
      --contacts "$RUN_ROOT/contacts.npz" --output "$ref"
    python benchmarks/custom_solvers.py "$task" --num-envs "$n" --device cuda:0 \
      --contacts "$RUN_ROOT/contacts.npz" --compare "$ref" \
      --output "$RUN_ROOT/batch-cuda-$task-$n.json"
  done
done

litchisim run mopping --headless --set film.batch_device=cuda:0
```

The serial paths are offline CPU references. The film batch, native demos
and robot capture require CUDA. The serial loop can take minutes. The driver writes
one JSON and a sibling NPZ per measurement. `--compare` checks the workload
metadata and final state for the first, middle and last worlds. Keep both
files together. The batch also checks force balance or water and pigment
balance across **all** worlds. The separate regression script checks every
step of smaller cases against sparse equilibrium or scalar transport.

- **Flexure** starts at fixture tick 110 and spans the loaded part of the
  cycle. Amplitudes range from 85% to 105% of the configured stroke or peak
  load. Use `--control force` on both runs to switch control modes. The
  default is displacement. Every step updates the controller, all sections,
  reactions and gauges. The fixed linear response is prepared in setup.
- **Mopping** replays finite pad loads, pose and slip sampled from the
  MuJoCo robot. Worlds start from a common floor state and use offsets
  `360 + world_index % 200` in the contact stream. The solver includes
  transport, uptake, saturation and conservation checks. Capturing the
  robot, uploading inputs, reading samples and rendering are outside the
  timed loop. This measures floor and cloth throughput only. The native
  robot benchmark includes contact generation and wet friction on the GPU.

The five default windows advance consecutive states. The flexure defaults
are four warmup steps and 32 steps per window. Mopping uses two warmup
steps and three steps per window. Override `--warmup`, `--steps` and
`--repeats` together across comparisons. Provide the same arguments to
`capture` for long film runs. Device input storage grows with trace length.
The JSON records each synchronized window, median and p10/p90 rates,
batch latency, setup and warmup (including any lazy kernel compilation).
Warp initialization precedes setup. The GPU high-water mark covers the
Warp memory pool including resident inputs. It excludes driver overhead
and other allocators. Linux RSS is the process high-water mark. Missing
memory counters are recorded as null.

## Contact-driven hand tasks and Newton cutting

Run from the checkout root. Use one visible GPU per sweep. Set `OUT`
to an empty directory in the ignored Harness run tree. The benchmark
uses the repository's scene builder, native control and configured
duration. Use the same YAML and the same scene for recording.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export LITCHISIM_PROJECT_ROOT="$PWD"
mkdir -p "$OUT"
for k in press chime soap punch lint plant; do
  python -m benchmarks.check_hand_fixtures "$k" > "$OUT/$k-control.log"
  for n in 1 64 512 4096; do
    python -m benchmarks.hand_fixtures "$k" --num-envs "$n" \
      --output "$OUT/$k-$n.json"
  done
done
python -m benchmarks.impedance_cut --num-envs 4 --controls \
  --output "$OUT/meat-control.json"
for n in 1 64 512 4096; do
  python -m benchmarks.impedance_cut --num-envs "$n" \
    --output "$OUT/meat-$n.json"
done
```

Each fresh process warms up at least 50 steps and measures five
consecutive windows of the same episode. Only window boundaries
synchronize. Build time, warmup, window seconds, device name,
Warp pool high-water mark, per-world extrema and verification results
are separate fields. The memory estimate excludes allocations outside
Warp's pool. The benchmarks block Warp array NumPy reads during stepping.
Also inspect the actual step path for implicit synchronization and host
transfers. Use `--nominal` on the hand benchmark for equal inputs.
Default batches vary a physical parameter or control target across worlds.

Integrated contact loads are sampled after solving and before updating
the contact indices with `mjw.step1`. Stage transitions use these loads
with the new body poses. The punch updates kinematics alone after
integration because releasing a chip invalidates the old constraints.
It also checks that the main paper panel stays above the desk and within
its horizontal bounds. Fixtures requiring forces at the new poses can
keep the extra forward solve. Compare the timing of stage transitions,
peak forces and object trajectories when choosing a sampling point.

For hand controls, one of four worlds intentionally misses its goal.
Verify the failed index, reset state and first twelve steps on replay.
For the soil pile, repeat the reset 25 times. Compare each replay to
the original twelve steps, checking positions and rotations separately.
For cutting controls, alternate cutting and non-cutting strokes, then
replay the entire mixed episode. A successful cut disconnects one
cross-section of the stock. Use `python -m benchmarks.check_meat_cut`
to check lateral shifts, partial strokes and misses. Exclude these
controls from throughput.
Record contact solver iteration limits even if the task succeeds.
Contact-buffer overflow, invalid state or a failed world invalidates
a performance result. Keep the failure evidence and fix the cause
before repeating the sweep.

Hand setup uses the calibrated static MuJoCo model. Dynamics use
single-precision MuJoCo Warp, including at one world. The historical
CPU scenes use double precision. Capture world zero at the original
camera settings in both revisions. Compare time-aligned trajectories,
force, contact and breakage metrics in addition to task completion.
Instrument audio belongs to offline rendering.

### Cohesive shell peeling

```sh
python -m benchmarks.peeling --num-envs 2 --controls --output "$OUT/peel-control.json"
for n in 1 64 512 4096; do
  python -m benchmarks.peeling --num-envs "$n" --output "$OUT/peel-$n.json"
done
```

The unmodified 12 substeps and 20 iterations per substep include the
colored membrane, hinge and cohesive constraints, core and pad contacts,
self-contact, damage history and at-cadence motion diagnostics. Default
batches vary the peeling-pad preload between 1 and 1.002 times nominal.
`--nominal` keeps it fixed. Use `--probe-steps 4` in a fresh process
for a capacity probe with the same geometry. Probe output uses a separate
field and skips task acceptance. Use the full runs for throughput claims.
The alternating two-world check releases both peeling pads in the
second world. It repeats the episode after resetting contact, damage
and motion records.

The benchmark measures surface exposure, signed gaps and layer thickness
after the timed rollout using the original trimesh queries. At 4096 worlds
or above it uses up to six CPU workers for those independent geometry
measurements. Only immutable per-world snapshots go to the workers. The
parent owns the CUDA arrays and runs every solver step. Use
`--verification-workers 1` for serial measurements. The normal demo uses
serial verification.

## Batched policy checks

The [registration module](../src/litchisim/tasks/physical_batches.py) maps each
short name to the owning scene. Use `LitchiSim-<name>-v0` for `rl train`
and the short name for `python -m benchmarks.check_policy_batch`. Run from
the source checkout on CUDA with the RL extra. Collect enough steps to
include the relevant contact or material response.

Choose the profile that matches the intended control problem. Each link
describes the physics, measurements and task-specific limits. The action
width is per world. Offset tasks already add their commands to a controller.
Direct tasks also support the optional residual mode below.

| Task | Actions | Policy rate | Control and physics |
| --- | ---: | ---: | --- |
| [PullNail](../demos/industrial/pull_nail/README.md) | 7 | 25 Hz | Arm offsets, claw contact, board resistance and final settling |
| [DriveNail](../demos/industrial/drive_nail/README.md) | 7 | 25 Hz | Arm offsets for the driving interval, measured hammer impacts |
| [PipetteTransferPair](../demos/laboratory/pipette_transfer/README.md) | 7 | 25 Hz | Wrist and finger offsets, two independent dropper chambers |
| [ShovelSnow](../demos/household/shovel_snow/README.md) | 3 | 20 Hz | Blade controls, bonded snow clods and a fixed windrow |
| [PlasticBag](../demos/household/plastic_bag/README.md) | 8 | 24 Hz | Two grips and translations, reduced film and fruit contact |
| [GranularBag](../demos/laboratory/granular_bag/README.md) | 5 | 30 Hz | Grips, inlet and transport, granular parcels and flexible panels |
| [Tea](../demos/food/tea/README.md) | 5 | 10 Hz | Grip, lift, feed and aim, strainer panels and leaf parcels |
| [Toothpaste](../demos/household/toothpaste/README.md) | 4 | 25 Hz | Press and nozzle, held tool with flow and brush deposition |
| [DispenseSoftServe](../demos/food/dispense_soft_serve/README.md) | 5 | 12.5 Hz | Lever, cup motion and grip, held cup with load and slip |
| [Banana](../demos/food/banana/README.md) | 6 | 40 Hz | Reference speed, torques and force limits, dynamic hands and a coarser fracture mesh |
| [ThermalPartialPourStirred](../demos/laboratory/thermal_partial_pour/README.md#two-resolution-pouring-policy) | 2 | 60 Hz | Tilt and spin offsets, secured cup and twelve thermal layers |
| [ThermalPartialPourStirredNative](../demos/laboratory/thermal_partial_pour/README.md#two-resolution-pouring-policy) | 2 | 60 Hz | Same offsets, free glass, hand contact and full MPM for small-batch replay |

For a reduced profile, also inspect the corresponding native task before
using its policy outside the training model. Quantities such as particle
temperature extrema and fracture state can be privileged observations.
The robot needs an estimator or another observation model for these signals.

```bash
python -m benchmarks.check_policy_batch GranularBag --num-envs 64 --steps 0
python -m benchmarks.check_policy_batch GranularBag --num-envs 64 --steps 0 \
  --checkpoint "$CHECKPOINT" --residual-scale 0.15
python -m benchmarks.check_nail_policy pull
python -m benchmarks.check_nail_policy drive
python -m benchmarks.check_thermal_policy
```

- The first command uses the reference controller. `--perturb` forces the
  final command channel to −1 in odd worlds. Its physical meaning depends on
  the task. There is no imposed outcome for either group.
- The second command uses a policy trained with `--task-option residual_scale=0.15`.
  Direct control tasks default to the entire normalized action box. A positive
  scale up to 2 appends the current reference command to the observation and
  applies `clamp(reference + scale * policy, -1, 1)`. Supply the same scale at
  training and evaluation. Tasks already defined as offsets use their native
  reference and reject an additional scale. The zero-mean initialization of
  the residual policy preserves the initial reference when exploration is off.
- All tasks receive independent float32 commands on the GPU. The manager
  replaces nonfinite input with a zero action, fails that world and resets it.
  A fixed-size device mask clears terminated worlds, policy history and
  episode counters. `extras["outcomes"]` and `extras["returns"]` preserve
  terminal results alongside the next episode's observation. Checkpoints
  resume the networks, normalization and optimizer with fresh physical episodes.
- The check first exercises an invalid input, selective reset and checkpoint
  boundary. Timed steps include observation, control, reward and automatic
  reset. With `--steps 0` each world runs for one horizon. Totals count the
  first outcome of each world only. Timings count every step, including new
  episodes after early termination. Warp and Torch allocator peaks are
  reported separately. They exclude driver overhead and external allocations.
- An optimization step confirms that the learner can run. Evaluate independent
  episodes, varied controls and physical measurements before drawing conclusions
  about a trained policy. The reduced profiles approximate contact and transport.
  Validate the resulting controller on the full scene for its intended use.
