# Water pouring

Run the two-glass service in the gallery. For the original single receiver,
add `--config configs/newton_mpm_pour.yaml`.

```bash
uv run litchisim run newton-mpm-pour --headless
```

## Two-glass service

The split-serving configuration uses a Panda arm with a Wuji2 hand.
The thumb and fingertips close directly on the bare wall of a free glass. The hand lifts and tips
the glass into one fixed receiver, moves across to the second receiver,
then returns the glass to the bench and opens the hand. Both receivers
must collect at least 35% of the initial mass.

```bash
python -m demos.food.newton_mpm_pour.run --config configs/newton_mpm_pour_split.yaml --headless
```

For the gallery film, use a fresh output directory with the OVRTX runtime.

```bash
litchisim demo render newton-mpm-pour --out "$LITCHI_OUTPUT/service"
```

The registry selects the split preset. This runs the verified capture below
and renders the two pours at 1920×1080 and 30 fps. The default film uses
32 samples, 12 bounces and spatial denoising. The counter, kitchen fittings,
procedural surface maps and window lights are presentation only.
The output includes `film/demo.mp4` and the corresponding `film/rgb` frames.

To reuse a verified `cradle_capture` directory with no film yet, add
`--render-only`. To record first without rendering, use `--capture-only`.
This route keeps the original every-other-step cadence, water surface and
service camera sequence. The single-receiver experiment below has separate
view and surface controls.

The same capture and OVRTX export commands work for the
[stirred thermal task](../../laboratory/thermal_partial_pour/README.md#stirred-dose)
by substituting its configuration and a fresh output directory. Set
`OVRTX_PYTHON` to the interpreter in the separate OVRTX environment.

```bash
python -m demos.food.newton_mpm_pour.cradle_capture configs/newton_mpm_pour_split.yaml "$LITCHI_OUTPUT/service"
python -m demos.food.newton_mpm_pour.cradle_stage "$LITCHI_OUTPUT/service" --python "$OVRTX_PYTHON"
```

The `motion.hand` branch first runs a 960 Hz MuJoCo Warp contact solve
on CUDA. The seven Panda joints receive bounded motor torques and the hand
uses finger actuators. Approach, lift, tilt and return waypoints in
`motion.cradle` describe the desired movement of the hand. Wrist tracking
uses measured cup pose feedback. The source has a free joint and a convex
outer shell. With `motion.hand.grasp: body`, the arm approaches laterally
and the fingers bear directly on that shell. The hand's adapter angle
sets the wrist mounting orientation in degrees. There is no cup attachment.
The stirred thermal preset retains its separate side grip. The receiving glasses sit at fixed
locations. Contact transfers forces between the fingers and the free glass.
The grasp record includes opposition while airborne, clearance from the
receivers, arm effort, support after placement and release.

The resulting poses drive the open, hollow source boundary in Newton
implicit MPM. Each cup uses its own wall and base for fluid collision. The service
recipe uses a 1.5 mm marker spacing and a 3.5 mm grid at 600 Hz.
`robot.enabled` and `cups.source.dynamic` remain off in this configuration
to avoid adding the legacy robot or integrating the cup a second time.
Coupling to MPM is one-way. The rigid solver uses a fixed loaded mass of
260 g for the bare glass and 294 g for the side-grip variant. Water pressure, slosh and the changing payload
do not feed back to the arm. Numerical packing and apparent fill level
can change as the fluid settles. Quantify portions from particle mass and
cup poses.

The HDF5 `contact` rows hold MuJoCo qpos, eight contact load channels
and seven Panda joint speeds. The `nq` and `contact_rate_hz` attributes
specify the split and sampling rate. The first three load channels measure thumb, other digits and remaining
hand links on the grasp surface. Channels four and five record table support
and contact between glasses. The last three measure contact of the same hand
groups with other glass surfaces. For the bare grasp these are the receivers alone.
For the side grip they also include the source glass wall. The legacy
`pivot_error_m` reports the MPM source position discrepancy against the
recorded free glass for these hand-driven trials.

The OVRTX exporter uses the recorded positions of all particles. It
normalizes a Gaussian field at conical walls and in thin sheets, then adds
compact support for isolated drops. Each frame must cover every recorded center
and produce a watertight mesh with consistent winding. The surface audit
records the original splat integral and the number of centers that need
compact support. These checks concern display geometry. Mesh volume, drop
size and the refracted water line can differ from the mass-derived volume.
The OVRTX material uses a refractive index of 1.333 and illustrative tint.
No reconstructed surface or color enters a simulation step or task check.

## Solver scope

The [two-glass default](../../../configs/newton_mpm_pour_split.yaml) uses Newton
MPM for water transport. The [scene](scene.py) disables the optional temperature
update in this preset. Only the native fluid model contributes to the default pour.

## Dynamic glass and heat transport

The native scene requires CUDA. It samples the prescribed cup targets and
their velocities at the original substep times once during setup. The
dynamic cup still receives a spring and damper wrench based on its current
pose, velocity and orientation. The trajectory specifies targets only.
The scene supports explicit external commands and motion callbacks, which
sample their own inputs on demand.

The standard dynamic pour uses the forward CUDA spatial grid in
[`custom.particle_thermal`](../../../src/litchisim/engine/backend/custom/particle_thermal.py).
The grid is built from live particle positions once per mechanical
substep and reused for the scalar substeps. Each material point gathers
its own heat transfer. It stores no fixed-width neighbor list. The solver
reports excess neighbor counts and unstable time steps at verification.
A stable cell sort and particle IDs determine the order of summation.
This can affect the final rounding of temperature. Heat
remains passive and has no effect on density, viscosity or contact.

Use the dynamic OVRTX capture below to check material history, temperature,
receiving mass and equilibrium together. The heat-only benchmark uses a
fixed particle cloud and excludes MPM and glass dynamics.

## Parallel Newton 1.7 MPM validation

`demos.food.newton_mpm_pour.batched_backend.BatchedPourBackend` provides a separate
four-second MPM pouring fixture. It constructs `create_solver("newton", ...)`
through the [shared MPM entry point](../../../src/litchisim/engine/backend/mpm/__init__.py). It replicates the actual watertight cup meshes
and water particles into independent worlds. A GPU trajectory table prescribes
settling, a 100-degree tilt, hold, return and final settling; GPU reductions
report source/receiver containment, escaped particles, mass and reaction
impulses. The receiver capture criterion is at least 35 percent after the full
horizon. Material values are authored for native Newton 1.7 units.

```python
from demos.food.newton_mpm_pour.batched_backend import BatchedPourBackend

pour = BatchedPourBackend(num_envs=8, device="cuda:0")
try:
    for _ in range(pour.frames):
        pour.step()
    pour.validate()
    capture = pour.metrics_torch()["destination_fraction"]
    pour.reset([0, 3])
finally:
    pour.close()
```

The default uses native GPU dispatch for every substep. Set
`use_cuda_graph=True` to capture the complete physics frame after one native
warmup frame. The graph retains the pre-capture strain-matrix allocation that
Newton replaces during its eigenbasis transform, so recorded assembly and
rotation kernels keep valid input storage across replays. Newton owns its
internal nonlinear-solve conditional graphs in both modes. Actions, clocks
and masks must remain on device; reconstruct the backend to change mode.
Missing GIMP support invalidates the batch instead of substituting a PIC
integration sample. Graph replay reduces host launch overhead but does not
guarantee a speedup for GPU-bound workloads. This fixture validates the MPM
solver; it does not include the canonical scene's robot, XPBD cup drive,
thermal sensor or two-way rigid coupling. Both cup boundaries are prescribed
kinematically.
Selected reset restores physical state, native history and the world clock.
`reset_mask(mask)` accepts a device Warp boolean array with `num_envs + 1`
entries directly; `reset(ids)` is a host-side convenience boundary. The
final mask entry follows Newton's global-object convention. Reaction angular
impulses are measured about the world origin.

Large-batch experiments may pass `world_layout="overlap"` to share physical
coordinates while retaining independent world IDs. `sparse_capacity` accepts
positive total counts named `active_cells`, `leaf_nodes`, `lower_nodes` and
`upper_nodes`; unspecified entries retain the existing conservative budgets.
With zero grid padding, allocating one center voxel per active particle bounds
active cells by the particle count. Tighter hierarchy budgets depend on spatial
spread and must pass `validate()` throughout a complete episode; a capacity
failure invalidates the executor. These options do not change particle count,
voxel size, material parameters or the time step.

The optional Glass Cups Pack converter is demo-owned offline tooling. It lists
meshes from a user-supplied binary FBX and normalizes the selected glass to a
Z-up, metre-scale GLB:

```bash
uv run python -m demos.food.newton_mpm_pour.tools.import_glasscups_fbx \
  /path/to/glass_cups.fbx --list

uv run python -m demos.food.newton_mpm_pour.tools.import_glasscups_fbx \
  /path/to/glass_cups.fbx --mesh <mesh-name> --height 0.14 \
  --output data/runtime/newton_mpm_pour/pint_glass.glb
```

## Optional finalized GIMP CSR prefix

`fluid.valid_csr_prefix: false` preserves the existing solver path. The optional
restriction applies only to this demo's `SolverImplicitMPM` instance. Enable it
in a separately bound experiment with an explicit output directory:

```yaml
fluid:
  integration_scheme: gimp
  valid_csr_prefix: true
  valid_csr_prefix_audit_directory: outputs/my_run/csr_instances
```

The option checks the exact ten imported Newton/Warp sources against
`quadrature_source_binding.json`. That reviewed environment includes custom
Warp sources; an ordinary same-version installation may be rejected. Do not
update the binding merely to bypass a mismatch. Each build creates a unique `instance-*` directory with `steps.jsonl` and
`metadata.json`, so RL resets can reuse the same scene config without overwriting
prior evidence. The diagnostic snapshot records the actual paths. The metadata
records the effective fluid config, imported module paths and hashes, local
implementation hash and finalized quadrature count. Per-quadrature JSONL rows
record exposed capacity, valid prefix length and unchanged base pointers.
Instance files are opened exclusively. Output flushes and CSR host readback add
synchronization/IO costs; this is an explicit experimental option.

Only three finalized CSR array views are shortened to the last CSR offset,
after each quadrature construction and before scratchpad/step consumers. Valid
values, order, unique physical particle count, material and result fields are
unchanged. No installed package, global FEM class, or second solver is patched.
This bounds unused capacity; it neither locates a corrupting writer nor repairs
an in-range map corruption. Passing CPU tests or a task score does not establish
native numerical validity. Native acceptance must inspect unique valid dispatch,
effective weights, active Fe/C/velocity and the resulting trajectory.

Always call `DemoSetup.close()` in a `finally` after successful construction.
It restores the instance's original method and finalizes audit metadata. Later
instrumentation wrappers must be removed first, in reverse installation order.
The thermal partial-pour close path propagates cleanup even if its renderer
raises. Existing unified runner cleanup covers its stepping/verification block;
registration/warmup and derived-builder failures occur before that block and
still require caller-owned cleanup. The hook has no global side effects, and
an incomplete audit must not be treated as a completed run.

## Experimental P0 density feedback

With Newton 1.9, a zero `fluid.volume_recovery_fraction` keeps the standard
solver. For a positive fraction `alpha`, the demo sets the native recovery
time to `-dt / log(1 - alpha)` using the mechanical substep. At `alpha = 1`
the time is `dt / 40`, which gives full recovery at floating-point precision.
Newton applies the strain offsets, point warm starts and plastic normalization
once. Both GRID and particle measurements use the installed implementation.

The OVRTX profile uses GRID recovery with `alpha = 0.05` and passes
`fluid.critical_packing_fraction = 0.95` to the native critical fraction.
Keep the separate `fluid.critical_fraction` at zero. The point capacity check
counts the collider's particle centers even when GIMP uses more integration
points. Diagnostics include the recovery time, measurement and call count.
Inspect the recorded mass, destinations and free surface independently.

### Legacy Newton 1.7 implementation

`fluid.volume_recovery_fraction` defaults to `0`, which constructs the original
Newton solver. A positive fraction in `[0, 1]` enables the demo-local,
instance-specific density feedback adapted from the pinned draft/unmerged
revision of [Newton PR #5021](https://github.com/newton-physics/newton/pull/5021),
commit `8a718b3d025fa443c9d605430f9a3e371040c57b`. This selected Apache-2.0
adaptation does not upgrade the installed solver to the complete upstream PR.
It supports only one material-world ID, a non-rebuildable sparse grid, P0 strain
and `critical_fraction: 0`, material hardening zero, effectively infinite
stiffness and explicit `warmstart_mode: particles`. Unsupported configurations or
mismatched native consumer/caller, tensor-kernel or material-model source hashes
fail explicitly. The fraction applies at every
native step, so changing the step size changes the recovery schedule.

The measurement uses actual collider poses to estimate available kernel volume.
Overfilled particles contribute a nonpositive offset to the existing strain
solve through the original quadrature. It does not directly move particles,
reset history, change masses or patch an installed/global solver. Native strain
and Jp updates remain active; Jp is accumulated material history and is not a
measurement of water density or geometric volume. This option does not establish
water quality or task success. Existing numerical, mass, density and free-surface
checks still apply, including any configured Jp bounds.

For this zero-hardening recording path, the extension completes native pointwise
plastic-increment normalization using the same `1/(2*M)` tensor kernel as the
native hardening branch. `M` is strain-node particle volume in grid units; this
removes occupancy-dependent scaling of the stored history increment. It changes
neither material rates nor particle history directly. Jp remains a weak-FEM/GIMP
history variable and cannot replace independent mass-density or geometric-volume
measurements. A configured Jp violation remains a failed capture admission.

`numerical_diagnostics()["volume_recovery"]` exposes the actual solver class,
fraction, supported scope and source pins without reading particle arrays.
Native capture reports preserve these diagnostics. Enabled captures include the
extension, attribution/license and native consumer/caller sources in provenance.
See [source attribution](density_recovery_upstream/NOTICE.md).

`fluid.volume_recovery_measurement` selects `grid` (default) or `particle`.
Both are explicit measurement choices for the same recovery fraction; fraction
zero still constructs the original native solver. Particle mode uses a
particle-centered cubic B-spline with support one voxel per axis and scale0.5,
with matching collider-free kernel capacity. It measures reference volume times
`det(Fe)` at every physical particle center and never uses Jp as density.
A separate geometry-indexed center PIC must contain each physical ID exactly
once in its finalized CSR prefix; malformed/missing IDs fail without repair,
capacity-tail consumption or fallback. Native GIMP's integration lists and
fractions remain unchanged and integrate offsets once. Center-PIC host checks
add synchronization overhead. The mode, kernel and actual CSR validation are
exposed in numerical diagnostics and its extra source is included in capture
provenance. Neither choice grants water-quality or task admission.

The OVRTX profile allocates `fluid.pic_storage_per_cell` slots for the
point basis of each active cell. Every mechanical step measures occupancy
on the GPU before assembling the point basis. All quadrature points must
fit. A single overflow invalidates the episode at verification or reset.
No overfull result qualifies for capture. The alternative diagnostic
configuration without this field synchronizes to discover the maximum
occupancy at each step. Both use Newton's `pic` collider basis.

With positive recovery and the `pic` collider basis, the extension also
bounds-checks point impulse warm-start transfers. Newton 1.7's indexed transfer
includes unused evaluation slots marked `NULL_QP_INDEX` (`-1`); an unchecked
scatter can write before the destination array. The local kernels gather and
scatter only physical IDs in `[0, particle_count)`, zero unused gather slots and
skip unused scatter slots. Malformed positive IDs and unexpected array layouts
fail before launch. The quadrature arrays, dispatch map, particle state and
strain warm start remain unchanged. Capped point collider bases are rejected
for this extension; grid collider bases retain the native warm-start methods.
Fraction zero still returns the original Newton solver.

Valid duplicate GIMP IDs retain native concurrent assignment semantics; this
memory-boundary fix does not provide a deterministic duplicate reduction or
prove water quality. Diagnostics record whether the guard is active and its
transfer counts. The GPU path compares CSR offsets before and after the transfers, validates
physical IDs and retains error codes on device. An explicitly installed
warm-start observer requests the detailed host audit. Independent density
and free-surface checks remain necessary.

`fluid.critical_packing_fraction` defaults to `0`. With positive GRID recovery,
an explicit value in `[0, 1]` permits underfilled material to compress through
the existing pressure solve. For measured fraction `phi` and matching
collider-available fraction `A`, the two per-particle offsets are:

```text
recovery = alpha * min(A/phi - 1, 0)
critical = max(c*A/phi - 1, 0)
```

Here `alpha` is `volume_recovery_fraction` and `c` is
`critical_packing_fraction`. The positive critical term is a compression
allowance, not an attractive force or a position correction. For `c < 1`, the
interval `c <= phi/A <= 1` has neither allowance nor recovery. Gravity and the
native pressure/contact solve still determine motion. Positive combined
offsets remove cohesion through the original native yield preprocessing.

This option requires P0, complete `pic` collisions, GRID measurement, positive
recovery and all existing material/world/warm-start restrictions. Newton's
separate `fluid.critical_fraction` must remain `0` to avoid double counting.
The critical term shares the existing phi/A buffers, is integrated once with
the original GIMP weights, and is combined in the unrotated P0 basis before
the signed RHS bridge. No particle or history array is directly edited.
Diagnostics expose the actual critical fraction and assembly/combination counts;
the kernels and attribution remain in capture provenance. With both fractions
zero the factory still constructs the original Newton solver. The dedicated
OVRTX recipe explicitly selects grid recovery and a critical
packing fraction; density, free-surface and complete-task verification remain
necessary.

## Native OVRTX pouring replay

The task-owned exporter records the finite-mass XPBD source cup, both glass
visuals, persistent MPM particle IDs, velocity, elastic strain, velocity
gradient, material history (`particle_Jp`, stored as `plastic_volume`) and
temperature before building a USD replay. Particle-derived isosurfaces
reconstruct only the display surface. Display extraction leaves the recorded
particle positions, sampling radii and masses unchanged and never replaces the
liquid with an animated fill level. Receiving-cup capture is measured from
particle mass in the actual cup cavity, independently of that display mesh.

The dedicated `configs/ovrtx.yaml` beside this demo uses a low source cup,
slower tilt, upright return and a floor beneath a wider worktable. Its 4 mm
backing stays within the nominal glass exterior. The `pic` collisions
sample the cup at particle quadrature points. The recipe uses 1 mm particle
spacing, 0.5 mm radius and a 3 mm sparse MPM grid, with Q1 velocity, P0 strain,
GIMP integration, PIC transfer and explicit particle warm starting. Fill
centers span 20.5–43.5 mm, preserving the 20–44 mm occupied-cell envelope.
The configured emitter produces 37,222 particles / 37.222 g at 1000 kg/m³.
This profile uses PIC for particle-to-grid velocity transfer because APIC
sustained a central upflow and a wall downflow after the cup came to rest
with Newton 1.9. PIC is more dissipative and can reduce splashing. The
canonical configuration retains its own transfer scheme.

Native MPM steps run at 1200 Hz with up to 500 nonlinear iterations. This
recipe uses zero viscosity and yield stress, effectively infinite stiffness,
`volume_recovery_fraction: 0.05`, grid measurement and
`critical_packing_fraction: 0.95`. The separate user setting
`fluid.critical_fraction` remains zero. Both plastic-history rates are zero. These are explicit
experimental numerical/material choices, not calibrated water properties.
The density-feedback implementation and source attribution are described above.

The passive thermal sensor uses 3.5 mm support, diffusivity `2e-5 m²/s`,
2048-neighbor capacity and three thermal substeps per MPM step. A capacity
setting alone does not establish complete neighborhoods; inspect actual topology
and thermal stability/conservation evidence. The scalar does not feed back into
water mechanics. The capture requires an 18 mm equilibrium core over its final
0.5 seconds, in addition to the numerical and mass-transfer gates.

The finite-mass source cup follows a compliant pose wrench. The dual-FR3/Sharpa
robot is a static kinematic background model: this is a mechanically driven
pouring experiment without a grasp controller or robot policy-success claim.
Liquid-to-cup reaction forces are measured but are not applied back to the cup.

The dynamic cup's XPBD solver and collision pipeline share a rigid-only model
view. MPM alone advances the liquid particles. This prevents XPBD's in-place
particle updates, gravity and frictional sphere contacts from also acting on
the liquid. Rigid body, joint and shape arrays remain shared with the full
scene; the liquid model's particle counts, masses and flags are unchanged.
`numerical_diagnostics()["integration_ownership"]` reports both solvers'
particle counts.

`fluid.warmstart_mode` forwards Newton's public `none`, `auto`, `particles`,
`grid` or `smoothed` mode; the default remains `auto`. For an ordinary sparse
grid with P0 strain, effectively infinite stiffness and zero hardening,
Newton's automatic grid warm start can skip stored particle elastic-strain
and plastic-strain-history updates. Select `particles` when auditing those histories;
constant initial Fe/Jp values alone do not demonstrate incompressibility.
Particle warm starting enables that update path and does not guarantee
numerical admission or correct spatial density.
The readout's `numerical_diagnostics()["particle_history"]` records the resolved
native warm-start mode, material extrema and whether particle history updates
are active.

`fluid.hardening_rate` and `fluid.softening_rate` set Newton's plastic-history
accumulation rates; both default to the native value `1`. Setting both to zero
declares a liquid without plastic hardening or softening history. Particle warm
starting still updates elastic strain and stress. With material hardening zero,
these rates affect only the mechanically unused Jp record. The diagnostics report
the actual rate ranges and `Jp_tracks_plastic_strain`. An in-range Jp with zero
rates provides no evidence of density or volume preservation; independent
mass-density and free-surface checks remain necessary.

The capture path can additionally require a settled, approximately horizontal
receiving pool with an explicit fixture-sized observation core:

```yaml
verification:
  water_equilibrium:
    core_radius_m: 0.018
    window_s: 0.5
```

This optional check uses raw receiving-cup particles throughout the final
window, with at least six observations no more than 0.1 seconds apart. At
1 mm particle spacing it checks 2 mm columns at two grid phases and 3 mm
columns, including missing or underpopulated columns. The surface-height
p95–p05 range must not exceed 2 mm, fitted-plane RMS 1 mm, tilt 2 degrees,
or central-to-outer-core top95 difference 1 mm. Receiving-pool speed p95 must
also be at most 0.05 m/s. Threshold lengths scale with particle spacing;
the configured core must remain clear of the modeled wall. The receiver
must be static and upright. `water_equilibrium.json` retains observations
and reasons for rejection. This finite-particle equilibrium screen supplements
the numerical and mass-transfer gates; it does not measure physical density,
surface tension or continuum convergence. Configurations without this block
retain their existing verification behavior. This equilibrium gate covers
surface shape and speed; complete raw density, floor-coverage and local-packing
review remains separate from the capture gate and display settings.

With the optional OVRTX runtime and a compatible OIDN shared library available,
run from the `LitchiSim/` directory:

```bash
uv run --locked --group ovrtx --python 3.12 python -m \
  demos.food.newton_mpm_pour.render_ovrtx \
  --config demos/food/newton_mpm_pour/configs/ovrtx.yaml \
  --out outputs/newton_mpm_pour/my_run \
  --device cuda:0 --every 2 --no-pch --view closeup \
  --samples 512 --max-bounces 12 --oidn-library /path/to/libOpenImageDenoise.so
```

`--capture-only` performs native simulation in the base environment without
OVRTX; the combined capture/render command above selects the optional OVRTX
group and Python 3.12. `--render-only`
reuses a previously accepted capture; it never reruns physics. `--view both`
also exports the complete registered robot background. The closeup shows the
same measured cups and water with background robot meshes omitted. Raw state
and configuration remain in `state.h5` and `config.yaml`; `capture.json`
contains actual mass transfer and numerical bounds, while the stage's
`.surface.json` records display parameters and reconstructed surface volume.
All outputs require a new directory. Rendering keeps the video and selected
inspection frames rather than a full PNG sequence.

The optional `render.surface` block selects observation geometry independently
of physics. The dedicated recipe uses the installed Newton
`newton.geometry.ParticleSurface` normalized-density reconstructor:

```yaml
render:
  surface:
    mode: newton_particle_density
    voxel_m: 0.00025
    max_grid_cells: null
```

This mode accepts only `mode`, `voxel_m` and `max_grid_cells`. If omitted,
the voxel size is one quarter of the captured particle spacing. The fixed
profile uses a compact cubic density field and a neighbor-search/kernel
reference radius of `3 * spacing`, kernel scale 0.3, per-particle weighted PCA,
anisotropy scale 4, ratio limit 16,
inverse-radius blend strength 0.95 and minimum-neighbor setting 25. The native
count includes self, so anisotropy requires at least 25 other positive-weight
neighbors; sparser neighborhoods use the official isotropic kernel. Binning
is disabled. The wider dense-region kernels reduce fine reconstruction ridges
in a resting pool while keeping the sparse isotropic fallback scale unchanged.
Center smoothing is zero; the field receives one five-tap-per-axis
Gaussian pass with radius two voxels, followed by one native mesh-smoothing
iteration with lambda 1. The requested density level is 0.25; the native
mesh-smoothing compensation resolves it to 0.2375 for the declared 0.25 mm
voxel and 3 mm support. There is no collider extrapolation, clipping, hole
filling, projected particle position or component filtering.

Every captured physical particle is submitted once as an ACTIVE kernel at its
original position and sampling radius. Native active counts, unchanged input
arrays, successful sparse status, finite nonempty logical mesh arrays,
official normals, closed topology, consistent outward winding and positive
signed volume are checked. A capacity failure or invalid query fails export;
the exporter does not discard particles or silently change resolution.

All particle centers are queried against the actual output mesh. The sidecar
preserves inside, outside and ambiguous IDs, counts and outside-center
nearest-surface distances as measured display diagnostics. These observations
are not an exact-all-centers-inside requirement and are not a physical-density
test. Outside or ambiguous IDs are not hidden or reported as covered. Kernel
normalization does not guarantee that a smoothed threshold surface encloses
every center, preserves particle-cell volume, resolves every small droplet,
or matches a physical liquid boundary. Boundary erosion and isolated-surface
shrinkage remain possible. Reconstructed volume and rest-volume reference are
reported separately; mass transfer, raw density, packing and water equilibrium
continue to be evaluated from the native recording.

`max_grid_cells: null` selects the official exact-size sparse allocation path.
A positive integer requests a fixed sparse active-cell capacity; overflow
fails explicitly. This is not the dense Gaussian reconstruction budget or a
total process-memory bound. The sidecar records actual parameters, device,
active counts, allocation/status, logical mesh lengths, center observations,
surface volume and the installed implementation's source/version provenance.

The existing CLI `--device` is forwarded to native surface extraction as well
as the simulation/render workflow. Offline Python export also supports CPU
extraction through `surface_device="cpu"`, usually at a higher time cost;
OVRTX rendering still requires CUDA. To change the display algorithm of an
immutable accepted capture, use an explicit Python override:

```python
from pathlib import Path
from demos.food.newton_mpm_pour.stage import export

export(
    Path("outputs/newton_mpm_pour/accepted_capture"),
    Path("outputs/newton_mpm_pour/native_density.usdc"),
    surface_device="cpu",
    surface_override={
        "mode": "newton_particle_density",
        "voxel_m": 0.00025,
        "max_grid_cells": None,
    },
)
```

Captured YAML and native state remain unchanged. The USD layer and
`.surface.json` distinguish captured settings from the effective mode,
resolved fixed profile and explicit override. Native capture admission still
applies before export; a different display surface does not grant task or water
quality. Full-sequence inspection must also check temporal surface stability.

Existing captures without a surface block retain the original 1.8 mm voxel,
2 mm Gaussian width and 0.30 isovalue. `mode: particle_scale` retains the
Gaussian display path with explicit spacing ratios; it samples every center's
field value and requires that value to reach its configured level. `mode:
legacy` reports coverage without rejecting previously usable coarse replays.
These Gaussian modes retain their declared dense-grid allocation limit,
defaulting to 20 million cells and accepting limits up to 160 million. The
limit is checked before allocation; no coarsening or particle removal occurs.
A 160-million-cell float32 field alone needs 640 MB, and input/output fields,
mesh extraction and USD storage need additional memory. Gaussian threshold
meshes also do not conserve liquid volume.

For display-resolution comparisons, the existing `--surface-voxel-m` option
or the Python `surface_override={"voxel_m": ...}` changes only observation
resolution and uses separate output naming. Gaussian-specific parameters do
not apply to `newton_particle_density`; unsupported keys fail explicitly.
All exported glass quaternions are normalized in float64 before USD
conversion, preserving small measured rotations near identity.

New exports orient closed water meshes outward. The dedicated OVRTX recipe
selects a dielectric profile using the installed `OmniGlass.mdl` for water and
glass transmission. Other configurations can select the same profile:

```yaml
render:
  appearance:
    mode: refractive_water
```

The exporter locates `OmniGlass.mdl` and its required sibling modules in the
single installed `ovrtx` package directory without importing its native runtime.
An explicit `mdl_asset` path can identify that installed module outside the
Python search path. Missing or ambiguous locations fail clearly. The USD uses
the built-in `OmniGlass.mdl` identifier, so replay must use the same OVRTX
installation and its registered template search paths. Metadata records that
identifier, the resolved module/dependency paths and hashes, and all inputs.

The profile requires closed, consistently wound water and cup meshes with
positive signed volume. Water IOR is 1.333 and glass IOR is 1.5. Both are thick
dielectrics (`thin_walled: false`) with white transmission/reflection, disabled
cutout opacity and zero bulk absorption. This uses Fresnel reflection and
refraction, rather than alpha transparency, and does not claim calibrated water
absorption. All three MDL surface, volume and displacement connections follow
the bundled material convention. This material changes light transport, not
recorded particle motion or reconstructed surface shape. Captures without the
block retain their original PreviewSurface materials.

For an immutable accepted capture, the Python exporter supports an explicit
`appearance_override={"mode": "refractive_water"}`. Layer metadata and the
surface sidecar preserve both captured and effective appearance settings,
including the resolved MDL path, hash and actual shader parameters.

The exporter rejects a cup backing that enlarges the nominal glass exterior
before building the native scene. Passing the canonical 30 mm-backed config to
this true-exterior presentation therefore fails explicitly. A capture is also
rejected on nonfinite native fields, particles leaving the
configured workcell, excessive speed or Jp outside its numerical budget. The full episode
must meet both the configured receiving-cup criterion and the presentation's
spill limit. These checks are admission bounds for this MPM experiment;
they do not establish calibrated water dynamics, sub-grid splashing, resolved
glass-wall contact or robot control quality. The MPM liquid reads the moving
cup boundary; its measured reaction impulses are available to external coupling
but are not applied back to the driven cup in this scene. Cup boundaries
retain the declared exterior and use native `project_outside` wall treatment.
Jp is a material-history variable, not an independent measurement of spatial
water volume or density. Outside projection changes particle positions after
that history update. Inspect raw spatial packing, shape and display-surface
volume alongside mass capture before interpreting water fidelity; neither
Jp near one nor whole-cup surface volume excludes local clumping.
The measured thermal scalar remains in the capture and is not inferred from
shaded RGB.

The renderer API retains six bounces and disabled native denoising as its
defaults. The dedicated OVRTX recipe explicitly records
`render.max_bounces: 12` and `render.denoise: false` for thick glass and water.
A larger depth changes light transport and cost; image denoising changes the
image. Neither changes physics, reconstruction, samples per pixel or admission.
For high-quality output, select the existing CPU OIDN filter explicitly.

For an immutable accepted capture, override the recorded render settings without
editing its YAML:

```bash
uv run --locked --group ovrtx --python 3.12 python -m \
  demos.food.newton_mpm_pour.render_ovrtx \
  --render-only --out outputs/newton_mpm_pour/accepted_capture \
  --samples 512 --max-bounces 12 \
  --oidn-library /path/to/libOpenImageDenoise.so
```

Explicit CLI values take precedence over recorded `render.max_bounces` and
`render.denoise`, then the API defaults. Bounce values must be positive uint32
integers; denoising values must be YAML booleans. `--no-denoise` overrides a
recorded `true`; use it when selecting OIDN for a capture that recorded native
denoising enabled. Explicit render controls require rendering and are rejected
with `--capture-only` before simulation. Native denoising and
`--oidn-library` are mutually exclusive; choose one image filter.

`--denoise` requests the native renderer path. It requires complete, compatible
NVIDIA driver OptiX resources in addition to the OVRTX runtime. Missing resources
can cause denoiser skips or rendering failure. A requested flag or worker label
does not prove that the native denoiser executed; inspect capability errors and
renderer logs. OIDN instead requires its supplied CPU library and dependencies.

Non-default depth uses a `*_bounces_<value>` render directory. Enabled native
denoising appends `_denoise`, including after a depth suffix; disabled denoising
preserves the existing path. `render_settings.json` records the actual depth,
and the generated render USD authors the depth and native-denoising flag.
Python callers can use `render_usd(..., max_bounces=12, denoise=False,
oidn_library=Path("/path/to/libOpenImageDenoise.so"))`.
