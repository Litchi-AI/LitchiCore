# Custom physical mechanisms

Import the modules you need from this directory. Keep parameters and
geometry explicit. Task assets, timelines and rendering stay in demos.

## Solver identity and reuse

A **Litchi solver** implements a distinct physical relation that predicts
a task-relevant response, transfers across tasks and can be checked in
isolation. A force law, a state update or a backend extension can qualify
without advancing time itself. The [`PhysicsSolver` protocol](../base.py)
defines the separate time-step contract for backends.

A demo may introduce zero, one or several solvers. A single consumer is
enough when the implementation passes all three checks below. Multiple
callers alone cannot turn a utility into a solver.

Each solver has one short [README](docs/) at `docs/<solver_id>/README.md`.
Start with the predicted response and link the implementing symbol to its
source file using a relative Markdown link. Explain how inputs determine
the result. Use a separate file for each independent solver, even when
several share a module. Keep documentation here even if the implementation
lives in a demo. Documenting a solver requires no demo edits.

### Find existing mechanisms

At the start of each demo task, the person or agent leading the work
searches the current checkout. Describe the physical input and the
response the simulation must predict. Search using English physical terms
such as a material, load or boundary condition. From the `LitchiSim/` directory,
substitute your own terms and a solver ID.

```sh
uv run --locked litchisim solver search "yield stress" pressure tube
uv run --locked litchisim solver show bingham_tube_flow
uv run --locked litchisim solver list --json
```

The CLI reads `docs/*/README.md` on demand. The directory name supplies
the ID and the opening sentence supplies the summary. All commands support
`--json`. Without an installed environment, set `PYTHONPATH` to `src` and run
`python -m litchisim.cli.main solver list`. Discovery imports no physics modules.

Search matches words in IDs and notes, including symbols and linked filenames.
An exact ID comes first, followed by the most distinct matching words.
For example, start with pressure and yield stress for a tube of toothpaste.
If the result is empty, try other physical terms. `show` prints the full note
and gives repository paths for missing sources (`present: false` in JSON).

Also search the code for related terms, including mechanisms without a
note. Trace each candidate function or class to its callers and compare
the demo's `Solver scope` with the current code.

```sh
git grep -n -I -i -F -e '<physical term>' -- src/litchisim/engine/backend demos
git grep -n -I -F -e '<symbol>' -- src/litchisim demos configs
git grep -n -I -F -e '## Solver scope' -- 'demos/*/README.md'
uv run --locked litchisim demo list
uv run --locked litchisim demo show '<demo>'
```

Follow the default configuration reported by `demo show` through the scene,
wrappers and enabled branches to the code that produces the response.
Calls confined to tests or optional presets do not establish default use.
Compare the state variables, units, boundary conditions and timestep
with the new task. Inspect the checks that validate the response.
Reuse a compatible implementation. If the task needs more physics, name
the missing response before extending or adding a solver. Follow the
[development guide](../../../../../AGENTS.md#simulation-development) when integrating it.

### Give an agent a file-only reference

From the Git checkout, set `LITCHI_OUTPUT` to the run directory. Choose a
fresh directory inside it that the agent can read.

```sh
uv run --locked litchisim solver export "$LITCHI_OUTPUT/solver-reference"
```

Include the generated `agent.txt` instructions in the assignment. They point
to `library/README.md`, an index linked to the notes and their sources.
If you move the export, give the agent the new index path. The export uses
the working copies of tracked files and checks local links before writing.
It includes shared helpers and linked demo files. Check default usage in
the full checkout. Keep generated references out of Git.

### Choose the unit to count

Start from the physical prediction. Apply these checks to both new and
existing entries before assigning a separate solver ID.

1. **Independence.** State the physical inputs, units, relevant history
   and predicted output without referring to a task script. Identify the
   distinct response that would be missing without this relation.
2. **Transferability.** Describe another object or setup that can use
   the same implementation by supplying different physical parameters,
   geometry or boundary conditions. The law must work without rewriting
   the original scene's control logic or depending on its object indices.
3. **Isolated verification.** Give an input and an observable prediction
   that can be checked without running the full demo. A limiting case,
   conservation balance, measured curve or reference solution can serve
   as the check. A successful episode alone gives insufficient evidence.

Use the result to decide what belongs in the count.

- **Independent solver.** All three checks pass. Reuse an existing ID
  where the same solver already exists. Count it once, even if its only
  implementation currently lives in a demo.
- **Candidate.** A distinct physical relation still depends on the scene
  or lacks an isolated check. Describe the missing boundary or test locally.
  Keep it out of the total until it meets all three criteria.
- **Component.** Group the stages of a single prediction under their
  parent, even when implemented in separate files. Keep their individual
  tests. A component warrants its own ID only for a distinct response
  that passes the same checks. A candidate's components add no entries.
- **Task logic or utility.** Leave scene-specific loads, event switches,
  geometry filters, bookkeeping and readouts outside the count. Keep
  the implementation wherever the simulation needs it.

For example, a valve law can predict flow from pressure drop, aperture,
fluid density, discharge coefficient and line resistance. It applies to
other outlets and predicts zero flow at zero aperture. The controller
that sets the opening and the test for crossing a drain plane stay local.
Likewise, a shell solve can include grip constraints and self-contact
without creating a new solver for each internal correction.

### Report reuse

Identify the physical predictions used by the default configuration.
Name the parent of any ambiguous substep. If only native engine features
are used, identify them and explain what the scene supplies. Keep native
features and optional presets out of the default Litchi solver count.
Before reporting a new ID, check for duplicate laws
and overlap with existing solvers. Keep inventories and task counts out
of maintained guides. Build reports from each revision under review.

- Preserve identity across parameter changes, wrappers, kernel layouts
  and documented reference and device paths for the same model. Verify
  equivalent paths on matched inputs and name the path each task uses.
  Keep local copies of a formula out of both the new-solver and reuse
  counts. A task earns reuse credit when it uses the shared implementation
  or a verified path of that model.
- For partial reuse, credit only the prediction exercised by the default
  path. Sharing data structures, initialization or a caller is insufficient.
  A physical calculation at setup qualifies when its result affects the run.
- Review identical task sets for coupled components. Separate predictions
  can have the same consumers. Apply any regrouping to every revision
  in a comparison, including historical single-use entries.

For each independent solver, count the **distinct registered tasks** that
use its implementation by default. For grouped components, count the union
of tasks that exercise the parent prediction. Count each task once across
calls, instances, presets and aliases. Coverage includes the first use.
For `n` covered tasks with `n ≥ 1`, the number of reuses after the first
is `n − 1`.

Exclude unused imports, native engine behavior, scripted actions,
rendering and read-only measurements from Litchi solver counts.

## Interface notes

The mechanisms take SI inputs. `cuttable_sheet.ElasticSheet` takes 2-D
rest coordinates in metres, triangle indices and a predicate on rest coordinates
which identifies pinned vertices even after remeshing. Its `cut(normals, offsets)`
clips against the intersection of world-space half-spaces; `commit=False`
returns the prospective area. [SheetResponse](sheet_response.py) solves
the elastic and contact equations on CUDA in double precision. [SweptArea](swept_area.py)
computes swept and instantaneous intersections on CUDA. The scissors
controller uses them for its passive hinge torque and work budget.
An accepted cut still uses host clipping and topology assembly. Active
set and convergence decisions also synchronize with the host.
`plastic_strand.Strand` takes a material mapping,
world-space nodes and one radius per segment. Pass moving pin indices,
positions and floor elevation to `step(dt, grip_ids, grip_points, floor)`.
`surface_film.SurfaceFilm` takes grid/transport and pad parameters plus an
`initial_depth(x, y)` callback. Pass pad pose, cell normal loads in newtons
and slip velocity in m/s to its step; `water_total()` and `dirt_total()`
include both grid and pad.

## Batched execution

Follow the [solver performance requirements](../../../../../AGENTS.md#parallel-solver-performance)
and [benchmark protocol](../../../../../benchmarks/README.md) when changing these
mechanisms. Run production physics on CUDA even for a single world. Validate
the device with [cuda_device](device.py). Use CPU implementations only as
explicit references for these batched solves. Share immutable problem
data and keep mutable fields and diagnostics per world. Check precision
at the boundary between a mechanism and the engine.

- [SupportedBeam](beam.py) provides `point_load_response(tare_loads, station, device=device)`.
  It solves the fixed and unit loads once. Use `at_force(force_n)` or
  `at_depth(depth_m, unilateral=True)` for a single push-only loading nose.
  Rebuild the response if stiffness, supports, initial loads or station change.
  For [parallel loads](beam_batch.py), call `response.batch(amplitudes,
  device=device, displacement=True, offset=offset)` and `batch.step(factor)`.
  The command in each world is its amplitude times the common factor plus
  the offset. The state keeps every deflection, rotation, reaction and gauge.
- [SurfaceFilm](surface_film.py) provides `batch(num_envs, device=device)`
  on CUDA for a common grid, material and initial state. Supply [PadInputs](surface_film_batch.py)
  to `batch.step(dt, inputs, absorption=True)`. Positions and velocities are
  world-frame vectors in m and m/s, rotations are local-to-world matrices
  and normal loads are in N per pad cell. Use arrays on the same device or
  `PadInputs.from_numpy(positions, rotations, forces, velocities, device=device)`
  with shapes `[N,3]`, `[N,3,3]`, `[N,pad_cells]` and `[N,3]`.
  `validate()` checks all lanes and returns per-world maximum absolute water
  and pigment balance errors in m3 and kg. `read_environment(i)` retrieves
  one grid and its pad.

- [LinearEddyBrake](eddy_current.py) provides [batched drag](eddy_current_batch.py)
  for a sliding fin or a pendulum. Use the same Jacobian for speed and
  generalized force. The [MuJoCo Warp adapter](../cuda_mj.py) advances
  independent float32 rigid states with device-side feedback.
- [Capillary transfer](capillary_batch.py) prepares a shared volume profile
  and one initial gas and liquid state. Compose `advance` and `can_detach`
  with the task's reservoir and particle kernels. Use the same timestep,
  pressure law and bisection count as the scalar reference.

- [Pneumatic membrane](pneumatic_batch.py) converts a chamber and slack
  membrane into fixed SI parameters with `membrane_spec`. Use `gas_exchange`
  for standard volume delivered over one step and vent retention, then
  `equilibrium_volume` for a float64 target. A negative target signals that
  the upper stretch limit was reached. The controller owns response time,
  valve commands and the per-world gas inventory.
- [StrandBatch](strand_batch.py) advances independent float64 strands with
  common material and topology. Supply a reference strand, world count,
  inner timestep, floor elevation and CUDA device. Update `s.pin` and
  `s.grip` before `step()`. Each block solves one strand with up to 1023
  segments. `s.error` latches invalid positions, velocities and pin drift.
  `reset()` clears pins, restores rest lengths and retains material scales.
- [DeviceEdgeProjection](strain_batch.py) accepts an `EdgeStrainLimiter`
  and a world count. `project(q, v, dt)` expects flattened per-world Newton
  vec3 arrays in source order. The deterministic neighbor gather uses
  float64 workspace and writes float32 positions and corrected velocities.
  Set `released[e]` to one to remove the pin constraints in world e.
  This projection limits edge elongation only. Principal triangle stretch
  needs a separate constraint.

- `ParticleThermalSolver(total, dense_worlds=n, ...)` is a forward-only CUDA
  option for equal, small, contiguous clouds. Each thread gathers the
  compact exchange in stable ID order inside one world. It needs linear
  storage and quadratic work per cloud. With this option `max_neighbors` is
  checked as a capacity bound. Call `validate()` at an observation boundary
  to detect invalid state, overflow or unstable integration. Keep the
  default hash grid for large sparse clouds, explicit topology and Tape
  rollouts. See the [thermal pour demo](../../../../../demos/laboratory/thermal_partial_pour/README.md).

Keep state on the device throughout the step loop. Sample at observation
boundaries. The native GPU demo checks exercise reset and world isolation.

For thin films, the membrane response and normal air drag contribute to
one prediction of film motion. Construct `thin_film_vbd.adaptive.AdaptiveVBD` with the
task's Newton model, then call `thin_film_vbd.membrane.configure` with
the membrane and compression settings. Tiled solves support both film-only
and mixed triangle/tetrahedral models. The optional collision filter lives
in `thin_film_vbd.self_exclude`. For independent bag scenes, call
`film_model(builder, spec, num_envs, device)` after coloring. Supply the
single-film indices and motion tracks to `RecordedFilm`. It replicates the
pin records and records one trajectory per world. Sample with
`samples(world, start)` after stepping. The allocation scales with particle
count times world count times recorded frames. Signed contact indices and
device capacity both limit batch size. See the [upstream attribution and license](../../../../../demos/laboratory/trash_bag/SOURCE.md).

## Mutable voxel surfaces

[WarpRigidCut](voxel_cut.py) keeps the current surface on CUDA.
Use `device_vertices` for device queries. A new cut replaces the mesh,
so obtain a fresh view after a change. Reading `vertices`, `faces` or
`vertex_colors` materializes the corresponding host array. A topology
change invalidates all three. Rigid piece motion invalidates positions
while preserving faces and material colours. Use the material-frame labels
from [voxel components](voxel_components.py) to split a disconnected body.

[VoxelSweeps](voxel_cut.py) shares a single undeformed float32 field
across independent material volumes. Pass CUDA vec3 samples shaped
`(worlds, 2, points)` to `advance`. Each row supplies the previous and
current polylines in material coordinates. `combined` is a direct input
to `VoxelComponents.compute`. A nonzero final status column freezes the
affected row until `reset`. Check it before accepting a trajectory.
The two mutable float32 grids cost eight bytes per cell per world.
For deformable bodies, pass `points=` with one current CUDA vec3 per
world and material index, in the same frame as the blade. These samples
must be finite and retain their material indices as they move. Distances
then record sweep history in material order. For example, the dough
lattice uses this field to disable links and computes components over
the surviving graph. Only grid-indexed fields use six-face connectivity.

The single-mesh wrapper accepts two rows with
`apply_device_polyline_sweep` and reads the surface update decision once
per sweep. The batched fields do not build independent rigid colliders.

[MovingStock](moving_stock.py) tracks a pair of moving, re-cuttable stocks
per environment. Supply one common rest grid with a negative exterior halo,
placements shaped `(2, 3)` or `(worlds, 2, 3)`, SI material parameters and
one toughness multiplier per initial solid sample. The tool arrays contain
two transforms per world.
The first tool provides the cutting edge along local Y and advances along
negative Z. Call `carve` before material contact substeps and `relabel` after
them. [Stock contact](stock_contact.py) provides surface projection,
component interpolation, reaction accumulation, strain and rigid integration.
Count these contact stages with the cutting and fracture update that
advances the stock. Evaluate any additional interface law separately.
Tasks specify their own supports, tools and friction or adhesion laws.

Each fragment measures its own line sweep in material coordinates using the
same `sweep_distance` as `VoxelSweeps`. Only the owning fragment can change
a sample. [Topology](stock_topology.py) queues changed volumes on CUDA and
reuses a bounded `VoxelComponents` workspace across those volumes. The
persistent field and owner grids use eight bytes per grid cell per stock.
Anchor, distance and surface-index storage add twelve bytes per initial
solid sample. The contact list grows monotonically as the cut exposes new
material. There are ten rigid slots per stock. Inspect `v.flags[:, 1]` for
faults, including capacity overflow. The integrator supports three normal
strain modes per piece and cannot model unrestricted internal deformation.
Run `python -m benchmarks.check_moving_stock --num-envs 4096` on CUDA to
check independent cutting, ownership, mass, work and reset at scale.

## Contact-driven batches

[Shallow water transport](shallow_water.py) uses square cells and sealed
sides. Set the dynamic bed, liquid depth and effective acceleration on
the selected device before calling `step(pool, dt)`. The caller handles
inflow, overflow and reaction forces. Check `pool.invalid` for a violated
wave-speed limit or invalid depth. Reset clears all dynamic fields.
See [ingredient rinsing](../../../../../demos/food/ingredient_rinsing/README.md)
for an example with moving food and a ballistic jet.

[Slender jet transport](slender_jet.py) advances material sections with
`advect`. A scene that only calls `emit` to fill the per-world ring and
implements its own flight model shares storage alone. Check the overflow
flag and volume balance before accepting a run.

[Fiber traction](fiber_batch.py) evaluates axial spring and damping forces.
`tensile_bond` combines the previous damage with the opening response
from [`_damage_value`](fracture_shell.py). The caller supplies relative
velocity and applies equal and opposite forces at the endpoints.

[HandSequence](../cuda_hand.py) supplies calibrated hand commands,
stage timing and normal contact forces to the CUDA scenes. It reuses
the preceding post-integration forward solve when only controls or
wrenches change. Damping updates refresh velocity terms and weld
changes trigger a full step. This optimization assumes that the
scene does not edit position or velocity between calls. See the
[benchmark protocol](../../../../../benchmarks/README.md) for
isolation, reset, full-episode and recording checks.

The [fracture shell](fracture_shell.py) runs colored XPBD passes on
one row per CUDA world. The public particle arrays retain a flat view
of world zero. Use `world_view(i)` for observations and the world-major
arrays in `worlds` for device control. The banana task records live
edge failure and flap motion before applying its original verification
criteria to each world.

The bilinear damage law in the same module also works outside the shell.
`cohesive_damage` evaluates scalar or array openings in NumPy. Warp kernels
call `_damage_value`. Both map opening and two thresholds to the same
damage fraction. Check the two paths at onset, between thresholds and at
failure. The caller maintains any irreversible damage history.


## Shared workcell interfaces

Use [Sharpa Wave](../../robot/sharpa_wave.py) for paired Panda arm assembly,
contact geometry, bar grasp targets and setup IK. The
[control kernels](../../robot/sharpa_control.py) consume per-world targets,
bias and torque limits on CUDA. [Panda contact](../../robot/panda_contact.py)
also defines `thread_joint`, a passive hinge and slide equality for an
engaged thread. The socket detent and driver contact belong to their tasks.

[MuJoCo Warp setup](../cuda_mj.py) provides `ImplicitData` for implicitfast
models with absent effective-metric buffers and `DryData` for models that
only lack the fluid block. Use `reduction_levels` when sibling links must
accumulate into a parent in a consistent order. This does not impose a
total ordering on other contact or force reductions.

[Connectivity](voxel_components.py) exposes `union_edge` and
`component_labels` to consumers with their own edge lists. Use -1 for
inactive nodes and -2 for active roots. Only merge live nodes within the
same world. [Surface film](surface_film_batch.py) exports `face_flux` for
the donor-cell transport and thickness gradient used by cold melt films.
