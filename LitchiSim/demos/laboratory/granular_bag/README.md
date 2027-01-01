# Granular bag filling

Grains are poured into a canvas bag before the bag is lifted and shaken.

## Implementation

[`run.py`](run.py) launches [`resimulate.py`](resimulate.py): Newton 1.9 MPM
owns the fill, VBD owns the dynamic cloth, and proxy coupling transfers loads
between them. The solver, grain contacts and wall reactions live in
[`mpm_vbd.py`](mpm_vbd.py), [`grain_contacts.py`](grain_contacts.py) and
[`wall_projection.py`](wall_projection.py). [`physics.py`](physics.py) contains
shared task parameters, snapshots, grip kernels and rim construction helpers.

OVRTX renders the newly solved state directly as time-sampled USD. Portable
initial geometry, UVs, materials, camera calibration and soybean display meshes
are loaded from `data/runtime/granular_bag/`; Blender is not required.

The native episode retains the separate baked canvas and hem maps and the
calibrated `camera_source`. For the default film, [counter.py](counter.py)
composes the packing bench, window and work lights, and five views in
`bundle/packing.usdc` and `bundle/lights.usda`. [surfaces.py](surfaces.py)
generates maps under `bundle/counter_maps/`. The weave and stitches use fixed
reference-surface UVs. Bean colour varies by prototype with the original
skin and hilum. These layers do not change the recorded motion.
The pads, arms and saddles follow the recorded jaw positions even after a
grip fails. The lift carriages and rails follow their vertical displacement.

## Solver scope

[Grain contacts](grain_contacts.py) update finite-radius particle velocities from
position, mass, radius, stiffness and damping. Check a pair collision and free
motion with no contacts. The [wall projection](wall_projection.py) is a candidate
for two-way coupling. Separate its mesh-dependent corrections from the impulse
returned to a moving wall before counting it independently.

The opt-in [training batch](training.py) reuses the configured canvas
mass, grain dose, emitter geometry and grip friction. Its
[discrete grains and suspended panels](training_dynamics.py) form a
reduced model of this task. The normal force follows the same unilateral
contact law. The large-row variant reuses the demo's spatial hash.
Training and rendering have separate integration paths. The default
Newton workflow and its checks are unchanged.

## CUDA training batch

Run from the project root with CUDA PyTorch and Warp installed.

```python
from demos.laboratory.granular_bag.training import TrainingBatch

batch = TrainingBatch(num_envs=64, device="cuda:0", seed=0)
try:
    batch.reset(None)
    obs = batch.observe()
    for _ in range(batch.horizon):
        reward, success, failure = batch.step(batch.nominal_actions())
        obs = batch.observe()
finally:
    batch.close()
```

A policy step spans 1/30 s. The horizon is 480 steps. The example
continues to the end to check settling. A trainer should track timeouts
and call `reset(mask)` with a CUDA boolean vector of length N for the
finished worlds before reading the next observation. There is no internal
reset. Only the nominal controller reads a per-world step index. It
samples the lift and shake from [motion.py](motion.py) and opens the
hopper during the fill. A proportional velocity correction tracks the
measured carriage position on both axes with gain 5/s and a 0.1 mm
deadband. It operates only in `nominal_actions()`, including when used
as a residual reference. The commanded speeds stay within their limits.
Direct actions bypass this controller. Replace its output with any normalized CUDA
float32 action tensor of shape (N, 5).

| Action index | Meaning for inputs from −1 to +1 |
| --- | --- |
| 0, 1 | Independent left and right pad targets from 0 to 40 N, with 35 ms pressure response |
| 2 | Closed through full flow, up to 0.2016 kg/s |
| 3 | Vertical carriage speed from −0.25 to +0.25 m/s |
| 4 | Lateral carriage speed from −0.75 to +0.75 m/s |

The lift stroke is 0 to 125 mm. Lateral travel is ±120 mm. A metering
slot must fill before admission. Each request checks the moving panels
and existing grains at the next seeded outlet. A blocked request waits
at the head of the queue. Closing the valve pauses the meter. Spilled
grains continue moving and retain their mass.

`observe()` returns a CUDA float32 tensor of shape (N, 28). Body coordinates
are horizontal x, y and the heights of the left and right bottom edges.

| Indices | Observations |
| --- | --- |
| 0–3 | Jaw x, lift, lateral and vertical speeds divided by 0.12 m, 0.1 m, 0.75 m/s and 0.25 m/s |
| 4–7 | Body x relative to the jaw divided by width, y divided by depth, and both bottom displacements divided by 0.1 m |
| 8–11 | Four body velocities in m/s |
| 12–15 | Transverse pad loads divided by 10 N and two held flags |
| 16–19 | Emitted, inside and spilled-to-ground fractions of the dose, then an outlet blockage flag |
| 20–23 | Mean grain x relative to the bag divided by width, mean height above the floor divided by bag height, downward reaction divided by 10 N and normalized loaded travel |
| 24–27 | Two pad compressions divided by 40 N, meter fraction and inside grains' mean lateral speed in m/s |

`step()` returns a float32 reward and two boolean flags per world. The
reward is the change in a potential of 6 times the retained fraction,
8 times that fraction times normalized lift, and 4 times normalized
loaded travel, plus up to 2 for centering and settling. The last term
multiplies retained fraction, normalized lift and normalized travel by
`2 / (1 + abs(x)/0.012 + norm(body_speed)/0.035 + abs(grain_vx)/0.03)`
in SI units. Moving away again forfeits the corresponding credit.
The reward charges for pressure squared and blocked flow.
Lift saturates at a 75 mm rise of the lower edge. Loaded travel integrates
the absolute lateral velocity of the grain center of mass at policy
cadence with the full dose inside and the floor raised. It saturates at
0.4 m. Success requires both targets, all grains retained, both grips
held, the body centered within 12 mm and low body and grain speeds.
Ground spill or grip loss fails the task and sets the potential to −2.

### Training physics and limits

The regular discrete element method (DEM) batch uses 84 spherical parcels of 9.6 g, each carrying the
mass and solid volume of 64 native material points. Six lanes feed
these larger parcels. Use `native_grains=True` to check resolution at
5,376 spheres and 24 lanes. Both represent the same 0.8064 kg dose.
The seed offsets the original inlet jitter and birth velocities.
The regular path uses 64 symplectic substeps per action and scans
each world's short row in fixed order. The fine path uses 128 substeps
and one linked hash table per world. Storage scales linearly with world
and grain count. Neither path stores a rollout or a pair matrix.

Two half-panel masses share horizontal motion and have independent
vertical support, shear compliance and ground contact. Interpolating
their heights tilts the open floor. Every wall contact uses the local
panel velocity and returns the opposite force with the same interpolation
weights. Each suspended panel carries tension only when extended. Its
elastic force in newtons is `140 e + 600000 e³` for extension `e` in meters,
with 5 N s/m axial damping. These approximate stiffnesses model the
change from a loose to a taut panel. Lateral shear at the elevated grip
also loads the two bottom edges through a force couple. Coulomb friction
limits the transverse traction at each grip. Overload releases that side
until reset. The other grip then feels the redistributed weight.

This approximation omits cloth folds, local rim deformation, MPM strain
history and grain spin. Spheres preserve solid volume and include direct
impact damping. Peak grip forces, packing and mixing can differ from the
Newton reference. Use the default workflow for cloth and material
evaluation. Run `python -m benchmarks.check_granular_training --device cuda:0`
for matched controls, mass and impulse checks, isolation and masked replay.
The native inlet test remains `python -m benchmarks.check_granular_feed`.

## Reproduce

### Simulate

Use the locked Newton 1.9.0 / Warp 1.20.1 environment. From the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets granular-bag --fetch
uv run --locked litchisim run granular-bag --headless --out outputs/granular_bag/physics_001
```

### Render with OVRTX

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render granular-bag \
  --out outputs/granular_bag/run_001 --render-width 1920
```

The full 16 s simulation exports `bundle/episode.usdc` and renders
`render/demo.mp4`. The example above uses 1920×1080. The CLI defaults remain
1280×720 and 128 samples. The film uses spatial denoising.
`--end-s` shortens the run on a recording-frame boundary.
`--no-export` runs physics without visual assets; `--no-render` exports USD
without RGB rendering. `--render-python` selects a separate OVRTX interpreter,
and `--render-device` selects a render GPU. Use a fresh output directory.

The soybean display uses 32 fixed mesh orientations, UV-mapped skin and a
roughness map. Subsequent orientation follows the native MPM material frame.
Display dimensions are independent of the MPM quadrature radius. `--config`
overrides `config_mpm_vbd.yaml`; `--kernel-cache-dir` can reuse a task-local
compilation cache. See [OVRTX setup](../../../README.md#render-a-demo)
and [asset management](../../../data/README.md#fetch-and-verify-a-pack).

The demo follows Newton's
[VBD–MPM example](https://github.com/newton-physics/newton/blob/v1.7.0/newton/examples/multiphysics/example_vbd_mpm_coupled_solver.py):

- VBD advances the cloth. MPM advances the fill. Each grip initially holds
  a small patch. [Support reactions](support.py) follow the cloth momentum
  change after subtracting gravity and the previous fill reaction. The force
  and its moment about the jaw midpoint determine the transverse load on
  each pad. The estimate assumes a suspended bag, neglects torsion about
  the span and excludes support by the ground. The remaining grip carries
  the whole transverse load after one side slips free.
  The default normal force of 40 N per pad and friction coefficient of 0.65
  give each patch a transverse load limit of 26 N. Both are model assumptions.
  Lowering the compression tests loss of support during shaking.
- Supply `step(grip_normal_n=force)` with two CUDA float32 normal loads in
  newtons to change left and right compression. The loads persist. A jaw
  opens at zero or loses its hold above its Coulomb limit. The solver restores
  the released mass in the parent, cloth and scaled proxy views. A released
  patch remains free. Render exports store the jaw centres separately.
- The open bag surface, with inward collider winding, is registered with MPM
  through `collider_particle_ids`. No artificial mouth cap is added.
- `SolverCoupledProxy` performs lagged relaxation passes, harvesting native
  collider impulses into cloth-vertex feedback forces. Collider proxy vertices
  are excluded from MPM material volume and constitutive updates.
- Native MPM owns bulk/bag contact, using the particle-based `pic27` collider
  basis on the 8 mm velocity grid. The 6 mm margin and 3.4 mm projection
  radius both measure distance from a grain centre to the bag mesh. Newton
  1.9 already accounts for the 2.5 mm particle radius in PIC, so the default
  mesh offset is 3.5 mm. The offset is clamped at zero for smaller margins.
  Grid-based contacts use the configured margin directly.
- After grain microsteps, Newton's native `project_outside_collider` operation
  repairs any remaining wall penetration and applies its Coulomb velocity
  response. It operates only on material flags, leaving cloth/proxy positions
  untouched. The wall radius is 3.4 mm, conservatively enclosing the displayed
  beans. The collider mesh uses the accepted cloth end pose, so this operation
  uses zero additional pose extrapolation time.
  The actual grain velocity impulse receives an equal and opposite reaction,
  distributed to cloth vertices with Newton's mesh barycentric convention and
  applied during the next VBD step. Position repair is never divided by time
  to invent an extra impulse. Diagnostics sum these distinct velocity impulses
  with the native proxy feedback; they do not count either reaction twice.
  `coupling.grain_wall_projection: false` disables this operation.
- Finite-radius **grain/grain normal contacts** supplement the continuum MPM
  model. Starting from each step's input positions and accepted MPM velocities,
  four symplectic microsteps replace native PIC advection. Central repulsive
  spring/damper forces separate overlapping spherical proxies; pair forces are
  equal and opposite, with no tensile attraction. This is an explicit hybrid
  extension of the demo, not a feature supplied by Newton's official example.
  It preserves MPM material history and native bag feedback. No random motion,
  artificial lid, or duplicate grain/wall feedback is added. Wall position
  repair and velocity-impulse feedback are explicitly described above.
  The proxy radius is 2.7 mm, stiffness 100 N/m, and damping 0.01 N s/m. The
  integrator rejects contact parameters outside its timestep stability bound.
  Setting `coupling.grain_contact_ke_n_m: 0` restores native MPM advection.
  These spherical contact proxies approximate the ellipsoid display shapes;
  they add neither tangential grain contacts nor independent rolling torques.
- The demo adapter also transfers all five MPM history arrays between the
  parent state and MPM entry. Newton 1.7 core-state distribution/reconciliation
  omits these custom arrays. Elastic strain, plastic history, APIC gradients,
  stress and particle frames must persist across time steps. Each proxy
  relaxation pass restarts from the same parent input history; only the final
  pass is committed. This transfer requires the checked full-domain identity
  particle mapping and does not modify the native material solve.
- Births initialize the new points' five history arrays in both parent state
  buffers, enable only emitted material points, and refresh native MPM masks.
  Inactive native quadrature rows can have zero history after stepping; they
  must not be reused as the constitutive initial condition for a new birth.
  [`inlet.py`](inlet.py) prepares the prescribed grips and outlet schedule at
  setup. During a scheduled step, CUDA checks the moving cloth and occupied
  points, resolves simultaneous arrivals in order and updates masks and
  material volume in place. Blocked points remain pending until the end of
  the filling interval. Manual feed queries and snapshots are explicit
  observation boundaries.

With `coupling.capture_coupled_step`, the fixed-capacity parent solver,
cloth collision and MPM work are captured for each of the two state-buffer
bindings. Capturing each binding on first use keeps Newton's compliance
check on the device from the first step. Finite grain contacts use
preallocated cell tables inside the same graph. Outlet admission and wall
projection run on CUDA outside the graph. When outer capture is disabled, `coupling.vbd_cuda_graphs` can capture
only the cloth iterations. Do not nest graph launches. The native sparse-grid
status is checked at each snapshot. The profile represents one physical bag
per coupled domain.

VBD self-contact queries only the verified cloth prefix for vertex/triangle
pairs. The detector uses a Newton model view over the same buffers. This
avoids an exclusion list containing every face for each material point. Newton
1.7 entry views retain unowned particle indices with zero mass, so admitting
those points to VBD detection would create kinematic obstacles and duplicate
the fill/wall contacts owned by MPM. Cloth/cloth self-contact remains enabled.
The `coupling.vbd_detection_gap_m` default is 4 mm. This is detection slack,
not physical cloth thickness: it gives VBD's conservative displacement bounds
enough room to transmit grip motion and relax the stiff fabric. The contact
interaction distance remains half the configured cloth thickness. Too little
slack can stall the body while driven grips stretch its neck.
`coupling.vbd_collision_iterations` refreshes cloth self-contact every 16 VBD
iterations, allowing the conservative trajectory references to advance while
the stiff fabric relaxes. Zero selects the native pre/post-initialization
schedule, which can converge poorly under the full moving load.

The MPM configuration uses a stiff canvas body and a 24 mm reinforced hem.
Finite elastic springs connect the first three neighbors along the mouth ring,
with rest lengths taken from the original mesh. Together with hem bending,
these local stitches resist folding without fixing free rim vertices or
closing the opening. `rim_spring_ke` and `rim_spring_kd` control their stiffness
and damping; zero stiffness disables them. Spring
connections also refine VBD vertex colors because Newton 1.7's cloth coloring
does not include springs. The material settings are visual demo parameters,
not a calibrated fabric model.

`coupling` configures grid pitch, material stiffness, MPM iterations, proxy
iterations, relaxation, virtual mass, collider margin and grain/wall friction.
`coupling.grain_wall_friction` controls MPM contact against the bag independently
of `physics.cloth_friction`, which controls VBD cloth contacts. The provided
configuration uses grain/wall friction 0.15 and internal material friction 0.2
for a frictional fill. The inlet has 24 lanes at 10 mm spacing within each
outlet, a 0.65 m/s downward birth velocity, and a seeded balanced lateral
velocity spread of scale 0.06 m/s. The lateral spread acts only at birth;
zero disables the lateral birth spread. The MPM grip drive uses a 3 Hz horizontal shake;
friction changes alone do not ensure visible internal rearrangement. Assess
material motion after removing the best-fit rigid translation and rotation. Both coefficients are
visual demo choices, not measured soybean properties. Zero yield stress and
zero tensile yield ratio keep the fill cohesionless. Reducing wall friction
does not soften the fabric or remove the normal load transferred to it. `physics.radius_m`
is the half-width of each cuboid material volume: mass is
`density * (2*radius_m)**3`. These are continuum sampling points, not rigid
soybeans or a discrete-element model. Replay glyphs follow the polar rotation
of Newton's advected material frames. These display frames do not introduce
independent grain torques or rolling contacts. Quaternion keys use continuous
hemispheres to avoid interpolation through opposite representations.
The default 8 mm grid uses 5376 material points at a 5 mm reference sample
spacing (roughly four samples per cell in uniform bulk). Their total reference
volume is 672 ml and their mass is 0.8064 kg. Keep sample density and grid pitch
consistent: refining the grid without adding quadrature points can allow
severe point clustering; elastic stiffness does not repair this defect.
`motion.emitter_lanes_per_outlet` and `emitter_lane_spacing_m` subdivide each
of the six original outlets. The MPM configuration uses 2x2 lanes per outlet
to maintain mass throughput with smaller material volumes. The default
single-lane mode uses the original six-outlet emission schedule. The material has zero
hardening, so its hardening/softening accumulation rates are explicitly zero:
`Jp` does not affect this yield law and unused exponential accumulation can
overflow in freely dilating regions. Elastic strain, stress and APIC history
still evolve normally.
The thin cloth vertices need a larger proxy inertia than the solid cube in
the upstream example; the provided mass scale and underrelaxation account for
this mass contrast without changing the cloth's physical mass.
The bag's signed-distance collider is one-sided toward its interior; exterior
impacts and folded-surface contact quality require scene validation. The
grid contact is resolution dependent and does not imply exact contact
convergence. No artificial mouth cap or geometric containment clamp is applied.

Outputs include `simulation.npz`, `config.yaml`, `metadata.json`, and
`coupling.npz` with relaxed cloth feedback in newtons sampled at recording
frames. Direct export writes `bundle/episode.usdc`; default RGB output is
`render/demo.mp4`, with representative PNGs and renderer metadata. The portable
scene pack supplies the workcell appearance and initial geometry.

To render an already exported simulation without running physics again:

```python
from pathlib import Path
from demos.laboratory.granular_bag.counter import presentation
from litchisim.render.ovrtx.stage import render_usd

episode = Path("outputs/granular_bag/run_001/bundle/episode.usdc")
shot, settings = presentation(episode)
render_usd(shot, Path("outputs/granular_bag/rerender_001"),
           start=0, end=480, fps=30, resolution=(1920, 1080), samples=128,
           **settings)
```

Use the exported episode's actual final frame for `end`; the `python` keyword
selects a separate OVRTX worker interpreter. For a source-camera comparison,
pass `episode` directly with `camera_name="camera_source"` and omit `**settings`.
