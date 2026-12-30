# Lychee peeling

The lower hand supports the lychee while the upper thumb and index finger
squeeze its shoulders. The fingers relax before the upper hand lifts away.
The lips of the crack can come back together as the fruit unloads. Any
neighbouring pair of rind elements can separate under load. Cracks may
branch, join or stop, and the pieces can have different sizes. The gallery
film predates this change and uses the single-suture model described below.

## Implementation

- `squeeze.py` is the scene: the planned hands, the solved fruit, viewers and checks.
- `hands.py` solves both hands' grips on the fruit (thumbs on the robot's side,
  index and middle fingers behind) with the arms. The fingers squeeze with both
  wrists still. It uses the shared dual FR3 + Sharpa Wave
  assembly and its Newton kinematics.
- `rupture_mesh.py` builds the 1.24 mm rind as a closed surface of triangular
  prisms, each made of three tetrahedra. It also builds the flesh and stone.
- `rupture.py` steps both on Newton's VBD solver.
- `sensors.py` turns the solver's contact forces into what the fingertips feel:
  each finger's force and each pad's optical tactile image.

The grip, finger movement, wrist motion and material overrides are in
[`configs/lychee.yaml`](../../../configs/lychee.yaml). Other parameters take
their defaults from `rupture.Parameters`. The earlier scanned shell model
is available as [`layered_scene`](#scanned-layered-rind-in-the-robot-scene).

## Solver scope

Newton's VBD solver, through the shared
[adaptive wrapper](../../../src/litchisim/engine/backend/custom/thin_film_vbd/adaptive.py),
supplies elasticity, contact, friction and time stepping. The scene adds the tear.
These forces act on the fruit, and no others:

- Elasticity and viscosity of the rind, the flesh and the stone (neo-Hookean
  tetrahedra). Squeezing the flesh loads the rind from inside.
- Both endpoints of each shared wall carry cohesive ties at the outer and
  inner surfaces. Each tie represents a quarter of the wall area. At every
  substep, the solver averages the endpoint displacements along each skin
  and projects them onto the current wall normal. The smaller of the two
  normal openings, clamped to zero, drives damage. This approximation
  requires tension through the wall to break all four ties together.
  Bending that leaves one skin closed cannot initiate a through crack.
  The default `shear_weight` is zero. A positive value also counts mean
  tangential slip in quadrature while both skins open.
- Damage tracks the largest opening so far. Softening starts at
  `rind_strength_pa / rind_stiffness_pa_m` and ends at
  `2 * rind_energy_j_m2 / rind_strength_pa`. Once broken, ties stay broken
  even if the lips close. The strength and toughness are uniform throughout
  the rind. The yellow stripe on the skin has no mechanical role.
- Weaker bonds join the flesh to the inner skin, with stronger attachment
  around the stem. Incident prisms share each flesh vertex's bonded area.
- Contact and Coulomb friction of the hands' whole collision meshes on the fruit,
  and of rind and flesh on each other. Nothing is attached to a finger.
- Gravity.

The hands follow a kinematic plan. Fracture is discrete. The path is limited
to inter-prism walls, and changing `fruit.mesh.seed` or the mesh resolution can
change the result. A failed wall spans the rind thickness. This model omits
sub-element cuts, partial-depth cracks within a wall and juice.

Before the shot (`motion.preroll_s`) both hands close on the fruit while drag
limits its motion. The drag is gone and the full weight is on before time zero.

`grip.tilt_deg` rotates the grip around the thumb-to-index axis. At 0° the
hands face each other across the fruit. At 90° the right hand is above the
left. Pad targets and wrist motions follow the grip frame. The fruit stays
upright and gravity is unchanged. The upper fingers press farther inward
than the supporting fingers. The region between the upper pads can stretch
and open, with the same fracture law everywhere on the rind. The pad offsets
in `motion.lifts` are kinematic targets relative to the resting skin. They
do not specify a force or the indentation of the moving fruit. Turning a
loaded wrist can continue to tear the rind near a pad, so the upper fingers
return to a light grip and open before the wrist translates.

### Material data and limits

[Chen et al. (2011), sections 1.2–1.4 and 2.2](https://nygcxb.ijournals.cn/nygcxb/article/pdf/20111267#page=2)
tested fresh Feizixiao lychees. The demo uses their rind specimen thickness,
flesh compression modulus (0.45 MPa) and transverse stone modulus (5.86 MPa).
Their two rind tensile moduli average 5.02 MPa. To use that reference with
the current grip, pass `--set rupture.rind_young_pa=5020000`.

The default models a firmer rind. The effective modulus (12 MPa) and fracture
energy (22 J/m²) are simulation choices to reduce indentation and crack
branching under the rigid fingertips. Both need experimental calibration.
Each tissue is isotropic here. The rind and flesh Poisson ratios follow the
paper's model. The stone shares the flesh Poisson ratio in this solver.
[The rubber roller experiment on Thieu fruit](https://www.mdpi.com/2624-7402/1/4/40)
provides an estimate for pad friction (0.90).

The simulated fruit is 34 mm wide. Its size, contact geometry and squeeze rate
differ from the plate tests. Compare the crack direction and the opening during
the squeeze separately from any tears during release. Whole-fruit plate
loads and tangential peeling force have different loading conditions from a
fingertip. Cohesive strength and fracture energy are effective model parameters
that still require calibration. The solver has no prescribed initiation point,
time or crack path.

## Reproduce

### Simulate

From the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets lychee --fetch
uv run --locked litchisim run lychee --frontend headless
```

Use `--duration 1` for a short solve. The report includes the number of
interfaces, first failure time and rest position in fruit coordinates,
the total length of broken edges in the undeformed mesh, and peak finger
force and overlap. The distance to each initial side is a diagnostic only.
See [asset management](../../../data/README.md#fetch-and-verify-a-pack)
for selective downloads and checksum verification.

#### Batch the squeeze

The squeeze requires CUDA. This runs the normal squeeze and a hold-only
control together with the same fruit and grasp.

```bash
uv run --locked litchisim run lychee --frontend headless \
  --set sim.num_envs=2 --set 'sim.squeeze_scale=[1.0, 0.0]'
```

`sim.squeeze_scale` accepts a single fraction or one per world. For the
default grip, positive fractions interpolate the brace and squeeze joint
targets from the hold posture. They keep the release and lift. Zero stops
the finger plan at hold and keeps the wrists still. The solver uses the
collision meshes from forward kinematics of each distinct plan.

`sim.worlds_per_batch` bounds the number of concurrent Newton worlds.
Larger batches replay the same CUDA graph in groups to stay within the
mesh query index range. The groups reuse collision workspace. Each world
retains its own positions, velocity, previous velocity for the adaptive
guess, clock, opening, damage, break times and load statistics. The hands
and all contacts are recomputed each substep. A contact buffer overflow
invalidates the affected group. `rupture.soft_contacts_per_world` sizes
the shared pool of hand contact records per concurrent world.

The viewer, film and tactile recording follow world zero. The original
single-world report fields remain available. For multiple worlds
`Squeeze.verify()` also returns a `worlds` list in input order.
`Squeeze.report(world)`, `Squeeze.fracture_record(world)` and
`Rupture.loads(world)` are explicit observations. The peak force and
overlap include every twelfth frame from the start of pre-roll.
`Squeeze.reset()` restores all worlds before pre-roll. Repeat the
runner's warmup after a reset. Pass a world index to reset just that
world. Other worlds continue as it takes the fruit again.

#### Check the load path

Run `python -m benchmarks.check_lychee_squeeze` to advance the complete
controller with a full squeeze and an unloaded hold side by side. Add
`--width 1` to exercise collision workspace reuse. The regression checks
loaded fracture, the hold and reset isolation separately from the scene's
numerical and penetration checks. It does not require a fixed crack count.

Keep the mesh and material fixed and rotate the fruit inside the same grip.
Compare `first_tear_rest_m` and the broken edges in fruit coordinates. For a
control, hold the fruit with both hands and skip the squeeze and release.
The control should have no fractured walls.

```bash
uv run --locked litchisim run lychee --frontend headless --set fruit.yaw_deg=55
uv run --locked litchisim run lychee --frontend headless --duration 2.0 \
  --set 'motion.fingers.left=[away, [-0.75, -0.3, hold]]' \
  --set 'motion.fingers.right=[away, [-0.75, -0.3, hold]]' \
  --set 'motion.moves.right=[]'
```

To isolate squeezing, end the default run at 1.9 s. The upper fingers begin
to relax at 1.93 s and the wrist starts lifting at 3.42 s. For a longer
hold at full squeeze, remove the release and wrist motion.

```bash
uv run --locked litchisim run lychee --frontend headless --duration 1.9
uv run --locked litchisim run lychee --frontend headless --duration 4.4 \
  --set 'motion.fingers.right=[away, [-0.75, -0.3, hold], [0.25, 1.75, squeeze]]' \
  --set 'motion.moves.right=[]'
```

To run the legacy mesh with the current motion and materials, replace the
mesh settings as a group. The two halves can separate only along the generated
suture.

```bash
uv run --locked litchisim run lychee --frontend headless \
  --set 'fruit.mesh={thickness_m: 0.001, gap_m: 0.0004, fine_m: 0.0006, coarse_m: 0.0009, flesh_m: 0.0012, wander_m: 0.00045, seed: 3}'
```

### Film with OVRTX

Use the [OVRTX environment](../../../README.md#render-a-demo), then run:

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render lychee \
  --out outputs/lychee/film_001
```

The command solves the task once (`record/record.npz`), replays that record in a
summer kitchen and writes `render/final.mp4` (the whole task) and
`render/cell.mp4` (a looping cut). The record holds the rind's outer and
inner nodes, the flesh's surface and the robot's joints 240 times per second.
`rind_interface_nodes[edge, endpoint, side]` identifies the paired outer
columns. `rind_break_s[edge, layer, endpoint]` gives the substep failure time
in seconds relative to the shot. Unbroken ties have time `+inf`.
`replay.Episode` lists the fields. Finished frames stay in `frames/`, so the same
command resumes an interrupted render. `--record PATH` films an existing record,
and `--shot crack:0:30` renders part of a shot. Shots, lenses and cuts are in
`configs/lychee.yaml` under `render.film`.

`skin.py` grows the tubercles, the colours and the flesh's veins on a sphere.
`display_surface.py` follows the recorded separations and opens the fine
surface only at failed walls, using their recorded break times. Legacy records
use the older gap-based reconstruction. `replay.py` writes robot, rind and flesh as
time-sampled USD inside the set of `kitchen.py`, and `film.py` averages the
shutter, grades and cuts.

What is solved and what is dressing:

- Robot joints, rind motion, the crack and the flesh come from the record, at
  real size. The crack's growth plays at one fifth speed in the default close-up.
  Real-time shots average the four recorded samples under a 180-degree shutter.
  The last close-up averages ten moments there, on straight lines between those
  samples, so the departing hand blurs smoothly.
- Each display vertex follows a smooth blend of the solver triangles near it on
  its side of the crack: the skin follows the outer nodes, the membrane the
  inner ones. The crack line wanders inside the triangles beside it, so the mesh
  does not show.
- The tubercles stand up to 0.9 mm above the solved outer surface, which is
  smooth, so those under a fingertip sink into its rubber pad. The white fringe
  of the lips is drawn and grows with the solved gap. When torn lips come
  back into contact, the display smooths over small overlaps.
- The flesh follows its solved surface; the drawn hollows, ribs and crinkles lie
  up to 0.3 mm below it. The stone that shades it from inside, the wetness and the
  colour are drawn too. No juice is simulated or drawn.
- In the close-ups a soft light shines on the flesh alone, and the grade darkens
  the white thumbs by about half a stop.
- The kitchen, the other fruit, the cloth and the glass never touch the robot or
  the solved fruit.

### Fingertip sensors

The same command also writes `render/sensors.mp4`: the cut `render.film.sensors`
beside what the thumb, index and middle fingertips of both hands feel, frame by
frame. The graphs give the force on each finger's links, averaged over 1/30 s;
the tiles show each pad from inside the fingertip, where the Sharpa Wave has its
camera, with the fingertip up.

- `record.py` keeps every contact force the solver applied in the last substep of
  each recorded frame (`Rupture.hand_contacts`), where it applied it, and the poses
  of the hands' collision meshes. Vertex, edge and face contacts contribute
  when the VBD solver enables their force. Recording and replay apply the same
  mesh contact filter before summing forces on the finger links.
- `python -m demos.food.lychee.record OLD/record.npz --out NEW/record.npz` adds
  them to a record made before they were kept, by the same contact law at the
  recorded positions and the solve's own clock, which adds substeps in float32 and
  runs about 1 ms ahead of `frame / fps` by the end. Friction takes each substep
  to make an equal share of the frame's motion. In the original single-suture test, compared with the
  recorded forces, each finger's force differs by a median 2% until the halves part (4 s)
  and 4% after.
- `sensors.py` spreads the contacts over each pad's taxel grid with the shared
  `MPMTactileSensor` and the Sharpa Wave preset. The solve's rind is smooth at the
  scale of the tubercles, so the film's relief (`skin.py`) carries each pad's
  pressure on the tubercle tips under it, keeping the local load. The pads are
  rigid in the solve: the gel's indentation is the preset's stiffness under that
  pressure and does not act back on the fruit. The gel's three coloured lights and
  its markers, which move with the pad's sideways load, are drawn in the common
  layout of camera-based tactile sensors, not traced optically.

## Layered scanned-rind FEM experiment

`layered_scan` is a separate bounded mechanics fixture for developing a
continuous hard shell with geometric tubercles. It uses Oliver Harries's
[Food Lychee 01](https://polyhaven.com/a/food_lychee_01) scan under CC0,
retains source UV/material maps for offline rendering, and does not fit
the scan to a convex hull. Prepare the optional scan in the local artwork directory.

```bash
.venv/bin/python -m demos.food.lychee.prepare_layered_scan --cache-dir data/runtime/local/lychee/food_lychee_01 --download
.venv/bin/python -m demos.food.lychee.layered_scan --asset-dir data/runtime/local/lychee/food_lychee_01 --output outputs/lychee-scan/indent --mode indent
.venv/bin/python -m demos.food.lychee.layered_scan --asset-dir data/runtime/local/lychee/food_lychee_01 --output outputs/lychee-scan/pull --mode pull
```

Preparation verifies published asset checksums, chooses the largest connected
surface, fills only small holes supported by Trimesh's `fill_holes`, and
asserts zero vertex movement. It records provenance and repair hashes.
Simulation downloads nothing. CUDA and the repository's Trimesh/ray-query
dependencies are required. `--subdivisions` controls the radial physical
surface resolution; outputs report distances from the source geometry.
Radial sampling retains resolved concavities and protrusions but removes
reentrant undercuts. Homothetic inner surfaces provide positive volume
cells; their layer thickness is a hypothesis, not a tissue scan.

The backend `custom/layered_fem.py` uses two material layers of corotational
linear tetrahedral FEM. Both Lame coefficients enter the full 3D stress.
Adjacent triangular columns communicate through four quadrature points on
each shared thickness face, per layer. Opening at outer and inner depths
therefore drives different cohesive histories under bending. All interfaces
start intact with the same layer law; no privileged seam or weak path is
specified. Crack trajectories remain restricted to this volume partition.
Finite interface compliance is part of the numerical model.

The implicit solve uses matrix-free PCG with block Jacobi preconditioning,
a corotated positive tangent, and determinant/Armijo energy backtracking.
Sufficient decrease uses the physical gradient dotted with the proposed
update and a tight floating-point allowance. A loose allowance proportional
to total stored energy can otherwise hide local uphill contact updates.
Constitutive updates, nodal gathers, PCG reductions, damage, contact and line
search execute on the GPU, including graph replay. Double precision avoids
stiff-interface coordinate quantization at the expense of consumer-GPU
throughput. Geometry preparation and checkpoint diagnostics/exports are
explicit CPU boundaries. Fixed iteration budgets are not a convergence
guarantee: inspect residuals, minimum determinant and failed line searches,
then compare time steps, solve budgets and mesh resolutions.

`indent` drives a 5 mm sphere against the outer surface, using three-point
surface contact integration. `pull` translates one pinned cap while a back
cap supports the fruit; it is a prescribed-displacement fixture, not a
demonstrated robot grip or peel policy. Effective inner compression support
and separate inner adhesion damage model the substrate. They do not solve
volumetric flesh. Outputs contain trajectories, per-layer damage, reactions,
geometry errors, run settings and source hashes.

The standalone fixture supports monotonic mechanism experiments and leaves
failed-face reclosure and arbitrary-fragment contact disabled. The robot-scene
mode below attaches sampled contact mechanisms. Calibrated tissue properties,
exact edge/edge CCD and validated robot peeling remain absent. Thin linear tetrahedra can lock in
bending; refinement and material experiments are needed before quantitative
physical claims.

## Scanned layered rind in the robot scene

This earlier model of the task runs the layered FEM with the original finger
motions, table, bowl, rigid actors and camera.

```bash
.venv/bin/litchisim run lychee --headless --config demos/food/lychee/layered_scene.yaml
```

Prepare the CC0 cache with `prepare_layered_scan` as shown in the preceding
section. To use another cache,
append `--set layered_scene.asset_dir=/path/to/prepared/cache`. The preset
covers the entire 8.04-second source trajectory. The external step interval
is fixed. Four internal steps per interval start at `sim.refined_start_s`,
ahead of the fast hand motion and subsequent release.

The simplified physical rind uses 1,280 outer triangles and two material
layers, with the original high-resolution scan and UV maps transported for
display. The six fruits in the bowl share the same scan and textures. They are
registered together as static visual geometry without rind or collision state.
A positive affine fit matches the held fruit bounds while preserving
resolved protrusions; it does not use a convex envelope. The model reports
geometry errors after fitting. Four compliant sphere proxies follow the
support/peel thumb and index pads. Their initial placement is calibrated to
the fitted surface, with an explicit maximum allowed offset and recorded
offsets. Contact uses lumped outer-node area quadrature, so small features
remain resolution-dependent.

Grips are acquired on the GPU from contact proximity, rather than supplied
vertex groups or pinned shell caps. Captured offsets rotate with each pad.
Huber spring potentials bound the sum of grip-force magnitudes per pad,
participate in the implicit residual, tangent and line search, and release
after excessive slip or an explicit release command. A smooth unloading ramp
scales the peel spring and its force limit together before the source release
time. Passive normal contact
is an additional penalty response; the grip limit does not bound that
response. This is a sticky compliant grip approximation, not Coulomb friction.

The effective flesh support follows the prescribed fruit frame. Its closed
surface provides one-sided signed-distance contact; the old infinite inner-node
compression planes are disabled in this mode. Adhesion has a separate damage
law and contributes no spring force after complete failure. GPU changes
of coordinates preserve each material point's inertial world position and
velocity as that frame moves. Gravity acts in the world frame. Two-way robot
dynamics and volumetric flesh are absent. The shell evolves through the original
motion commands, but the hands are kinematic. Displayed flesh is a closed
surface nested inside the physical rind; it replaces the authored cut flesh.
The film cuts the display surface where three quarters of an interface's
quadrature points failed; this visibility threshold is a rendering approximation.
Configured viscous damping affects fragment motion and is not a calibrated
air-drag model. Transported scan detail does not increase the collision mesh
resolution.

Fast finger motion requires smaller time steps than the static fixture.
The preset scene step is 1/960 s. `sim.substeps` optionally refines mechanics
within each public step (four gives 1/3840 s). Commands
are sampled at every internal step; the runtime backend still advances exactly
one public step per call. Diagnostics retain the worst force residual and
penetration across all internal steps, rather than only the last one.
The solve uses principal-column block Cholesky preconditioning and an additive
six-mode rigid-component coarse correction. GPU connectivity and coarse matrix
assembly are numerical preconditioning operations, without deleting physical
cohesive bonds. Nested GPU conditional loops stop PCG and nonlinear iterations
using their device-resident residuals. A projected
trust metric regularizes strain within a column while retaining all six
local rigid translation/rotation modes. The metric changes the search direction only:
physical forces and energies remain unchanged. A GPU-reduced bound on the
nontranslation update controls rotation/deformation before energy backtracking.
At least one mechanical iteration per stage resolves gravity and free motion,
even when the global force norm is below the nonlinear stopping target.
Finite budgets still require residual and time-step checks.
The preset uses an inexact linear solve (1% relative PCG target), a 0.5 mN
nonlinear force target, and larger iteration ceilings for difficult steps.
These ceilings are not fixed work counts: device residuals end each loop
early. The separate whole-run acceptance target remains 1 mN.
`force_balance_resolved_at_checkpoint` reports whether that checkpoint meets
the explicit 1 mN residual target with no failed searches. Device reductions
also retain the maximum residual, minimum determinant, maximum sampled
penetration and count of unresolved internal steps for the entire run;
`force_balance_resolved_for_run` checks this complete history. Finite execution
or a rendered crack does not imply this criterion passed. This mode makes no
quantitative force-accuracy or task-completion claim.

`self_contact` enables GPU BVH refitting and signed contact against the closed
boundary of every thickness column. Area-weighted vertices, edge midpoints and
face centroids sample those boundaries. Intact local neighbors are excluded;
failed neighborhoods can reclose. Contact adds equal/opposite nodal forces,
a positive distance tangent and an explicit penalty energy to the same FEM
solve. Active contacts are compacted on the GPU and capacity overflow is a
verification error, not silent truncation. The block preconditioner retains
the full elastic, cohesive and sampled collision principal blocks, including
within-column collision off-diagonal entries. Cross-column couplings remain
in the matrix-free operator; the coarse correction addresses rigid motion.

`environment_contact` queries the original closed `bowl.002` and
`Extruded.001` meshes using a float BVH query only to seed a conservative
nearest-distance bound. Near contact, padded triangle bounds enumerate
candidates and double-precision closest points select the actual nearest
triangle. Angle-weighted vertex/edge pseudonormals determine its oriented
sign, including distances below float-mesh resolution. Forces, potential and
swept endpoint checks use this same mechanical surface, avoiding energy jumps
when a float-coordinate query changes its selected triangle. These are normal penalty
contacts, without an added friction model. Contact stiffness and clearance are
configured separately from the hand-pad response. Swept sample guards reject
complete traversal of another column or a thin static mesh during line search.
Moving columns are swept with their mean translation and bounded local
deformation; this is not exact rotating edge/edge CCD. Sampling, clearance,
penetration, step-size sensitivity and the uncalibrated materials remain
limits on physical claims.

### CUDA stepping and validation

The layered scene uses the shared [layered FEM](../../../src/litchisim/engine/backend/custom/layered_fem.py)
with column contact and static mesh contact. It prepares the prescribed
finger poses, frame transforms, gravity directions and release schedule at
each accumulated internal time in double precision. Frame transport and
the interaction with the moving rind run on the selected GPU. The table
covers the configured episode, including the refined integration interval.
Set the duration before building the scene.

Each nonlinear convergence check assembles the forces and contact terms
at the latest positions. The next Newton update reuses that assembly.
The CUDA conditional graph stops the line search at the first admissible
trial or its configured limit. The search normally halves a rejected
step. For the last three proposals a downhill direction and positive
quadratic curvature allow a smaller step, clamped to 10–50% of the
rejected length. A rejected search leaves the positions
unchanged and increments the existing failure counter. PCG, the Armijo
condition and the positive determinant guard retain their own thresholds.

Run `python -m benchmarks.check_layered_solver --device cuda:0` after
preparing the reference asset to exercise first, intermediate and last
accepted trials, a failed search, graph replay and a change of step size.
Inspect the full-run residual count, the minimum Jacobian and the damage
history on a complete recording. This is a single-fruit experiment with
a global residual norm. It has no independent multiworld termination test
and does not establish quantitative force accuracy.
