# Lychee peeling

Two robot hands squeeze a lychee beside its suture until the rind cracks between
the thumbs and the crown. The tear runs along the suture, and the right half of
the shell turns away from the flesh.

## Implementation

- `squeeze.py` is the scene: the planned hands, the solved fruit, viewers and checks.
- `hands.py` solves both hands' grips on the fruit (thumbs on the robot's side,
  index and middle fingers behind) with the arms, then moves only the fingers to
  squeeze and only the palms to open. It uses the shared dual FR3 + Sharpa Wave
  assembly and its Newton kinematics.
- `rupture_mesh.py` builds the fruit: a rind one millimetre thick in two halves
  that meet along a wandering suture, and the flesh with its stone.
- `rupture.py` steps both on Newton's VBD solver.
- `sensors.py` turns the solver's contact forces into what the fingertips feel:
  each finger's force and each pad's optical tactile image.

The grip, the squeeze and the opening are in `configs/lychee.yaml`; the materials
and the tear are the defaults of `rupture.Parameters`. An earlier model, which
peels a scanned shell, is kept as [`layered_scene`](#scanned-layered-rind-in-the-robot-scene).

## Solver scope

Newton's VBD solver, through the shared
[adaptive wrapper](../../../src/litchisim/engine/backend/custom/thin_film_vbd/adaptive.py),
supplies elasticity, contact, friction and time stepping. The scene adds the tear.
These forces act on the fruit, and no others:

- Elasticity and viscosity of the rind, the flesh and the stone (neo-Hookean
  tetrahedra). The flesh is nearly incompressible, so squeezing it loads the rind
  from inside.
- Cohesion across the suture, at the outer and the inner surface: elastic up to a
  strength, then softening until the tear energy is spent, never healing. The
  suture is weakest at the crown's scar and toughest around the stem. Where and
  when it tears follows from the squeeze: here it breaks first on the thumbs'
  side, about 40 degrees from the crown, and reaches the crown moments later.
- The same law, much weaker, between the flesh and the rind's inner skin, and about
  as strong as the suture at the stem, where the flesh grows from the shell. The stem
  stays with the left half, so the flesh does too.
- Contact and Coulomb friction of the hands' whole collision meshes on the fruit,
  and of rind and flesh on each other. Nothing is attached to a finger.
- Gravity.

The hands are kinematic: they follow the plan whatever the fruit does. The rind
can tear only along the suture, as a lychee squeezed this way does; cracks across
the halves are not modelled. Material values are typical of fruit tissue, not
measured on this one. No juice is simulated.

Before the shot (`motion.preroll_s`) the left hand closes on a fruit that floats,
held back by drag. The drag is gone and the full weight is on before time zero.

## Reproduce

### Simulate

From the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets lychee --fetch
uv run --locked litchisim run lychee --headless
```

Use `--duration 1` for a short solve. After stepping, the run reports how much of
the suture tore and when it started, which half kept the flesh, the fingers'
largest force and contact overlap, and the arms' distance from their joint limits. See
[asset management](../../../data/README.md#fetch-and-verify-a-pack) for selective
downloads and checksum verification.

### Film with OVRTX

Use the [OVRTX environment](../../../README.md#render-a-demo), then run:

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render lychee \
  --out outputs/lychee/film_001
```

The command solves the task once (`record/record.npz`), replays that record in a
summer kitchen and writes `render/final.mp4` (the whole task) and
`render/cell.mp4` (a 10-second loop). The record holds the rind's outer and
inner nodes, the flesh's surface and the robot's joints 240 times per second;
`replay.Episode` lists its fields. Finished frames stay in `frames/`, so the same
command resumes an interrupted render. `--record PATH` films an existing record,
and `--shot crack:0:30` renders part of a shot. Shots, lenses and cuts are in
`configs/lychee.yaml` under `render.film`.

`skin.py` grows the tubercles, the colours and the flesh's veins on a sphere.
`display_surface.py` lays them over the solved rind and cuts it along the
suture that failed in the solve, `replay.py` writes robot, rind and flesh as
time-sampled USD inside the set of `kitchen.py`, and `film.py` averages the
shutter, grades and cuts.

What is solved and what is dressing:

- Robot joints, rind motion, the crack and the flesh come from the record, at
  real size. The crack's growth plays at half speed from recorded samples.
  Real-time shots average the four recorded samples under a 180-degree shutter.
  The last close-up averages ten moments there, on straight lines between those
  samples, so the departing hand blurs smoothly.
- Each display vertex follows a smooth blend of the solver triangles near it on
  its side of the crack: the skin follows the outer nodes, the membrane the
  inner ones. The crack line wanders inside the triangles beside it, so the mesh
  does not show.
- The tubercles stand up to 0.9 mm above the solved outer surface, which is
  smooth, so those under a fingertip sink into its rubber pad. The white fringe
  of the lips is drawn and grows with the solved gap. Where the thumbs press the
  suture shut, its two sides overlap by up to 0.4 mm in the solve and are drawn as
  one skin until they part.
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
  to make an equal share of the frame's motion. Against a solve that kept its
  forces, each finger's force differs by a median 2% until the halves part (4 s)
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
