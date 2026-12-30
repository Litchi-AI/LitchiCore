# Toothpaste

[Watch the hands load the toothbrush](../../../media/demos/toothpaste.mp4)

Two Franka FR3 arms with Sharpa Wave hands pick up a manual toothbrush
and an open tube. The right hand steadies the brush with the tufts up.
The left tilts the tube, squeezes while drawing the nozzle along the head,
then eases off and lifts until the thread separates. The right hand carries
the loaded brush forward while the left puts down and releases the tube.

## Reference and scale

EgoDex test sequence `put_toothpaste_on_toothbrush/16.mp4` shows the purple and white brush
in the right hand near 3.7 s, work around the cap near 5.9 s and the
counter and reach around 8.0 s. The left hand lifts the tube around 8.6 s
and angles it down toward the raised head around 9.5 s. The tip approaches
the tufts around 10.4 s. The hands separate around 11.1–11.6 s and the
brush rises near 13.5 s. The white tube and brush are also visible near
12 s in `put_toothpaste_on_toothbrush/1.mp4`.

This task starts after uncapping. The cap and charcoal cup stand loose on
the worktop. Both tools start on the counter to test pickup. The tube
points along +X from the left and the brush head points back toward it.
The contact view looks from negative Y with close shots of the outlet and
the loaded tufts. A fixed reverse view keeps both arm bases in frame.
These are inspection views. The monocular clips do not establish metric
camera poses, the dose, or the material parameters.

The 153 mm tube, 193 mm brush and 106 mm cup are estimates. The tube and
brush masses are 82 g and 26.9 g. The tabletop and object contact friction
coefficient is set to 0.5. The geometry, print and textures are procedural.
The moulded brush has a flat underside and 56 flexible tufts over a
roughly 28 by 12 mm area. The screw thread is visual. The plastic backing
is rigid. MuJoCo accounts for the mass of the filaments, with collisions
on that inertia proxy disabled.
Both tools, cup and cap have free joints. There are no kinematic object
targets, attachments or tool supports.

## Solver scope

The [runner](run.py) reads [the default configuration](../../../configs/toothpaste.yaml).
The [online drive](online.py) combines Newton's SolverMuJoCo on CUDA for the
two robots and free tools with the existing Newton implicit MPM solver on
CUDA for the paste. The [controller](motion.py) applies bounded torques at
2,500 Hz. Opposing fingertips carry both tools. The thumb can back off
on the return stroke if its last 10 ms of mean contact load exceed twice
the tube weight. This correction affects finger targets only.

The passive [tube wall](scene.py) has a 600 N/m spring and 2.3 N s/m
damping. The [pressure law](paste.py) uses an effective area of 340 mm²
and a lumped stiffness of 40 GPa/m³. Gauge pressure depends on displaced
volume minus the integrated flow and pushes back against the thumb.
The outlet discharges to ambient pressure. Gravity head enters the
pressure drop. [The Bingham law](../../../src/litchisim/engine/backend/custom/hydraulics.py)
also supplies the pressure-flow table for [cake piping](../../food/cake_piping/cream.py).
The assumed tube has a 2.55 mm bore radius and an effective flow length
of 16 mm. The nominal shear yield stress is 410 Pa, the bore viscosity
is 17.5 Pa s and density is 1,320 kg/m³.

[Material transport](material.py) reuses
[`NewtonMPMSolver`](../../../src/litchisim/engine/backend/newton_mpm.py)
and the inlet pattern of [soft serve](../../food/dispense_soft_serve/physics.py).
The last approximately 3 mm of the nozzle are initially filled.
Before yield this mass belongs to the reservoir. Its display samples
carry no MPM forces. The first pressure-driven discharge or contact
of the exposed bore face with the bristle envelope or counter transfers
the entire fill to native particles. This switch is one way. The
`upstream_priming` and `resolved_count` records account for both sides.
The contact check uses the brush envelope at the rigid step rate.
The
upstream cross-section samples the moving tube velocity plus Q/A along
its axis. Newton uses zero-mass quadrature samples for that velocity
boundary inside the bore. These samples do not enter the dose or mesh.
Only a complete slice of integrated volume activates a new group of
positive-mass particles. After admission the particles remain active.
Newton evolves them under gravity, constitutive stresses and contact.
All solid surfaces have zero adhesive traction. Tangential resistance
uses Coulomb friction with coefficients 0.15 at the bore and 0.6 at the
tufts. There is no assignment to brush coordinates or release angle.

The default material grid is 0.9 mm at 800 Hz with about two samples
per axis per cell. Estimated Young's modulus is 15 kPa, Poisson ratio
0.435, compressive yield pressure 60 kPa and tensile limit 60 Pa.
This tensile limit allows the thinning filament to yield during withdrawal.
Newton's deviatoric yield is the shear yield times the square root of two.
The resolved paste uses a rate-dependent flow stress. The local shear
rate g is the square root of twice the squared Frobenius norm of the
symmetric velocity gradient, in inverse seconds. The Cross viscosity
is the bore value times `0.10 + 9.90 / (1 + 0.35 g)`. It approaches
175 Pa s at rest and 1.75 Pa s at high rates with the default settings.
Each substep uses the preceding velocity gradient to evaluate
`410 Pa + viscosity(g) * g` as the shear resistance. This explicit
approximation keeps the viscous contribution out of the implicit plastic
update in sparsely occupied cells near the breaking filament. The
upstream pressure law uses the constant bore value.

The contact projection searches at least one grid cell diagonal and
covers the distance a drop travelling at 2.1 m/s can fall in one
substep, plus a fifth of a cell. Faster impacts can require finer steps.

The [Centre for Industrial Rheology's toothpaste tests](https://www.rheologylab.com/toothpaste-rheology/)
motivate checking flow, filament breakup and shape retention separately.
These coefficients describe an illustrative formulation. They have not
been fitted to a measured paste.

[Short-range cohesion](cohesion.py) acts between active positive-mass
paste samples only. Symmetric central forces derive from a cubic kernel
in squared distance with range 1.6 grid spacings. The energy scale is
0.055 N/m. The interaction saturates with local packing to reduce the
additional pressure in the dense interior. It has no measured surface-tension calibration.
The material can separate anywhere. No connected
component, prescribed break plane or attachment steers the dynamics.

[Each bundle](tufts.py) reuses the shared Timoshenko
[SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py)
and the symmetric half-span reduction from
[bead sweeping](../bead_sweeping/scene.py). A tuft represents
38 fibres of 0.13 mm diameter and 11.5 mm length with an assumed modulus
of 1.25 GPa. An effective splay of 18 degrees projects the bending
compliance onto two transverse axes and one compression axis. The mode
shape gives the generalised mass and interpolates the visible deflection.

[The contact loop](flex.py) distributes the native MPM impulses to the
tip modes with triangle barycentric weights. An implicit damped update
moves the tip envelope and changes its local velocity before the next
MPM step. Damping includes a 0.04 N s/m effective bundle drag. The roots
stay in the brush backing. The envelope spans the unresolved gaps between
adjacent tufts. The record contains every tuft's displacement and average
load in 10 ms windows. Motion is rendered at the simulated scale.

The [renderer](visual.py) reconstructs a density isosurface from particle
positions. Fine droplets below the display threshold still enter the
particle accounting.

The [coupled scene](online_material.py) advances the arms and material
in 10 ms exchange windows. Every window keeps the measured tool poses
and cumulative discharge at the rigid tick rate. Native MPM interpolates
only across adjacent completed ticks. The measured 10 ms mean brush
wrench acts on the free brush in the next window. A simultaneous
uncoupled rigid world measures head displacement for the verifier.
The two worlds share the same nominal commands. Neither reads the
other world's future motion. The fixed particle spacing leaves less
than a layer of pending material at the inlet. The verifier checks
that this inventory plus the activated volume equals the integrated
flow throughout the episode, and that the transferred wrench matches
the measured contact impulse. Use `--offline-reference` for the
[original multi-pass controller](simulate.py).

The standalone `TubeBatch` supports independent pairs of arms,
squeeze joints and reservoirs. Its `actions` array holds 58 joint
targets in radians. Enable `external` on the worlds to be controlled,
call `step()` per rigid tick, and use a CUDA bool mask for `reset(mask)`.
The brush `reaction` is a world-frame wrench about the head centre.
The complete native particle scene couples one pair of arms to one
material domain. Batch observations alone cannot establish deposition,
bridging or retention. Check reservoir depletion and reset with
`python -m benchmarks.check_online_flow toothpaste --num-envs 3 --perturb --steps 0`.

The reservoir accounts for outflow weight and momentum. This model omits
feedback from exterior paste to the bore pressure, fully converged
two-way robot coupling, independent contact with individual filaments,
self-contact of the fibres, capillary wicking and folds in the tube. The assumed material and friction values
have no experimental calibration. The pressure, beam and implicit MPM solvers keep their existing
identities. The local coupling and constitutive terms are task-specific.

## Run and verify

Use Python 3.11, the checkout's locked Newton 1.9.0 and Warp 1.20.1,
a CUDA device, and a fresh output directory per run. OVRTX renders the
100 Hz recording at 50 fps by default.

```bash
out=../LitchiHarness/output/toothpaste/local
python -m litchisim.cli.main run toothpaste --headless --record "$out/nominal"
python -m demos.household.toothpaste.verify "$out/nominal/record.npz"
python -m litchisim.cli.main demo render toothpaste --out "$out/movie" --view paired --renderer-python "$PWD/.venv-ovrtx/bin/python"
python -m litchisim.cli.main run toothpaste --headless --record "$out/roll" --control tilt
python -m litchisim.cli.main run toothpaste --headless --record "$out/flick" --control shake
```

The [verifier](verify.py) measures fingertip and table support, pressure
and flow, integrated volume and the moving brush load. The nominal task
requires 0.24–0.70 mL around the head at 7 s, an axial 1st to 99th
percentile span over 13 mm, and more than 90 percent retention through
the end. The brush must keep supporting the load during withdrawal.
At least 99 percent of the load must form one spatial component using
a neighbour radius of 1.25 grid spacings. During withdrawal the verifier
uses this radius to compare the principal components in the bore and in
the first 3 mm above the bristles. The `pinch_off` field reports the first
separate sample and the height of the outlet centre above the undeformed
brush in that frame. Its time resolution is 10 ms. At 5.92 s, after the nozzle
has retracted, the verifier records the entire component overlapping
the tuft region and tracks these IDs separately from any material
connected to the bore. It counts arrivals on the counter at 7 s and at
the end, including losses before the wrist motion. The release controls
also check the airborne component size and elastic return of the unloaded
tufts. The reported hydraulic dose excludes the initially filled
channel. The final inventory includes that channel, the brush, the
counter and all other locations. Small fragments remain in the inventory.

Diagnostic runs still record the task result. A failed task returns a
nonzero standalone verifier status. Check the separate `diagnostic` field
for the intended failure. The two release controls follow the IDs of
particles on the brush at 7 s and check which ones land on the counter
while the brush remains grasped. A quadratic fit to the mass centre of
those still airborne during the eight samples after unloading checks
free fall. It requires at least 88 percent of the original load, brush
force below 10 µN and acceleration within 0.5 m/s² of gravity. The fit
only reads the recorded trajectory.

| Control | Change |
| --- | --- |
| `--control tilt` | Roll the right wrist through 64 degrees after loading. |
| `--control shake` | Reverse a lateral wrist motion with the brush nearly level. |
| `--control miss` | Aim 24 mm behind the brush. |
| `--control high` | Raise the outlet 16 mm during discharge. |
| `--control no-squeeze` | Hold the open tube without increasing the grip. Check the initial plug separately from fresh discharge. |
| `--hz 5000 --material-hz 1200` | Halve both integration steps. |
| `--shift-m 0.0015` | Move the initial brush along its handle. |
| `--viscosity 35` | Double the bore viscosity and resolved viscosity scale. |
| `--young-pa 5000000000` | Quadruple the elastic modulus of the filaments. |
| `--cohesion-n-m 0` | Disable the extra short-range interaction, retaining MPM stresses. |

## CUDA training batch

[TrainingBatch](training.py) starts at the dispensing part of the task with
an upright brush and a downward-facing, held tube. The default CLI, pickup,
withdrawal tests and original MPM grading above remain separate. This batch
isolates the 6 g squeeze wall, its travel limits, spring and damping in
Newton at 2,500 Hz. A compliant finger presses the panel. The measured
stroke drives the same [reservoir](online.py) with yield, gravity head,
pressure feedback on the wall and a finite 2.38 mL supply.

Instantiate `TrainingBatch(num_envs, device, seed=0)` on CUDA. Call
`reset(None)` before the first observation or pass a device boolean vector
to restore selected worlds. Seeded initial nozzle offsets repeat on reset.
Each `step(actions)` advances 40 ms, with four 10 ms material exchanges.
Actions are CUDA float32 rows in [-1, 1]. The first commands pad travel
from 1 mm of clearance to 5 mm of compression, with zero at contact.
The other three command nozzle velocity along the brush, across it and
upward, scaled to 24, 24 and 45 mm/s. The pad approaches at up to 5 mm/s
and retracts at up to 12 mm/s. `nominal_actions()` uses measured discharge
to sweep the nozzle, ease the squeeze and lift.

The [material model](../../../src/litchisim/engine/backend/custom/extrusion_batch.py)
uses the outlet as its control surface. Each positive dose increment
feeds nine equal-volume samples across the bore. They inherit nozzle
motion and axial flux velocity, fall under gravity, and transfer mass
and normal momentum on impact. A 14 by 6 grid of 2 mm cells follows the
brush. Gravity and pressure under the die drive conservative flow across
cell faces when basal stress exceeds the paste yield stress. Volume beyond
the open edges is lost. Weight, impact, die compression and direct contact
load a damped patch of ten tufts with stiffness from [the beam model](tufts.py).
Its deflection moves the receiving surface on the next exchange.
Hydraulic volume and cell inventories use float64. Tool motion and stresses
use float32. This reduction omits the primed bore, strand tension, individual
filament motion, free grasps, tilt and counter dynamics.

`observe()` returns one 32-value float32 row per world. Columns 0–6 report
pressure, remaining supply, wall position and velocity, pad travel,
normal force and flow. Columns 7–19 give dose, retained, airborne and lost
volume, support load, peak height, clearance, centroid and four longitudinal
dose bins. Columns 20–31 give nozzle position and velocity, tuft deflection,
span, two spread measures, die load and gravity head. Quantities use task
scales, with 0.40 mL as the dose scale.

The return tuple contains float32 reward and boolean success and failure
vectors. Reward measures the change in coverage, retained dose, clearance,
alignment and losses. Success requires 0.24–0.70 mL retained, over 90%
capture, more than 13 mm of span and 3 mm of axial standard deviation,
support above 2 mN, negligible airborne material, stopped flow, a released
pad and over 12 mm clearance. Large losses, excess dose, excessive die load
and invalid physics fail. The caller handles the 96-step timeout and all
resets. Release the batch with `close()`.

Run these checks from the project root with the CUDA, Warp, Newton and Torch
dependencies installed. The first exercises masked recovery, actuator
variation, a scalar hydraulic comparison and negative controls. The second
times complete episodes with variable inputs and reports final inventories.

```bash
python -m benchmarks.check_extrusion_training toothpaste
python -m benchmarks.check_extrusion_training toothpaste --num-envs 4096
```
