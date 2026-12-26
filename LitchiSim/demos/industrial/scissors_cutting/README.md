# Scissors cutting

The [cuttable sheet backend](../../../src/litchisim/engine/backend/custom/cuttable_sheet.py) advances a planar elastic triangle mesh and clips it against convex world-space cutting volumes. This demo supplies the rectangular card, clamp, blade contact and cutting-work budget.

A dynamic Franka FR3 with a Sharpa Wave right hand holds articulated scissors
and cuts a clamped elastic sheet. Material starts as one connected triangular
mesh. The measured cutting-edge sweep creates new cut boundaries through
triangle interiors; connected components and fragment motion emerge at runtime.

This replaces the `scissors-manipulation` / `sharpa-scissors-physics` CLI scene.
The [earlier floating-hand tracking experiment](../../../src/litchisim/tasks/scissors_manipulation/README.md)
is retained for historical research. Its policies and tracking metrics do not
measure this cutting task.

## Robot and scissors

`robot.py` and `world.py` assemble the existing seven-joint FR3 and 22-joint
right Sharpa hand from a MuJoCo model. Bounded joint torques drive wrist impedance
and finger control. Measured free-tool pose feedback adjusts the wrist target.
The scissors have a free base and a passive hinge with bearing friction and
damping. Handle contacts transmit finger forces. The scene starts with the
handles presented to the fingers; picking scissors from a rack is outside the
task. No tool motor, attachment equality or runtime pose playback is used.

The original tracking asset's scanned blades have a millimetre-scale gap
between their inner faces. `blades.py` retains the source handles and builds
steel blade wedges from the source outline, with a finite bevel and a specified
face gap. Collision and rendered blades use this same generated geometry.
The original asset files, mass/inertia estimates and attribution are retained;
generated meshes are written to the configured output cache. Blade compliance,
wear and experimentally identified inertias are outside this model.

## Material and runtime cutting

The shared backend implements an implicit triangular membrane with edge elasticity,
quadratic hinge bending and consistent element mass. A band of material is
clamped in its initial pose. The remaining sheet bends, accelerates under
gravity and contacts the blade solids and bench. Unilateral contact uses the
sheet's implicit mechanical response; equal and opposite blade wrenches feed
back into the native tool dynamics.

`device_cut.py` constructs finite convex volumes from successive measured poses
of the moving sharpened edge. A thin process zone accounts for sheet thickness
and edge radius. During actual hinge closure, its intersection with the current
sheet determines the potential fracture area. Native implicit dry-friction
constraints model passive hinge resistance from fracture energy and plastic
shear. The brake divides the remaining fracture work by the closing angle.
The process zone thickness at the mean blade radius sets a lower bound on
that angle, keeping the torque finite at a stall or a small reversal. Only
measured closure work against the solved friction reaction, after subtracting
bearing loss, can pay for a subsequent topology change. Static resistance
can stall the fingers. The constraint remains passive when the hinge reverses.

Each accepted cut clips intersected triangles, interpolates material
coordinates, positions and velocities, and rebuilds masses and constraints.
New vertices share identity through their original mesh vertex, edge or parent
element. Existing crack banks retain independent degrees of freedom even when
their rest coordinates are close.
Cuts can cross old elements at arbitrary positions and directions. There is
no authored separation line, candidate offcut body or fragment library.
Connectivity follows the surviving physical mesh, including partial cuts,
curved cuts, holes and successive cuts producing more than two components.
Resolved components retain deformable dynamics and the same contact model.
Emergent chips smaller than a thickness-sized material patch use mass-weighted
rigid shape constraints. Their mass and geometry remain in the simulation.

The native hinge uses a 2 ms friction time constant and high impedance to
reduce soft-constraint creep, following the [MuJoCo solver-parameter model](https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters).
The finite kerf is a regularization of the unresolved shear process; the
removed area and its mass are reported explicitly. Cuts accumulate to a small
spatial increment before remeshing. Interior edge conditioning retains the
cut boundary. Sub-thickness bending and elastic frequencies are regularized,
and the linear system uses mass scaling and component-local coordinates to
handle small fragments. Resolved strain diagnostics cover edges with the
nominal material stiffness; raw strain and strain on regularized sub-resolution
edges are also reported. Geometry, timestep and kerf remain resolution limits.
This is an isotropic thin-sheet model with demonstration parameters. It does
not resolve fibres, bulk plasticity, crack propagation away from the blade,
self-contact, or general volumetric objects. Real-material cutting accuracy
has not been calibrated or validated.

## Solver scope

[`ElasticSheet`](../../../src/litchisim/engine/backend/custom/cuttable_sheet.py)
predicts deformation and topology changes from mesh, material and cutting geometry.
Test a loaded sheet with and without a prescribed cut, checking area and deflection.
The [blade contact](device_contact.py) and [work budget](device_cut.py) supply
boundary forces and the admissible cut area within that solve.

## CUDA execution

The free tool, hand, arm torques and hinge feedback use MuJoCo Warp in
[device_robot.py](device_robot.py). The model retains its 0.05 mm margins.
MuJoCo Warp requires single-point convex mesh contact for these margins.
This changes the distribution of grip loads relative to native MuJoCo. [BladeContact](device_contact.py) shares the
Warp stream and rigid-body buffers with the double-precision sheet response.
The material inverse is scaled and cached per topology. Unilateral contacts
use a double-precision Cholesky factorization of the active compliance
matrix with positive diagonal penalty. Match warm-start contacts by
vertex and face key on CUDA. Compact the next indices and the repeat
flag together. An empty set after removing every tensile reaction must
still clear the forces and check the remaining penetrations. After blade
projection, a CUDA kernel checks the updated positions of free vertices
against the desk and ground. It uses the original contact normals and
double-precision support heights. Points exactly at the contact height
receive no floor penalty. The floor solver reuses its factorization
while the index set and stiffness remain unchanged.

Each scene has a private evolving mesh. [CuttingWork](device_cut.py)
uses the solved friction torque and actual hinge motion on CUDA. Every
four substeps, [SweptArea](../../../src/litchisim/engine/backend/custom/swept_area.py)
clips triangles in barycentric coordinates against each moving and current
edge section to preview the required material area. The remaining work,
reversal, final short increment and passive torque are evaluated on CUDA.
A pending flag synchronizes at that sampling boundary. An accepted cut
still uses host-side Qhull clipping and topology reconstruction. The
actual area removed is debited from the budget. Iterative contact tests
also synchronize with the host. The native episode supports one world.

Run `python -m benchmarks.check_sweep --output outputs/scissors_cutting/sweep.json`
for the moving and instantaneous convex section benchmark. This check
shares rest coordinates and connectivity, varies positions and cutter
offsets per world, and compares samples to the CPU polygon clip. It
exercises one edge segment and its current section. The full scissors
demo uses all six segments and changes its topology during accepted cuts.

Run `python -m benchmarks.check_sheet --output outputs/scissors_cutting/elastic.json`
to measure independent velocity columns sharing the uncut domain. The
reported rate covers the elastic iterations only. The test also compares
three columns against a sparse reference and checks contact consistency.
Use the full demo to test tool feedback and cutting.

## Run

Run one CUDA scene from the `LitchiSim/` directory using the compatible dependencies
in `uv.lock`:

```bash
uv run --locked litchisim run scissors-cutting --headless \
  --set assets.cache_dir=outputs/scissors_cutting/smoke/cache \
  --out-path outputs/scissors_cutting/smoke/scene.rrd
```

The default episode lasts five simulated seconds. Completion requires a
substantial detached mass, at least 15 mm of separation under gravity,
physical grip and cutting resistance, bounded tool drift, conserved reference
area accounting, and fracture work no greater than observed cutting work.
A microscopic chip alone does not complete the task. Short episodes can finish
before task completion and fail the completion check.

The shared runner supports headless and Rerun views. Generic OVRTX bundle v1
accepts rigid topology only and explicitly rejects this deformable scene.
Use the dedicated USD capture path below for OVRTX.

## Capture and OVRTX rendering

The dedicated entry point writes time-sampled physical vertices, topology and
rigid transforms to USD, with overview and closeup cameras. Shell faces and
new cut rims use the configured physical sheet thickness. Rendering replays
the recorded geometry and advances no physics. `sheet_states.h5` retains
material coordinates, velocities, masses, component labels and triangles for each captured frame;
`native_states.npz` retains the robot/tool generalized coordinates.

```bash
uv run --locked python -m demos.industrial.scissors_cutting.render_ovrtx \
  --capture-only --out outputs/scissors_cutting/capture

uv run --locked python -m demos.industrial.scissors_cutting.render_ovrtx \
  --out outputs/scissors_cutting/rendered \
  --python /absolute/ovrtx-environment/bin/python --device cuda:0 \
  --samples 128 --oidn-library /absolute/path/libOpenImageDenoise.so
```

Use a new output directory. Capture writes the resolved config and measured
observations; failed task verification produces a failure report and prevents
rendering. For optional OIDN denoising, see the render command's `--help`. Install the
renderer using the [OVRTX setup instructions](../../../README.md#render-a-demo).

## Controls and diagnostics

[`configs/scissors_cutting.yaml`](../../../configs/scissors_cutting.yaml)
sets material pose, mesh spacing, thickness, elasticity, fracture parameters,
blade gap, torque limits and closing timing. Material pose defines an intact
sheet, independent of any future cut. Optional `control.tool_path` waypoints
provide `time_s` and world-space `offset_m` values relative to the initial tool
position; the arm follows interpolated wrist targets through joint torques.
The default controller holds the pivot target stationary during the closing
stroke, then advances the arm by 8 mm. Only the hand and arm receive torques.
The tool remains free to move under contact.

Useful counterfactuals include disabling finger closing, disabling cutting,
moving the sheet beyond blade reach, removing handle contact, and increasing
material toughness. Reducing the native timestep and refining the sheet test
numerical sensitivity. Task scalars expose component count, detached mass,
removed area and area balance, fracture/cutting work, reaction forces, handle
contact and tool-position error. Execution probes and results belong under the
ignored `outputs/` tree.

## Provenance

Robot and hand assets retain their original notices. The opening and closing
targets in `control.grasp` were designed by fitting the Sharpa finger links to the
scissors handle geometry within joint limits. The thumb enters the moving
loop, the middle and ring fingers enter the fixed loop, and the index finger
supports its outer edge. Starting from the lightly seated finger angles, the
joint servos apply the opening targets to establish grip force. Each target
specifies the palm position in metres and `xyzw` orientation relative to
the scissors base, plus finger angles in radians in hand MJCF order.
The controller interpolates these wrist and finger targets during closure.
Handle contact drives the free tool.

The cutting task runs without any recorded motion. Only the historical
tracking experiment uses an externally supplied trajectory. See the
[scissors asset notice](../../../data/runtime/sharpa_scissors/NOTICE.md).
