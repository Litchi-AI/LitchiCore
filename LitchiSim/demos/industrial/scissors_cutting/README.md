# Scissors cutting

The [cuttable sheet backend](../../../src/litchisim/engine/backend/custom/sheet_batch.py) advances a planar elastic triangle mesh and clips it against convex world-space cutting volumes. This demo supplies the rectangular card, clamp, blade contact and cutting-work budget.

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

The default [scene](scene.py) builds one [SheetBatch](../../../src/litchisim/engine/backend/custom/sheet_batch.py)
and one Newton MuJoCo Warp batch. The cuttable sheet predicts deformation
and topology changes from mesh, material and cutting geometry.
The standalone [reference](../../../src/litchisim/engine/backend/custom/cuttable_sheet.py)
retains sparse operators and Qhull geometry for comparison.
The [blade contact](device_contact.py) and [work budget](device_cut.py) supply
boundary forces and the admissible cut area within that solve.

## CUDA execution

The same CUDA path serves one world and a batch. The free tool, robot
torques and hinge feedback use MuJoCo Warp in [device_robot.py](device_robot.py)
with separate friction-loss rows and a per-world contact-force reduction.
The model retains its 0.05 mm margins and single-point convex contact.
Grip loads can differ from native MuJoCo. The sheet uses double precision.
Each independent mesh has its own connectivity, velocities, consistent mass,
component labels, pin constraints and compliance matrix.

Every four substeps [CuttingWork](device_cut.py) tests each measured blade
section and its current endpoint using the [convex sweep](../../../src/litchisim/engine/backend/custom/swept_area.py).
A CUDA graph branch commits paid changes. The [topology kernels](../../../src/litchisim/engine/backend/custom/sheet_topology.py)
clip parent triangles in barycentric coordinates. For each positive
intersection, the three parent edges connect to support vertices of the
convex overlap. Fans from the parent corners triangulate the remaining
material. This also works when the cutter lies entirely inside the parent.
Matching uses original edge and face identities. The resulting triangulation
can differ from the reference's Qhull partition, changing the number and
shape of small fragments. Short interior edges collapse only after link
and orientation tests. The debit uses the actual lost rest area.

Only changed worlds rebuild their operators. A mass-scaled symmetric
factorization and inverse sweep supply the implicit response for the
elastic iterations and both contact projections. [BladeContact](device_contact.py)
matches warm-start keys and solves the active contact compliance system
by diagonally preconditioned conjugate gradients. The shared sections of
adjacent blade wedges partition the material along the blade axis. Only
outer faces can generate contact forces. Blade and bench contacts both
remove tensile reactions before admitting new penetrations. The bench
uses the original normals and post-blade positions. For poorly conditioned
contacts on small fragments, the solver recomputes the residual every
512 iterations and restarts the search direction up to three times.
Residual failure (code 14) and an unsettled contact set after 20 passes
(code 15) invalidate the world. Elastic retries and contact solves
terminate on the device. The 512-point capacity applies separately to
blade contacts and support points. Successive blocks reuse scratch matrices
across groups of 256 worlds. The default mesh arena allows 1024
vertices and twice as many faces per world. Set `material.vertex_capacity`
between the initial vertex count and 2048. Each compliance matrix uses
`8 * vertex_capacity**2` bytes, plus contact, rigid and mesh storage.
Overflow or failed factorization invalidates the affected world.

### Batch control and observation

Set `sim.num_envs` to a positive integer. Optional `material.offsets_m`
has one pair of in-plane offsets per world. Keep the clamped band inside
the fixture. Optional `control.actions` provides one initial row per world.
The default row is `[1, 0, 0, 0]`. The first entry scales the prescribed
grasp closure from zero to one. The other three entries shift the target
in world XYZ metres. The robot still tracks the target through bounded
torques. A CUDA action stays active until the next update or reset.

```python
import warp as wp

# With the scene built for two environments
world = setup.runtime_backend
action = wp.array([[1., 0., 0., 0.], [0., 0., 0., 0.]], dtype=float, device=world.device)
setup.step(0., {"scissors_action": action})
world.reset(wp.array([False, True], dtype=wp.bool, device=world.device))
```

Actions can also be contiguous CUDA float32 Torch tensors of shape
`(num_envs, 4)`. Use `world.reset()` for a whole batch. Rendering,
`world.metrics()` and `world.observe()` mirror only world zero. Request
`world.scores()` at a verification boundary for per-world measurements.
`world.verify()` enforces the full completion criteria in every world.
The dedicated USD capture requests a full-rate trace explicitly.

### Regression checks

Set `OUT` to a fresh absolute directory under Harness output. The geometry
check compares free deformation against a sparse solve and checks repeated
through cuts, interior holes, a miss, retained mass and reset. The control
check deliberately holds every second hand open and checks device transfers,
selective reset and replay. Run each timing size in a fresh process.

```bash
python -m benchmarks.scissors_batch --geometry --output "$OUT/geometry.json"
python -m benchmarks.scissors_batch --controls --num-envs 2 --output "$OUT/controls.json"
python -m benchmarks.scissors_batch --num-envs 1 --output "$OUT/one.json"
python -m benchmarks.scissors_batch --num-envs 64 --output "$OUT/batch.json"
```

Timed batches vary target X by up to 80 micrometres. Use `--nominal`
for identical inputs. Use `--probe-steps` for partial capacity and timing
checks. A partial trajectory cannot establish final task success.
For a memory-constrained probe, `--vertex-capacity` changes only the
reserve for new vertices. Keep that setting with the result. Increasing
batch size does not change the mesh pitch, contact model or pass criteria.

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
uv run --locked --extra vision python -m demos.industrial.scissors_cutting.render_ovrtx \
  --capture-only --out outputs/scissors_cutting/capture

uv run --locked --extra vision python -m demos.industrial.scissors_cutting.render_ovrtx \
  --out outputs/scissors_cutting/rendered \
  --python /absolute/ovrtx-environment/bin/python --device cuda:0 \
  --samples 128 --oidn-library /absolute/path/libOpenImageDenoise.so
```

Use a new output directory. Capture writes the resolved config and measured
observations; failed task verification produces a failure report and prevents
rendering. For optional OIDN denoising, see the render command's `--help`. Install the
renderer using the [OVRTX setup instructions](../../../README.md#render-a-demo).

[look.py](look.py) dresses the recorded scene as a paper-cutting bench and
[textures.py](textures.py) draws the maps it needs. The look only adds
render-only props, materials and lights. It is written with its maps to
`look-<key>/` in the output directory, where the key covers the capture, the
rendering code and the source maps, so a later run reuses it only when all of
them are unchanged. `--view overview` and `--view closeup` keep the comparison
cameras.

`--view film` renders three 16:9 shots at `--film-height` (1080 by default) and
encodes `film-<key>/film.mp4` once every frame exists; this key also covers the
sample count, height and renderer interpreter, and the directory is printed at
the end. Later runs with the same key render only the missing frames, so
`--film-frames` can preview a few moments first. Nothing is deleted or
overwritten: the double-size source frames stay in `film-<key>/part_*`, and
unused directories are yours to remove.
`--record` renders an existing capture without solving again:

```bash
uv run --locked --extra vision python -m demos.industrial.scissors_cutting.render_ovrtx \
  --record outputs/scissors_cutting/capture --out outputs/scissors_cutting/film \
  --view film --samples 64 --film-frames 0 42 110
```

A capture that failed task verification is refused unless `--allow-failed` is
given. `render.json` then states the failure next to the images.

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
