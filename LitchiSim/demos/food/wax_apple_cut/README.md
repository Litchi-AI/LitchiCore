# Wax-apple cutting

Run the scene through the unified demo CLI:

```bash
uv run litchisim run wax-apple-cut --headless
```

Render the existing scripted task through native NVIDIA OVRTX:

```bash
uv run --locked --group ovrtx --python 3.12 python \
  -m demos.food.wax_apple_cut.render_ovrtx \
  --out outputs/wax_apple_cut/run_001/artifacts/ovrtx
```

The entry point verifies the scripted dual-arm cut, then replays its recorded
rigid poses and changing fruit topology as animated USD. Surface colors follow
the remeshed peel and exposed flesh; the cutting board retains its UV texture.
The exporter writes time-sampled USD, the resolved configuration and
`capture.json`; the renderer consumes that stage in separate overview and
closeup passes. The renderer does not advance
physics. Sensor markers and camera-frustum diagnostics are omitted from these
views; scalar observations are retained in `capture.json`.

Use `--view overview` or `--view closeup` to render one view, `--capture-only`
to export without rendering, and a new `--out` directory for each run.
`--python /path/to/ovrtx/python` selects an existing isolated renderer runtime.
When both views are requested, `--device cuda:0 --second-device cuda:1` renders
them concurrently. The scripted preview requires `rl.enabled: false`.

Both passes play in a daylight fruit-prep kitchen that
[counter.py](counter.py) writes as a separate layer, `wax_set.usdc`, above the
capture: room, props, window, sun and light cards. The layer also holds the
three shots of `CutCamera` (cradle, approach, cut; the last one rises when the
left hand opens). `CutCloseup` keeps its original lens and framing, but it
shows the same room, materials and lights, so its picture differs from
earlier versions too. [finishes.py](finishes.py) bakes the
materials into `maps/` beside that layer. Peel and flesh share one atlas held
to the uncut fruit, so the pattern stays put through every remesh. The layer
overrides materials, texture coordinates, triangle orientation and shading
normals only; captured points, triangles, poses and timing are unchanged. The
props are render-only and stand clear of both arms.

Rendering either view needs the Poly Haven set in
`data/runtime/sets/home_rooms` (four texture folders and one HDRI, CC0, see
its `SOURCES.md`) next to the fruit model in
`data/runtime/wax_apple_cut`. `--capture-only` does not read it.

The demo-owned tactile visualization tool renders geometry-only proximity maps.
Its output is explicitly diagnostic and must not be interpreted as contact
force, pressure, or an optical tactile model:

```bash
uv run --extra vision python -m demos.food.wax_apple_cut.tools.visualize_tactile \
  --config configs/wax_apple_cut.yaml \
  --output-dir outputs/wax_apple_cut_tactile
```

The scan is oriented with its broad calyx against the board and reconstructed
at 0.75 mm spacing. Baked skin and flesh colors are converted from sRGB to
linear USD colors for OVRTX. Area-weighted shading normals are filtered on connected
peel triangles separately from the exposed flesh. This reduces voxel
banding in specular highlights while keeping the contact mesh and the
cut rim intact. The side plate holds four render-only copies of the
uncut scan from the first sample. The knife asset is leveled before centering;
the nominal wrist target and active cutting segment use that same local frame.
The left hand pinches the larger side across the fruit from behind. Its palm
and curled remaining fingers stay behind the fruit and clear of the full
knife body, while the knife enters
from outside the free cap. The cap is outside both supporting fingers and can
tip onto the board after separation. Cutting starts only
after visible triangle contact within half a voxel; the opened slot accommodates
the blade body. The cut volume follows the freely moving fruit's frame.

Newton solves contacts and friction between both complete authored Sharpa
collision models, the 60 g fruit, the 100 g free knife, the cutting board and
the tool rack. Both hands are prescribed position-controlled boundaries. It pre-shapes above the fruit and approaches from
above; individual finger feedback establishes the configured contact load.
After sustained opposing contacts, the wrist holds its acquired pose while
individual finger feedback maintains load. Pinch-midpoint corrections are
limited to the approach. The fruit remains a free body throughout.
Support requires sustained opposing **fruit contact forces**, not marker
proximity, and is cleared when those contacts disappear. Proximity images remain
geometry diagnostics; the separate `*_contact_force_N` scalars report solved
fruit-pair forces. Six-dimensional friction cones approximate a finite finger
contact patch, including torsional and rolling resistance; their length scales
are configured separately from sliding friction.

The right hand uses a palm-backed power grasp. The index, middle, ring and
little fingers flex around a rounded handle sleeve; the thumb folds across
its side. The sleeve is part of both the visible mesh and the free knife's
collision geometry. A C-shaped pre-grasp leaves the handle clear before the
fingers close. The wrist is inclined, with the entire hand behind the blade
and above the board. Solved right-hand/fruit forces reject accidental pushing.
Two narrow cradles sit on the inner table, behind the cutting area;
the front pedestal is removed. The hand lifts clear of their blade guides,
moves sideways, advances past the cradle, then enters the cutting position.

The handle and blade have separate convex collision shapes on one dynamic
rigid body. Per-finger knife-pair force feedback closes the grip; observed
tool pose feedback commands only the robot wrist and retains the grasp
calibration near the board. Palm sensing includes the fifth metacarpal, which
forms the ulnar palm, and excludes that body from little-finger force feedback.
A loaded grasp requires opposing palm/thumb and wrapping-finger forces, with
at least three wrapping fingers engaged. Verification also requires all four
wrapping fingers to have contacted the knife. Joint targets stay within the
official limits. The knife has no hand attachment, pose following or
stabilizing wrench. Both hands must have opposing physical contact forces for
cutting to advance. The `*_knife_force_N` and `palm_knife_force_N` scalars report
solved tool-pair forces; marker distances remain geometric diagnostics.
`release_knife` smoothly opens the wrapping fingers; configured
`knife_release_joint_positions` keep the folded thumb clear of the handle
during release. The tool is then free to fall. Setting
`contact.knife_hand_collisions: false` filters hand-tool pairs at construction
for a negative control, so the arm can move without lifting the knife.

The cutting polyline samples the visible blade's curved lower edge in the
authored knife frame, including its lowest point. This avoids a residual base
bridge when the physical knife stops on the cutting board.

Warp updates a continuous signed distance to the swept cutting edge, in metres,
and intersects it with the fruit-local body field. Marching Cubes interpolates
the knife surface between grid samples; a binary removal mask is retained only
for voxel-count diagnostics. Two bulk material components must
each exceed the configured minimum fraction and have separate closed surfaces
before splitting. Surface islands are assigned as a whole to their nearest
bulk component; an interpolated bridge must be cut before independent bodies
are created. The fragment
collision meshes are convex hull approximations of their closed cut surfaces;
they inherit pose and COM velocity without a separation kick. Both fragments
continue in Newton with hand, board, mutual, and blade contacts. In this scripted
sequence the unsevered cut remains geometric. The separate RL backend
includes a blade reaction described below. Neither path deforms the flesh. Tool grasp, gravity, board and hand
contacts are dynamic throughout, with blade-fragment contacts after severing.

After the downward stroke, `task.times.clear_board` specifies when the
knife target returns to its raised position. The right wrist keeps the
existing grip controller during withdrawal and moves clear to the side.
The left fingers then open. Only the hand controllers are commanded. The
knife and separated pieces remain free. Omit this time to hold the final
cutting pose.

Scene inputs `support_translation` (at most 5 cm), `release_support`, and
`cut_enabled` allow independent grasp/lift/release checks with the same
controller. `contact.cache_dir` selects the generated convex-collider cache.
Contact stepping requires the matching MuJoCo and mujoco-warp versions in the
lockfile; use `uv sync --locked` when an existing FK-only environment differs.

After severing, `contact.fragment_contact_damping` controls normal impact
dissipation. `fragment_linear_damping` and `fragment_angular_damping` are
nonnegative exponential velocity-decay rates in inverse seconds. They preserve
free gravity/contact motion and leave the pre-cut grasp controller unchanged.

### CUDA execution and scope

`backend.custom.voxel_cut.WarpRigidCut` samples every segment of the
observed polyline in order. A single remesh uses the field from the last
segment that changed material. The removal counter counts unique eroded
material cells. `backend.custom.voxel_components.VoxelComponents` treats a
positive signed distance as occupied. It joins adjacent z-runs across
faces, counts cells at the minimum index of each component, and retains
labels for the surface transfer. A compact result with more components
than its capacity must be rejected. The mesh path allows the maximum
possible component count. Small material islands and the closed-surface
test still use the configured thresholds.

`device.ContactStep` writes measured hand targets into
`NewtonRigidSolver.kinematic_buffers` with angular and COM velocities.
The Newton rigid solve, force matrices, averaging and uncapped fragment
damping run on CUDA. The contact graph samples the previous and current
material coordinates from the solved poses. A separate graph updates
the ordered distances for one polyline. It skips points only when the
distance to the segment's swept bounding box already exceeds the
previous distance plus a rounding margin. The force and tool records
share a single observation with the measured grip and clearance. Each distinct collision topology has its own
capture. The [controller](device_control.py) uses the shared
[FR3 solver](../../../src/litchisim/engine/robot/workcell/fr3_device.py)
for both mounts. It uses measured opposing forces, the pose of the free
tool and the position of the fruit. Calibrated hinge axes transform both
22-joint hands directly into the rigid solver's target buffers. The
[observation kernels](device_observe.py) query the current surface, both
hands' tactile centres and all left-hand visual boxes along the full
swept edge. Host FK reconstructs the visual arm links at snapshots.

The visible first contact uses the nearest 32 material vertices to
the actual edge. [SurfaceContact](device_visibility.py) ranks points and
checks their distance to the tool triangles in double precision on CUDA.
The host receives the minimum gap for the first-damage decision. Surface
vertices, faces and colours are materialized on the host on demand during
recording and mesh handoff. Step diagnostics, cut scheduling and the
one-time closed-mesh collider rebuild still involve the host. Each native scene owns an evolving mesh. Separate connectivity
and controller benchmarks do not include coupled contact or mesh changes.

Run `python -m benchmarks.check_voxel` and
`python -m benchmarks.check_wax_contact` on CUDA. For a throughput
measurement supply `--mask scan.npz --output /path/to/metrics.json` to
the voxel check. Run `python -m benchmarks.check_wax_control --output outputs/wax_apple_cut/control.json`
for independent force and pose fixtures with FK comparisons. The voxel input is a 3-D uint8 array named `mask` containing
the native material occupancy. This evaluates through and partial cuts
against an offline six-face reference for each world. Use the native
OVRTX command above to verify a complete episode.

### Policy-controlled cut

The registration module `demos.food.wax_apple_cut.rl_task` exposes
`LitchiSim-WaxAppleCut-v0` through the standard signal runtime. Select an
indexed CUDA device such as `cuda:0`. The [factory](rl_backend.py) enables
`rl.enabled` in memory. The checked-in demo still runs the entire scripted
sequence, including post-cut fragment contacts and withdrawal.

Each run first simulates the original approach and pickup on CUDA. At
`task.times.cut_start`, [ContactBatch](batched_contact.py) replicates the
Newton model and restores the solved joint and body states, controller
memory, last boundary poses, forces and solver warm starts. The material
is initially intact in every world. Selected resets restore the same
pickup and clear only those worlds' fracture histories and clocks.

A policy sends three normalized actions in X, vertical, Y order. The
default vertical velocity is −0.035 m/s and more negative values lower
the wrist. The bounded reference moves the right arm through the native
FR3 controller. Both hands continue force regulation. The observed knife
position and velocity come from the free rigid body. The actor also sees
fruit offset, measured finger and palm loads, both grasp predicates,
damage, projected cut coverage, blade clearance and its previous action.

[Fracture](batched_fracture.py) uses successive solved knife and fruit
transforms. Both loaded grasps are required, with sustained opposing
support and a half-voxel visible triangle test at first damage. A CUDA
mesh query finds candidate triangles among the nearest edge samples.
Coverage is the fraction of occupied YZ columns with removed material.
The separation distance is the distance between the two bulk voxel
centroids at fracture. Reward uses new material removal, measured
downward velocity under load, safe completion and action and hand-contact
costs. An unsafe split ends the episode without the success bonus.

The policy episode ends at disconnection. A completed world holds its
measured body state, forces, controller and material history through the
rest of the policy interval. A valid cut requires exactly two bulk
six-face components at the configured size threshold. The padded field
must also keep at least one of these components free of even diagonal
contact with any other material island. This conservative test rejects
ambiguous Marching Cubes bridges and can delay termination. The RL path
does not construct post-cut rigid fragments. Use the scripted run for
fragment motion and the closed-mesh collider transfer.

### Cutting resistance in the RL task

[CuttingLoad](cutting_load.py) uses the same physical response for one
and many worlds. A newly eroded voxel contributes once, at the first
crossing of zero distance. The GPU accumulates the number of crossings
and their index sums while sweeping. Their mean gives a material point
fixed in the fruit. The projected area increment is the removed volume
divided by the full kerf width, ΔA = N Δx³ / (2 r). No extra voxel field
is needed.

Each completed sweep sets a power budget P = G ΔA / Δt for the following
rigid tick. G is work per unit projected area, including both new faces.
The provisional 8 J/m² is an uncalibrated material parameter. The response
lags by one 5 ms tick. The last sweep at disconnection leaves no subsequent
contact tick. A repeated pass through an open slot supplies no new budget.
Unused work expires.

At each contact substep the relative point velocity includes each body's
angular motion about its COM. Its blade-plane component has speed u. The
load opposes that component only while it agrees with the measured advance
of the nearest moving edge segment. Its magnitude is the smaller of
P / sqrt(u² + u₀²) and m_eff u / h. Here u₀ is 0.002 m/s, h is the
contact step and m_eff includes both bodies' translational and rotational
inertia along the load direction. This bounds dissipative power by P and
prevents the cutting impulse alone from reversing slip. Equal and opposite
forces at one point give each body a torque about its own COM. Newton sends
the resulting world-space wrenches to MuJoCo before solving contacts.

The diagnostic signals `cutting_work_j` and `peak_cutting_force_n` track
the integral of resisting power evaluated before each substep and the
largest force so far. Set `rl.cutting_energy_j_m2` to zero to disable the
response. The analytic check covers effective mass, withdrawal and rotation.
Its optional CUDA comparison uses a common solved pickup for the loaded
cut, two zero-energy cuts and a raised-blade control. It also checks the
actual MuJoCo wrench, angular balance, work bounds and selected reset.

```bash
python -m benchmarks.check_wax_load --device cpu
python -m benchmarks.check_wax_load --output "$OUT/load.json"
```

Use an empty output directory, hydrated assets and the CUDA environment
of the scripted demo. The mixed control compares descent with a miss and
checks the registered observations, rewards, isolation and selected reset.

```bash
python -m benchmarks.check_wax_rl --controls --num-envs 2 --output "$OUT/controls.json"
python -m benchmarks.check_wax_rl --num-envs 1 --output "$OUT/native-1.json"
```

The cut control applies a slight inward wrist velocity while descending,
so both pieces can exceed the bulk threshold. The miss raises the tool.
A repeated pickup may settle differently, so compare load histories and
per-world outcomes along with speed.

The second command measures complete native physics ticks and validates
the cut separately. Repeat with larger batches as memory allows. The
default grid keeps two float32 distance arrays per world. The original
body field and blade geometry are immutable. Visibility and connectivity
reuse scratch for up to 256 worlds per CUDA batch, including partial
batches. All material distances and contact histories remain independent.
The memory check covers voxel and visibility buffers only. Newton needs
additional space. The contact graph needs an even number of substeps.
Any detected solver overflow invalidates the episode.

## Solver scope

The [scene](scene.py) uses
[`WarpRigidCut`](../../../src/litchisim/engine/backend/custom/voxel_cut.py) to
update the voxel field as the blade sweeps through the fruit. Count the sweep and
resulting cut as one prediction. Arm motion and remeshing for display stay outside
this count. The [policy backend](batched_backend.py) uses the same
`VoxelSweeps.advance` and `VoxelComponents.compute` kernels, with per-world
activation masks. Native Newton contact, hand control and the terminal
bridge check are coupled stages of the same task.
