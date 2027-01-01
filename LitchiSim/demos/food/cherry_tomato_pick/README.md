# Cherry tomato picking

This demo ports the current cherry-tomato assets and task sequence from
`git@github.com:yxsdev/cherry_tomato_sim.git` revision
`43610761c4f667dc24ac6b5f7d66b71ebf72c1a1` into LitchiSim's Newton runtime.
The selected workflow lays the bunch on the work surface, presses
`tomato_07` with the right arm, and grasps and lifts `tomato_10` with the left
arm. Both sides use the dual-FR3 carrier and the official left/right Wuji Hand
2 Beta2 `with_mount` geometry; there is no proxy gripper. The checked-in hand
assets are pinned to upstream revision
`4c1073d0a3ad1daaf6546d219db751d8448d3888`; see
[`wuji_hand2_beta2_official/PROVENANCE.md`](../../../data/runtime/robots/wuji_hand2_beta2_official/PROVENANCE.md).

The upstream split contains a stem and twelve fruits, `tomato_00` through
`tomato_11`. All twelve have independent contact, motion and breakable
attachments in the default scene. The upstream model supplies attachment
points for `tomato_02`, `tomato_07`, `tomato_09` and `tomato_10`. The other
eight use the closest stem and fruit vertices recorded in the metadata.
The four entries in `scene.detachable_targets` identify authored controller
targets. The scripted sequence picks one fruit.

The purchased tomato model and textures are stored under this demo with the
project owner's authorization. See
[`ASSET_PROVENANCE.md`](../../../data/runtime/cherry_tomato_pick/ASSET_PROVENANCE.md) for the exact source,
revision, imported files, and licensing boundary.

## Demo

**Category:** Food service.

[![Stem–fruit separation with the green calyx retained on the stem](../../../media/demos/cherry-tomato-picking.gif)](../../../media/demos/cherry-tomato-picking.mp4)

The OVRTX video opens on both arms approaching the bunch. An overhead
close-up shows the fingers clearing the adjacent fruit, then slows to half
speed as the picked tomato separates. The green calyx stays on the flexible
pedicel. Click the preview for the MP4.

See the [modeling integration](UPSTREAM.md) for the supported bunch,
compliant pedicels, harvesting and deposit preset, and OVRTX commands imported
from `orange0131/tomato_pick_sim`. The default press-and-pick configuration below selects one
harvest target on the supported bunch.

## Prepare and run

Rebuild the runtime meshes from the checked-in split OBJ source:

```bash
uv run python -m demos.food.cherry_tomato_pick.tools.import_assets
```

The demo-owned importer prefers the latest split OBJ directory. It applies the
upstream metre scale and `-90°` X assembly rotation,
emits separate centered render meshes for `tomato_00..11` plus the stem,
preserves UVs, and records source hashes in `data/runtime/cherry_tomato_pick/runtime/metadata.json`.
It also emits `tomato_fruit_basecolor.png`: source red fruit texels are
unchanged, while atlas regions unused by fruit are remapped to red with their
luminance retained. The stem keeps the untouched source atlas. This isolates
fruit material from Newton mesh-attribute reuse when a fruit rotates.
The standalone bilateral demo renders the stem and all twelve fruits as
separate shapes. Each fruit visual follows its own dynamic Newton body.
The legacy target/support/cluster outputs remain available to external users.
The older FBX and ZIP inputs remain supported for reproducibility.

The importer preserves the vertices duplicated at texture seams and converts
the source bottom-left UV convention to the runtime's top-left image convention
with `v_runtime = 1 - v_source`. Do not merge these vertices by position: the
single atlas contains both red fruit skin and green stem/leaf regions, so losing
a seam coordinate can visibly paint a tomato green. External replicated scenes
must keep the stem and individual fruits as separate render shapes and bind
`tomato_fruit_basecolor.png` to fruit shapes: object splitting alone did not
prevent rotated fruit from sampling green stem regions in Newton.

Run the scripted task:

```bash
uv run litchisim run cherry-tomato-pick --headless

uv run litchisim run cherry-tomato-pick \
  --frontend rerun \
  --live
```

## Offline OVRTX rendering

Capture the scripted harvest and render the measured poses from an overview
and a hand-detail camera:

```bash
uv run python -m demos.food.cherry_tomato_pick.render_ovrtx \
  --out outputs/cherry_tomato_pick/render_001 \
  --python /absolute/ovrtx-environment/bin/python
```

Use `--capture-only` to stop after physics validation and animated USD export,
or `--view overview` / `--view closeup` to select one view. `--second-device`
allows the two views to render concurrently. Camera placement is configured
under `render.ovrtx`. The existing Newton RGB-D cameras and HDF5 collection
are disabled for this offline path; their geometry and calibrated camera
transforms remain in the capture. Prepared collision meshes are cached below
the explicit output directory. The OVRTX interpreter needs the separate
[OVRTX environment](../../../README.md#render-a-demo).

The capture runs the prescribed dual-arm controller in LitchiSim. Newton
solves hand contact and the motion of all twelve fruits. After fracture
the wrist continues upward while contact retains the free fruit. OVRTX
replays the recorded poses and deformable meshes without advancing the
simulation. Runtime top-left UVs are converted to USD bottom-left coordinates
without merging texture-seam vertices. Camera-frustum diagnostics are omitted;
the worktop visual coincides with the configured physical ground plane.

The supported press-and-pick scene is presented on a propagation bench.
[greenhouse.py](greenhouse.py) writes a separate USD layer and its procedural
maps to `<out>/greenhouse/` and composes them over the captured stage. The
layer holds the finishes, lights, two film cameras, plant racks and one pruned
leaf on the bench. These props are visual only. The captured poses, meshes,
fruit UVs and calibrated cameras stay as recorded, and other configurations
render without the layer. Map paths are relative to the layer. The first run
compiles the materials and can take a few minutes before the first frame.

## Collect a synchronized episode

Enable the task-owned HDF5 recorder with YAML overrides. The headless command
below records the scripted harvest without also creating the generic offline
render cache:

```bash
uv run --locked litchisim run cherry-tomato-pick \
  --headless \
  --set recording.enabled=true
```

The default `recording.auto_increment=true` advances after the highest existing
episode number: `episode_000001.h5`, `episode_000002.h5`, and so on. Run the same
command for every collection episode; no filename override is needed. Existing
files remain protected. Set `recording.auto_increment=false` to require an exact
unused path, or pass `--set recording.overwrite=true` only when replacement is
intentional. A live Rerun view can be combined with collection:

```bash
uv run --locked litchisim run cherry-tomato-pick \
  --frontend rerun \
  --live \
  --set recording.enabled=true
```

The output uses the versioned `litchisim.episode/v2` HDF5 schema. All arrays
share the recorder timestamps, which default to the cameras' 10 Hz cadence.
It contains:

- RGB images in `frames/images/gemini_435le`,
  `frames/images/gemini_305_left`, and
  `frames/images/gemini_305_right`;
- forward depth in metres under the matching `frames/extra/*_depth_m`
  datasets, static calibration under `cameras/`, and per-frame
  `world_from_gemini_*` transforms for the moving wrist cameras;
- 54 joint positions and finite-difference velocities ordered as left FR3 7,
  left Wuji2 20, right FR3 7, and right Wuji2 20, plus both TCP poses and hand
  closures;
- TCP/closure control targets, the 10-D task command, tomato poses and
  velocities, fingertip contact forces, attachment state, phase, and task
  outcome flags.

The recorder sample rate must align with and cannot exceed either camera
sample rate. A normal completed run marks the final transition terminated when
the task reaches success, drop, or IK failure; an interrupted or otherwise
incomplete run is still finalized and marked truncated.

The scene also contains a fixed Orbbec Gemini 435Le RGB-D camera on a white
centre pedestal between the two arms, matching the mounting relationship in
the supplied laboratory photographs. Its procedural enclosure follows the
[published 138.5 x 40.5 x 70.0 mm envelope and 95 mm stereo baseline](https://www.orbbec.com/gemini-435le/).
The photo-derived optical pose, look-at target, mount dimensions, 94 x 68 degree
field of view, clipping range, resolution, and sample rate are all owned by the
top-level `camera` section in `configs/cherry_tomato_pick.yaml`. The default
320 x 200 Newton preview publishes aligned color and forward-depth images under
`sensors/gemini_435le/`; replace the YAML pose with a measured hand-eye
calibration before treating the output as real-to-sim extrinsic ground truth.

Two Orbbec Gemini 305 RGB-D cameras are mounted beside the left and right
Wuji2 wrist connections through photo-matched outboard brackets. The optical
origins sit 80 mm outboard of their wrist frames, leaving clearance around the
FR3 flange and link housing. Their procedural
models use the [published 42 x 42 x 23 mm housing, 18 mm stereo baseline,
94 x 68 degree color field of view, and 4 cm minimum operating
range](https://www.orbbec.com/gemini-305/). Both cameras move rigidly with their
respective Wuji2 root frames and publish independent color and forward-depth
images under `sensors/gemini_305_left/` and `sensors/gemini_305_right/`. The
photo-derived `wrist_cameras.mounts` transforms are initial estimates; replace
them with measured camera-to-wrist extrinsics before collecting calibrated
data.

The sequence follows the current upstream behavior design:

1. both arms approach the bunch;
2. the right Wuji2 extends its index finger onto the opposite endpoint and
   keeps the other fingers folded away;
3. the left Wuji2 reaches and forms a thumb/index/middle fruit grasp;
4. the left arm lifts until the pedicel fails;
5. the detached fruit remains physically retained in the closed left hand.

The pedicel has no synthetic line primitive. Before failure, only the purchased
stem mesh is visible. After failure, the target mesh separates from the bunch;
there is no green line or other visual connection left behind.

## Detachment model

The main branch is held in a fixture. Each fruit has a 20 g free body,
a convex hull from its own scan, and a short compliant pedicel. The model
combines a quasi-static beam with a six-axis junction in series. The
displayed stem and calyx follow the beam solution. The material and common
1.4 mm radius are provisional. The model uses small-strain kinematics and
has no calibration against measured fruit tissue.

The break force is 2 N, taken from the upstream tensile prototype.
The runtime combines positive tension and lateral peel in quadrature.
Compression reduces the shear contribution by 0.30 times the compressive
force. Torque influences motion without entering the failure threshold.
A 30 ms exponential moving average filters the normalized load. The
filtered load must reach at least 1 for 80 ms continuously while armed.

Either hand can initiate a pick. Its thumb and at least one other finger
must each exert 1 N or more on the same fruit for 100 ms.
A 5 mm translation or 0.08 rad rotation of the
thumb relative to the branch arms that joint while the grasp holds. Lost
contact resets the hold. A pinch across two different fruits cannot arm
either one. The 2.5 ms physics update uses the preceding solved contacts.
Pad and distal hulls supply the pinch forces. The other finger links also
collide. Each surface has a 0.70 mm margin and the detection gap is 1 mm.

After release the wrist rises another 36 mm over 0.50 s. Friction must
retain the fruit with at least 0.10 N of opposing contact for 0.10 s.
The scripted check requires right-hand support, at least 20 mm of lift
from the measured fracture position, and release of the selected fruit
alone. The RL harvest distance uses displacement from the original
attached position. The two distances can differ.

## Solver scope

The [default configuration](../../../configs/cherry_tomato_pick.yaml)
enables `scene.interactive_cluster` for [press and pick](press_scene.py)
and the headless RL backend. [Newton](backend.py) integrates rigid motion
and frictional contact. [The cluster adapter](cluster.py) maps the split
meshes and measured contact matrix to the existing
[compliant attachment and failure solver](../../../src/litchisim/engine/backend/custom/docs/tomato_attachment_failure/README.md).
Its CUDA path updates the restoring wrench, tension and peel, filter,
overload time and release state together. The solver uses float32 at run
time and precomputes the material matrices in float64. Check isolated
loads as described in its documentation. In the full demo, check for
unintended releases and hand intersections against the displayed meshes.

The scene exposes `fruit_attachment_load` and `fruit_detached` in the
metadata's fruit order. OVRTX captures the per-fruit scalars under
`task/<fruit>/`. The separate multi-fruit deposit preset keeps its own
moving-support model. The camera ISP and OVRTX stage conversion process
observations and render geometry without changing physical state.

### GPU control and observation boundaries

The supported press-and-pick preset enables `robot.device_control`. At
setup the MJCFs supply the hinge axes, mesh transforms and joint limits.
The script supplies only the phase endpoints. The [CUDA controller](device_control.py)
interpolates the Cartesian targets or integrates a ten-channel policy command.
It reuses the [FR3 device solver](../../../src/litchisim/engine/robot/workcell/fr3_device.py)
for double-precision FK and IK, computes Wuji2 hinge motion and writes
the Newton pose and velocity buffers on the same device. Both arms keep
their previous joint positions if either IK solve fails.

[Device feedback](device_feedback.py) reads Newton's aggregate and
fruit-specific contact forces, filters each closing finger independently
and updates support, retention, release and task success at the physics
rate. Retreat begins at the wrist pose and time of the measured release.
The [registered RL adapter](rl.py) selects [one Newton model](cluster_dynamics.py)
with a copy of the fixed cluster and both hands in each world. Each copy
retains all twelve fruit joints and all driven finger and pad hulls.
Newton filters pairs of immovable bodies before contact generation.
The MuJoCo solver already discards those pairs. All pairs involving a
dynamic fruit retain their original collision rules. Contact order may
change, including small differences in the solved poses and local
differences in the pressure field.

The [rollout](batch.py) consumes a CUDA tensor of shape `(worlds, 10)`.
Every physics step updates both arms, contacts, loads, pressure and
control history on the device. The controller holds both arms on an IK
failure in that world. The `solver_overflow` signal retains the solver
capacity flags until reset. Nonzero flags suppress success and terminate
the affected episode as an invalid state. Newton reports shared contact
buffer overflow in every world and local constraint overflow only in the
affected world. Selected resets clear both Newton state buffers, warm
starts, capacity flags, attachments and feedback in place.
Training samples XY, strength and mass on the GPU
using each world's episode counter. Identical seeds reproduce the new
sampler's sequence, which differs from the host sampler.

This path supports the fixed, single-pick CUDA fixture with rigid convex
contact. It uses the Cartesian policy or the scripted wrist trajectory.
The visual runner, direct joint or pose setters, host controller and
moving-bunch deposit preset retain their scene interfaces. They do not
use replicated dynamics.

The scripted runner reads back state at camera, recording, display and
verification boundaries. At those points MuJoCo reconstructs visual
links from the solved joints and the host prepares the pedicel meshes.
OVRTX replays those samples offline. To compare with the original host
controller on the same cluster, set `robot.device_control=false`. The
cluster attachment solver still requires CUDA.

### Optional MuJoCo reference

[DetachablePedicels](../../../src/litchisim/tasks/cherry_tomato_pick/mohr_coulomb.py)
is a CPU reference for offline comparison. It shares the tension and peel
formula. Its cluster-wide grip policy differs from the default same-fruit
contact test. This reference needs a
MuJoCo model with a `stem` body, independent fruit bodies and a thumb
geom (`scene.thumb_geom`, default `left_thumb_elastomer`). Initialize it
after refreshing kinematics at rest. For multiple fruits, list the target and other
breakable bodies in `scene.breakable_fruit_names` and specify their
`scene.fruit_attachment_local_m` vectors. Use one instance per episode.

At each physics step pass the current model, data, a mapping of fruit
names to contact forces in newtons (thumb first), and time in seconds to
`evaluate`. Add its output to a fresh `xfrc_applied` buffer for this step.
The filter compares combined tension and peel against the break force.
Compression reduces the lateral contribution by 0.30 times its magnitude.
A grasp across the attached cluster can arm a loaded fruit after the
hold and motion gates. Check `detached_names` for the individual results.
This model requires external contact measurements and does not run as a
second constraint in the default demo.

## RL design and upstream comparison

Task ID: `LitchiSim-CherryTomatoPick-v0`

The latest upstream tomato contribution is a behavior/waypoint design, not a
tomato-specific RL task. Its `policy/` directory deploys a DP3 checkpoint from
the older lemon-picking workflow. That distinction determines what is safe to
merge:

| Contract | Upstream DP3 path | LitchiSim tomato task |
| --- | --- | --- |
| Learning mode | Offline imitation checkpoint inference | Online PPO environment |
| Task data | Existing lemon demonstrations/checkpoint | Tomato-specific physics, rewards, resets, and terminations |
| Observation | 1024 fused XYZRGB points plus joint history | 221-D actor with proprioception, task geometry, attachment state and tactile feedback, 236-D privileged critic |
| Action | 29 absolute joint targets: left FR3 7 + left Sharpa 22 | 10 bilateral task-space velocity/yaw/closure commands |
| Right arm | Deterministic scripted motion outside policy action | Policy-controlled support arm |
| Success definition | External lemon workflow checks | Support + grasp + load + irreversible break + retained separation |

The merge therefore imports the new object split, endpoint mapping, hand
profiles, `xyzw` orientations, and press/reach/grasp/lift phase ordering while
retaining LitchiSim's trainable bilateral control contract. Reusing the lemon
checkpoint or silently changing the tomato action space to 29 left-side joint
targets would not be task-equivalent. A future vision-policy adapter can add
the upstream-style dual-camera point cloud as another observation group while
keeping the current physics and success semantics.

The normalized action is:

| Index | Command | Scale |
| --- | --- | --- |
| 0..2 | left harvest TCP linear velocity XYZ | 0.10 m/s |
| 3 | left TCP world-Z yaw rate | 1.5 rad/s |
| 4 | left Wuji2 closure rate | 2.0 s⁻¹ |
| 5..7 | right support TCP linear velocity XYZ | 0.10 m/s |
| 8 | right TCP world-Z yaw rate | 1.5 rad/s |
| 9 | right Wuji2 closure rate | 2.0 s⁻¹ |

Rewards are staged around right-side support, left-hand reach and grasp,
increasing attachment load, detachment, post-fracture separation, retained
success, and safe actions. Episodes terminate on success, a dropped fruit,
invalid kinematics/numerics, or timeout. Training resets randomize bunch XY,
fruit mass, and break force.

Run a framework-neutral smoke rollout:

```bash
uv run litchisim rl smoke \
  --registration-module demos.food.cherry_tomato_pick.rl \
  --task LitchiSim-CherryTomatoPick-v0 \
  --config configs/cherry_tomato_pick.yaml \
  --device cuda:0 \
  --num-envs 1 \
  --policy random \
  --steps 20
```

Run one bounded PPO update after the smoke passes:

```bash
uv run --extra rl litchisim rl train \
  --registration-module demos.food.cherry_tomato_pick.rl \
  --task LitchiSim-CherryTomatoPick-v0 \
  --config configs/cherry_tomato_pick.yaml \
  --device cuda:0 \
  --num-envs 4 \
  --num-steps-per-env 16 \
  --max-iterations 1
```

### Native rollout checks

Use the configured CUDA environment and the same FR3, Wuji2 and split
tomato assets as the demo. Set `RUN_ROOT` to a fresh output directory.
These checks run the registered task with policy actions from pregrasp.
They cover partial resets and independent commands. The control case
includes a pick, a miss, a drop and a sustained grasp without a pull.

```bash
python -m benchmarks.check_tomato_pick_batch --num-envs 1 --output "$RUN_ROOT/one.json"
python -m benchmarks.check_tomato_pick_batch --num-envs 4 --controls --output "$RUN_ROOT/controls.json"
python -m benchmarks.check_tomato_pick_batch --num-envs 64 --randomized --probe-steps 2 --output "$RUN_ROOT/reset.json"
```

Full runs use nominal mass and strength for a repeatable harvest. Timing
covers five synchronized windows during approach and closure, including
the eight physics updates per action, pressure, RL outputs and validation
reductions. Full runs require every world to meet its expected terminal
condition. Use `--probe-steps` only for early capacity checks. They cannot
verify detachment or success. Change the world count in a fresh process
for each size and check device memory and overflow flags.

### Other consumers

LitchiSim also exposes
`litchisim.tasks.cherry_tomato_pick.CherryTomatoAttachmentFacade` plus a
content-addressed single-root carrier view and the tracked detailed visual-asset
paths for LitChiMimic's replicated Newton Environment. That view takes nominal
arm/hand servos from [robot_actuators.xml](../../../data/runtime/cherry_tomato_pick/robot_actuators.xml), with one
position actuator per controlled joint. It preserves the shared carrier's
geometry, passive properties and coupling constraints; the shared MJCF and
standalone demo remain unchanged. The task-owned facade is
device-native fixed-weld fracture state only: it consumes solver-owned
activation and reaction views and never applies a body wrench.
LitChiMimic decomposes the measured weld reaction against a configured world-
frame break direction. Its flat-bunch task breaks only under upward tensile
load, publishes lateral shear separately, and does not allow shear or wrist
torque to detach the fruit. The visual accessor
lets an external one-world recorder attach the separate stem and twelve fruit
meshes as non-colliding render geometry without replacing analytic training
collision. The source provides explicit attachment anchors for
`tomato_02`, `tomato_07`, `tomato_09`, and `tomato_10`; metadata clearly marks
the other eight all-fruit task anchors as reproducible closest stem/fruit
source-vertex pairs rather than source-authored ground truth. In LitChiMimic,
all twelve fruits are independent physical bodies and balanced episode targets;
LitChiMimic owns its separate observation, reward, reset, terminal, metric, and
native PPO contracts and does not import this demo's RL runtime.

## Fingertip pressure

Both harvesting presets enable `tactile_field`. The shared
`MeshTactileSensor` consumes Newton's individual solved contact forces and
positions after the last substep. The ten Wuji2 sensor pads use grids fitted
to their own collision geometry. Fruit and stem contacts use the local
curvature of the collision mesh. Each compressed pad distributes its load
over a finite footprint. The Hertz-like approximation and effective material
parameters describe simulated pressure. They require calibration for a
specific physical sensor. Distal-link contacts can contribute to grip-control
forces outside the instrumented pad.

The pressure field uses Pa and `(finger, row, column)` order, left hand then
right hand, with thumb, index, middle, ring and little finger on each hand.
Both episode recorders store it as `tactile_pressure_Pa` at robot sample
times. The RL actor and critic receive a 4 by 4 average-pooled map per finger
in MPa on the GPU. The scripted controller still uses its force thresholds.
Set `tactile_field.enabled: false` to load policies trained with the original
observation dimensions. Select `tactile_field.rigid_contact_model: point`
for a same-shape ablation. Disabling the field restores 61 actor and
76 critic inputs.
