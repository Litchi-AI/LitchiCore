# Banana peeling

One hand steadies the banana while the other pinches the stem, pulls it back to open the neck, then turns the wrist and draws the flap down the curved body toward the far end. At the end of the first stroke the hand holds one broad flap open. A crack can initiate at any loaded skin interface. The wrist motion follows the first peel at 3–5 seconds in [Pavel Danilyuk’s video](https://www.pexels.com/video/a-person-peeling-a-banana-4386642/).

The default GPU shell benchmark shows both mounted arms at a kitchen counter before
moving in to show neck rupture and the descending peel. The support hand
loads the skin through the pads in contact at the start of the stroke.
Both arm trajectories and the flesh pose are prescribed. The counter and
bowls are visual fixtures. Set `render.prep_station: false` to use the source
furniture and the configurable automatic view.

## Upright, motor-driven workcells

Set `robot.dynamic: true` and `sim.num_envs` for independent CUDA workcells.
The renderer records the first workcell. Use a fresh output directory.

```bash
uv run --locked litchisim run banana --headless --set robot.dynamic=true
uv run --locked litchisim run banana --headless --set robot.dynamic=true --set sim.num_envs=4
uv run --locked --group ovrtx --python 3.12 litchisim demo render banana \
  --dynamic --out outputs/banana/upright --width 1280 --height 720 --samples 24
```

The [shared workcell](../../../src/litchisim/engine/robot/panda_sharpa_pair.py)
runs two Panda arms and two Sharpa Wave hands. Newton's SolverMuJoCo integrates all 58
motors with joint feedback, bias compensation and capped effort. The
[controller](upright.py) starts with one hand around the lower end of an
upright fruit. Inward finger torques load a free rigid body with a curved
capsule envelope. Gravity, friction and contact determine its pose. The
other hand reaches for the stem and draws one strip down to the middle.

The upper thumb and index finger drive the existing shell's compliant
contact pads from measured joint motion. Each shell step returns the two
resultant loads to the finger links and applies their opposite loads to
the free fruit. The exchange includes low-pass filtering and a one-step
lag. The shell uses the initial gravity direction in the moving fruit
frame. The support hand contacts the outer profile of the attached skin
through the rigid proxy. Only the two pulling pads contact the movable
flap. The model omits detailed finger tissue and the inertia of the moving
reference frame. Material and grip coefficients are illustrative.

Verification checks the grip, inter-arm contacts, stability of the free
fruit, axial crack reach, a single moving band and the exposed patch.
Each completed workcell receives the same upright checks, including worlds
controlled by a policy. A failure raises after all reports are collected.
The initial pose, wrist IK and desired motor angles and rates are prepared
once. The [CUDA controller](upright_batch.py) advances eight 1/1920 s
Newton steps per shell command at the default rates. It measures the actual
pad transforms in the fruit frame, then converts the final shell substep's
normal and grip multipliers to forces. The filtered loads act at the moving
pad centers, including each body's moment arm. The rigid solver and the
controller use single precision. Small contact differences can change
crack paths. The moving-frame approximation targets a supported fruit,
so a dropped fruit is outside the validated peeling regime.

### Device actions

Pass contiguous Warp arrays on the simulation device to `setup.step(t, inputs)`.
Every row addresses a separate workcell. The coupler retains the standard
wrist reference and accepts these independent actions. The default
controller approaches for 0.67 s, permits new contact acquisition through
0.98 s and then pulls. Until contact occurs, a positive force request
cannot attach the skin. The two pads can be released independently.

| Input | Shape and type | Effect |
| --- | --- | --- |
| `motor_torque_nm` | `(N, 58)` float32 | Residual torque added to bias compensation, PD feedback and support preload before motor saturation. Omit for zero residual. Each side has 7 arm then 22 hand joints, left side first. |
| `pad_preload_n` | `(N, 2)` float32 | Nonnegative thumb and index force limits, capped at `grip.preload_n`. Holds its last value until changed or reset. Zero releases the pad. Restoring force during the pull tries to acquire the current contact for one tick. |

For example, use the standard reference with a smaller thumb force in
world one. Both the action and observed state can stay on CUDA.

```python
from pathlib import Path

import warp as wp
import yaml
from demos.food.banana.scene import build

cfg = yaml.safe_load(Path("configs/banana.yaml").read_text())
cfg["robot"]["dynamic"] = True
cfg["sim"]["num_envs"] = 2
setup = build(cfg)
scene = setup.runtime_backend
device = scene.solver.device
effort = wp.zeros((2, 58), dtype=float, device=device)
force = wp.array([[5.0, 5.0], [2.0, 5.0]], dtype=float, device=device)
setup.step(0.0, {"motor_torque_nm": effort, "pad_preload_n": force})
joints = scene.robot.rigid.data.qpos
reaction = scene.robot.reaction
scene.reset()
setup.close()
```

In upright mode `setup.runtime_backend` is the coupled scene. Its
`solver.worlds` holds the shell state and `robot.rigid.data` holds the
actuated mechanisms and free fruit in MJCF order. Use `scene.reset()`
for a synchronized full-batch restart. This restores both solvers, the
motor clock, preload, grip, filtered load, damage and observations.
The demo runner advances all rows together. Use the training batch below
for per-world control clocks and partial resets.
Read `scene.batch.results` and `scene.batch.failures` after verification.

The horizontal demonstration uses the full shell and starts each
peeling pad at `grip.preload_n` (5 N). To try a gentler pinch without
changing the force limit for live control, pass
`--set grip.prescribed_preload_n=4.5`. This option only affects the
prescribed horizontal grip. Override `pad_preload_n` during the solve
to change the applied grip.

Each corner accumulates contact corrections in the order of the original
rest pairs, independent of which endpoint it occupies. This removes
scheduling-dependent summation at closing seams. Fracture can still
depend on the contact history, mesh resolution and controller.

## CUDA training batch

[TrainingBatch](training.py) combines the two actuated arms, a free fruit
and a breakable shell. Each world has its own input cursor and motor clock.
The six policy inputs set a reference speed, three torque offsets and two
pad preloads. The measured fingers, shell contact and returned forces
determine whether the hand misses, slips or peels.

```python
from demos.food.banana.training import TrainingBatch

batch = TrainingBatch(8, "cuda:0", seed=0)
try:
    batch.reset(None)
    obs = batch.observe()
    action = batch.nominal_actions()
    action[1, 2] = 1.0  # lift the pinch away from the stem in one world
    for _ in range(batch.horizon):
        reward, success, failure = batch.step(action)
        obs = batch.observe()
        # The caller owns episode ends, timeouts and selective reset.
finally:
    batch.close()
```

Inputs are float32 CUDA tensors of shape `(N, 6)` in `[-1, 1]`. The
nominal row is `[1, 0, 0, 0, 1, 1]`. Starting poses are fixed for
matched trials. The constructor accepts a seed for the shared interface.
There is no randomization in the batch. The simulator returns float32
rewards and two Boolean flags, each of shape `(N,)`. Reset any subset
with a Boolean CUDA mask of shape `(N,)` or use `None` for all rows.
Reset restores the initial motor state, bias, solver warm starts, skin
geometry, fracture history, friction anchors, moments, load filter,
observations and reward potential. The next solve rebuilds the
contact lists. CUDA events order simulator work against the caller's
current PyTorch stream.

| Index | Command |
| --- | --- |
| 0 | IK reference rate `min(2, 1.5 * (1 + a))`. A value of −1 holds the current reference while the physical simulation continues. |
| 1 | Right arm joint 1 torque, ±32 N m. |
| 2 | Opposing right arm joint 2 and 4 torques, −80 and +80 N m times the action. |
| 3 | Right arm joint 7 torque, ±6 N m. |
| 4, 5 | Thumb and index force limits, independently mapped from 0 to 5 N. Zero force releases that pad. |

The residual torques use a first-order filter with gain 0.06 per shell
command before normal motor saturation. The capture interval follows
the input cursor on the original eight-second IK reference. Stopping
the reference does not freeze an existing crack or maintain a grip
without contact. The reference reaches its final pose after four seconds
at maximum rate. Continuing to pull after a successful state can cause
additional damage.

`observe()` returns a float32 CUDA tensor of shape `(N, 44)`. The two-pad
channels use thumb then index. The tool coordinates are in the upright
fruit frame. Distances in the table are divisors for normalization.

| Zero-based columns | Measurement |
| --- | --- |
| 0–5 | Midpoint offset from the stem grasp center / 100 mm and index-minus-thumb span / 20 mm. |
| 6–17 | Two pad velocities / 0.2 m/s, then two filtered reaction vectors in N. |
| 18–23 | Active corners / 16, force limits / 5 N and maximum anchor slip / 6 mm per pad. |
| 24–31 | Core translation in mm, vector part of its quaternion times 20, support force / 25 N and loaded digit count / 5. |
| 32–39 | Broken edges / 32, longitudinal reach / 100 mm, detached bond area fraction, released area displaced over 8 mm, distal bond loss, downward draw / 100 mm, longitudinal crack length fraction and maximum triangle edge stretch. |
| 40–43 | Requested rate / 2, fraction of the reference traversed and the nearest shell gap / 20 mm at each pad. |

### Physical score and resolution

Reward is the change in a potential computed from surface proximity,
active grip, longitudinal fracture, displacement of released material,
pull distance, slip, core drift, excessive stretch and unintended tearing.
There is no clock term or terminal bonus. A successful row has both
pads gripping, at least three supporting digits, 55–95 mm of longitudinal
crack reach, at least 85% longitudinal crack length in the body, at least
8% lifted bond area and at least 90 mm of draw. Failure includes an empty
pinch more than 40 mm from the grasp center, arm collision, a speed
violation, over 5 mm drift or 5 degrees tilt, excessive reach, distal
loss above 1.5%, stretch above 2.5 or solver errors. A paused hand can
time out without either flag. The policy horizon is 200 steps at 40 Hz.

Each policy step covers six shell commands at 240 Hz with four motor
steps per command. The training preset uses a 960 Hz motor solve with
tolerance `1e-7`, the second native mesh reduction (1,680 corners),
seven shell substeps and ten XPBD iterations. Material, grip and slip laws
are shared with the upright demo. Coarser edges change the available
crack paths and can release a substantially wider flap. Online lifted
area is a bond-weighted displacement measurement. The original offline
grade also measures flesh exposure, patch continuity, the moving band
and shell connectivity. Use the full demo settings and grade when
comparing against the original task.

### Regression and timing

Run the [training benchmark](../../../benchmarks/banana_training.py)
from the project root with the demo assets, CUDA runtime and an existing
output directory. The mixed test checks contact, miss, slip, independent
pad release, force balance, return loads, paused input, CUDA transfer
guards, selective reset and replay. Timing varies the first right arm
joint residual from 0 to 0.1 N m and includes the complete scene,
policy observations and scores. It integrates all 200 steps even
after a terminal state. Reports distinguish first terminal outcomes
from final states and compute the additional offline geometry grade
on world zero. Setup, two warmup steps, resets and offline readbacks
are outside the synchronized timing windows.

```sh
python -m benchmarks.banana_training --check --output "$OUT/controls.json"
for n in 1 64 512 4096
do
  python -m benchmarks.banana_training --num-envs "$n" --output "$OUT/training-$n.json"
done
```

## Implementation

The task welds the source skin pieces at coincident rest positions into one closed surface. The original flesh remains a separate collider. The simulation mesh is derived from the asset's quad subdivision. Each internal edge joins two independently moving triangles. The shared `DeviceFractureShell` integrates stretch, bending, mixed-mode cohesive fracture, breakable flesh adhesion, pad contact and finite-friction grip on Warp. In the banana material both ends of an edge share the maximum tensile damage history. A released interface transmits no tension or bending.

The longitudinal material field follows a centerline fitted to geodesic cross-sections of the intact fruit and is projected onto each face. Fiber-aligned tension stiffens the sheet. Cutting across the fibers requires a higher peak traction and more fracture work, with a continuous angular transition. The protruding stalk has axial reinforcement. A finite band near its junction with the flesh has its own transverse peak traction and fracture energy. The band has the same properties all the way around. Its center and transition widths are measured relative to the unloaded flesh and free stalk. The body retains a high resistance to cutting across its fibers. The local tensile, shear and bending reactions determine which sector opens first and which connection survives to pull the flap. The material contrast is qualitative. Pedicel weakening has been observed in experiments on ripe banana fruit. [Imsabai, Ketsa and van Doorn (2006)](https://doi.org/10.1016/j.postharvbio.2005.10.001). Grip acquisition uses physical pad contact over the whole skin. The preset hand motion supplies the load; crack initiation, direction, branching, arrest and flesh detachment come from the solve.

The body tissue grades in with depth from the unloaded flesh tip, uniformly around its circumference. Its membrane and flexural stiffness are lower than at the neck, so it can stretch and fold before transmitting the full load to the crack front. Peak traction and fracture energy are separate material fields. The higher body fracture work extends cohesive softening, while lower peel–flesh adhesive stiffness allows the fold to advance under smaller loads. Initial contact area and pith thickness are determined by the fitted resting geometry. The material coefficients are effective values for this demo.

The peel has a fibrous outer shell and compliant inner pith. The nearest points on the unloaded flesh triangles define the lining over the fruit body. Beyond the flesh tip it tapers to a free stalk lining. These material offsets set the shell-to-flesh contact distance and pith mass per unit area. The shared Warp foundation takes compression and the cohesive interface takes opening and shear. The body interface begins to soften at 0.42 mm of effective opening and loses its remaining traction at 4.284 mm. Mass-proportional velocity damping in the shell predictor dissipates transient recoil. This is an effective simulation-frame damping coefficient. Peeling irreversibly releases the local bonds. The outer shell carries the effective in-plane and bending response. The pith has lumped inertia and effective normal compliance. It has no separate volumetric degrees of freedom. Self-contact still uses the outer-shell particles.

The peel renderer transports the inner lining through the same face deformation and intact connections as the exterior. Walls at a live crack connect the two surfaces. The fit check measures area-weighted thickness and the 95th-percentile positive gap and penetration of the surviving bonded lining at triangle centroids. Body area starts 10 mm inward from the flesh tip. A bond weight of at least 0.95 counts as full initial contact.

The visual mesh retains the original UVs. Face-local transport stitches adjacent render corners only while their physical connection survives. The yellow exterior and lighter interior follow the solved peel. The flesh uses the asset's rigid pose and a compliant contact foundation. The finger pads are effective contact spheres and self-contact is particle based. Cracks follow simulation edges. The coefficients express a qualitative fiber bias and have not been fitted to banana tissue measurements.

## Solver scope

[`DeviceFractureShell`](../../../src/litchisim/engine/backend/custom/fracture_shell.py)
advances a deformable shell with breakable interfaces. A loaded shell patch can test
bending and separation independently of the fruit. Core contact, pad capture and
self-contact are constraints in that solve. The independently reused bilinear damage
law (`_damage_value` in Warp) predicts damage from opening.

Both modes use the same XPBD force limit. Actual positive contact pressure
acquires each corner during closure. Each pad shares its finite preload
among the captured corners with unit friction coefficient. At the command
rate [slide_patch](../../../src/litchisim/engine/backend/custom/fracture_shell_grip.py)
moves a saturated spring's anchor along the pad sphere by the excess
tangential displacement. Escape is measured from the original capture
point. This prevents accumulated slip from extending the patch indefinitely.
The shell still determines crack initiation, propagation and arrest from
the computed tractions and bending moments.

## Changing the grip and pull

The stock controller reads `grip.bend_back_joints_deg`. Each row contains elapsed source time and seven native joint angles in degrees relative to the grasp. Optionally append seven angular velocities in degrees per source second to every row. The stock stroke uses these tangents to pass continuously from the backdraw into the descending pull. Cross-section centers of the flesh set the direction of the draw, with an offset for the folded peel. Sampling 175 poses of the stock grasp measured up to 1.5 mm of overlap with the supporting hand. The arm follows the timed joint trajectory. The material determines when the neck opens. Angle-only tracks retain their shape-preserving interpolation. The shared runner also accepts custom configurations. Copy `configs/banana.yaml` and optionally add a `pad_track` list under `grip`. Each sample contains `t` in seconds, `centers_m` as two world-space XYZ positions, and `phases` as two integers. Start at time zero and increase the times strictly. Positions interpolate linearly; phases hold until the next sample. The pads can approach, grip, pull and release at independent times. A new acquisition after release can address another location. A custom track displays the two physical tools in place of the source peeling arm.

A controller can also send `pad_positions_m` (2 × 3), `pad_rotations_xyzw` (2 × 4) and `pad_phases` (2) to `DemoSetup.step(t, inputs)`. Phase 0 approaches, 1 acquires contact, 2 pulls and 3 releases. Positions are world-space meters. Use `grip.virtual_pads: true` to visualize a live controller. Grip positions specify the load and may be anywhere on the surface.

For independent virtual tools, leave `robot.dynamic` false and pass all
three fields as contiguous `(N, 2)` Warp arrays of `wp.vec3`, `wp.quat`
and `wp.int32` respectively. The same `pad_preload_n` input is available.
The host forms above broadcast to all rows and incur an explicit upload.
Dynamic hands accept motor and force actions only.

For example, add this under `grip` to pull outward from the side of the fruit with the first pad. The second pad stays released. Run the modified file with `litchisim run banana --headless --config path/to/banana.yaml`.

```yaml
  pad_track:
    - {t: 0.0, centers_m: [[-0.045211, -0.441653, 0.688586], [0, 0, 1]], phases: [1, 3]}
    - {t: 0.08, centers_m: [[-0.045211, -0.441653, 0.688586], [0, 0, 1]], phases: [2, 3]}
    - {t: 0.85, centers_m: [[-0.021686, -0.414696, 0.675784], [0, 0, 1]], phases: [2, 3]}
```

The verification report measures fully broken skin edges, summed crack length, maximum open crack gap and detached flesh-bond area separately. The default episode checks that one connected skin remains. It checks the fold and requires the first stroke to expose at least 11% of the flesh body surface. At least 90% of that exposure must be in one connected patch. Three area-weighted quadrature samples per flesh triangle cast rays along the local outward normal against the deformed outer skin, inner lining and crack walls. This measures uncovered surface independently of the camera. The default grip and material coefficients were tuned together for this first stroke. It measures adhesion loss and displacement over the farthest 38% of the initial surface distance from the pinch. These regions affect verification only.

At output cadence the stock episode also measures the pinch midpoint and the area-weighted RMS speed of skin face centers already displaced more than 12 mm, both in the flesh frame. These speed checks cover the middle 15–95% of the pull. Over the full stroke the default configuration also checks initial travel toward the stem, neck rupture before the highest pinch position, and subsequent descent and advance toward the opposite end in the flesh frame.

At every output frame, the stock task also measures the two lips of fully failed edges more than 7 mm down the fruit. If both adjacent faces have travelled over 4 mm in the flesh frame, it counts their mean endpoint separation as a slit in the moving flap, including at the fold beside the flesh. The peak opening must stay below 4 mm.

The pedicel check observes newly broken cohesive edges at the output cadence. It measures their angular coverage around the neck before a fiber-aligned crack first reaches the body 20 mm from the flesh tip. It also measures the angular extent of the largest connected neck crack, the length-weighted fraction of body cracks within 30 degrees of local fibers, and their axial reach. A section 25 mm from the flesh tip measures the circumferential width of skin displaced at least 4 mm. Distinct moving intervals at least 1 mm wide count as separate bands. The default episode requires one such band, one connected skin and retained adhesion at the supporting end.

## Reproduce

### Simulate

From the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets banana --fetch
uv run --locked litchisim run banana --headless
```

Use `--duration 1` for a short solve. The shared runner invokes the task's
verification callback after stepping; the complete episode also checks task
completion. See [asset management](../../../data/README.md#fetch-and-verify-a-pack) for
selective downloads and checksum verification.

The original banana scenes were commissioned by and belong to the project
owner. They and the derived banana assets are released under Apache-2.0.
For the offline Blender reference workflow, fetch the original scene and its
robot dependencies with `litchisim demo assets banana --source --fetch`.
Place the separately supplied reference bundle in
`data/runtime/local/banana/reference_v1/` or pass its path with `--inputs`
to `python -m demos.food.banana.reproduce`.

### Render with OVRTX

Use the [OVRTX environment](../../../README.md#render-a-demo), then run:

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render banana \
  --out outputs/banana/run_001
```

LitchiSim runs the task, verifies the result and exports the measured surface
samples to `bundle/episode.usdc`. OVRTX writes `render/demo.mp4`; the run also
contains `verification.json` and the resolved configuration. Use a fresh output
directory. `--capture-only` exports the solved episode without rendering;
`--render-device` and `--python` can select a separate OVRTX GPU or interpreter.

The render adds a kitchen look layer from `kitchen.py` and `finishes.py` under
`bundle/presentation/`, with its generated maps beside it. The layer changes
materials, lights and rear fixtures only. The recorded meshes, poses and focal
length stay as solved. For the upright film with its own camera path, add
`--dynamic --width 1920 --height 1080 --samples 32`. To use another look, set
`render.ovrtx.environment` in the configuration.

## Parallel CUDA execution

With `robot.dynamic: false`, set `sim.num_envs` to run independent shells on `sim.device` or the
configured top-level CUDA device. The controller samples the same rig
and pad track at setup. During normal stepping `peel_batch.py` selects
the prescribed row, updates pad acquisition, runs the existing
`custom.fracture_shell.DeviceFractureShell` and accumulates motion,
slit and first-break observations on the GPU. Explicit external pad
commands still replace the two peeling-pad targets. The renderer
observes world zero. Verification evaluates every world. The benchmark
can distribute the final surface measurements across CPU workers.
This reads the actual deformed geometry after stepping. The live
contact and damage updates remain on CUDA.

The shells share rest geometry, coloring and material coefficients.
Every world has separate contact, multiplier, grip and damage buffers.
The self-contact grid radix-sorts particle IDs on CUDA. Each world
has its own range of cell keys. The narrow phase measures true
distances to reject distant particles that hash to the same cell.
Actual positions remain in the local fruit frame. The grid and contact
ordering can still affect the trajectory of a released flap.
The crack remains limited to the original shell edges. A high-volume
capacity probe does not establish a successful peel.

Use the [prescribed benchmark](../../../benchmarks/README.md) for the
original rig and the [upright regression](../../../benchmarks/banana_upright.py)
for the coupled task. Set `OUT` to an existing run directory and run from
the checkout root, with the same Python environment and assets as the demo.

```sh
python -m benchmarks.banana_upright --num-envs 2 --pads --output "$OUT/pads.json"
python -m benchmarks.banana_upright --num-envs 4 --controls --output "$OUT/controls.json"
python -m benchmarks.banana_upright --num-envs 1 --output "$OUT/full-1.json"
for n in 64 512 4096
do
  python -m benchmarks.banana_upright --num-envs "$n" --probe-steps 12 --output "$OUT/probe-$n.json"
done
```

The four-workcell check deflects an arm with joint torques in world one,
reduces preload after acquisition in world two and releases both pads
in world three. Only world zero should pass. The check includes force
balance, feedback from changing only the pressure, host API guards,
reset and the first twelve replayed steps. The virtual-pad check exchanges
contact and empty space after release. It also compares self-contact
against all-pairs distances with overlapping worlds and wrapped bins.

Remove `--probe-steps` for complete graded episodes. Timing runs vary
the first right arm joint's residual torque from 0 to 0.1 N m unless
`--nominal` is set. The five synchronized windows include control, the
rigid solve, shell and feedback. They exclude setup, warmup, recording
and verification. Rates and batch times give minimum, median and maximum.
Memory is the Warp pool high-water mark. Only a complete successful run
reports verified episode throughput.
