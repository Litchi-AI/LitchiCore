# Thermal partial pour

This task starts a source cup and a receiving cup at different uniform water
temperatures, physically transports liquid through Newton MPM, and evaluates
only the contents of the receiving cup. Its historical scripted tilt and return are a
simulation diagnostic, not evidence of learned pouring or verified hardware
execution. The separately scoped dry grasp learner is described below.

Run the hand-held pour in the gallery with `litchisim run thermal-partial-pour --headless`.
For the scripted two-cup comparison use the original configuration:

```bash
litchisim demo assets thermal-partial-pour --fetch --verify
litchisim run thermal-partial-pour --config configs/thermal_partial_pour.yaml --headless
```

Use `litchisim run thermal-partial-pour --frontend rerun --live` to see the scene and the
`thermal_camera/apparent_temperature` image in Rerun. Its fixed color limits
come from `sensors.thermal_camera.display_range_c`. Read
`setup.runtime_backend.observe()["temperature_c"]` for the full 160 by 128
numeric Celsius observation (array shape 128 by 160).

## Solver scope

[Particle heat transport](../../../src/litchisim/engine/backend/custom/particle_thermal.py)
advances temperature from positions, stable particle IDs, diffusivity and sources. A
fixed particle cloud with an initial temperature gradient can test diffusion and
heat balance without the pouring controller.

## Stirred dose

```bash
python -m demos.laboratory.thermal_partial_pour.run --config configs/thermal_partial_pour_stirred.yaml --headless
```

A torque-controlled Panda arm closes a Wuji2 hand around the side grip of a
free glass, tilts it to dose hot water into the cold receiver and sets it
down before opening the fingers. The default preset couples a 960 Hz Newton
SolverMuJoCo grasp to 600 Hz Newton MPM on CUDA. The rigid model uses a
122.29325 g dry shell plus a 34 g handle. The shell mass is an estimate
obtained by subtracting the original sampled water mass from the 294 g
loaded assembly. It stays fixed when the water fill changes.

Every 1/120 s the gripper advances eight contact steps under the previously
measured liquid load. Each of the five MPM substeps samples the actual
free glass pose at its own endpoint. The source collider's liquid impulses
and their moments about the glass centre of mass are summed on the GPU and
divided by the interval duration. That force and torque load the free
glass on the next interval. This staggered calculation has an interval of
latency. The fixed receiver is supported by the bench. No extra water
weight is added to either body.

The instrument carriage positions a pitched impeller,
lowers it and rotates it while cycling its height.
The paddle and immersed shaft use a closed moving MPM collider. Their
motions are prescribed. Motor loads and heat transfer to solids are omitted.
The original passive particle heat transport and the mean-and-uniform
acceptance checks apply. The effective diffusivity is uncalibrated.

This recipe uses a 1.5 mm particle spacing, a 3.5 mm MPM grid and two heat
integration steps per physics substep. The heat support radius scales with
particle spacing. Temperature is advected and diffused on the particles. It
has no feedback on fluid density or viscosity.

### Parallel control

Use the default config with `--set sim.num_envs=2` to replicate the whole
grasp and liquid task. Newton separates the sparse grids by world and each
heat stencil uses only its world's stable particle IDs. The bounded grid
uses `coupling.active_cells_per_world` as its capacity budget. Overflow
invalidates the run. Check available memory before scaling a complete scene.

`setup.step(t, {"action": goals, "action_mask": enabled})` accepts a contiguous
CUDA float32 array with one row per world. The five entries are the target
pivot XYZ in world metres, Y tilt in radians and [0, 1] closure. The optional
contiguous CUDA bool mask has one entry per world. The reference controller
runs wherever the mask is false. Targets persist until replaced.
`setup.runtime_backend.set_action(None)` restores reference control.
`hand_observations()` returns live joint, contact, reaction, and privileged
accounting buffers. The viewer and thermal camera show world zero, including
its wall temperature history. The HDF5 film exporter expects one world.

Use `setup.runtime_backend.reset(mask)` to restart selected episodes with a
contiguous CUDA bool vector of length `sim.num_envs`. Each selected world
returns to its initial rigid state, liquid, thermal field, controller, loads,
wall response and task history. Its hand and paddle clocks restart at zero.
Keep advancing `setup.step` at the current batch time. The camera keeps its
exposure cadence across selective resets and holds the previous image until
its next exposure. Use `reset()` without a mask to restart the entire batch
and the sensor clock. Run full-episode verification at the configured end
of a synchronous recording.

Run `python benchmarks/check_stirred_pour.py --control` to check the offset
impulse, two independent hand targets, the glass endpoint, thermal balance,
and both selective and full reset. Use `--num-envs 1 --steps 0` without `--control` for a complete
reference episode. The task score includes temperature mean, local error,
retention, transfer, spillage and holding time. Native verification and
task success remain separate.

### Film

```bash
litchisim demo render thermal-partial-pour --out <directory>
```

The command records the stirred dose, replays the record on a teaching-laboratory
bench and encodes `thermal-partial-pour.mp4` (1920 by 1080, 30 fps).
`--record <capture>` reuses a finished recording and `--frames A:B` films part of
it. Running the command again renders only the missing frames. `film_set.py` builds
the set, `film_shot.py` the glasses, robot, stirrer and camera, and `film_water.py`
the water.

Temperature is shown as dye. At each vertex of the water surface the exporter
follows the refracted line of sight through the recorded particles and stores
its length `L` and mean warmth `w = (T - 20) / 40`. A lookup texture gives the
Beer-Lambert transmittance between a blue dye at 20 degrees Celsius
(0.060, 0.25, 0.93 linear RGB through 60 mm) and a red dye at 60 degrees
(0.94, 0.035, 0.052), mixed by `w` in absorbance.

The thermometer displays the recorded water temperature within 10 mm of the probe
taped to the receiving glass, averaged over 0.4 s. This readout is privileged. The
independent thermal camera retains its own observation model. Check the recorded
local error and holding time before claiming task success.

The film shows every recorded frame after the initial particle fill, at its
recorded time. It differs from the simulation in these ways:

- The laboratory, the probe, the thermometer, the motor and the stirrer stand are
  scenery without physics.
- The water surface is smoothed, seated 0.25 mm into the glass wall with a small
  meniscus, and extended over the clearance that the solver keeps around the
  paddle. Recorded particles are never moved.
- Thin water is tinted more strongly than the dye law gives: the effective path is
  `60 mm * (L / 60 mm) ** 0.8`.
- Groups of at most 12 particles that left the bulk are drawn as round drops of
  their recorded volume. The record spills about 0.1 g over the rim onto the bench
  liner; the exact drops differ between GPU runs.
- The paddle is drawn as sheet metal on a round shaft inside its recorded collider.
- Each frame averages two to six instants of a 5.3 ms exposure. The arm follows the
  960 Hz joint record, the water its recorded particle velocities, and the glasses
  and stirrer interpolated recorded poses.

The older neutral-studio export remains available through the
[capture and export commands](../../food/newton_mpm_pour/README.md#two-glass-service).

## Camera observations

Both `configs/thermal_partial_pour.yaml` and `configs/thermal_partial_pour_robot.yaml`
select the bundled `fixed_scene` thermal response. It models first-hit liquid
and cup surfaces, local cup-wall heating, a world-anchored tabletop finish,
single reflections of visible mesh geometry and slowly varying component temperatures.
It acquires at about 10 Hz and holds each exposure for repeated actor reads.
Temperature and emissivity parameters are effective engineering priors.
The two-cup comparison uses scripted cup motion. The robot variant needs the separately
supplied dual FR3/O30i assets described below.

`fixed_scene_camera.json` lives alongside the demo and contains its aggregate
sensor response and surface settings. A recipe can supply its own `profile.path`
or explicit `scene_radiance` and `cup_wall_response` mappings. Recipes without
a preset continue to use their explicitly configured camera behavior.

## GPU state and diagnostic reads

The scripted two-cup recipe selects `sensors.thermal.forward_only_stream`.
Each mechanical substep builds its heat transport grid on the device. The
runtime also updates the cup contents by origin, the weighted temperature
statistics, the acceptance interval and the 8 by 12 wall patches on CUDA.
The camera still samples on the simulated clock. Dry and wet patches keep
separate time constants. These wall temperatures only affect observations.

Use `runtime.snapshot()` for a report and `runtime.cached_state_arrays()`
for the full state. The first state read in a step makes the diagnostic
copy. Both calls are observation boundaries and should stay outside timing
windows. At validation the runtime rejects invalid particles, invalid poses
or particles inside both cups, including errors from earlier steps.
`setup.verify()` checks physical invariants. The separate `task_success`
field reports whether the original temperature, spill and mass criteria
held continuously for the required interval.

Run `python -m benchmarks.check_pour_accounting --device cuda:0` to exercise
both acceptance protocols, interruption of a successful hold and isolation
between overlapping worlds. The optional trace benchmark replays measured
particle positions with per-world thermal offsets. Its throughput includes
state staging, accounting and wall response. MPM and image projection are
outside that measurement.

## Fixed-camera dry grasp learning

The current setup uses the separately supplied O30 archive and fixed body-mounted
RGB/thermal cameras aimed forward/downward, with thermal slightly higher. The
first supplied video is the robot camera view. This supersedes the historical
right-hand-imager assignment below for new work. Prepare an independent assembly:

```bash
.venv/bin/python -m demos.laboratory.thermal_partial_pour.tools.prepare_o30_assets \
  --hand-archive ../bartender-hardcode-main-simulation-assets-robot_assets-o30i.tar.gz \
  --base-source data/runtime/local/thermal_partial_pour/bartender_o30i \
  --output data/runtime/local/thermal_partial_pour/bartender_o30
```

The preparer binds both sources, copies the new hand assets and verifies retained
arm/mount files. It never executes bundled launch/build files. Identical geometry
permits an existing reviewed convex cache only after checking source/hull hashes.
Real passive/actuated mapping remains an independent question.

`grasp_runtime.py` uses Newton's SolverMuJoCo on CUDA for independent MJCF
states. Differential arm IK and individual hand commands change slew-limited
actuator targets. The right arm/hand remain dynamically servoed. Optional left-arm
model-bias compensation uses the existing joint-total effort-limited drives,
never forces on the cup. Reset restores the configured scene posture, not
MuJoCo's reference pose. Contact compliance is explicit in the task recipe;
its time constant must span at least two physics steps. Reset settling and
control intervals retain substep minimum contact distances. Mesh construction
explicitly permits all source vertices in each convex hull: the default
64-vertex reduction can shrink detailed fingers inside their visible surfaces.
The retained palm decomposition is still a separately reviewed approximation.
The dry recipe also explicitly disables native MuJoCo midphase culling: the
current exported thin-wall model can otherwise omit intersecting wall/finger
pairs that direct `mj_geomDistance` detects. Broadphase and narrowphase remain
active. This task-scoped workaround and full-hull coverage have native regression
checks; it is not a change to the engine-wide default or a material calibration.
The source cup starts on the table beside an ungrasped
hand; both cups remain free bodies. No water or liquid-load surrogate is present.

`camera_rig.py` shares a fixed installation between policy observations and OVRTX
capture. Metric calibration remains a prior. The explicit surface-raycast backend
uses original visual triangles and simple shading, without collision hulls or
actor-visible depth/target segmentation. Dry thermal values use a declared
uniform surface temperature and visibility. These observations are uncalibrated;
the diagnostic renderer does not satisfy the OVRTX final visual-review gate.

The sibling entry `LitChiMimic/tools/train_thermal_grasp.py` compares exact initial
and trained deterministic policies and records RGB/thermal trajectories. Its
recipe is `LitChiMimic/data/tasks/thermal_partial_pour/envs/thermal_grasp.yaml`.
Environment owns grasp reward and acceptance, including rejection of support
from other objects. Convergence here does not establish complete pouring or
sim-to-real acceptance.

## Dynamic contact preflight

The configurations below retain a **kinematic diagnostic**: the source cup
follows a left-flange attachment and finger poses are prescribed. The maintained
robot recipe uses a fixed body-mounted camera; legacy hand-mounted configurations
remain explicit alternatives. These configurations are not eligible as evidence
of real robot task execution. Numeric task success does not repair those mechanics.

`contact_preflight.py` provides a separate dry native rigid scene for correcting
that boundary. Both FR3/O30i articulations use joint drives. Arm end-effector
poses go through bounded IK; each hand has named joint targets. Cups and the
imager are free bodies affected by gravity and contact, with no object pose
drive or hand attachment. The open tapered cup cavity is built from convex wall
wedges instead of a sealed convex hull. The imager has video-informed housing,
grip and screen geometry, with explicitly unmeasured dimensions and mass.

Run from this repository using locally prepared assets:

```bash
.venv/bin/python -m demos.laboratory.thermal_partial_pour.contact_preflight \
  --asset-root data/runtime/local/thermal_partial_pour/bartender_o30i/simulation/assets \
  --out outputs/thermal_contact/preflight_001 \
  --steps 240 --exercise-commands \
  --ovrtx-bundle outputs/thermal_contact/preflight_001/ovrtx_bundle
```

This Newton Warp preflight records per-step body/joint
state, drive targets, raw/applied actuation, contact pairs, distances and contact
wrenches. Contacts belong to the solver interval, not a recomputation at the
integrated endpoint. The initial actuation cache predates control synchronization;
post-step rows are the evidence for applied commands. The optional command
probe only checks small arm/hand target changes and is not a grasp trajectory.
Targets interpolate over every physics substep; IK output never overwrites
measured joint or object state. Outputs preserve completed state prefixes on
stepping failure.

The provided hand URDF has 20 coordinates per side, but `ring_mcp_roll` declares
zero effort and velocity. It is passive here, leaving 19 modeled hand drives;
its real coupling/actuation remains unresolved. Arm mass/COM comes from the
supplied USD; zero authored inertia requires an explicit solid-hull estimate.
Hand inertias come from URDF. Link convex collision proxies, gains, cup/tool
properties and initial poses still require validation. Actual joint velocity is
recorded; target slew limits do not impose a physical speed cap in this solver.

`collision_geometry.py` generates optional source-bound palm convex parts from
all connected components of the original visual mesh. Generate a new cache with
`--asset-root <prepared-assets> --out <new-cache>`, then pass its `manifest.json`
to the preflight's `--collider-cache` option. This keeps the original visuals,
inertias and collision filters. An absent cache retains the unvalidated single
convex link proxies for diagnosis; it is not an accepted grasp configuration.

A decomposition that loses sampled original material remains incomplete and is
rejected. After inspecting such a failure, a separate `--conservative-source
<incomplete-manifest>` invocation can add only missing original samples to the
existing hulls, with explicit expansion/volume bounds and the unchanged
coverage test. It never deletes source components or retries decomposition.
Caches include source/hull hashes and remain local experimental assets; sample
coverage does not prove full geometric equivalence or valid dynamic contact.

This path remains **preflight-only** until initial self-penetration, actual
motion limits, sustained grasp/release and physical parameters are validated.
It has no water, MPM load coupling, thermal sensor or RL integration. It does
not replace these missing parts with prescribed forces or invisible objects.

OVRTX capture stores the same native rigid poses and rejects particles or
changing mesh vertices unsupported by bundle v1. Replay uses the existing
[OVRTX environment and worker](../../../README.md#render-a-demo):

```bash
.venv/bin/python -m demos.laboratory.thermal_partial_pour.render_contact_preflight \
  outputs/thermal_contact/preflight_001/ovrtx_bundle \
  --out outputs/thermal_contact/preflight_001/ovrtx_rgb \
  --python /path/to/verified/ovrtx/python
```

An unavailable runtime is an explicit error. No Newton/VTK fallback is selected.
Capturing USD/HDF5 is not RGB rendering, and a dry bundle cannot establish
complete pouring visual acceptance. Liquid representation and calibrated
thermal observations require separate implementation and evidence.

## Supplied robot and bounded entry points

From the `LitchiSim/` directory, prepare the reviewed local archive into a
new output directory if it has not already been prepared:

```bash
.venv/bin/python -m demos.laboratory.thermal_partial_pour.prepare_robot_assets \
  --archive ../bartender-hardcode-main.tar \
  --output data/runtime/local/thermal_partial_pour/bartender_o30i
```

The command verifies the reviewed archive SHA-256, copies only selected regular
data files with source notices and hashes, and rejects an existing output
rather than overwriting it. It does not execute bundled hardware scripts.
`robot.asset_root` points to `simulation/assets` inside the prepared
`data/runtime/local/thermal_partial_pour/bartender_o30i/` tree. If the archive
is already unpacked elsewhere, set `robot.asset_root` to its existing location.
The workspace reference audit is `ref_docs/BARTENDER_ROBOT_INPUT.md`; these local
assets are not redistributed with the demo. The runtime requires the existing
Newton/Warp environment plus NumPy, SciPy, trimesh and USD Python bindings.

A short assembly diagnostic can be run on an explicitly selected available CUDA
device; use the framework research-loop worker for persistent experiment records:

```bash
CUDA_VISIBLE_DEVICES=5 .venv/bin/python -m demos.laboratory.thermal_partial_pour.run \
  --config configs/thermal_partial_pour_robot.yaml --headless --duration 0.5 \
  --set robot.pour.max_tilt_degrees=0
```

The full robot configuration is 4.6 simulated seconds: four seconds for the
scripted motion followed by 0.6 seconds of settling. Motion planning uses
its configured duration and complete tilt/hold/return sequence before physics
begins, so even a shorter run can reject an unreachable full motion. To run the
preserved robot-free fixture, use `configs/thermal_partial_pour.yaml`. Both
fixtures use `data/runtime/newton_mpm_pour/pint_glass.glb` for cup visuals.

For the stock scripted robot with the camera fixed to the robot body,
startup samples the left flange at the original mechanical substep
times. It also stages each occluding mesh at each physics boundary,
including the initial exposure. The GPU reads the cup transform during
MPM steps and selects the corresponding mesh poses when an exposure
is due. The reflected radiance pass reads the same poses. This caches
prescribed geometry only. Liquid, contact loads, thermal transport,
wall response, occlusion and sample-and-hold history use current state.

Reading `runtime.robot_motion` or recording the scene updates the visual
robot on demand. Online feedback, right-hand camera mounts and calls
outside the recorded interval still evaluate live motion on the host.
The scripted measurements do not cover those configurations or
articulated contact.

Run `python -m benchmarks.check_pour_robot --asset-root PATH` with the
prepared `simulation/assets` directory. The check compares *every*
prescribed substep and every rigid mesh pose against the supplied robot,
then runs the full episode and checks the actual GPU cup and exposure
poses. It rejects host FK and host transfers through Warp array reads and assignments during
the measured steps. The thermal task outcome is reported separately
from this regression check.

The supplied robot's local visual meshes, URDF kinematics, joint limits, and USD
assembly transforms are used directly. IK produces a sequence of arm joint
positions. The source cup collider follows actual left-flange forward
kinematics at every MPM substep. In the maintained robot recipe, the thermal
camera pose is constant in the robot-body installation and the right arm keeps
its configured seed; explicitly selected legacy `right_hand` mounts retain the
right-flange path. Unreachable moving-arm targets raise an error with pose
residuals. Joint interpolation preserves the rigid cup attachment, although
intermediate tool poses need not exactly follow the requested Cartesian path.

Both objects start attached to their hands with explicit unmeasured tool
transforms and visual hand preshapes. The current left attachment places the
cup base at flange-frame `(-0.065, 0, 0.18)` metres with a relaxed finger
preshape; the original wrist-overlapping offset is retired. The revised mount
was checked using every selected hand/wrist mesh vertex, sampled whole-robot
poses, and 30,780 cup-surface points queried against actual mesh triangles.
These bounded checks detected no sampled penetration and a minimum sampled
surface gap of about 0.69 mm. They do not certify continuous collision freedom
or physical grasp stability. The model does not acquire a grasp or
establish force closure. Robot/tool meshes participate in rendering and thermal
visibility; articulated robot contact, actuator dynamics and grasp forces are
not part of the MPM solve. The cup collider and liquid are simulated. This
separates a rigidly carried cup experiment from a validated physical robot grasp.

## Provisional inputs and fixed evaluation

Scene placement, cup geometry, fill heights, temperatures, target, tolerances,
effective thermal diffusivity and camera geometry are engineering priors. The
supplied archive also contains other cup assets; none is silently claimed to
match the photographed cups. The source begins already raised. Its attachment,
table coordinates and source trajectory have not been calibrated to the real
installation.

The maintained robot recipe exposes a 160 by 128 policy image. When a measured
episode profile is configured, this is the finite-aware 4× area reduction of a
640 by 512 numeric Celsius interface and carries measured cadence/noise metadata.
The overhead-forward camera pose and pinhole intrinsics remain synthetic
visibility priors. The historical 240 by 240 product claim does not identify the
current interface or establish calibrated optics, geometry or absolute radiometry.

The robot variant uses 5 mm particle spacing and a 15 mm MPM voxel for bounded
iteration; the original fixture keeps its numerical settings. Report emitted
particle mass for each cup, including the effect of grid sampling, rather than
claiming exact half-full volumes. These resolutions require convergence and
physical-data checks before fidelity claims. No accepted temperature or mass
criterion is relaxed when changing a scripted motion.

The task-local controls are `robot.pour.max_tilt_degrees`, `tilt_start_s`,
`tilt_duration_s`, `hold_s`, `return_duration_s`, and `pour_offset_m`. They change
the motion of the source cup, followed by its return to the fixed initial pose.
Receiving-cup geometry/position and acceptance remain baseline inputs. The
motion intends a partial transfer but neither transfer amount nor thermal task
success is guaranteed.

## Stationary receiver contact

Set `cups.dest.separate_collider: true` to give the unchanged receiver mesh its
own fixed kinematic body. The supplied-robot recipe enables this option. It
prevents Newton from concatenating the coincident, oppositely oriented receiver
bottom and tabletop into one signed-distance mesh. The generic pouring builder
keeps its default `false` for existing inputs; old experiment files remain
unchanged. Separation adds no motion DOFs, preserves earlier robot/body indices,
and changes neither world geometry nor contact materials.

Actual CPU model/SDF checks and a matched 20 s native replay support this local
repair: three below-table escapes in the legacy case disappear with separation.
Both task evaluations still fail. This does not establish general contact
correctness, solver convergence or calibrated water behavior. In particular,
`fluid.transfer_scheme` (APIC/PIC), `integration_scheme` (GIMP) and
`collider_basis` (PIC) are independent controls. Keep complete particle-state
and video evidence when testing numerical variants; a calmer-looking scene or
finite arrays alone are insufficient.

## Temperature acceptance versions

Set `task.acceptance.temperature_criterion` in a new scene input to select
`mean_only` (`thermal_partial_pour.mean_only/v2`) after the user has approved
that task meaning. This mode requires receiver mass-weighted mean temperature,
received/remaining/retained water and spill checks for the configured holding
interval. Spatial spread, standard deviation and maximum local error remain
recorded diagnostics; they do not delay task success. Keep all numeric
thresholds explicit. The framework also excludes the uniformity reward penalty
in this mode and binds the criterion into policy execution contracts.

Omitting the field preserves `mean_and_uniform`
(`thermal_partial_pour.mean_and_uniform/v1`), which additionally requires the
maximum local target error. Do not change a running experiment to switch
criteria or reclassify historical results as new successes. The snapshot
records `acceptance_protocol`, `required_checks` and `diagnostic_checks`.
Diffusion within a closed cup can reduce spatial variation but does not bring
an incorrect mass-weighted mean to the target without changing energy/mass.

## Runtime observations and artifacts

`build(cfg)` returns the normal `DemoSetup`; call `setup.step(t, {})` once per
`dt`. `setup.register(frontend)` and `setup.snapshot(frontend, t)` expose the
actual robot/cup/tool meshes and simulated particles to the recorder. The
framework renders recorded artifacts without repeating the fluid solve.
`runtime_backend.render_frame()` is an optional VTK diagnostic preview requiring
a working offscreen rendering context. Call `setup.close()` to release it.

The task runtime supplies three readouts:

- `snapshot()`: JSON-safe privileged evaluation with per-origin/current-location
  mass, receiving-cup mass-weighted mean, standard deviation, range, maximum
  local target error, sampled holding time, individual checks and `task_success`.
  It also records robot binding, motion completion and IK residuals. Repeated
  reads do not advance physics or holding time. The global liquid mean is never
  the task score.
- `observe()`: NumPy `temperature_c`, `depth_m`, and `valid` arrays `[H,W]` plus
  frame/intrinsics/profile metadata. The underlying ideal camera selects the
  frontmost particle surface along each pixel ray. Matching analytic opaque-cup/
  table depth and, in robot mode, actual posed robot/tool meshes block hidden
  liquid. `depth_m` and the ideal liquid-pixel count are privileged diagnostics.
  Without a profile, the legacy path returns zero-invalid ideal liquid pixels and
  `valid` is perfect liquid-surface visibility. With a profile, it returns
  full-frame apparent temperature: non-liquid pixels receive the declared
  episode-background prior and `valid` means a finite sensor sample, not liquid
  segmentation. Neither mode identifies bulk water state.
- `state_arrays()`: copied privileged particle positions, velocities,
  temperatures, masses, origin IDs (`0` source, `1` destination), and source
  pose. Robot mode adds both arm joint vectors and the camera world transform.
  These arrays must not silently enter policy observations.

Accounting advances every simulation frame independently of recording cadence.
Particles inside a cup are assigned to its true cavity. Outside particles at or
below `task.spill_height_m` count as spill; the others remain in flight. Stable
origin IDs distinguish transferred water from the receiving cup's original
contents. Success requires receiving-cup mean temperature, received mass,
retained source water, receiver retention, spill tolerance, and a continuous
sampled holding interval. The default v1 criterion additionally requires worst
local temperature; user-approved mean-only/v2 leaves it diagnostic. Rebuilding
creates a fresh experiment. The native acceptance runtime composes Newton
mechanics, particle-temperature transport and the thermal camera.

`setup.verify()` checks finite state and closed equal-mass heat conservation.
These numerical checks, task success, and hardware validity are distinct.
The scripted controller does not read thermal observations or evaluator values
to adjust its motion.

## Optional scripted spout control

`robot.pour.spout_target_zup` and `spout_local_point_m` optionally identify a
world target and the corresponding point on the held cup. Supply both together.
The configured `spout_blend_angles_degrees` blends the ordinary cup translation
into a position that holds this point at the target, while retaining tilt.
Returning upright reverses this blend. With neither point supplied, the desired
cup poses retain the original behavior.

`spout_sweep_radius_m` defaults to zero and accepts at most 0.01 m. A positive
radius commands one smooth circle during the hold; it requires an anchor,
positive hold duration and enough tilt to complete the blend. The circle starts
and ends at the target, with its center one radius along world X, so maximum
displacement from that target is twice the radius. These are action parameters,
not measured scene geometry or a claim of improved mixing. Verify the complete
actual robot trajectory and cup clearances for each proposed configuration.
Planning timestamps are rounded to 12 decimals before deduplication to avoid
different IK solutions at effectively identical phase-boundary times.

## Fixed feedback control

`robot.control_mode: feedback` enables an action-driven alternative to the
unchanged default `scripted` mode. Configure `robot.feedback` with the bounded
control parameters from [FeedbackLimits](feedback_motion.py). The interval must
be an exact integer number of simulation steps. The three normalized action
values command tilt rate and world-X/world-Y lip sweep rates. Tilt follows the
nominal configured cup path; the sweep adds a bounded lateral displacement.
The camera arm remains at its solved initial pose.

At each policy boundary, call `runtime_backend.actor_observation()` and pass
one action through `setup.step(t, {"action": action})`. Intermediate simulation
steps take `{}`. Missing, repeated, mistimed or unknown inputs fail before
physics. Target integration is bounded; IK failures and joint-speed violations
reject a command before it changes the committed trajectory. Actual supplied
robot FK drives the accepted interpolated target at each MPM substep. Record the
preceding observation before queuing the next control interval.

The actor readout contains copied apparent temperatures, path-specific validity,
timestamp, both arm joint vectors and the preceding action. A configured episode
profile makes validity finite-sample coverage over the full frame; the unprofiled
fallback retains ideal liquid visibility. It excludes depth, ideal liquid-pixel
diagnostics, particle IDs, internal temperature, mass, and evaluator outputs.
The separate `snapshot()` and `state_arrays()` readouts remain privileged. The
profile binds the numeric interface, preprocessing, observed noise and cadence,
but real liquid localization, camera geometry and absolute radiometry remain
unverified.

[SurfaceFeedbackPolicy](surface_policy.py) is a deterministic diagnostic
baseline that starts tilting after a hold and returns upright when the visible
receiver region reaches its target. Insufficient valid pixels pauses pouring;
a fixed elapsed-time deadline forces return even if the image stays cold or
invalid. Configure its reviewed image ROI and other parameters under
`robot.surface_policy`; construct its target from the frozen
`task.acceptance.target_temperature_c`. A separate target in the policy
configuration is rejected. This policy does not estimate the cup's bulk
thermal state: a hot surface can cause premature return, which the unchanged
privileged evaluator must reject.

Feedback IK constrains each solve to the URDF joint limits intersected with a
box around the preceding accepted joint pose. Its width comes from the declared
joint-speed limit and the cubic segment's maximum derivative; the final speed
check and tool-pose error checks remain mandatory. An unchanged target keeps
its accepted joint pose instead of repeatedly refining a redundant IK solution.
Normalized tilt fractions within1e-12 of an endpoint snap to0/1 so floating-point
residue cannot clear an otherwise completed upright return. Other pose-only IK
callers retain their existing behavior unless they explicitly request a joint
step limit. These are kinematic guarantees, not grasp or dynamic-contact proof.

After each action, `policy.last_decision` records the explicit branch, ROI valid
pixel count and mean, threshold/start/deadline flags, and the original latched
return cause/time. Later observations cannot overwrite the cause of a previous
return. Copy this record beside each requested action, including rejected
commands; an action sign or later hot image cannot identify its trigger.
Start and deadline comparisons tolerate one nanosecond of clock roundoff, so a
value such as `0.39999999999999997` does not delay a nominal 0.4-second boundary
by a control interval. Temperature thresholds and strictly increasing timestamp
requirements remain unchanged.

The framework research worker owns fixed-policy execution and action/observation
records. Running the ordinary demo launcher in feedback mode without supplying
actions fails explicitly. The runtime publishes `feedback_enabled`, the policy
step interval, accepted command evidence and return completion. Completion
requires a prior positive tilt followed by an elapsed upright-return segment;
an initial zero-action hold cannot complete it. Return completion, thermal task
success, and learned-policy acceptance are different outcomes.

Feedback does not add dynamic grasps, continuous collision guarantees or
actuator tracking. Joint-speed limits are declared controller priors. Test the
actual trajectory and sweep clearance before interpreting a native rollout as
physically feasible. A native replay alone does not establish a validated
hardware policy.

## MPM runtime selection

Use the general Newton MPM path for mechanical simulation; see
[solver selection](../../../src/litchisim/engine/backend/mpm/__init__.py). The parallel mesh-cup fixture
supports mechanical pouring but does not implement this task's thermal transport,
robot or camera contract. The native thermal runtime described above remains
available. A parallel thermal RL adapter requires explicit integration and
validation of temperature transport, observations, rewards and selected reset.

## Thermal gaps and focused verification

Particle IDs advect temperature and local diffusion provides effective transport.
The original profile uses a uniform apparent background. For a stationary
installation, fit a new profile from a declared quiet prefix of a completed bag
with the Harness command below. Use a separate later interval or recording to
evaluate it and pass the resulting file through `sensors.thermal_camera.profile.path`
or the Harness trial's `--sensor-profile` argument.

```bash
litchi-thermal-fit-camera --bag /path/to/rosbag_0.db3 \
  --profile /path/to/thermal_sensor_profile.json --fit-frames 60 \
  --output /path/to/new_fixed_camera_profile.json
```

The fitted response represents the fixed background with six polynomial
coefficients, estimates noise after finite-aware area reduction, and holds
exposures at the fitted source period. Each exposure uses the first physics
state on or after its scheduled time, even when the actor or recorder reads
less often. The query and acquisition timestamps are reported separately.
Recording transport latency remains metadata.
For a surveyed installation, `fixed_rig.body_from_thermal_optical` takes a
4×4 optical-to-body transform. The contact path includes current articulated
visuals in its wet-camera occlusion pass. Optional `robot.surface_policy.minimum_contrast_c`
requires local thermal contrast against a three-pixel surrounding ring before
tilting and triggers upright return when contrast is lost. Validate both ROI
placement and distractors for the actual installation.

An optional `sensors.thermal_camera.cup_wall_response` mapping takes
`ambient_c`, `emissivity`, `wet_time_constant_s`, `dry_time_constant_s`,
and `water_contact_band_m`. Surface patches heat from nearby simulated water,
cool toward ambient, and emit a gray-body apparent temperature on visible
cup pixels. The response is one-way and its material parameters require
independent measurement. The tabletop can reflect registered mesh components. Fluid energy exchange with the wall,
evaporation, lens response and cup reflections remain separate modeling questions.

`sensors.thermal.integration_substeps` defaults to one. Values above one reuse
the particle topology within each fixed MPM substep and subdivide only the
explicit scalar heat integration, allowing a declared effective diffusivity to
satisfy its numerical stability bound without changing fluid motion. Reports
record both values. A stable run still does not identify turbulent transport
from the supplied real episode; any non-default effective diffusivity remains a
provisional scene assumption requiring sensitivity evidence.

Use the default two-cup run at the top of this page to check the thermal camera
with the demo's Git LFS glass mesh. Inspect visibility, sample-and-hold timing,
the geometry-bound material response and the default viewer image.

## Two-resolution pouring policy

`LitchiSim-ThermalPartialPourStirred-v0` and
`LitchiSim-ThermalPartialPourStirredNative-v0` share a 60 Hz interface.
Two residual commands scale the desired tilt by 0.875–1.125 and the
paddle spin by 0–2. The motor integrates angular increments, so speed
changes preserve phase. A stationary spindle still follows the vertical
plunge. The demo and both training profiles share the
[stirred configuration](../../../configs/thermal_partial_pour_stirred.yaml).
The spindle stops at 35.2 s and the episode ends at 36.6 s. The longer
stir gives hot pockets time to mix after the mean reaches the target.
The maximum local error and the continuous hold still determine success
alongside the mean, fill, retention and spill limits. To replay the earlier
timing in a separate configuration, set `stirrer.stop_s` to 19.2 and
`sim.duration` to 20.6.

The eleven observations are time fraction, measured tilt, normalized source,
received, in-flight and spilled masses, normalized mean, minimum and maximum
temperature errors, and the two commands. These include privileged physical
measurements. A camera or real robot needs an estimator for hidden quantities.
Reward follows changes in temperature error and spill, with a small input
penalty and the terminal decision.

[Training](training.py) models a secured pivot driven through a torque limit.
The pressure head comes from tilted-frustum quadrature. A rectangular weir
with effective width 34 mm and discharge coefficient 0.60 feeds a ballistic
stream with a lip velocity factor of 0.48. Equal-mass remapping adds the hot
inlet at the top of twelve layers. The particle heat solver supplies reference
pair fluxes. A symmetric correction accounts for the filled height and
a mixing diffusivity of `0.003 |N| D²`, with spindle rate N in turns/s and
diameter D in metres. These are reduced-model coefficients. The column
does not resolve radial hot spots, coherent splashes, cup slip or arm loads.
Exceeded transit, layer, transport stability or cup bounds invalidate the world.

[Native replay](training_native.py) uses the free glass, contact-driven hand,
two-way MPM reaction and the full particle temperature field. It checks the
hand's grip and support in addition to the thermal criteria. Replay a compatible
checkpoint with `python -m benchmarks.check_policy_batch ThermalPartialPourStirredNative --num-envs 1 --steps 0 --checkpoint "$CHECKPOINT"`.
Use small native batches. A layer-grade pass alone cannot certify the particle
temperature extrema. Run `python -m benchmarks.check_thermal_policy` to check
mass and heat balance, partial reset, underpour, overpour and speed response.
