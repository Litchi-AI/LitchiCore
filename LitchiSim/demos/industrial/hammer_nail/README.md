# Nail hammering

A torque-controlled Panda grips a free hammer on two supports, lifts it, swings
and recovers after each contact. A 55 mm nail starts 6 mm into a fixed timber
board. SI units are used throughout.

## Physical model

[rigid.py](rigid.py) builds the arm, synchronized moving fingers, parallel
profiled jaw inserts, hammer, supports and nail in a single MuJoCo model.
The inserts use friction and retaining lips to resist changes in grip angle.
The 550 g hammer has a free joint. Its pose is integrated under gravity and
contact throughout. There is no latch or tool pose target. Collision proxies
approximate the scanned hammer and the arm skips internal self-contact.

[motion.py](motion.py) computes an initial joint configuration and tracks
joint references with bounded torques. The stroke target follows measured
penetration. The first resolved face contact triggers recovery at the next
control update. The moving arm contributes inertia and is actively controlled
during impact. A free hammer energy calculation alone would omit that coupling.

[board.py](board.py) gives the nail mass and one axial degree of freedom.
The initial hole carries lateral loads. MuJoCo's dry-friction constraint
opposes axial motion with a bound of 480 N plus 28 N per additional mm,
updated at 2 kHz. There is no prescribed advance per stroke. The model
omits splitting, nail bending, loss of lateral support and wood fracture.
The force law is illustrative. Results depend on the contact compliance,
time step and the controller.

The [Bevan penetration trials](https://tile.loc.gov/storage-services/public/gdcmassbookdig/experimentalinqu00john/experimentalinqu00john.pdf#page=124)
give a static reference of 235 lbf for one inch of penetration into pine with
a sixpenny nail. [Wood insertion tests](https://www.jstage.jst.go.jp/article/jsms1963/38/430/38_430_747/_article/-char/en)
distinguish initial penetration from shank friction. The nail and timber here
have no matched experimental calibration. The [human hammering study](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2017.00045/full)
uses a force plate. That setup measures a different signal from the simulated
axial force at the hammer face.

## Solver scope

The [penetration law](board.py) maps entry resistance, force gradient and
penetration depth to an axial force bound. With the robot removed, check the
intercept at zero depth and the slope under increasing penetration. The engine
applies the friction constraint.

## CUDA worlds

The [CUDA loop](gpu.py) runs feedback control, the Newton solve, impact
detection and work accounting at the configured rates. Set `sim.num_envs`
(default 1) and `sim.device` (default `cuda:0`) when calling `build`.
`setup.runtime_backend` holds the batch. To vary wood properties, call
`batch.law.set_boards(entry_N, gradient_N_m)` with one positive entry force
and one nonnegative gradient per world, then `batch.reset()`. Each world
has its own tool, slide coordinate, controller state, resolved contacts,
friction bound and measured impacts. The visible recording follows world
zero. The positive verifier checks every world.

At setup the controller samples inverse kinematics along the allowed slide.
At the start of a stroke, [gpu_motion.py](gpu_motion.py) interpolates the
joint target from that world's measured penetration. It switches to recovery
from measured joint positions only after a resolved hit. The hand can miss
and the hammer can slip. The native solve, controls and contact diagnostics
use single precision. Elapsed time and accumulated work use double precision.

From the project root, the first command checks an isolated free striker
against CPU MuJoCo. The others run full episodes, including a negative
control. The striker test covers two resistance slopes, a lateral miss and
a striker released from rest before it can reach the nail.

```bash
uv run python -m benchmarks.check_nail --num-envs 4096
uv run python -m benchmarks.check_nail --demo --num-envs 2
uv run python -m benchmarks.check_nail --demo --num-envs 2 --control no-strike
```

## Policy control and partial reset

On the CUDA batch, write bounded arm torques in N m and finger forces in N
to `batch.policy.command` in MJCF order. Its shape is `(num_envs, 9)`.
Set the corresponding entries of `batch.policy.enabled` to true on the
device. Enabled worlds sample those efforts at the normal controller rate
with the same actuator limits. Other worlds follow the reference controller.
`batch.reset([1, 3])` or a CUDA boolean mask resets only the selected
worlds, including the friction work, controller clock, impact history and
policy flags. Material parameters persist across resets.
`python -m benchmarks.check_claw --task hammer --num-envs 2` exercises
effort clipping, independent resets and short simulation windows.

## Verification and replay

```bash
uv run litchisim run hammer-nail --headless
uv run python -m demos.industrial.hammer_nail.render_ovrtx \
  --out "$LITCHI_OUTPUT/hammer_capture" --capture-only
```

Use a fresh directory under Harness output. Omit `--capture-only` and select
an OVRTX worker with `--python` to render the measured transforms. Cameras,
grasp geometry, control gains and friction parameters are in
[hammer_nail.yaml](../../../configs/hammer_nail.yaml).

[gpu_contact.py](gpu_contact.py) sums the axial component of resolved face-to-cap
forces at each native step (50 microseconds by default). Impact windows in
`contacts.csv` and the per-blow list in `capture.json` retain the raw peak,
maximum moving 1 ms average, impulse, contact duration above 1 N and travel
during the first 20 ms. The energy diagnostic integrates the dry-friction
row alone. Video-rate instantaneous samples can miss entire impacts.

Verification checks a bilateral grip before lift and at each impact, joint
speed limits, face offsets, overlap, depth before striking and final insertion.
At least 95% of the advance must occur within the impact windows. Setting
`task.grip_enabled` or `task.strike_enabled` to false provides negative
controls. The positive verifier is expected to fail for these cases. Doubling
`sim.substeps` keeps the control frequency fixed while halving the native step.

## Workshop film

Both configured views use the workshop finishes and lighting. The default
`--view both` still renders the original overview and closeup cameras. Select
`--view film` for the pickup, striking and low nail-level shots, with cuts at
2.50 and 6.25 seconds. The cameras use the recorded poses at their native rate.

```bash
litchisim demo render hammer-nail --out "$LITCHI_OUTPUT/hammer_film" \
  --view film --width 1920 --height 1080 --samples 64
```

To reuse a capture, add `--replay "$LITCHI_OUTPUT/hammer_capture/bundle/episode.usdc"`
and keep the bundle and its assets together. Use the same configuration and
`--fps` as the capture. For a short inspection add `--frames 110:120 --png`.
Frame indices start at zero and the stop index is exclusive. Multiple ranges
share the presentation layer and produce separate folders under each view.

The renderer generates wood, metal and enamel maps in the chosen output
directory from the demo's registered assets and fixed procedural patterns.
The extra shop fittings have no contact geometry. The film uses spatial
denoising and one measured pose per frame, including on impact.
