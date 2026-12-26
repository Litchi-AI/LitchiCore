# Bulb installation

Turn an LED bulb in a portable adapter, carry both to a test outlet, unplug
and retest. Two seven-axis Franka Panda arms carry Sharpa Wave hands.
The right hand supports a nearly horizontal adapter while the left hand
turns the bulb in eight strokes. Both hands turn the assembly upright.
The left hand plugs it in, pulls it back for a second two-handed inspection,
then plugs it in again and lets go.

## Run

Use a CUDA installation with MuJoCo Warp, Warp and PyTorch. Select a fresh
directory for each recording. Rendering additionally uses USD and OVRTX.

```bash
litchisim demo assets bulb-installation --fetch
litchisim run bulb-installation --num-envs 4 --record "$LITCHI_OUTPUT/nominal"
python -m demos.household.bulb_installation.verify "$LITCHI_OUTPUT/nominal"
litchisim run bulb-installation --view detail --out "$LITCHI_OUTPUT/film" --ovrtx-python "$OVRTX_PYTHON"
litchisim run bulb-installation --view ego --width 960 --height 720 --out "$LITCHI_OUTPUT/bench" --ovrtx-python "$OVRTX_PYTHON"
```

The 4:3 `ego` render uses [measured poses](camera.csv) and a
[wide-angle projection](../../../src/litchisim/render/ovrtx/equidistant.py).
The camera fit uses the lamp centre, outlet strip and windowsill. Its
estimated equidistant focal length is 284 pixels at 400 × 300. OVRTX
captures the wider pinhole view in `overscan/`. The projected movie is
`ego/demo.mp4`. Other aspect ratios and export-only previews use pinhole
projection. The window, blind, tablet, extra sockets and cable runs are
procedural visual references.

The native R002 run has 1,178 frames at 25 Hz (47.12 s). The reference
video has 284 frames (11.36 s). Retain the complete recording for speed
and contact checks. For side-by-side review, align the first switch-on,
withdrawal and second switch-on with reference frames 167, 193 and 252
(zero-based). Detect switches in the recorded circuit state. The nominal
run switches at 821, 850 and 1120. The same state drives the cap material
and light intensity, including in short previews.

Choose `wide` for the workcell, `thread` for the shoulder, `socket` for
the blades, or `section` to open a viewing window in the right slot.
The inspection window only changes the view. The moving noses and spring
lengths follow the recorded joint deflections. Use
`--ungrasp` to omit the left grasp, `--release` to open in midair or
`--no-power` to test a disconnected outlet. Change thread friction in N m
with `--drag` or specify a rigid frequency with `--hz` (a multiple of 25
at least 500). The CLI records per-world metrics in `metrics.npz`, terminal
outcomes and peaks over every physics tick in `episode.json`, and the
first world's pose, velocity, control and load samples in `states.npz`.
The offline check reconstructs contacts at those samples with MuJoCo.

Set `--detent` to the spring stiffness per nose in N/m. Zero disables all
four retaining contacts and leaves the electrical terminals active. Use
`--gentle` to end after the low-force probe of the first insertion, before
the firm push and withdrawal. Compare the two runs below using the last
`lift`, `connected`, `lit` and `detent_z` samples. Both diagnostics time
out before the second insertion required for task success.

```bash
litchisim run bulb-installation --gentle --record "$LITCHI_OUTPUT/probe"
litchisim run bulb-installation --gentle --detent 0 --record "$LITCHI_OUTPUT/free"
```

## Policy interface

```python
from demos.household.bulb_installation.env import Env

env = Env(num_envs=4, device="cuda:0")
observation = env.reset()
action = env.action_space.new_zeros((env.n, 58))
observation, reward, success, timeout, info = env.step(action)
```

An action contains two groups of seven arm joints and 22 finger joints in
model order, left first. Use float32 CUDA tensors. Each component in
[-1, 1] specifies a fraction of joint speed. Position targets integrate at
the rigid frequency with range and motor effort limits. Passing an action
bypasses the reference and its alignment feedback. Calling `step()` without
an action follows the reference at the current clock. Reset the full batch
before advancing beyond `env.horizon` control steps.

Observation tensors are live views. Clone samples for history. At 25 Hz,
`q` contains 58 robot angles, adapter XYZ and WXYZ, clockwise angle,
axial advance, two terminal deflections and four retaining slides. The free joint has six velocity
coordinates in `v`. The first ten columns of `load` give normal loads
in N by finger, thumb first in each hand. Two matching blade loads and
the remaining fixture load follow. Columns 13 and 14 (zero-based) give
the signed world-Z forces of the clips on the blades and of the left hand
on the lamp. Positive means upward. Columns 15 and 16 give the summed clip
normals for each blade. The info dictionary exposes `clearance` in metres
at the shoulder, `flex` on each clip slide, `detent_z` and `hand_z` in N,
and the reference wrist correction `relief` along Z in metres. Recorded
force peaks for the clip are at the 25 Hz observation instants.
The observation also includes joint
targets, efforts, alignment corrections, running peaks, supply status and
event flags. Reward is the change in grasp, assembly, alignment and test
progress with a bonus for eight stable samples. Success requires a turn
under opposing grasps, a seated lift, four lit samples, full withdrawal
and a second lit, stationary hold after release. Joint limits, penetration,
lead error, unexpected impacts and solver capacity are checked throughout.

## Physical scope

The scene uses the existing Panda contact model, Sharpa Wave left MJCF,
the mirrored right hand from courier bag, and the shared CUDA MuJoCo Warp
stepper. Fingertips use rounded pads and short capsules.
The contact radii and finger IK poses are fitted together for this grasp.
The left thumb presses its elastomer against the lamp, while the side of
the right thumb braces the adapter. The fit uses the main cylindrical
surfaces. Decorative ridges have no separate collision geometry.
Joint targets come
from an IK reference with GPU wrist corrections from the observed plug
pose. During the probe the controller integrates the hand's signed force
error into a bounded vertical wrist correction, then recovers the position
target at a limited speed for the final push or pull. External actions
bypass these corrections. All commands act on robot motors. The adapter has a free joint and
can fall. Finger forces, thread friction and the outlet springs determine
the outcome.

The bulb starts in the adapter with its thread already engaged. A passive hinge
and slide share a 4 mm lead through a joint equality. The model covers the
last two turns to the axial stop at 8 mm of travel. Seating requires the
measured clearance between the shoulder and housing to be within 35 µm
as well as the angle being near its stop. It excludes thread pickup, cross-threading and full
separation. The adapter starts free with the right pads at
first contact. Motor effort supplies the clamping force. Higher friction
constraint impedance and 32 contact solver iterations reduce tangential
drift between regrips. The inspection after unplugging uses a lighter
right-hand grasp on the housing, clear of the blades.

Each blade has a rounded bead on each face. Inside the test socket the
opposed spring-loaded noses deflect as the beads pass. Contact normals
oppose insertion up to the crest, then pull the adapter toward its seat.
Withdrawal must compress the springs again. The spring law is linear
and the flank profile supplies the change in force direction. Each test
blade must load its own spring terminal above 0.04 N simultaneously, with a
seated screw, the adapter near the outlet and power enabled. Light follows
this Boolean circuit. The renderer replays recorded states. The bench
instruments and cable are scenery. Loads, motor limits and dry contact
parameters are simulation estimates without hardware calibration.

## Solver scope

Newton's SolverMuJoCo advances the passive thread constraint, spring contact and joints in
the [drive](drive.py). The light state reports whether the contacts close. The
scene uses native mechanics and a Boolean readout.
