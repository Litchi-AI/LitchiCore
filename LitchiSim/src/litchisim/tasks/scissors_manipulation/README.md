# Historical floating-hand scissors tracking

First slice of the regrind (IsaacLab) dexterous-manipulation pipeline ported onto
LitchiSim/Newton: a free-floating SharpaWave right hand (22 actuated finger DoFs)
tracks a retargeted human demonstration to manipulate articulated scissors on a table.

The active task is now [Franka/Sharpa scissors cutting](../../../../demos/industrial/scissors_cutting/README.md).
This package preserves the earlier floating-hand tracking experiment. Its checkpoints,
training results and keypoint success metric do not describe the cutting task.

## Historical task behavior

The reference motion approaches the scissors on the tabletop, grasps and lifts
them, changes their orientation, then repeatedly opens and closes the blades
while holding them. The scene contains a floating right hand, scissors with
one passive hinge, a table, and a ground plane. There is no arm or material to
cut; material separation and cutting forces are outside this task.

The policy tracks the reference scissors pose and opening angle through
hand/tool contact. Its 28 actions adjust 22 finger targets and the hand's
six-dimensional base pose. Evaluation measures scissors keypoint tracking
through the demonstration; it does not measure a completed cut. The 120 Hz
reference is time-stretched to a nine-second episode with a 30 Hz policy.

The historical Python package and RL ID remain explicit research entry points.
There is no floating-hand CLI demo in the maintained catalog.

## Run

```bash
# training
uv run --extra rl litchisim rl train \
    --registration-module litchisim.tasks.scissors_manipulation.register \
    --task LitchiSim-ScissorsManipulation-v0 --num-envs 256 --device cuda:0
```

`LITCHISIM_SCISSORS_ASSETS` overrides the RL asset directory;
`LITCHISIM_SCISSORS_ADAPTIVE_RSI=1` enables adaptive reference-state sampling.

The public hand and scissors models live in `data/runtime/sharpa_scissors/`.
This historical experiment also needs a separately authorized motion file.
Place it at `data/runtime/local/sharpa_scissors/retargeted_120fps.h5`.
A custom asset directory can still supply the file next to its models.
The loader reads the 120 Hz trajectory, converting source quaternions
from `wxyz` to Newton's `xyzw` convention. See the
[asset notice](../../../../data/runtime/sharpa_scissors/NOTICE.md).

## Design

- `physics.py` — task-owned batched Newton physics that does not import
  `litchisim.rl`, reference-motion, or reward code: one
  `ModelBuilder.replicate()` world per env,
  `SolverMuJoCo` (MuJoCo runs its own collision; Newton contacts are not computed),
  finger joints driven via coordinate-layout `control.joint_target_q`, and a per-substep SE(3)
  impedance PD on the hand base applied through `state.body_f`. The hand is
  gravity-compensated per body, matching regrind's `disable_gravity=True`.
  The hand loads from the **vendor MJCF** (`right_sharpa_wave.xml`): Sharpa's
  calibrated actuator gains, armature and joint friction are what keep the
  contact-rich grasp numerically stable — hand-tuned URDF drive gains diverged
  (real NaNs), and the resulting solver churn was also an ~8x slowdown. Solver
  iterations stay at MuJoCo defaults; contact accuracy is prioritized over speed.
  Newton conventions that cost debugging time, verified against source:
  `body_f` = (force, torque) at COM in world frame; free-joint `joint_qd` = (linear,
  angular); free-joint `joint_q` and task-facing quaternions are `xyzw`.
- `motion.py` — the retargeted demo resampled to the 30 Hz policy rate, per-env demo
  clocks, RSI sampling, finite-difference target velocities.
- `runtime.py` — `SimulationRuntime` adapter; exposes state + tracking targets as
  signals; advances the demo clock once per policy step (with per-env skip-on-reset);
  resets non-finite envs in place as last-resort crash protection (never a reward
  or termination signal; logs a warning and has not fired with the MJCF dynamics).
- `mdp.py` / `env_cfg.py` — regrind's reward structure (exp-shaped tracking errors,
  same stds/weights where portable) and terminations; 28-dim action = 22 finger
  residuals + 6 base pose deltas around the demo.
- `rl_cfg.py` — regrind's PPO recipe (1024-512-256-128 ELU, obs normalization,
  zero-init actor head via `litchisim.rl.rsl_rl.models.ZeroInitMLPModel`, init std 0.5,
  gamma 0.998).

## Results

Full 20k-iteration training (2048 envs, corrected recipe): **100% play success
(64/64)** under the acceptance protocol (from demo start, no RSI/aug, g=9.81,
keypoint error < 0.15 m through demo end), median max keypoint error 0.023 m,
with push-curriculum robustness training completed. Reference artifacts live in
`results/sharpa_scissors/` (policy checkpoint, .rrd recording, mp4).

## Parity with the Isaac Sim implementation

Open-loop (zero-action) tracking on the same trajectory: mean object position error
0.118 m here vs 0.118 m on Isaac Sim 6.0 (Wuji baseline 0.123 m), with the same
tight-until-lift error profile and ~1 cm wrist tracking.

## Not ported (deliberate)

- the Drake retargeting stage itself (runs in the regrind repo; its `.h5` output is
  the input here)
- object scale randomization (needs per-env build variants)
- multi-segment demos

## Eval-protocol note

`training=False` disables obs noise/delays and trajectory augmentation; regrind's
Play cfg keeps them. The success protocol here is therefore slightly cleaner than
regrind Play rollouts — keep that in mind for cross-sim comparisons.
