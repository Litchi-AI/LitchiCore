# Yarn unpacking

Two seven-axis Panda arms with 20-joint Wuji Hand 2 hands lift four skeins
out of an open tote in two passes. Each hand grasps one skein per pass
and releases it on the desk in front of a monitor.

## Run

Use the CUDA runtime with MuJoCo Warp and PyTorch. Set `LITCHI_OUTPUT`
to the run directory and choose a new subdirectory for each recording.
For rendering, install USD and point `OVRTX_PYTHON` at the OVRTX interpreter.

```bash
litchisim demo assets yarn-unpacking --fetch
litchisim run yarn-unpacking --record "$LITCHI_OUTPUT/pair" --num-envs 64 --seed 676
litchisim run yarn-unpacking --record "$LITCHI_OUTPUT/drop" --release
python -m demos.household.yarn_unpacking.verify "$LITCHI_OUTPUT/pair" "$LITCHI_OUTPUT/drop"
litchisim run yarn-unpacking --out "$LITCHI_OUTPUT/movie" --view detail --ovrtx-python "$OVRTX_PYTHON"
```

Use `detail` for the moving view, `wide` for the cell, `top` to see the
whole transfer or `grip` for the right hand. The renderer follows the
recorded poses of world zero. With a seed, this world retains its nominal
start. Other worlds vary each skein's initial x and y by up to 1.5 mm
and yaw by up to 0.038 rad. Reset restores the same initial batch.

The default `detail` film follows each pair and cuts to a wider view
during the return. The thread shelf, sample card and needles are visual
only. Each export writes its own procedural wood, fabric and yarn maps
beside the USD layer. Keep the matching `<view>_textures` directory with
the layer. For a 1080p film add `--width 1920 --height 1080 --samples 32`
to the movie command. To replay an existing recording without simulating
again, use the same renderer with a fresh output directory.

```python
from demos.household.yarn_unpacking.visual import shoot

shoot("pair", "movie", python=None, width=1920, height=1080, spp=32)
```

Paths here are relative to the recording's parent directory. Use
`python=None` for an environment with OVRTX installed, or pass the path
to the OVRTX Python interpreter. The output is `movie/detail/demo.mp4`
at the recorded 25 Hz. A winding's UVs are fixed before its spring-driven
compression transform is applied.

## Contact model

Newton's SolverMuJoCo advances the robot, free tote, folding
walls, handles, skeins and loose ends together. The workcell and torque
servo come from dough shaping. Joint commands and limit monitoring use
the ice scooping kernels. The reference controller tracks a sequence of
IK targets for the arms and finger postures for each grasp. Only robot
motors are actuated. Finger friction and opposed contact must support
the loads. Try `--ungrasp` to keep both hands open or `--release` to open
them above the tote. A hard drop may exceed the passive contact limit.
Always inspect the recorded limits on failed episodes.

Each skein has a rounded core and two damped sliding surfaces that
compress under finger pressure. Each surface has 7 mm of inward travel.
Use `--stiffness` to vary the spring rate from 400 to 2800 N/m per side
(default 1150). Use `--squeeze` for the finger closure scale from 0 to 1.1
(default 0.92). Eleven jointed 14 mm segments per skein represent a
loose end anchored in the winding. They can swing, drag and collide.
The rendered outer strands follow the compression of the two surfaces.
Individual wound fibres, unwinding and local dents are outside this model.
The tote starts open. Two hinged panels per wall and spring-mounted
handles approximate its folds. It cannot crumple like a cloth shell.
The desk and screen have collision geometry. Small desk decorations are
visual only. Parameters are modelling choices without material calibration.

## Solver scope

The [drive](drive.py) uses Newton on CUDA for springs, joints and rigid contact during
bundle compression and loose-end motion. The packed geometry and hand motion set
the inputs to those dynamics.

## Control and observations

```python
import torch
from demos.household.yarn_unpacking.env import Env

env = Env(num_envs=4, device="cuda:0", seed=676)
obs = env.reset()
action = torch.zeros_like(env.action_space)
obs, reward, success, timeout, info = env.step(action)
```

Each row of the CUDA float32 action contains 54 joint rates, ordered by
arm (left then right), seven arm joints then twenty finger joints. Rates
are clipped to [-1, 1] and scaled by each joint's speed limit. Zero holds
the previous targets. Calling `step()` without an action selects the
reference at the current time. The 12 second horizon has 300 control
frames at 25 Hz. The default integrator runs at 1000 Hz. Set `--hz` to
an integer multiple of 25 at or above 750. Reset the whole batch after
the horizon. Clone live observation tensors before retaining history.

Observations include positions, velocities, motor torques, joint targets
and rates, contact loads, running peaks and transport flags. The 36 load
channels are sampled on the last physics step of each control frame.
The first 20 are five normal loads per skein (thumb through little finger,
in pass order, left then right). The next three groups of four are signed
vertical forces on the skeins from the hands, tote and table respectively.
The final four are per-hand normal loads on the tote and on loose ends.
All forces are in newtons. The peak contact force is for one contact,
independent of the sampled sums per digit.

A grasp requires the thumb above 0.15 N and at least two other digits
above 0.12 N. A supported lift requires more than 0.15 N upward from the
hand and a centre 32 mm above the rim. Each skein must rise inside the
opening, clear the far side by 35 mm under grasp and arrive within 23 mm
of its own target with table support. The hands must support both members
of each pair concurrently above the rim. Success also requires eight
consecutive settled, released frames with the tote near home and the
speed, torque, joint and contact limits respected. Reward tracks changes
in grasp, lift, transfer, placement and legality with a settlement bonus.

`episode.json` and `metrics.npz` cover all worlds. `states.npz` holds the
initial poses and the first world's full trajectory at 25 Hz. The offline
audit checks the batch outcome and reconstructs first-world collisions
at the last physics tick of each saved frame. It verifies load-bearing
digits, lift and transport events and table contact. It does not rerun
the GPU dynamics or estimate intermediate forces from video.
