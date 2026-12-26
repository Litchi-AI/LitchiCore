# Cake piping

Two Panda arms with Sharpa Wave hands pipe a rising band of cream onto
a sponge cake. One hand grips a bag in its cradle, lifts it, closes the
fingers against a moving wall and returns the bag. The other repeatedly
pushes the turntable rim and lets it coast between strokes.

## Run

Use `--view ego` with `--out` for the calibrated first-person view. The camera
follows simulation time. The gallery film has its own edit and lighting.

Use the CUDA environment with MuJoCo Warp and PyTorch. Set
`LITCHI_OUTPUT` to a run directory and choose fresh subdirectories for
each recording. The last command also needs USD and an OVRTX interpreter.

```bash
litchisim demo assets cake-piping --fetch
litchisim run cake-piping --num-envs 64 --seed 771 --record "$LITCHI_OUTPUT/cake"
litchisim run cake-piping --no-turn --record "$LITCHI_OUTPUT/no-turn"
python -m demos.food.cake_piping.verify "$LITCHI_OUTPUT/cake" "$LITCHI_OUTPUT/no-turn"
litchisim run cake-piping --out "$LITCHI_OUTPUT/movie" --view detail --ovrtx-python "$OVRTX_PYTHON"
```

The `detail` camera follows the work. Use `wide` for the arms, `top` for
rim contact, `nozzle` or `grip` for close views during discharge and
`finish` for the result. Rendering reads world zero's recorded state.
The verifier checks all worlds' metrics and reconstructs sampled contact
geometry and coating coverage for world zero.

Defaults live in [config.yaml](config.yaml). The following controls
change the reference motion or physical properties.

| Option | Meaning |
| --- | --- |
| `--pressure` | Finger closing stroke multiplier after priming, from 0 to 1.2. Zero skips priming and holds the bag. Pressure follows from wall displacement and flow. |
| `--gap` | Nominal approach clearance in metres, from 0.002 to 0.035. Grasp motion changes the measured clearance. |
| `--viscosity` | Plastic viscosity from 0.6 to 12 Pa s. |
| `--drag` | Bearing damping from 0.0001 to 0.05 N m s per radian. |
| `--hz` | Integration frequency, a multiple of 25 Hz at or above 750 Hz. |
| `--no-turn` | Raise the sweeping hand by 24 mm so its fingers miss the rim. |
| `--release` | Open the bag hand during discharge. |
| `--ungrasp` | Keep the bag hand open throughout. |

Choose at most one of the last three controls. With a seed, world zero
keeps the nominal start. Other worlds vary the bag position by up to
0.6 mm on each horizontal axis and sample the full turntable angle range.

## Control and evaluation

```python
import torch
from demos.food.cake_piping.env import Env

env = Env(num_envs=4, device="cuda:0", seed=771)
obs = env.reset()
action = torch.zeros_like(env.action_space)
obs, reward, success, timeout, info = env.step(action)
```

Each row contains 58 float32 CUDA joint commands, seven arm and 22
finger joints per side in model order, left side first. Commands in [-1, 1] scale each
joint's target speed limit. Zero holds the previous target. Calling
`env.step()` without a tensor uses the joint reference. Both paths run
through the torque servo. Each call covers 40 ms. Reset the whole batch
after 300 calls to restore its original starts. Clone live observation
and diagnostic tensors when retaining history.

Policies built for the previous 54-command layout require retargeting.
The two arms now start at indices 0 and 29. Finger groups have 5, 4, 4, 4
and 5 joints from thumb to little finger. Use the matching model revision
to replay older recordings.

Observations include joint state, targets, efforts, contact loads,
limit peaks, bearing impulses, cream statistics and the coating volume
per cell in cubic metres. Reward measures the change in grasp, support,
dispensing, coverage and rotation scores with penalties for losses and
limit violations. The eighth consecutive qualifying frame earns a bonus.
The task requires all of the following for those eight frames.

- At least three rim strokes separated by eight quiet frames and more
  than one turn in the intended direction.
- Over 14 mL attached while the grip supports the lifted bag, under
  1 mL lost and peak layer thickness below 11 mm. At least 95% of the
  angular strips must have a cross section of 9 mm² or more.
- A settled bag within 14 mm of the cradle centre, cradle load above
  0.75 N and both hands clear of their work. Motor limits, penetration,
  solver validity and volume balance must pass the checks in `env.py`.

## Model and scope

The scene reuses the Newton CUDA stepper, dough shaping hand assembly
and torque servo, and ice scooping inverse kinematics and command limits.
Only robot joints have targets. Contact supports the free bag. A passive
slide models the squeeze wall. The board and rigid cake share a damped,
unpowered bearing driven by contact and material momentum transfer.

Wall displacement in excess of discharged volume pressurizes a 52 mL
reservoir. Pressure pushes back against the moving wall. The shared
Bingham tube law is tabulated in 5 Pa increments with a 3.9 mm bore
radius, 12 mm length and 135 Pa yield stress. The pressure difference
includes gravitational head and local coating back pressure. A short
strand can bridge up to 10.5 mm along the nozzle axis. Tangential motion
draws out the strand until it breaks. A normalized footprint distributes
the transferred volume over a rotating grid of 240 angular strips and
43 height cells. Gravity sheds material above the yield limit.

This reduced model assumes an upright cake, local deposition and a
single squeeze mode. It corrects bag weight while retaining filled
inertias. It omits detailed film folds, cake deformation, subsequent
smearing and the landing of shed cream. The existing filling, lower
coating and top smear are visual details excluded from scoring. Material
and contact parameters are illustrative and have no measured calibration.

## Solver scope

The nozzle uses shared Bingham flow. [Deposition](cream.py) is a candidate tied to
this bag and cake grid. A transferable update would take a surface, feed volume and
contact load and predict accumulation and reaction. Check deposited volume against
integrated feed.
