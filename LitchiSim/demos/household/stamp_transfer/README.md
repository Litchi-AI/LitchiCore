# Transfer a stamp from pad to paper

A Franka Panda with a right Wuji Hand 2 pinches a woodblock in a tray,
dabs the relief on a red ink pad, presses it onto a sheet, and puts it back.
The arm and the twenty finger motors share a 500 Hz torque controller. The
block has a free joint. Finger contact and friction carry the load through
the two presses and release.

## Run

Use `--view ego` with `--out` for the calibrated first-person view. The camera
follows simulation time. The gallery film has its own edit and lighting.

Use a CUDA build with the Panda and Wuji assets. Set `LITCHI_OUTPUT` to an
absolute run directory and choose a new recording directory for each run.

```bash
litchisim demo assets stamp-transfer --verify
litchisim run stamp-transfer --record "$LITCHI_OUTPUT/print"
python -m demos.household.stamp_transfer.verify "$LITCHI_OUTPUT/print"
litchisim run stamp-transfer --out "$LITCHI_OUTPUT/movie" --view hands
litchisim run stamp-transfer --num-envs 64 --spread
```

For a separate OVRTX installation, set `OVRTX_PYTHON` or supply
`--ovrtx-python`. Use `overview` for a fixed camera. The `hands` camera
cuts between four shots: pickup, ink pad, print and return. The renderer uses
recorded joint coordinates and the accumulated pigment field. The desk, the
room and everything on the desk besides the tray, pad, paper and stamp are
scenery without collision. Keep `--samples` at 32 or lower for the whole film;
with more, path tracing can fail to converge on a frame. For a cleaner
picture, render a larger frame and scale it down.

| Additional arguments | Verifier expectation | Behavior |
| --- | --- | --- |
| `--ink 0` | `dry` | Dry pad, two presses and no mark |
| `--skip` | `skip` | Hand passes above the pad, no mark |
| `--depth 0.0002` | `light` | Reduced press depth and incomplete coverage |
| `--shift 0.038` | `shift` | An off-target impression 38 mm to the right |
| `--drop` | `drop` | Fingers open while carrying the block |

Pass the expectation to the verifier with `--expect`. A full recording
includes a per-lane outcome in `episode.json`, batched task statistics in
`metrics.npz` and the first environment at 25 Hz in `states.npz`. The
independent verifier rebuilds contact poses, checks opposed fingertip support
and return to the tray, and compares measured loads, ink balance and the
location of the print. The offline checks sample one frame per control step.

## Contact and ink

Ink pickup and transfer depend on the load on each of seven relief features.
Newton's SolverMuJoCo resolves soft contacts on six rounded petals and the circular centre.
Each 2 ms tick sums the solved normal loads by relief and counterface.
The uptake fraction is `1 - exp(-5.2 F dt)` of the difference between pad
saturation and surface fill. A paper contact deposits
`1 - exp(-4.2 F dt)` of the remaining fill. Here F is in newtons and dt
in seconds. One unit corresponds to a saturated relief feature.

Each deposit is rasterized at the measured stamp pose. The code distributes
pigment over that feature's footprint and accumulates the shares in the
surrounding paper cells. Sliding can spread a print. Sheet boundaries clip
the footprint. The pad is an inexhaustible source. The paper, pad, tray
and spare blocks are fixed. Rubber compliance is lumped into the contact
law, with no resolved rubber deformation, ink drying or fluid transport.
The coefficients and the flower design are modeling choices.

## Solver scope

[Ink transfer](station.py) is a candidate tied to this stamp's sampling grid and
reservoir. Separate the contact load history and initial ink distribution from the
hardware, then check the remaining and deposited ink over repeated impressions.

## Training

```python
import torch
from demos.household.stamp_transfer.env import Env

env = Env(32, device="cuda:0", spread=True)
obs = env.reset()
actions = torch.zeros_like(env.action_space)
finger_offsets = torch.zeros_like(env.trim)
obs, reward, done, timeout, info = env.step(actions, fingers=finger_offsets)
```

A step advances 40 ms. The first seven CUDA float32 inputs are joint
velocities normalized by the Panda speed limits. The eighth is hand closure
from zero to one. The twenty optional finger offsets are clipped to
±0.35 rad. Omitting the arm action follows the demonstration and still
permits finger corrections. Reset the entire batch before changing modes.
With `spread=True`, each block after the nominal first lane has a horizontal
offset sampled independently within ±0.35 mm on both axes.

The observation contains live device views. Clone them to store history.
`q`, `v` and `u` are the generalized coordinates, velocities and motor
commands. The last seven coordinates give the stamp position and quaternion
in wxyz order. The 19 columns of `load` hold the thumb, index and middle
finger forces, seven pad and seven paper loads, tray and table support.
`impulse` integrates the two sets of seven loads in N s. `ink`, `acquired`
and `dose` track remaining, collected and deposited pigment. `image` is
the 236 by 174 grid of paper cells at 1 mm spacing.

The reward is the change in grasp, lift, inking, impression quality and
return progress, with a penalty for invalid motion. Success requires
opposed transport, a deposited amount above 0.25 per relief, each feature
within 9 mm of its target and a legal, released block within 8 mm of its
seat for five consecutive control frames. A returned block must be supported
by the tray and move below 0.015 m/s and 0.5 rad/s. The default recorder
runs to 11.6 s to expose late slips. Use `info["success"]` to separate
success from motion and contact violations.
