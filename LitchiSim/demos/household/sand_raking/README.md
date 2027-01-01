# Sand raking

A torque-driven Franka Panda and a right Wuji Hand 2 pull a free five-tooth
rake across a shallow dry sand tray, lift it, reposition it beside the
lantern, then draw a second set of grooves. The strokes are based on two
outward passes in EgoDex, test sequence `rake_smooth_zen_garden/6`.
The source video is not bundled.

## Run

Use the CUDA environment and a new output directory for each recording.

```bash
litchisim demo assets sand-raking --verify
litchisim run sand-raking --record "$LITCHI_OUTPUT/rake"
python -m demos.household.sand_raking.verify "$LITCHI_OUTPUT/rake"
litchisim run sand-raking --num-envs 4096 --spread
litchisim run sand-raking --view hands --out "$LITCHI_OUTPUT/rake-hands"
litchisim run sand-raking --view film --width 1920 --height 1080 --samples 64 \
  --out "$LITCHI_OUTPUT/rake-film"
```

Set `OVRTX_PYTHON` or `--ovrtx-python` for rendering. The `hands` camera
frames the tray from above. The `close` view shows the ridges at a low
angle and `overview` includes the robot. `film` keeps `hands` for the first
pass, then cuts at 3.16 s to a low front camera that sees all five teeth
enter the sand beside the lantern. The surface mesh is reconstructed from
the measured bed at each frame. Texture grain is optical. The room in
[room.py](room.py) and the finishes in [finishes.py](finishes.py) are
render-only and generated with the film, so no texture files are stored.

## Mechanics

The shared precision hand drive also carries the loose block in Stamp
Transfer. A fitted grasp starts with the shaft between opposed fingertips.
The hand applies limited joint torque and the shaft can slip, roll or fall.
The feedback loop runs at 500 Hz. Panda targets for the demonstration are
computed once by inverse kinematics. Static stones and the rigid tray have
approximate collision geometry. The ornaments are fixed and the simulated
arm performs the active hand's motions only.

[GranularBed](../../../src/litchisim/engine/backend/custom/granular_bed.py)
uses a 1.5 mm grid and stores the depth above the floor in 0.1 micrometre
units. The initial shallow circular ridges are below the angle of repose.
Each tine samples the local surface under its current footprint. Normal
resistance depends on penetration and approach speed. Regularized sliding
friction acts opposite slip. The combined force and moment enter the free
body solve at its centre of mass. Each transfer debits and credits the same
number of volume units. Two symmetric downhill sweeps every 20 ms limit
steep banks. The model represents a shallow, closed dry bed. It omits
airborne particles, compaction and grain-scale inertia. Only the teeth
couple to the height field. Deep contact with the head or the hand is
outside the model.

## Solver scope

The [granular bed](../../../src/litchisim/engine/backend/custom/granular_bed.py)
evolves thickness and tool reaction from a height field, material and tool samples.
Drive a prescribed tip across a closed bed and check volume conservation and
reaction without the robot.

## Control and checks

```python
from demos.household.sand_raking.env import Env

env = Env(num_envs=64, device="cuda:0", spread=True)
obs = env.reset()
for _ in range(env.horizon):
    obs, reward, done, timeout, info = env.step()
```

At 25 Hz, supply `env.step(action, fingers=offsets)` for policy control.
The first seven CUDA float32 action columns are normalized arm velocities
and the eighth controls grip closure in [0, 1]. Optional finger offsets are
20 joint angles in radians. Omitting action selects the reference. Reset
the batch together and copy borrowed observation views before retaining
them. The 160-step episode includes the final lift.

| Observation | Meaning |
| --- | --- |
| q, v, u | Arm, hand and free tool positions and velocities, plus actuator torques |
| load, grip | Five normal contact loads in N from thumb to little finger, and closure |
| wrench | Sand force in N and moment in N m on the tool, world coordinates |
| height | Signed integer thickness grid, with -1 outside the active bed |
| travel | Previous head x, loaded travel on each side, normal impulse and central tip height |
| peak, invalid | Speed ratio, excess over joint range, unexpected and overall overlap, normal force, opposed grip load, time in unheld sand contact and solver status |

Reward is the change in supported travel, groove and bank area, grip and
final clearance, with a penalty for invalid motion. Success requires loaded
travel of 55 and 39 mm on the two sides, 0.022 N s total impulse, at least
620 lowered and 620 raised cells beyond 0.5 mm and five consecutive valid
observations with a supported, clear tool. The verifier reconstructs finger
contacts, checks the per-frame material balance, samples furrows at the
actual tooth tracks and integrates resisted work.

Use `--depth -0.012` with verifier option `--expect air` to test clearance.
Use `--drop` and `--expect drop` to test release. Change `--shift` in
metres for a different lateral path. `--spread` randomizes the initial
tool centre within ±0.15 mm in each planar direction after lane zero.
