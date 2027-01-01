# Ice scooping

The left Sharpa Wave tips a free bin toward a scoop held in the right hand.
The left hand then releases the bin and brings a cup under the lip.
Both hands return their loads to the counter after the pour. Each hand is
mounted on a seven-axis Franka Panda arm. The ice warms and melts as the
robots work. Wet contacts change the forces that carry the ice and tools.

## Run

Use `--view ego` with `--out` for the calibrated first-person view. The camera
follows simulation time. The gallery film has its own edit and lighting.

Use a CUDA environment with MuJoCo Warp and PyTorch. Use new output
directories for each recording. OVRTX rendering also needs USD.

```bash
litchisim demo assets ice-scooping --fetch
litchisim run ice-scooping --num-envs 4 --seed 6205 --record "$LITCHI_OUTPUT/ice"
python -m demos.food.ice_scooping.verify "$LITCHI_OUTPUT/ice"
litchisim run ice-scooping --out "$LITCHI_OUTPUT/film" --view detail --ovrtx-python "$OVRTX_PYTHON"
```

Choose `wide` for the whole workcell, `top` to see both grasps, `rim` to
inspect the pour, `macro` for stationary ice, `grip` for the right wrist or
`detail` for the edited drink-counter film. Add `--width 1920 --height 1080
--samples 32` for the HD edit, which plays every recorded sample once at 25
fps. At 64 samples a single OVRTX run stops converging at frame 204. The room,
finishes and air pockets in the ice are render-only, with textures written
beside each exported view. The renderer uses the first recorded world's poses.
The optional seed keeps world zero nominal and randomizes other ice centres by
up to 1.8 mm on each horizontal axis, their yaw by up to 0.085 rad and the cup
and scoop positions by up to 0.75 mm on each horizontal axis. Reset restores
that batch.

Set the dry ice coefficient with `--friction`. The `--hz` rigid frequency must
be a multiple of 25, at least 750. The default is 1000 Hz. Diagnostics
use the same scene. Choose `--ungrasp` for open hands throughout,
`--release` to open the right hand after lifting the ice, or `--level`
to keep the lip raised above the cup. Failed trials can include impacts,
overlap and objects leaving the counter. Inspect the per-world limits
and outcomes in `episode.json` before using a trajectory.

## Melting and wet grips

The default scene starts with tempered ice at −0.1 °C, a 22 °C room and
dry hands and a dry scoop grip. To compare ice from a freezer, longer exposure and
an already damp scoop, run the same controller with different initial states.

```bash
litchisim run ice-scooping --ice-c -18 --record "$LITCHI_OUTPUT/freezer"
litchisim run ice-scooping --room-c 22 --rest-s 90 --record "$LITCHI_OUTPUT/rested"
litchisim run ice-scooping --handle-um 25 --record "$LITCHI_OUTPUT/damp"
litchisim run ice-scooping --handle-um 25 --no-lubrication --record "$LITCHI_OUTPUT/fixed"
```

`--rest-s` adds 0–300 whole seconds of integrated physics before the reach.
Only the robot targets wait. `--ice-c` accepts −40 to 0 °C and `--room-c`
accepts 0 to 40 °C. `--handle-um` seeds 0–100 µm on the exterior scoop
grip to represent prior use. This water is separate from the melt budget.
A wet interior does not wet a remote handle. Digits pick up water from
contacted patches. `--no-lubrication` leaves the heat, mass and water
updates active while keeping the initial friction coefficients.

## Solver scope

The
[enthalpy update](../../../src/litchisim/engine/backend/custom/phase_change_batch.py)
predicts temperature and melt fraction from energy and thermal boundaries. Check a
prescribed heat input across the phase transition. [Wet contact](melt.py) uses
shared film flux, while the coupling between melt and friction remains a candidate
tied to the cube contacts.
[Box filtering](../../../src/litchisim/engine/backend/custom/box_contact.py)
validates contact geometry.

## Control

```python
from demos.food.ice_scooping.env import Env

env = Env(num_envs=4, device="cuda:0", seed=6205)
observation = env.reset()
action = env.action_space.new_zeros((env.n, 58))
observation, reward, success, timeout, info = env.step(action)
```

Use 58 float32 CUDA actions per environment. Each arm has seven joints
followed by its 22 hand joints, left first, in model order. An input
in [-1, 1] commands a fraction of the joint speed rating. The servo
integrates the targets with range and effort limits. Calling `step()`
without an action follows a precomputed IK reference. Use one mode per
episode to avoid target jumps. Reset after 475 steps at 25 Hz plus the optional rest period.

Policies built for the previous 54-command layout require retargeting.
The two arms now start at indices 0 and 29. Finger groups have 5, 4, 4, 4
and 5 joints from thumb to little finger. Use the matching model revision
to replay older recordings.

Clone any live observation tensors needed for history. The first 58
entries of `q` and `v` are the robot joints. The bin, cup, scoop and 25
cubes each add XYZ plus a WXYZ quaternion to `q`, and six velocities to `v`.
The `target` tensor holds desired angles followed by rates. Motor torques
are in `effort`. The `load` columns are in newtons, with upward positive
for signed vertical components. Indices start at zero.

| Columns | Measurement |
| --- | --- |
| 0–14 | Normal loads by digit, thumb first, grouped by bin, cup and scoop |
| 15–17 | Vertical forces of the fingers on those three objects |
| 18–20 | Vertical support forces on the ice from each object |
| 21 | Total normal force between scoop and bin |
| 22–23 | Counter support normals on cup and scoop |
| 24–48 | Scoop normal force on each ice cube |

The following observations are also saved in `states.npz`. The surface
order is 25 cubes, ten digits (left then right), three grips (bin, cup,
scoop), then the bin (15 × 10), cup (5 × 5) and scoop (7 × 3) base grids.
Grid columns vary fastest, increasing along local x.

| Tensor per world | Fields |
| --- | --- |
| `thermal[25,4]` | Specific enthalpy (J/kg), cumulative melt (kg), edge scale and cumulative heat (J) |
| `water[234]` | Liquid mass on each surface (kg) |
| `film_um[234]` | Mean local film depth (µm) |
| `mu[35]` | Sliding coefficients for the cubes and digits at the next rigid solve |

`metrics.npz` includes total `melt_kg`, total `water_kg` and mean `ice_mu`
for every world. The offline audit checks the first world's heat balance,
water mass, scale and friction before reconstructing contacts.

Progress uses opposed finger contact, bin tilt, transport and delivery.
Each credited cube must load the elevated scoop and cross the moving cup
rim downward during a held pour. Success requires at least four such
cubes in the cup, the remainder in the bin, the cup and scoop upright
on the counter, all three tools near their starting positions, released
hands and eight quiet, legal samples. The reference aims for five cubes.
Small differences in contact order can change whether the fifth cube rides
inside the scoop, balances on the lip or stays in the bin. A cube that falls
from the lip without a confirmed carry does not count toward success.
The reward is the change in progress with a bonus for the first stable
completion. `metrics.npz` records every world's samples and events.
`states.npz` stores initial poses for the batch and the first world's
robot and object trajectory. The offline audit reconstructs that world's
contacts before the last integration of each sample.

## Physical scope

This demo reuses the Panda and Sharpa Wave workcell and joint servo
from dough shaping and the shared Newton CUDA stepper. All 28
loose objects use six-degree-of-freedom free joints. No attachment or
object drive is applied. Friction, gravity, the shallow scoop bevel and
collisions carry the ice. The left hand grasps the bin wall and then the
cup body directly. Only the scoop has a handle. Each 20 mm cube weighs 7.3 g and has two rounded lower
edges. Side walls and the scoop handle use simple collision shapes. The controller
uses torque-limited tracking. Disturbances can cause misses and slips.

Before the rigid solve, [BoxContacts](../../../src/litchisim/engine/backend/custom/box_contact.py)
checks each contact between a cube core and another box. The six face
normals bound the penetration depth using the current poses and dimensions.
When a contact exceeds this geometric bound, Newton's `collide_box_box`
clips the oriented boxes again on CUDA. A consistent result replaces
the point, depth and contact frame before forces and friction are computed.
If clipping is inconclusive the original contact remains in the solve.
The scene checks the resulting overlaps and loads independently.

Each cube uses one material cell from the shared enthalpy solver. Heat
from air and a load-dependent contact area first warms the ice. Latent
heat then reduces the solid fraction. Air and contact coefficients are
11 and 45 W/(m² K) with a constant room-temperature bath. Volume follows
solid fraction. The next Newton step uses the updated collision
dimensions, offsets, masses, inertias and friction. Dry bounds remain
conservative. Retained liquid contributes to the mass of free bodies
with the host mass distribution. Liquid carried by fingers is counted
but its small contribution to robot inertia is neglected.

Each loaded contact exchanges liquid between patches based on normal
load and depth difference. The base grids reuse the shared surface film
flux with gravity projected into the moving plane. They have closed
edges. The cup uses a square approximation and wall contacts project to
the nearest base cell. The ice and digit films use one patch each. The
sliding coefficient follows `mu_dry * (r + (1-r)/(1+depth/h))`, with
`(r,h)` of (0.43, 3 µm) for ice and (0.075, 4 µm) for finger pads.
These curves and transfer parameters are estimates. Thermal energy and
liquid mass use float64. Rigid dynamics, contact loads and friction use
float32. Different parallel contact orders can change where cubes settle.

This short-duration model assumes uniform ice temperature and shrinkage.
It excludes complete melting, evaporation, freezing of liquid, fracture,
adhesion, free droplets, splashing and momentum transport by shed water.
The render scales the ice from the solid record and shows small optical
caps sized from local water mass. Individual bead positions and optics
are illustrative. Compliant contacts can overlap briefly during impacts.
