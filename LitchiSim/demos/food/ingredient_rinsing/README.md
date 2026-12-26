# Ingredient rinsing

Two seven-axis Panda arms with 22-joint Sharpa Wave hands pick up a
shallow dish by the rim. They lift it from the rails, pass it under
a fixed tap and return it with both vegetable rounds and the collected
water still inside.

## Run

Use CUDA with MuJoCo Warp and PyTorch. Rendering additionally needs
USD and an OVRTX Python interpreter. Choose fresh recording directories.

```bash
litchisim demo assets ingredient-rinsing --fetch
litchisim run ingredient-rinsing --num-envs 64 --seed 644 --record "$LITCHI_OUTPUT/rinse"
litchisim run ingredient-rinsing --centred --record "$LITCHI_OUTPUT/centre"
python -m demos.food.ingredient_rinsing.verify "$LITCHI_OUTPUT/rinse" "$LITCHI_OUTPUT/centre"
litchisim run ingredient-rinsing --out "$LITCHI_OUTPUT/movie" --view ego --width 960 --height 720 --samples 28 --ovrtx-python "$OVRTX_PYTHON"
```

The `ego` view uses the fixed 4:3 calibration in [camera.csv](camera.csv).
The dish corners, long axis and spout guide the overhead framing. The
nozzle enters from the lower right. Both hands support the dish throughout
the lifted sweep, including the part of the recording where a person uses
one hand. The dish proportions and spout position are estimates from the
clip. Each thumb presses the inside of a 4 mm wall while the other
fingers close on its outer face. The hands are staggered along the rim.
The blue shells use the Sharpa meshes. Brushed steel, moulded fibre and
droplets on the sink are procedural. The extra strainer is visual and
the low divider between the two bowls is part of the collision model.

Choose `detail` for a moving view, `wide` for both arms, `top` to see
the sweep or `water` to follow the dish and see the slices lift and turn. World zero retains the
nominal start. With a seed, other worlds offset the dish and contents
by up to 0.7 mm on each horizontal axis and vary each round separately
by up to 2 mm per axis. Reset restores the same initial batch.

The full episode lasts 12.8 seconds. For the 6.76-second comparison,
use frames 80 through 248 inclusive at 25 fps with zero-based numbering.

## Physical model

The CUDA MuJoCo workcell uses the Sharpa Wave hand assembly and torque
servo with paired Panda wrist inverse kinematics. The reference controls
robot joints only. The dish and both food pieces have free joints.
The tap is already running. The hands descend with open fingers,
pinch the two long walls and lift. Wrist targets compensate for the
changing water load as the arms turn the dish, move each cut face
through the jet and set the dish down. The rounds slide under gravity, liquid forces
and contact friction.

Each physics tick introduces one material section into the shared
slender jet. Gravity carries it to the moving rectangular opening, the
first exposed surface, or the sink. At impact 4.8% of the section leaves
as ballistic spray. The rest enters a 24 by 12 grid with 9 mm spacing.
The shared local-inertia shallow water solver accounts for the moving
bed, gravity, translational acceleration, damping and finite donor
volumes.

The round slices are 49 mm across and 13 mm thick. Contact uses convex
hulls with 40 points per ring and a 0.7 mm bevel on both cut edges.
The water solver uses the enclosing circular disk. An assumed effective
density of 925 kg/m³ sets the mass to 22.7 g per slice. These dimensions,
material properties and the 2.8 L/min flow are estimates for this scene.
The stream applies the normal impact at the hit position on the cut face,
including the off-centre torque. The remaining momentum enters the dish load.

The shared shallow-water solver transports depth and face speeds around
the moving slices. The bed uses their occupied thickness to account for
underwater clearance. The wrists sweep the jet across the dish and
alternate its tilt. Each free round samples the pool at 24 points around
its edge. A regularized plane fit estimates the wave slope relative to
hydrostatic equilibrium, using wet cells and excluding walls and solids.
The solver integrates the submerged volume and torque over 32 equal-area
patches. A wave crossing the round can raise one edge before the other.

We estimate the pressure gradient over the covered area using 57% of the
wave contribution and the full hydrostatic contribution. The linear wave
resistance coefficient for rocking is 75% of the heave coefficient, since
opposite edges displace water in opposite directions. These factors are
estimates. The quadrature also includes local quadratic drag and skin
friction. The dish receives the opposite wrench
along with the load of the retained water. Floor friction falls from 0.205
toward the wet limit over a 2 mm immersion scale.

This is a shallow-pool approximation for moderate tilt. The flow under a
floating slice is represented in the same water column as the flow above it.
The model does not resolve three-dimensional turbulence or pressure in a
sealed gap. Jet coverage is a geometric cut-face interception measure.
Drag and wet friction coefficients are approximate. Rippling highlights, fine bubbles, seeds and attached
water beads are optical details. The stream does not collide with
arbitrary robot links. Water reaching the sink bottom leaves the system.
After a failed rollover beyond 60 degrees the pool is counted as spilled
and the inverted dish no longer receives water. The free sheet of liquid
after a rollover is outside the model.

## Solver scope

The
[shallow-water update](../../../src/litchisim/engine/backend/custom/shallow_water.py)
predicts cell depths and face velocities from bed elevation, initial depth and
apparent gravity. Check mass conservation and equilibrium on a tilted bed. The
[dish feedback](water.py) couples the liquid to this scene. The incoming stream uses
[shared jet advection](../../../src/litchisim/engine/backend/custom/slender_jet.py).

## Controls and diagnostics

```python
import torch
from demos.food.ingredient_rinsing.env import Env

env = Env(num_envs=4, device="cuda:0", seed=644)
obs = env.reset()
action = torch.zeros_like(env.action_space)
obs, reward, success, timeout, info = env.step(action)
```

Actions are CUDA float32 tensors with 58 columns. Each side has seven
arm joints followed by 22 finger joints, left side first. Each input
is clipped to [-1, 1] and scaled by its speed limit. Zero holds the current
target. Omitting the action uses the reference at the current time. Reset
the full batch after 320 control frames at 25 Hz. The default rigid and
water timestep is 1 ms. Set `--hz` to a multiple of 25 at or above 750.

Policies built for the previous 54-command layout require retargeting.
The two arms now start at indices 0 and 29. Finger groups have 5, 4, 4, 4
and 5 joints from thumb to little finger. Use the recording revision to replay older
trajectories, including versions with different grips or pool resolutions.

Set `--flow-lpm` from 0 to 4 (default 2.8) and `--wet-mu` from 0.04
to 0.205 (default 0.06). A wet limit of 0.205 disables friction changes
without affecting the water supply. Use `--centred` to omit lateral
passes, `--release` to open both hands in mid-air, or `--ungrasp` to keep
the hands open. Impacts in failed controls can exceed contact limits.

The observations include live joint positions, speeds, targets and
efforts, depth, face velocities, jet sections, wet friction, force and
exposure histories. Clone live tensors before storing them. The 15 load
channels contain five normal forces per wall from thumb to little
finger, two upward hand forces, the sink support and two dish support
forces on the rounds, all in newtons. Water statistics contain total
emission, two direct impact volumes, rim spill, airborne, retained and
drained volumes, peak depth, maximum absolute balance error, cumulative
secondary emission and current downward impact force. Units are cubic
metres, metres and newtons. Direct impacts and spray are transfers.
Only retained, airborne, spilled and drained volumes sum to emission.

Credit requires an opposed grasp on each long wall with the thumb above
0.2 N and at least two fingers above 0.15 N. Each side must carry over
0.3 N with the dish above 52 mm and clear of the rails. Direct exposure
accumulates over supported control frames. Each round needs at least
45 mL of direct contact and 6 mL of distance-weighted exposure at each
of eight cut-face locations. These criteria measure water coverage only.
The reward tracks changes in grasp, lift, exposure, legality and placement
with a settlement bonus. Success requires retaining over 120 mL with
less than 2 mL of rim spill, both rounds inside, a return error under
14 mm and eight settled frames after release. Peak speed, torque,
overlap, unintended contact and conservation checks remain active.

The recording contains per-world metrics and a report plus world zero's
25 Hz trajectory and all initial poses. Offline verification checks
water accounting and task events across worlds, then reconstructs digit
and rail contacts at the saved ticks in the first world. It reports the
distance between the lowest point of each tilted cylinder and the dish floor. It does not
replay intervening dynamics.
