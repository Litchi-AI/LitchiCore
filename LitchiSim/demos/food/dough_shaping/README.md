# Dough shaping

Use two seven-axis Franka Panda arms to press and roll a single piece of dough,
cut it twice, clear the two slots and crimp the center piece into a bow.
By default, the left Sharpa Wave picks up and returns the roller. The
right hand picks up and returns the cutter, then pinches the center portion
directly between its thumb and index finger. Both tools start on the board.
Use `--no-hands` or `Env(hands=False)` for the wrist-mounted version.

## Run

The gallery uses `--hands --roll-only`. Both hands hold opposite ends of
one free rolling pin for 8.32 s. The wrist targets in `rolling.csv` drive
inverse kinematics. Contact determines roller motion and deformation of
the intact sheet. This preset uses 10.5 N/m shear stiffness, 2/s plastic
flow, 0.145 yield strain and 0.168 board friction.

The rolling task requires opposed grips at every sample, roller contact
above 0.5 N, no broken bonds and one connected sheet on the board.
Over the last five samples, the sheet must stay at least 5% thinner and
5% longer along the rolling direction than its initial dimensions.
Omit `--roll-only` for the full cut and crimp task.

With `--roll-only --out`, both `--view ego` and the default `detail` use the calibrated
first-person camera, which follows simulation time.

Use the project's CUDA environment with PyTorch, Warp, MuJoCo Warp and the
Panda and Sharpa Wave assets. Choose a fresh directory for each recording.
Rendering also requires USD and an OVRTX Python environment.

```bash
litchisim demo assets dough-shaping --fetch
litchisim run dough-shaping --hands --roll-only --record "$LITCHI_OUTPUT/roll"
python -m demos.food.dough_shaping.verify "$LITCHI_OUTPUT/roll"
litchisim run dough-shaping --hands --num-envs 4 --record "$LITCHI_OUTPUT/nominal"
python -m demos.food.dough_shaping.verify "$LITCHI_OUTPUT/nominal" --surfaces
litchisim run dough-shaping --hands --yaw 0.157 --offset 0.006 --record "$LITCHI_OUTPUT/diagonal"
litchisim run dough-shaping --hands --ungrasp --record "$LITCHI_OUTPUT/no-grip"
litchisim run dough-shaping --hands --close 0.048 --record "$LITCHI_OUTPUT/no-pinch"
litchisim run dough-shaping --hands --disable-cut --record "$LITCHI_OUTPUT/intact"
litchisim run dough-shaping --hands --out "$LITCHI_OUTPUT/movie" --view detail \
    --width 1152 --height 720 --samples 12 --ovrtx-python "$OVRTX_PYTHON"
```

The two negative controls leave the fingers open during pickup or during
the final pinch. `--disable-cut` independently inhibits fracture.
The run prints final task conditions and peak diagnostics for each world.
Inspect `completion` for task success. A run can finish with the dough intact.
`--record` writes `episode.json`, `metrics.npz` for the whole batch and
`states.npz` for world zero. `--out` also renders the selected camera
(`board`, `wide` or `detail`). The offline verifier checks world zero against
independent connected components, forward kinematics and rigid contacts.
`--surfaces` uses libigl with CGAL for triangle intersections and reports
sampled skin penetration at the tools and board. These checks operate at
recorded instants and do not bound overlap between frames.

See [config.yaml](config.yaml) for defaults. Target half-spacing (`--close`,
16 to 49 mm in hand mode), rolling gap, blade clearance (`--depth`) and
lateral shift use metres. These are nominal reference values. Actual tool
positions depend on load, finger compliance and slip. Yaw uses radians.
Toughness is in J/m². The two nominal cut positions guide the robot only.
An unreachable reference fails during IK.

Material inputs can be changed independently of the roller trajectory.
`--shear` controls spring stiffness in N/m. A lower value reduces the
restoring force for the same displacement. Plastic flow starts beyond the
dimensionless `--yield-strain` in tension or compression. `--flow` sets
the relaxation rate in inverse seconds. The softer preset uses 12 N/m,
0.032 strain and 27 per second. To compare against the previous firmer
material on the same controller, run with
`--shear 22 --yield-strain 0.045 --flow 18`. The roller clearance, volume
penalty and fracture energy are identical for both presets.

## Rolling film

[look](look) dresses the `--roll-only` replay as a pastry station: a floured
beech board, a maple pin, a parked cleaver and the usual clutter of a counter,
lit by a window and a weak lamp. It reads recorded poses and never feeds the solver.

```bash
litchisim run dough-shaping --hands --roll-only --out "$LITCHI_OUTPUT/film" \
    --width 1920 --height 1080 --samples 128
```

[textures.py](look/textures.py) draws every map on the CPU in a minute or two
before rendering starts. The stage `<view>.usdc` refers to
`<view>_maps` by relative path, so move them together with
`<view>_lights.usda`. [robots.py](look/robots.py) uses the meshes of the
simulated model. It rounds the coarse wrist covers by at most 2 mm and breaks
the edges of the tool boxes inside their collision shapes. The props in
[kitchen.py](look/kitchen.py) have no colliders and stay more than 2 cm from
everything that moves. [film.py](look/film.py) renders four extra recorded
frames before the first one, drops them, and adds a slight vignette and grain.

## Dynamics and control

[hands.py](hands.py) uses the Panda chain and the [Sharpa Wave hand
assembly](../../household/bulb_installation/model.py) with a quarter-turn
mount. The left hand and mirrored right hand retain model inertias and
joint limits. Finger motor caps of 1 or 3 N·m and an 8 rad/s command limit
are simulation settings. Rigid contacts use simplified palm shapes,
phalangeal capsules and rounded tips. The bar grasp fits a 28 × 24 mm
cross section. A separate interpolated thumb and index pose closes on
the dough.
The two tools each have three passive translations and three passive rotations.
Small feet support the parked tools. Contact and friction carry the load.
The hand model selects MuJoCo Warp's primitive box contacts for the board,
handles and supports. This avoids unstable convex witnesses during pickup.
The roller's internal spin responds to dough friction and bearing drag.
[arms.py](arms.py) provides the wrist-mounted configuration.

[drive.py](drive.py) integrates the rigid system with Newton's SolverMuJoCo at 500 Hz.
The reference uses IK splines and bounded joint torques. On approach, it
measures the middle stripe of the cut sheet once and adjusts the right
arm through its inverse Jacobian. It holds above an unrolled or incompletely
separated sheet. A material load above 40 N on a tool stops the reference.
[grasp.py](grasp.py) measures normal force at each handle, computes contact
between thirty finger segments and the material, and applies reaction forces
and moments to the rigid bodies for the next tick.

[physics.py](physics.py) uses a three-layer material lattice with axial and
diagonal springs, plastic rest lengths, reduced-integration cell volume
forces, gravity, damping and spatially hashed contact. Eight material
substeps per tick resolve board friction, the barrel, the bevel and the
fingers. Samples on intact axial links supplement the nodal right thumb and
index fingertip contacts. Every material substep rebuilds the hash using
bins slightly wider than twice the self-contact distance. Eight neighboring
bins cover the entire search interval. A height bound on the deformed
nodes culls finger segments before the exact node and axial-link tests.
All mutable physics, connectivity and feedback remain on CUDA.

[VoxelSweeps](../../../src/litchisim/engine/backend/custom/voxel_cut.py) accumulates
the measured sweep of the finite blade in a field indexed by material links.
Each eligible sample is the intersection of a deformed link with the current
blade plane during closing motion. Signed removal severs that link and opens
adjacent cells. The live graph provides component labels. The blade feels
fracture resistance over a finite approach zone and separate forces from its
bevel and sides. Inhibiting fracture leaves the contact forces active.
[skin.py](skin.py) reconstructs exposed faces and smooths them in material
coordinates during offline replay. The surface never drives the solve.

## Solver scope

The [material update](physics.py) is a candidate at the level of the deforming
lattice. The stress kernel is one stage of that update. Separate tool motion from
the material state and check residual strain under a prescribed load cycle. Credit
the shared swept cut only for the fracture calculation.

## Policy interface

```python
import torch
from demos.food.dough_shaping.env import Env

env = Env(num_envs=4, device="cuda:0", hands=True)
obs = env.reset()
action = torch.zeros_like(env.action_space)
obs, reward, terminated, truncated, info = env.step(action)
```

Pass a CUDA float32 batch of normalized joint velocities. In hand mode each
row has 58 entries in left then right order. Each side uses seven arm joints
followed by 22 finger joints in model order, with 5, 4, 4, 4 and 5 joints
from thumb to little finger. Commands integrate into bounded targets. Finger command
speeds are limited to 8 rad/s. Calling `step()` runs the scripted reference.
Use one mode per rollout to avoid target jumps. The batch advances at 25 Hz
for up to 650 actions. Wrist mode accepts 14 arm commands for up to 485 actions.
Reset the entire batch explicitly. Clone observation tensors for history.

Policies built for the previous 54-command layout require retargeting.
The two arms now start at indices 0 and 29. Finger groups have 5, 4, 4, 4
and 5 joints from thumb to little finger. Use the matching model revision
to replay older recordings.

- `q` and `v` include twelve passive tool coordinates after the 58 actuated
  joints in hand mode. `u` contains the commanded efforts.
- `p`, `rot` and `w` give the roller and blade site poses and the material
  wrench about each tool body's center of mass in world coordinates. Wrist
  mode reports the load at the corresponding wrist.
- `x`, `xd`, `rest`, `field` and `label` give material positions, velocities,
  rest lengths, sweep history and connected components. `contact` records the
  roller, fracture resistance and the two opposing finger loads.
- Hand mode adds `grip` with ten summed handle contact normals in newtons,
  left then right. `tips` and `finger_force` give thirty finger segment endpoint
  positions and material loads. Each block of ten runs right hand first,
  then left. Blocks follow distal pads, middle links (thumb metacarpals)
  and proximal links. `shift` is the measured planar correction. `rig` tracks maximum
  finger speed and torque fractions, joint limit excess, handle overlap
  and peak normal load, board overlap, unexpected overlap and unexpected load.

The reward tracks changes in flattening, extension, rupture, separation and
crimp geometry, with a bonus on first sustained success. The task requires a
loaded rolling stroke before rupture, exactly three substantial components,
two gaps above 4 mm, opposing contact, a center width below 39 mm and two
ridges above 15 mm with a valley deeper than 2 mm. Hand mode also checks for
opposing digit loads during lift and use of each tool.
Both tools must return to the board and the fingers must release.
The pieces must settle with the hands clear and diagnostics valid for five
frames.
`info["success"]` distinguishes this outcome from an overload stop.

## Scope

This is a mechanical approximation with a 6 mm material pitch. Spring flow,
contact stiffness and fracture energy are adjustable and have no calibration
to a particular recipe. Volume conservation is approximate. The finite
resolution can leave isolated particles on shallow or oblique cuts. Penalty
contacts allow some surface overlap. The crimp target measures the center
stripe in material coordinates and assumes the two cuts bracket it. The
reference models roller pressing, two cuts and one pinch. It omits
wrapping dough around the roller, hand tearing and forming the side pieces.
The handles and supports are purpose-built. Loads come from simulated
contacts without real sensor calibration. The reference is scripted and no
trained policy is provided.
