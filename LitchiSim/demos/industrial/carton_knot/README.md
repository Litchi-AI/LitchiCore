# Carton Knot

In E144, two Franka Panda arms with Wuji Hand 2 fingers tie a round cord around a stack of corrugated cardboard and lift it clear of the table. A single length of cord passes under the stack with one end held in each hand. The right hand lays its end on the top sheet and withdraws. The left hand carries the standing part across it. The right hand locates the released end and picks it up on the other side. After a second pass, the hands draw apart to tighten the knot. Both keep their grip and raise the stack together, one end in each hand.

## Run

The CLI, gallery and [Ego comparison](../../special/ego_workbench/comparison.py) use `carton-knot`. The former `carton-strap` CLI name resolves to this task. Use the knot controls below when updating older commands.

Use an indexed CUDA device with the repository's MuJoCo Warp environment, CUDA Python bindings and NVRTC. Fetch the Panda and Wuji assets. Give each recording a fresh directory and set `OVRTX_PYTHON` for rendering.

```bash
litchisim demo assets carton-knot --fetch
litchisim run carton-knot --record "$LITCHI_OUTPUT/lift"
python -m demos.industrial.carton_knot.verify "$LITCHI_OUTPUT/lift"
litchisim demo render carton-knot --out "$LITCHI_OUTPUT/movie"
```

Use `--view ego --width 960 --height 720` with `--out` for the 4:3 overhead comparison. The camera is registered to the corners and score lines of the upper sheet. The right hand draws its end toward the lower left of the image. This view ends at frame 494 when the cord tightens, matching the end of the reference action. The recording retains the full 25 Hz simulation for verification. Use `--view service` to include the subsequent lift.

The [procedural print](print_face.py) reproduces the placement of the handling marks, shipping label and folds with original artwork. The narrow white strip across the sheet is sealing tape on the top panel. It moves with that panel and applies no forces. The moving round cord carries the load.

The direct runner accepts `--out`, `--ovrtx-python`, `--view ego|service|wide|top|knot`, `--num-envs` and `--device`. The summary covers the full batch. A recording contains the first world's 25 Hz state samples for offline checks and rendering.

### Controls

```bash
python -m demos.industrial.carton_knot.run --skip --record "$LITCHI_OUTPUT/skip"
python -m demos.industrial.carton_knot.verify "$LITCHI_OUTPUT/skip" --case skip
python -m demos.industrial.carton_knot.run --drop --record "$LITCHI_OUTPUT/drop"
python -m demos.industrial.carton_knot.verify "$LITCHI_OUTPUT/drop" --case drop
```

The skip control leaves the ends uncrossed and attempts the same final draw and lift. The drop control releases both ends in midair. The offline verifier independently computes the solid angle of the open arcs and the clearance of the lowest corner. It checks the two right-hand releases and pickups, both vertical hand loads, loss of table support, sustained clearance and the mean cord force against the weight of the stack.

| Setting | Meaning |
| --- | --- |
| `--mass` | Stack mass in kg |
| `--mu` | Effective cord self-friction |
| `--surface` | Cord friction on the cardboard |
| `--preload` | Nominal finger preload in N used to set joint targets |
| `--wide` | Half the separation along the short axis of the stack at tightening, in m |
| `--lift` | Final commanded height of both pinches in m |
| `--spread` | Perturb the mass and both friction coefficients independently by up to 3% in worlds after the first |

## Physics

The [robot model](model.py) and [pinch reference](motion.py) drive both hands. The 128-point cord supports a free six-degree-of-freedom load. The [cardboard sheets](packing.py) move together with this rigid body. The folded pairs have staggered ends and slight differences in yaw estimated from the video. The offsets and corrugations are visual detail. The contact model uses one rounded envelope and does not resolve slip between sheets. The cord has a uniform 8 mm diameter, including the two short dyed tips. No connector joins the ends. There is no prescribed knot, fixed crossing, grip attachment, carton trajectory or switch to a carrying constraint.

The shared robot torque controller and Newton's SolverMuJoCo run at 1 kHz. Each tick advances two 0.5 ms cord steps. A CUDA block owns one world. It integrates inertia, gravity, bending, alternating length projections, non-neighbor segment contacts, limited tangential slip, finger pressure, and friction against the stack. Contact impulses change both the linear and angular velocity of the stack. The table runners can only push. Pinch reactions return to the distal bodies as force and torque on the next rigid-body tick. Static IK and the initial state are prepared before stepping. The solver, feedback, observations and rewards stay on CUDA. CPU readback is reserved for reporting and playback.

## Solver scope

The [rope and carton update](rope.cu) exchanges impulses between a strand and a free
body in one coupled solve. Treat it as a candidate while the kernel fixes the body
and strand layout. A transfer check would vary the contact geometry and test
momentum exchange with the grips released.

## Policy interface

`Env(num_envs, device="cuda:0")` in `env.py` exposes batch resets, observations and a 25 Hz step. `step()` runs the reference. Pass a float32 CUDA tensor of shape `[N, 16]` to take over, with fourteen normalized joint velocities followed by two closure fractions. The optional `fingers` argument supplies forty joint offsets in radians. The first seven arm commands and first twenty finger commands apply to the left hand. The reference uses the measured position of a point near the free tip for differential IK on each new pickup. On the return pass it reacquires the same point with a larger reach allowance for tip drift. The physics kernel considers every material point for contact.

The live tensor views include the joint positions, velocities and torques, cord points and velocities, pressure patches, material parameters, and box center, basis vectors and velocities. Columns 0–5 of `sensors` are the left and right reaction vectors in N. Columns 6–8 hold table support, vertical force from the cord on the carton and the broad-phase pair count. Columns 9–13 hold solver errors, peak remote strand overlap in m, peak segment extension fraction and the two pinch pressures in N.

For 38 consecutive observations the task requires an open-arc winding magnitude above 1.25, nearby nonadjacent segments, a two-handed hold and more than 50 mm of clearance with negligible table support. The `bimanual` flag requires a closure command above 0.5 and a pinch pressure above 0.5 N on each side. Each hand must also carry a vertical load exceeding 20% of the stack weight. The offline verifier checks both loads throughout the last two seconds. Joint speed, position and torque checks, capacities, finite state, strand overlap and extension gate success. The winding measure is continuous and is only a diagnostic for this two-pass throw. It does not classify knots.

## Scope

This is a reference manipulation task. Both ends are already accessible and the underside has clearance. The open two-turn throw relies on friction and can slip or unravel. The reference uses effective coefficients of 0.70 for cord self-contact and 0.75 for cord against cardboard. These are simulation settings tuned with the motion. The video supplies no friction measurements. Material changes, grip errors or contact order can produce failed pickups and drops. Check `--spread` separately from nominal replay before using the reference for training.

After the coupled solve, a red-black tension pass revisits links still stretched by more than 4%. Each pair receives equal and opposite position corrections. All segments remain subject to the original 10% extension check.

The strand has a circular effective section, discrete bending and no independent torsional dynamics. The braid is visual. The rigid stack uses rounded contact edges and simplified runner contacts. Only opposing fingertip patches exchange forces with the cord. Other finger surfaces and direct hand contact with the stack are outside this coupling and can overlap slightly. These approximations limit transfer to hardware.
