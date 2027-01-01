# Cable pickup

A Panda approaches a crimped orange lead with its fingers open, closes two
padded jaws on the connector and lifts the lead from a tray of coiled wires.
The jaw pads engage the recessed shoulders of a free connector by contact.
The lead can slip away if the fingers miss or remain open.

## Run

Use the simulation Python for Newton, Warp, SciPy and USD. Pass the separate
OVRTX Python to the renderer. See the [environment setup](../../../README.md#getting-started).

```bash
uv run --locked litchisim demo assets der-bin-pick --fetch
uv run --locked litchisim run der-bin-pick --headless
uv run --locked litchisim demo render der-bin-pick \
  --python .venv-ovrtx/bin/python --out outputs/cable_pickup/render_001
```

The closeup follows the pick from the socket to the suspended lead.
`--views film` renders the 1920x1080 take, which has its own camera, size and
sampling. `--record DIR` renders the finished capture in `DIR` without solving
again:

```bash
uv run --locked litchisim demo render der-bin-pick \
  --python .venv-ovrtx/bin/python --record outputs/cable_pickup/render_001 \
  --views film --out outputs/cable_pickup/film_001
```

Use `--capture-only` to export the animation without rendering. The output
directory must be empty. `--second-device` renders both views concurrently.
`--oidn-library` selects an installed OIDN library in place of OptiX.

## Assembly station

The [look](look) package dresses a finished capture as a wire-harness assembly
station. It writes `station/station.usdc` and its procedural maps into the output
directory, and the renderer lays this layer over the capture. The station
adds materials, finer surfaces, props and lights. It never changes a recorded
pose or centerline. Jacket print and wear follow the arc length of each lead.
Props stay at least 2 cm clear of everything that moves. `--plain` skips the
station and renders the captured geometry in the neutral studio.

## What moves the cable

Each coiled cable uses Newton rod joints between capsule segments, integrated
with CUDA VBD. The end sleeves carry their own mass and collision volume.
The crimp shell, stop shoulders and retaining lips share the first segment.
The assembly has no joint, weld or tracking target connecting it to the robot.
The tray walls, liner, support under the lead, adjacent cables and jaw pads
participate in contact. The fine ridges and copper detail are visual features.

Panda inverse kinematics gives a bounded joint path. Forward kinematics
supplies both jaw poses at the solver substep rate, including the changing
finger gap. The jaw pads and arm are kinematically driven. The remainder of
the arm is visual, and reaction forces do not alter the arm trajectory.
The effective insulation properties approximate a round lead with coil memory.
The model omits internal strand motion and electrical effects.

## Solver scope

Newton VBD solves cable deformation and gripper contact in the [pickup](pickup.py).
The scene supplies the cable layout and grasp trajectory. The default uses native
physics throughout.

## Configuration and checks

`configs/der_bin_pick.yaml` specifies the connector position, open arcs,
rod coefficients and motion. The first lead starts along the X axis, with the
first 36 mm occupied by the crimp and strain relief. A CUDA graph advances
pairs of solver substeps, so `sim.substeps` must be even.

The tray settles under gravity for `sim.settle_seconds` with the gripper
parked open before the first recorded state. The approach retains the
settled velocities and contact histories.

The complete run checks two-sided pad contact before lift, final retention,
endpoint displacement, free-tip height, lift relative to the other leads,
local length changes and floor penetration. Contact reports indicate collision
pairs, including the solver's contact gap. They do not measure force.
`trajectory.npz` saves centerlines including the last tip and rigid poses.
`capture.json` contains the sampled diagnostics and mesh names. OVRTX draws
clamped B-splines from these centerlines at the physical cable diameter.
Neither the curves nor the camera affect the simulation.
