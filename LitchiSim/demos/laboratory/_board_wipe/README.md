# Shared board-wiping implementation

This package supplies the contact solver, medium fields, wipe policy and
procedural appearance for two independent laboratory demos:

- [Chalkboard wiping](../board_wipe/README.md), `board-wipe`, with
  `configs/board_wipe.yaml`;
- [Whiteboard wiping](../board_wipe_whiteboard/README.md),
  `board-wipe-whiteboard`, with `configs/board_wipe_whiteboard.yaml`.

Each demo owns its scene entry and validates its medium. The shared package is
excluded from demo discovery. Their public READMEs contain separate videos.

## Physics

Newton `SolverMuJoCo` (MuJoCo Warp) at 240 Hz, policy at 48 Hz, 24 recorded frames per second. The eraser is a
rigid backing on a felt of 10 x 24 small spheres, one contact each, so every cell's normal force is measured;
each cell has its own compliance. The felt and backing meet the board through explicit MuJoCo contact pairs.
The pad contact pairs preserve the 100:1 compliance weighting. At setup the GPU pair parameters
are checked against MuJoCo's compiled pair order so chalk and felt keep their own materials.
The felt's Coulomb friction, `mu f_n v_t / sqrt(|v_t|^2 + v_eps^2)`, is applied per cell as a wrench before each
tick. The hand presses by servo stiffness: the gantry gripper's normal slide is a soft 4 Hz servo, so a depth
past touching is a force command. Chalk sticks or capped markers lie loose in the tray.

After every tick the medium's field (`chalk.py`, `ink.py`) reads the cells' contact forces and the eraser's slip,
and updates the board at 0.5 mm per pixel under the felt:

- chalk: loose chalk, chalk in the pores, the felt's load, smear trails, end piles and spill;
- marker: RGB optical-density films, their wet share, loose haze, gloss loss and ghosts, the felt's ink and its
  debris bands.

After the gripper's targets are written, each tick's felt friction, solver step, contact forces and field update
replay as one CUDA graph.

`WipePhysics.dt` is the public control period; `substep_dt` is the internal
physics tick. This task-local backend accepts the wipe action in `step(action)`.
The demo adapts it to `DemoSetup`; it is not a no-argument shared `PhysicsSolver`.

## Run

Headless physics (verifies the grip, the tray, that the board lost the medium and, for marker, that the felt
took it up; a loaded chalk felt sheds dust. It prints the physics time against video time;
`--set sim.report=out.json` also writes the board's means over the run):

```bash
uv run --locked litchisim run board-wipe --headless
uv run --locked litchisim run board-wipe-whiteboard --headless
```

`board-wipe` and `board-wipe-whiteboard` are independent scene entries with
separate configs; the shared builder implements their common runtime.

Run either scene and render its capture directly with OVRTX:

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render board-wipe \
  --out outputs/board_wipe/run_001
uv run --locked --group ovrtx --python 3.12 litchisim demo render board-wipe-whiteboard \
  --out outputs/board_wipe_whiteboard/run_001
```

Use a fresh output directory. The bundle retains camera and rigid poses
and changing albedo maps for the board and felt. OVRTX writes `render/demo.mp4`
with OptiX denoising. Use `--capture-only` to export the bundle alone or
`--device cuda:N` to select the render GPU.

The historical grading scripts `agx_lut.py` and `post.py` reproduce a
previous look-development workflow. The demo uses the OVRTX image directly.

## Configuration

The configs hold the medium, the world frame, every size and contact parameter, the field window, the wipe
plan's timings, the written texts, the camera and the picture. `world.room_side` keeps each medium in the
frame it was calibrated in: the chalk wipe's room is at y > 0 and is drawn mirrored, so the render frame
always has the room at y < 0. `sim.duration: null` runs the whole plan; `--duration` shortens a smoke run.
The model constants calibrated against reference photographs stay beside their kernels (`chalk.PARAMS`,
`ink.PARAMS`); `field_params` overrides them for today's wipe only, not for the old board's history.

## Calibration

The field constants were fitted to the source demos' reference photographs and look-development renders:

- marker: one pass at 8 N leaves about 3% of a dry film in fine broken lines (a light or tilted edge more) and
  takes about 80% of loose haze; a felt at 0.13 of its capacity lays about 3% of a fresh stroke back. Haze is
  picked up over many ticks (within one tick each pixel kept only its last lay-back, a weave), the rim's pressure
  ramps over more than a tick's travel, flakes mostly sink into the felt (at 16% laid back, the trail spelled the
  letters out), wet ink is wicked and smeared over 50-60 mm (at c_w 0.35 the letters stayed readable), and the
  debris band drops over 4-12 mm (over 2-6 mm it was a hard black line). A cell's face looks black long before it
  is full (`FELT_DARK`).
- chalk: half of what the felt picks up is laid back over a trail of about 2.5 cm; the spill past the felt's ends
  is a haze, not a ridge; the old board's haze (`OLD_K_S`) is lighter than today's, so the wiped bands read whiter.

## Scope

The maintained runtime is the locked Newton 1.9.0 / Warp 1.20.1 and
MuJoCo/MuJoCo Warp 4.1 environment. Simulation requires CUDA. The medium fields
are contact-driven reduced models fitted to images; these checks establish grip
and material-transfer invariants, not measured material accuracy or a dynamic
Panda arm control result.

The OVRTX bundle carries albedo only: the Isaac Sim stage's roughness and normal maps, its scene lights
(blackboard lamps, windows, blinds) and RTX depth of field are not reproduced. OVRTX renders under its own studio
rig, so the configs' white balance and exposure are fitted to the Isaac Sim films' board colour. The room is built only where
the locked-off camera sees it. The felt's pleats are a flat face, and the old board, wall and wood textures
use scipy and Pillow in place of OpenCV.

Ported from the ALE-R `chalkboard-rt` and `whiteboard` examples (originally
MuJoCo Warp 3.12, Newton 1.6, Isaac Sim RTX). Source revisions, file hashes,
attribution and reuse permission are recorded in [`SOURCE.md`](SOURCE.md).
