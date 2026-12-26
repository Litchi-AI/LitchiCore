# Pull a nail with a claw hammer

[Watch the extraction](../../../media/demos/pull-a-nail-with-a-claw-hammer.mp4) · [Watch the full operation](../../../media/demos/drive-and-pull-a-nail.mp4)

A Franka FR3 with a Sharpa Wave hand closes around the handle, seats the claw beneath a projecting nail head and rolls the hammer against the wood. The hand lifts and turns the hammer until the nail slides free and comes to rest on the board. The second FR3 stays clear. The opening frame starts with the handle between the fingers and the hammer head on the board. The episode omits tool pickup.

## Continue from a driven nail

Use `python -m litchisim.cli.main run pull-nail --from-drive <taps> --headless --record <pull>` to resume a successful [drive-nail](../drive_nail/README.md) recording. This path keeps the rear arm base, full power grip and loaded workpiece from the drive. The hand turns the hammer before inserting the claw. The standalone approach and the following standalone settings remain available without `--from-drive`.

## Reference and reconstruction

[House framer pulling nails out of board with hammer](https://www.pexels.com/video/house-framer-pulling-nails-out-of-board-with-hammer-20663033/) by Everett Bumstead shows the exposed timber around 14–18 s, a steel hammer entering from the right near 19 s and the claw approaching the nail as the grip rotates around 19.7–24 s. The framing obscures the end of the action. Extraction, transport and release are simulated continuations. The reference supplies no pixels or audio to the film.

The offcut rests on an open bench so the camera can see the underside of the claw. The 365 × 98 × 33 mm board, roughly 276 mm hammer, 32 mm shank, 10.5 mm head diameter and initial 15 mm embedment are estimates from an uncalibrated view. Camera cuts show one 25 fps trajectory at real speed. The board, metal and rubber use the [workshop material maps and lighting](../../industrial/measure_board/README.md#materials-and-lighting). The background, bench square and mat are outside the working area and provide no contact support.

## Solver scope

The registry resolves [the default configuration](../../../configs/pull_nail.yaml). [run.py](run.py) calls [simulate.py](simulate.py) for one offline MuJoCo world. [scene.py](scene.py) uses the insole trimming robot geometry. The bead sweeping torque controller tracks arm and finger joint references. The hammer, nail and wood have independent free joints. Native contact supplies grip friction, the rolling pivot, the loads on each tine, bore wall pressure and landing. A small rolling friction length of 0.08 mm applies to the shank and cap against wood. No link attaches a tool to a finger or a nail to a claw.

The driving task uses [the hammer nail configuration](../../../configs/hammer_nail.yaml) and the depth law in [board.resistance](../../industrial/hammer_nail/board.py). Here the same function limits axial withdrawal friction using remaining embedment in board coordinates. The nominal gradient is 840 N/m with zero intercept. A short elastic slip range at 30 kN/m and damping of 6 N s/m regularize friction. The bounded force acts at the same point with opposite signs on the nail and board. It vanishes when the tip leaves the hole. This adaptation adds no solver ID.

The contact model approximates a previously loosened nail in a pilot hole. Four flat bore walls provide a 3.38 mm opening around a 3 mm shank. The rendered mouth is rounded and the point tapers within a rounded collision tip. Mass, friction, stiffness and withdrawal resistance are assumed. The model omits wood fracture, fibre crushing and nail bending. The force trace cannot establish the strength of a real fastening.

## Run

Use `LitchiSim/` and `LitchiSim/src/` on the Python import path in the offline reference environment with Python 3.11, MuJoCo, NumPy, SciPy, Warp and PyYAML. Rendering uses the OpenUSD and mesh dependencies and an NVIDIA OVRTX interpreter. Use a fresh directory for each recording.

```sh
python -m litchisim.cli.main demo assets pull-nail --verify
python -m litchisim.cli.main run pull-nail --headless --record <run>
python -m litchisim.cli.main run pull-nail --record <movie> --renderer-python <ovrtx-python>
python -m litchisim.cli.main run pull-nail --headless --hz 6000
python -m litchisim.cli.main run pull-nail --headless --depth 13.5
python -m litchisim.cli.main run pull-nail --headless --strength 0.5
python -m litchisim.cli.main run pull-nail --headless --mode miss
python -m litchisim.cli.main run pull-nail --headless --mode stop
python -m litchisim.cli.main run pull-nail --headless --mode open
```

`simulation.json` contains the control configuration and measured outcome. `record.npz` holds the physics-rate trace and frame poses. The score requires opposing grip, at least 0.1 s of simultaneous two-tine and pivot loading during withdrawal, over 25 mm of tip clearance while carried, separation and settled contact on the wood. Both ends of the nail must move less than 0.2 mm over the final six frames. The board must drift less than 2 mm with peak contact overlap below 0.65 mm and no unrelated contacts.

The controls shift the approach sideways, hold the wrist before the lever stroke or open the fingers. Each should leave the nail embedded. Reducing the resistance gradient should reduce the measured peak withdrawal force. Depth and lateral board offset are in millimetres. The hand follows an open-loop path, so success depends on the actual alignment.
