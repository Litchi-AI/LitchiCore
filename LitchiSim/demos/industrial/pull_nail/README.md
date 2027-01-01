# Pull a nail with a claw hammer

[Watch the extraction](../../../media/demos/pull-a-nail-with-a-claw-hammer.mp4) · [Watch the full operation](../../../media/demos/drive-and-pull-a-nail.mp4)

A Franka FR3 with a Sharpa Wave hand closes around the handle, seats the claw beneath a projecting nail head and rolls the hammer against the wood. The hand lifts and turns the hammer until the nail slides free and comes to rest on the board. The second FR3 stays clear. The opening frame starts with the handle between the fingers and the hammer head on the board. The episode omits tool pickup.

## Continue from a driven nail

Use `python -m litchisim.cli.main run pull-nail --from-drive <taps> --headless --record <pull>` to resume a successful [drive-nail](../drive_nail/README.md) recording. This path keeps the rear arm base, full power grip and loaded workpiece from the drive. The hand turns the hammer before inserting the claw. The standalone approach and the following standalone settings remain available without `--from-drive`.

## Reference and reconstruction

[House framer pulling nails out of board with hammer](https://www.pexels.com/video/house-framer-pulling-nails-out-of-board-with-hammer-20663033/) by Everett Bumstead shows the exposed timber around 14–18 s, a steel hammer entering from the right near 19 s and the claw approaching the nail as the grip rotates around 19.7–24 s. The framing obscures the end of the action. Extraction, transport and release are simulated continuations. The reference supplies no pixels or audio to the film.

The offcut rests on an open bench so the camera can see the underside of the claw. The 365 × 98 × 33 mm board, roughly 276 mm hammer, 32 mm shank, 10.5 mm head diameter and initial 15 mm embedment are estimates from an uncalibrated view. Camera cuts show one 25 fps trajectory at real speed. The background, bench square and mat are outside the working area and provide no contact support.

## Film set and finishes

`--renderer-python` renders the recorded poses in a timber work bay. [maps.py](maps.py) computes the wood, forged steel, paint and housing maps for each output folder, so the repository holds no texture files. The offcut is cut from one procedural trunk and its rings meet at every edge. Wear on the hammer follows the claw V, the tine tips and the cheek that rolls on the wood. [shop.py](shop.py) builds the planked bench, wall, cabinet and tools and writes the lights as a separate layer. The rubber maps and the reflection panorama come from the [measuring bench assets](../../industrial/measure_board/README.md#materials-and-lighting).

The set is visual only. Every added prop stays more than 35 mm from the recorded robots, hammer, nail and board, and the bench planks share the plane of the simulated table top. Maps are referenced relative to `nail.usdc`, so a render folder can be moved. Frames are rendered at the recorded 25 fps in segments of 60 with at least 48 paths per pixel. Each segment first renders ten neighbouring poses and drops them, because a render brightens slightly when its scene first moves. Exposure, a highlight shoulder, slight lens falloff and fine grain are applied before encoding.

The [drive-nail](../drive_nail/README.md) films that start at time zero keep their plain set.

## Solver scope

The registry resolves [the default configuration](../../../configs/pull_nail.yaml). [run.py](run.py) calls [simulate.py](simulate.py) to run the [CUDA batch](batch.py) with Newton and MuJoCo Warp. [scene.py](scene.py) uses the insole trimming robot geometry. The native controller uses the bead sweeping gains and tracks arm and finger joint references. The hammer, nail and wood have independent free joints. Native contact supplies grip friction, the rolling pivot, the loads on each tine, bore wall pressure and landing. A small rolling friction length of 0.08 mm applies to the shank and cap against wood. No link attaches a tool to a finger or a nail to a claw.

The [depth law](../../../src/litchisim/engine/backend/custom/nail_batch.py) shared with [hammer-nail](../hammer_nail/README.md) limits axial withdrawal friction using remaining embedment in moving board coordinates. The nominal gradient is 840 N/m with zero intercept. A short elastic slip range at 30 kN/m and damping of 6 N s/m regularize friction. The bounded force acts at the same point with opposite signs on the nail and board. It vanishes when the tip leaves the hole. This adaptation adds no solver ID.

The contact model approximates a previously loosened nail in a pilot hole. Four flat bore walls provide a 3.38 mm opening around a 3 mm shank. The rendered mouth is rounded and the point tapers within a rounded collision tip. Mass, friction, stiffness and withdrawal resistance are assumed. The model omits wood fracture, fibre crushing and nail bending. The force trace cannot establish the strength of a real fastening.

## Control and reset

Use `make_batch` from [simulate.py](simulate.py) for resident CUDA stepping.
The default keeps the latest native observation in `batch.capture.trace[:, 0]`.
`record=True` retains the full trace and 25 fps poses for each world. Reserve
that option for scoring or playback and call `batch.results()` after
`batch.step(batch.length)`. Memory for full traces grows with both world
count and episode duration. The CLI records and scores one world.

```python
from demos.industrial.pull_nail.simulate import make_batch

batch = make_batch(num_envs=2, mode=["pull", "miss"], strength=[1.0, 1.02])
batch.step(100)
batch.reset([1])
batch.step()
```

The two FR3 scenes share a [CUDA controller](device.py). The reference
trajectory is sampled once per distinct mode. Each tick uses current arm
inertia, joint velocity and bias, then resolves actual contact. A policy
can write joint torques in N m to `batch.policy.command` and set
`batch.policy.enabled` for selected worlds. These buffers are Warp arrays
on the simulation device. Columns are the 58 robot joints in MJCF order.
The same arm and finger effort limits apply. Each lane stores its own
clock, warm start, command, material strength and elastic slip history.
`batch.reset()` resets every lane. Supply indices or a CUDA boolean mask
to restart a subset, clearing its policy commands and returning those
worlds to reference control. Material strengths are retained.

Use `python -m benchmarks.check_claw --task pull --num-envs 64` to measure
short native windows with reset checks. Run with `--num-envs 2 --episode
--negative` to exercise the full pull and lateral miss together.

## Run

Use `LitchiSim/` and `LitchiSim/src/` on the Python import path in the project environment with CUDA, Newton and MuJoCo Warp. Rendering uses the OpenUSD and mesh dependencies and an NVIDIA OVRTX interpreter. Use a fresh directory for each recording.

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

## Policy control

`LitchiSim-PullNail-v0` applies seven residual right-arm joint targets
(up to 0.018 rad each) every 40 ms. The existing 4 kHz inverse dynamics
controller and torque limits drive the hand. The observation includes joint
and free-body states, the instantaneous contact trace, the previous offsets
and elapsed fraction. Reward follows loaded prying time and carried height,
with an action penalty and the terminal grade.
[Online scoring](training.py) counts load, release, landing and sustained
support at the physics rate. A six-frame ring retains both nail endpoints
for the 0.20 mm rest test. The task still lasts 6.32 s.
Run `python -m benchmarks.check_nail_policy pull` to compare the streaming
decision with [full trace evaluation](simulate.py) under two different inputs.
