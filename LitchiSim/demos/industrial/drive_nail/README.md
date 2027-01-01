# Drive and pull a nail

[Watch the full operation](../../../media/demos/drive-and-pull-a-nail.mp4) · [Watch just the extraction](../../../media/demos/pull-a-nail-with-a-claw-hammer.mp4)

A Franka FR3 and Sharpa Wave hand make seven progressively lower strokes on a 32 mm nail started 9 mm into the board. The task ends with the hammer raised and enough shank exposed to get a claw under the cap. The companion [pull task](../pull_nail/README.md) can continue directly from that state. The other FR3 stays clear of the work. The hammer starts within the curled fingers, with its face 9 mm above the head.

## Run

Use the same environment and assets as [Pull a nail with a claw hammer](../pull_nail/README.md). Supply new recording directories under the Harness output tree. The two invocations below score the tasks separately.

```sh
python -m litchisim.cli.main run drive-nail --headless --record <taps>
python -m litchisim.cli.main run pull-nail --from-drive <taps> --headless --record <pull>
```

Run the whole operation, render from one state sequence or check missed contacts with the following commands.

```sh
python -m litchisim.cli.main run drive-nail --mode both --headless --record <full>
python -m litchisim.cli.main run drive-nail --mode both --record <movie> --renderer-python <ovrtx-python>
python -m litchisim.cli.main run drive-nail --mode hover --headless
python -m litchisim.cli.main run pull-nail --from-drive <taps> --mode miss --headless
```

The full operation is rendered by [look.py](look.py) as a window-lit woodworking bench. [surfaces.py](surfaces.py) computes the timber, bench, steel, shell and nail-cap maps, and [bay.py](bay.py) places static tools, offcuts and shavings at least 2 cm clear of every moving part. The replay reads the recorded poses and changes only materials, dressing, lights and framing. Run on its own, the companion pull task keeps its own look. With `--from-drive` it goes through this package, so it shares this one.

The drive ends at 5.08 s, after the seventh rebound. The same grip presents the claw at a shallower angle to slide under the lower cap. The record contains the complete MuJoCo integration state, including velocity and solver warm start, the bore friction history, physical settings and the controller clock. A successful drive enables continuation. It uses the recorded rate, initial embedment and wood coefficient. The first sample of the second task is the next physical step. Each task writes `simulation.json` and `record.npz`. To check continuity under the same build and settings, concatenate both recordings along the time dimension and compare `poses` and `trace` with the full recording. Compare the final `integration` and `bore` arrays as well.

## Solver scope

The [default configuration](../../../configs/drive_nail.yaml) selects the drive phase. [run.py](run.py) calls [simulate.py](simulate.py), which uses the free hammer, nail and timber and the shared [CUDA contact loop](../pull_nail/batch.py) on Newton and MuJoCo Warp. An open-loop joint trajectory closes the fingers around the handle and cycles the wrist. The handle has no attachment, the stock has no clamp and the nail can move and rotate independently. The same hand keeps the same grip throughout the wrist turn.

The [original hammering task](../../industrial/hammer_nail/README.md) supplies the [depth-dependent resistance law](../../../src/litchisim/engine/backend/custom/nail_batch.py). Its original Panda setup and full seating goal remain available separately as `hammer-nail`. This task uses the shared pilot hole and computes the force bound from current embedment with opposite reactions on the nail and board. The inward limit is 1.65 times the withdrawal limit throughout both tasks, representing greater resistance to advancement. The workpiece is rigid, with no splitting, crushing, or bending model. The force ratio, dimensions and friction are illustrative. No additional solver ID is introduced.

[The hammer face and nail cap](../pull_nail/scene.py) use a dedicated
steel contact pair. Its 0.75 ms response time is three steps at 4 kHz.
It reduces transient penetration on impact while keeping the friction,
impedance and zero contact margin of the original pair. The time constant
is a numerical model parameter. MuJoCo's reference safety limit still
applies at lower integration rates. Convex contact refinement uses
a 0.1 micrometre tolerance on the float32 GPU path. Transient native
storage errors invalidate the affected world through the next reset.

The wrist seats the nail in the wider part of the tapered claw, then
tilts the hammer to release it. The nail can jam or slide out under
contact and gravity. Nothing changes its pose at the release command.

Seven distinct impacts must advance the nail by more than 14 mm in total and leave it 24 to 27 mm deep. The reported gap measures the centre of the cap underside along the board normal. A side view keeps the same crop for the last five blows. The evaluator checks grip at impact, approach speed, centring, travel in the first 20 ms of each tap, overlap, board drift and arm speed. The pull requires separate measured claw loads, tip clearance, release and settlement. Hovering should leave the depth effectively unchanged. Missing with the claw should leave the driven nail in place.

The [framing clip](https://www.pexels.com/video/house-framer-pulling-nails-out-of-board-with-hammer-20663033/) informs the claw approach and tool proportions. The preceding blows, continuous turn and final release are simulated additions. The [shared materials](../../industrial/measure_board/README.md#materials-and-lighting) follow the board and tool in local coordinates. The close views use the same time samples as the wide shot.

## Batched control

[simulate.py](simulate.py) exposes `make_batch` with the same [command,
observation and reset interface](../pull_nail/README.md#control-and-reset).
Use `mode=["drive", "hover"]` and `num_envs=2` to run the striking and
unloaded trajectories together. Every lane has its own board and nail
state. Worlds using the same control mode share its static joint references.
The native solve and feedback use float32. Record times come from the
integer step index. Recordings retain the integration state and slip
history needed for the separate pull command.

```sh
python -m benchmarks.check_claw --task drive --num-envs 2 --episode --negative
python -m benchmarks.check_claw --task both --num-envs 8 --episode --output "$RUN_ROOT/drive-pull.json"
```

The second command scores the uninterrupted motion in every world.
It checks both the seven blows and the extraction, including release
and rest on the wood. A missed grade produces a nonzero exit code
after the report has been written. Use separate `drive` and `pull`
runs for hover and lateral miss controls.

## Policy control

`LitchiSim-DriveNail-v0` uses the [claw policy interface](../pull_nail/training.py)
for the independent 5.08 s drive interval. Seven normalized offsets change
right-arm targets by at most 0.018 rad every 40 ms. Observations include
joint and free-body states, current contact trace, residual targets and time.
Reward follows measured depth change, action cost and the final drive grade.
The streaming evaluator groups impacts 60 ms apart, checks grip, approach
speed, offset and 20 ms advance at 4 kHz and preserves the seven-impact,
depth, speed, overlap and drift limits. Run
`python -m benchmarks.check_nail_policy drive` to compare both decisions
with a complete independent [trace evaluation](simulate.py).
