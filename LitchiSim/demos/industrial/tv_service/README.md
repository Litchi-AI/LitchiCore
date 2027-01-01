# TV Service

Two torque-controlled Panda arms hold free tools with a pair of Wuji Hand 2 mechanisms. The same workbench supports a two-sided electrical check and two bracket screws. The operator starts with the handles in the hands. Both tasks use measured contacts, a 1 kHz Newton SolverMuJoCo step and 25 Hz actions on CUDA.

## Run

Choose a new output directory for each recording. Use `--out` instead of `--record` to render a movie with OVRTX. The `service` view follows the task and `wide` keeps the full apparatus in frame.

```bash
litchisim run tv-service --task board --record "$LITCHI_OUTPUT/board"
litchisim run tv-service --task tv --num-envs 16 --record "$LITCHI_OUTPUT/tv"
python -m demos.industrial.tv_service.verify "$LITCHI_OUTPUT/board"
python -m demos.industrial.tv_service.verify "$LITCHI_OUTPUT/tv"
```

The report counts successful worlds at the end of a full episode. Throughput counts simulated 1 ms world steps and excludes the first action. Recordings contain the first world's trajectory. The independent check reconstructs the last contact pose at each sample, measures tool displacement relative to the palm, checks the intended contacts and inspects the task outcome. It cannot rule out events between samples. Inspect the per-tick peak counters too.

## Direct two-hand service

The [direct variant](direct/run.py) uses two Sharpa Wave hands and a free
television. Fingers press on the side edges to carry the panel face down onto
a support pad. The right hand lifts a cordless driver. The left hand steadies
the bezel as the driver advances one captive screw. After returning the tool,
both hands stand the panel back up.

```bash
litchisim demo assets tv-service --verify
python -m demos.industrial.tv_service.direct.run --record "$LITCHI_OUTPUT/panel"
python -m demos.industrial.tv_service.direct.verify "$LITCHI_OUTPUT/panel"
python -m demos.industrial.tv_service.direct.visual "$LITCHI_OUTPUT/panel" --view ego --render
```

Select one visible CUDA device. The controller reuses the paired Panda
assembly and Sharpa effort limits. The screw has a passive thread constraint.
Only the arm, hand and driver motors receive commands. Screw count, closing
direction, panel mass and friction are modeling choices. Use `--motor 0` to
disable the powered turn, `--open` to test loss of edge grip or `--hz 2000`
to halve the default integration step. Use a fresh directory for each run.

The verifier checks both airborne intervals at the simulation rate, support
loads, left-hand contact from first to last bit contact, tool return, screw
travel and final upright release. It exits nonzero if a check fails. The
exporter writes `television.usdc` from recorded poses.

The E617 view follows the 460 samples at 25 Hz. The
[pose track](direct/camera.csv) uses the two ends of the vent edge and the
opposite corners of the panel during the carries. For the tool approach it
follows the rack, bit and screw. Adjacent keys at 119/120 and 175/176 retain
the two cuts in the recording. Frame indices start at zero. The camera fit
and dimensions of the surrounding shop are estimates from monocular RGB.

The robot carries the TV by its side edges. The person first reaches over
the top and later moves to a second fastener. This recording seats one
captive screw and returns the driver to its rack. The display artwork, worn
cloth, angled mirror, cables and parts trays are procedural. The mirror
reflects the simulated room. These details have no collision or load-bearing
role. The rigid cabinet, fastener, tool, rails, table and pad retain their
recorded contact geometry.

With `--view ego`, keep `maps/` and `lights.usda` beside the USD. Export
alone gives a pinhole preview. With `--render`, OVRTX captures a wider
rectilinear view in `overscan/`. The [lens model](../../../src/litchisim/render/ovrtx/equidistant.py) projects
those rays onto an equidistant sensor using FFmpeg's `v360` filter. The
calibration uses a focal length of 225 pixels at 400 × 300 and scales with
the requested width. The result is `movie/demo.mp4` at 25 fps. Use
`--ovrtx-python` to select the renderer interpreter and `--device` to
select its GPU. The original `--view service` keeps its own optics.

For a widescreen film, keep the full `ticks.npz` from the direct run. Choose
a fresh output directory so the USD, procedural maps, work lights and lossless
overscan frames stay separate from the recording.

```bash
python -m demos.industrial.tv_service.direct.visual "$LITCHI_OUTPUT/panel" \
  --view ego --render --wide --width 1920 --samples 32 \
  --output "$LITCHI_OUTPUT/tv-film"
```

The 16:9 gate covers 432 × 243 reference pixels around the original optical
axis. It keeps the focal length, camera positions and both cuts. The wide
version pitches down by up to 9 degrees on the tool approach and 12 degrees
on return so the shallower gate includes the grip. The 4:3 view keeps the
original orientation throughout. At 30 fps the exporter takes the closest
recorded physics tick to each exposure. The default
25 fps comparison still uses the 4:3 gate and `states.npz`. Both ego formats
use the same bench materials and focus on the cabinet, driver and screw in
turn. The unplugged meter and its probes are set dressing. They do not run
the board task or report a measurement. The film is `movie/demo.mp4` under
the selected output directory.

## Mechanics

- Each wrist carries a 20-axis hand. A shallow palm rest has an open underside. Opposed fingers support a transverse handle through friction and contact. Six free-body velocities remain on each tool. The solver uses capsule finger pads, rounded stops and simplified tool colliders. Joint frames, mass properties and motor limits come from the robot assets with additional reflected inertia and damping for the drive. The nominal grasp starts preloaded.
- **Board.** Two spring probes touch separate pads on the component side. A fork slides onto an exposed roller and turns a passive cradle through 180 degrees. The probes repeat the test on the solder side. With both tips bearing more than 0.12 N on a matching pair, tip load determines series contact resistance. A 1 V source feeds a 1 kΩ ballast and a 33 µF sampling capacitor. The parallel pairs are 330 Ω with 680 Ω and 1.5 kΩ with 3.3 kΩ. The meter integrates voltage, then infers resistance from the voltage divider. An open connection interrupts the 180 ms dwell. The operator must retract both probes after measuring both networks.
- **TV.** The left fork tips a spring-assisted hinge onto a mat and returns it upright. A sliding, spring-loaded bit is driven by a torque-limited motor. Slot faces transfer torque. Each captive screw has a passive hinge coupled to its axial coordinate at 1.5 mm per turn. The motor never drives the screw joints directly. Completion requires engagement in each slot, two turns and 3 mm of travel on both seats, withdrawal and a stable upright panel.
- The video motivates the operation sequence. Fixture design, tool dimensions, forces, resistance networks and the choice to tighten both screws are reconstruction assumptions. The cables, background supplies and small electronic details are visual. The circuit model covers the two test paths. The controller assumes a known layout. Training a general repair policy, picking tools from storage and whole-board fault diagnosis are outside this demonstration.

## Solver scope

The [meter circuit](station.py) updates capacitor voltage from probe contacts. It
remains a candidate while the resistor layout and probe indices are fixed by the
station. A separate RC model could be checked against the voltage curve after a step
input. The displayed resistance and pass conditions are readouts.

## Control

```python
from demos.industrial.tv_service.env import Env

env = Env(8, device="cuda:0", task="board")
obs = env.reset()
for _ in range(env.horizon):
    obs, reward, terminated, truncated, info = env.step()
```

Pass a float32 action tensor on the environment GPU with one 17-value row per world. Columns 0–13 command normalized arm joint velocities, 14 sets signed spindle speed and 15–16 command left and right closure between zero and one. The board ignores spindle speed. Optional `fingers=` takes 40 per-joint offsets in radians, clipped to ±0.35 before joint limits, in left then right asset order. Omit actions for the reference controller. Reset the whole batch before changing controllers. Tensors in observations are borrowed views. Clone any state to retain it.

The first 54 positions contain two blocks of seven arm and twenty hand joints. The remaining positions include the free tools, probe slides or spindle, swivel and any screw joints. `reaction` contains generalized constraint forces. The `load` columns are unintended contacts, fork, mat, four pad contacts, two slot beds, two rail pairs, two finger loads and two palm loads. These are sums of instantaneous contact force magnitudes in newtons. `meter` contains capacitor voltage, inferred resistance (−1 for open) and two contact durations. Episodes latch unsafe loads and invalid simulations. Success requires five consecutive valid, settled observations.

## Negative controls

```bash
litchisim run tv-service --task board --probe-bias 0.016
litchisim run tv-service --task tv --motor 0
```

The first moves the right probe 16 mm off the pad. The second disables the drive during seating. Neither should pass. Use `--offset` for lateral bit error and `--stroke` for spring preload distance in metres.
