# Flip a water bottle

A Panda arm with a left Sharpa Wave hand pinches a 30.6 mm cap, lifts a
partially filled bottle, swings it underhand and opens the fingers. The
swing starts the turn before release. The bottle lands on the workbench
and must remain upright.

## Run

Use the Linux CUDA environment and start in the LitchiSim directory.
Each recording needs a fresh directory. A full trace uses about 250 MB.

```bash
uv run --locked litchisim demo assets bottle-flip --fetch
out=$(mktemp -d) || exit 1
uv run --locked litchisim run bottle-flip --headless --record "$out/throw"
uv run --locked litchisim run bottle-flip --headless --no-grasp --record "$out/open"
uv run --locked litchisim run bottle-flip --headless --idle --record "$out/idle"
```

Use `CUDA_VISIBLE_DEVICES` to select one GPU. `--config` overlays the
[default settings](../../../configs/bottle_flip.yaml), including individual
`action` fields. The arm base offsets are measured back and left of the
bottle in metres. The initial water lattice spacing is in metres. The
controller uses seconds for timing, radians for yaw, newtons for nominal
pinch force and fractions of rated joint speed for the swing.

## What to check

`results.npz` contains arm and hand coordinates, motor commands, bottle
poses and water positions in the bottle frame at 180 Hz. It also contains
the wall reaction and contact data at the rigid step rate. The normal force
columns are desk, palm, thumb, index, middle, ring and little finger.
`measurements.json` contains the run settings and diagnostics.

The evaluation writes `audit.json` on success. It checks for opposing
fingertip loads on the cap, loss of contact after the open command, free
flight, forward travel and a signed turn from the initial pose through
landing. The combined centre of mass of the bottle and water must follow
a ballistic arc within 0.5 mm. Tilt must stay below 2 degrees for the final
200 ms. Motor limits, water containment and exchanged impulse are checked
separately. The open-finger swing and idle controls must leave the bottle
on the table. Changes to timing or friction can fail these checks.

## Render

Prepare the [OVRTX environment](../../../README.md#render-a-demo) and
install FFmpeg. To render an existing recording, use

```bash
uv run --locked python -m demos.household.bottle_flip.film "$out/throw" \
    --renderer-python "$PWD/.venv-ovrtx/bin/python"
```

The output is `film/flip-a-water-bottle.mp4`. The wide view plays at
real time. The close view follows the same throw with slow motion around
release. The optical surface is reconstructed from the recorded particles.
Its volume is checked against the 160 mL fill. To simulate and render in
one invocation pass `--renderer-python` and `--record` together and omit
`--headless`.

## Solver scope

The [workflow](run.py) builds the Panda and Wave from repository assets.
[Control](control.py) supplies targets and torque limits for 29 motors.
[Simulation](simulation.py) advances the free bottle and robot with the
shared Newton SolverMuJoCo CUDA backend at 3,600 Hz. Only contact and
liquid reaction act on the bottle in addition to gravity. The shell uses
a cylindrical body, a neck, cap and rounded rim contacts.

[Water](water.py) reuses the Warp SPH density, acceleration and integration
kernels for five substeps per rigid step. A moving slip wall confines the
liquid. The change in particle momentum supplies the reaction force and
torque. The cap is sealed, the bottle is rigid and the controller is tuned
to this geometry and fill.

This is a single-world experiment. The controller reads the solved state
on the host at each rigid tick and exchanges the wall wrench with CUDA.
The workflow makes no claim about batched training throughput.
