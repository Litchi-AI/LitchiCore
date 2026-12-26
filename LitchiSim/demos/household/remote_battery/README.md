# Install remote batteries

[Watch the demonstration](../../../media/demos/install-remote-batteries.mp4)

[Run the demo](run.py) to install two loose AA cells and close
the battery compartment. The left hand braces the remote on the desk. The
right hand lifts the first cell, compresses the negative contact and lowers
the positive button. The second cell starts facing the other way. The hand
grips it closer to the positive end and places it at an angle to clear the
first cell. The middle fingertip then pushes it toward the spring and down.
Finally, the hand lifts the loose cover by its sides, lowers the tabs between
the retaining lips, slides the cover toward the handle and releases it.

The local EgoDex excerpt N0212 (`slot_batteries/8`, starting at 0.52 s) shows
the open case, separate lid and two loose cells. The operator picks up the
first cell by about 1 s, brings it to the well near 1.6 s and presses it in
between 2.3 s and 3.5 s. N0110 (`slot_batteries/3`) gives a second view of
the grip. The clips show the second installation and the final cover motion.
We keep the case on the worktop and use an offset pinch and a separate finger
press for the narrow second bay. The 50.33 × 14.2 mm cell is the scale
reference. The housing, metal contacts and warm wood finish are procedural
approximations. No private frames are part of the scene.

## Solver scope

The [runner](run.py) reads the [default parameters](../../../configs/remote_battery.yaml) and calls
[simulate](scene.py). This offline reference runs Newton's SolverMuJoCo on CUDA. Two Franka FR3 arms
carry Sharpa Wave hands using the [insole assembly](../../industrial/insole_trimming/geometry.py)
and [marker pinch](../../household/marker_unbundling/scene.py). Torque limits
apply to the arms and fingers. The [planner](motion.py) reads initial
positions from the model and drives only the robot joints. MuJoCo
integrates the case, cover and both cells as
free bodies under gravity, collision and friction. Each negative contact
has one passive slide in the case. No joint couples a payload to the fingers
or locks it in place. The [moulded skirts and tabs](lid.py) are rigid shapes
on the cover. Four lips on the case retain the tabs against lift. Friction
resists reverse sliding. The design assumes a sliding cover without a separate
snap catch.

The [negative terminal](terminal.py) uses
[SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py).
The 15.6 mm span is a precurved steel strip 6.5 mm wide and 0.076 mm thick.
Its two ends can rotate and slide through slots. As the strip flattens, the
extra length enters the slots along the end tangents. The battery presses a
domed rivet. Its convex contact surface and the [visible head](spring_mesh.py)
use the same points. The centre displacement sets the strip shape at all
25 stations. The inverse point compliance sets the restoring force on the
slide, which reacts against the free case.
The compliance of a simply supported beam under a central force is
`L³/(48 EI) + L/(4 κGA)`. Check both this value and equal end reactions
under a 1 mm centre deflection. The rendering uses the same beam shape.

The steel grade, plating, friction, mass and geometry are estimates. The
model has one bending coordinate per strip. It assumes frictionless sliding
at the bearings, small deflections and an elastic response. It omits local
dent formation, torsion and yielding. Only the rivet handles battery contact
on the moving terminal. The verifier checks that the strip and cell stay
separate. MuJoCo allows small overlaps at contacts under load. This task
checks mechanical seating and contact pressure. It makes no prediction about
electrical continuity or remote operation. No new solver ID is assigned.

## Run and verify

```bash
uv run --locked litchisim demo assets remote-battery --fetch --verify
out=$(mktemp -d) || exit 1
uv run --locked litchisim run remote-battery --headless --record "$out/cell"
uv run --locked python -m demos.household.remote_battery.verify "$out/cell"
uv run --locked litchisim run remote-battery --headless --control no-slide --record "$out/open"
uv run --locked python -m demos.household.remote_battery.verify "$out/open" --expect-failure
uv run --locked --with pycollada==0.9.3 litchisim demo render remote-battery \
    --out "$out/render" --renderer-python "$PWD/.venv-ovrtx/bin/python"
```

The [verifier](verify.py) checks the pickup of each cell, polarity,
compression, floor support and load at both poles. The first cell must stay
seated while the hand installs the second. At the default 20 kHz physics rate
it checks both strips for clearance, material length and travel through their
slots. Each terminal must stay below 0.05 mm numerical overlap throughout
the episode. The positive button has a shallow 18 micrometre crown and a rounded
shoulder. Its collision mesh and rendered surface use the same profile.
The planner runs open loop. Brief forces during the fingertip
press are sensitive to timestep and are sampled at 100 Hz.

The terminal check uses all 8,000 physics steps in the last 0.4 s at the
default rate. Each pole must carry more than 0.12 N at every step. The mean
absolute difference between the two pole loads must stay below 0.06 N in
every sliding 10 ms interval (one 100 Hz sample period). This measures
sustained balance without depending on which individual substep was sampled.
The report includes this error, the instantaneous peak difference and the
minimum load. Recordings without `terminal_loads` retain the original check
on the 40 instantaneous samples and report that sample count.

The cover must move along the case with all four tabs ending under their
corresponding lips. Both hands must withdraw. A separate retention check
starts at rest from the final pose, applies 0.40 N upward at the cover for
45 ms and checks for a response at each tab. The permitted rise includes
clearance inside the channels. This force is used only by the verifier.

- `--control no-press` omits contact during the second fingertip press.
- `--control no-slide` lowers the cover and releases it at the entry gaps.
- `--control short` reduces the first insertion stroke by 1 mm.
- `--control no-pinch` skips the first grasp. `--control no-spring` removes
  the restoring force from both terminals.
- `--shift-m 0.0025` shifts the first pickup along its axis. `--hz 40000`
  halves the timestep.

Use `--expect-failure` with the verifier for negative controls. The paired
movie samples the 100 Hz pose recording at 50 fps. The left camera keeps the
full arms in frame. The right camera follows the work with close views of
the first spring and the cover seam. Use `--view contact` for that edit,
`--view grip` for the uninterrupted hand view, `--view spring` for the first
terminal, or `--view wide` for both arms. No meshes are hidden for close-ups.
