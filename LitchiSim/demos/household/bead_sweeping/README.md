# Bead sweeping

[Watch both arms and the brush contact](../../../media/demos/bead-sweeping.mp4)

Two Franka FR3 arms with Sharpa Wave hands collect loose craft beads on a
wooden worktop. The left hand lowers the dustpan lip against the table.
The right hand picks up a palm brush, makes two inward strokes and puts
the brush back on its bristles. The left hand lifts the loaded pan and
keeps it in the air long enough to check for roll-out.

## Reference and scale

EgoDex test clip `sweep_dustpan/3.mp4` (local excerpt N0585) shows the
yellow worktop and scattered pieces at 0.5 s, a white pan entering from
the left by 1.8 s and the brush returning across the pile at 4–9 s.
In `sweep_dustpan/5.mp4` (N0287, source time 71.681–82.056 s), the brush
crosses the dark leading edge around 72–74 s. The lifted brush exposes
the beads in the pan around 75.8 s. The next stroke reaches the edge near
77.6 s and the person turns the brush inward around 80.8 s.

The reference does not establish metric scale or a calibrated camera pose.
We estimate a 188 mm pan mouth, 124 mm brush and 9.2 mm beads from their
relative sizes. The work area runs along the X axis. Both strokes travel
toward negative X and converge from opposite sides of the pile. The
overview frames both tools and the scatter. The lower view looks along
the lip on the second stroke. The compact palm grip replaces the long
brush handle to give the robot an accessible grasp. Picking both tools
off the table and lifting the pan are additional tests of load transfer.
All task geometry and the surface pattern are procedural.

## Solver scope

The [runner](run.py) reads [the default configuration](../../../configs/bead_sweeping.yaml) and starts
the [Newton CUDA simulation](simulate.py). The [scene](scene.py) reuses
`litchisim.engine.backend.custom.beam.SupportedBeam` through the same
symmetric half-span construction as the radial strips in
[Flip a pancake](../../food/flip_a_pancake/bending.py). For a central
unit load each half carries 0.5 N. Twice the computed midpoint compliance
is the tip compliance of a clamped bundle of the half-span length.
Projecting this response onto the sweep and normal axes for opposing
15 degree filament inclinations gives two passive spring constants per
strip. The normalized beam shape also interpolates the visible fibres
from the fixed roots to the measured tips. This reuses the shared solver
with a local boundary condition.

Each of ten strips represents 1,080 filaments of diameter 0.28 mm and
effective length 27 mm. The assumed modulus is 1.8 GPa. The sliding tips
model the bottom 12 mm as finite contact regions. This small-deflection
approximation omits individual strand entanglement and large buckles.
The tool masses (84.6 g pan, 77.5 g brush), bead mass (0.31 g), friction
coefficients (0.28 for the beads and 0.53 for the tabletop) and damping
are estimates. The beads use convex barrel exteriors for contact. Their
bores are visual. The 18 mm ramp rises from 0.16 mm to 2.3 mm.

Newton's SolverMuJoCo integrates the two free tools, all 44 free beads, compliant brush
tips, gravity, friction and contacts. The [controller](motion.py) applies
bounded arm and finger torques. Only the robots receive commands. The
brush and pan can slip, and a bead can miss or leave the ramp. The motion
is open loop, with no collection trigger, scripted bead paths or recovery
for an arbitrary scatter.

## Run and verify

Choose a fresh output directory for each run. The public
workflow uses the same controller for recording and OVRTX rendering.

```sh
out=$(mktemp -d) || exit 1
python -m litchisim.cli.main run bead-sweeping --headless --record "$out/nominal"
python -m demos.household.bead_sweeping.verify "$out/nominal/record.npz"
python -m litchisim.cli.main demo render bead-sweeping --out "$out/movie"
```

Use `--seed 17` to change the scatter, `--hz 3600` to halve the default step,
or `--young-pa 3600000000` to double the filament modulus. The negative
controls `--control high` and `--control open-left` raise the sweep by
15 mm or leave the left fingers open.

The default `contact` film uses three views of the craft table at 1920 × 1080,
30 fps and 32 samples per pixel. Its frames use the nearest recorded poses
without blending. The procedural textures and lighting are written beside
`sweep.usdc` in the selected output directory. Keep these files together.

Use `--view paired` for the original wide and contact comparison, or
`--view edge` and `--view wide` for those individual cameras. These views
retain the 50 fps replay. If OVRTX is installed in a separate environment,
pass its interpreter with `--renderer-python`.

The [verifier](verify.py) checks opposing grip loads, loss of brush support
during pickup, tuft contact in both passes, elastic return, ramp contact,
release of the brush to the table and a lifted tray with no table load.
Each bead must stay inside through the lift, bear on the tray and move
less than 1 mm relative to it during the final 0.25 s. The count after
each stroke is a geometric intermediate measure. Contact loads are
averaged over 10 ms, poses are sampled at 100 Hz and maximum penetration
is measured at every physics step. All views play in real time.
