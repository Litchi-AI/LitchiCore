# Insole trimming

[Watch both arms and the cutting edge](../../../media/demos/insole-trimming.mp4)

Two Franka FR3 arms with Sharpa Wave hands trim an oversized foam insole. The left hand
lifts a loose foam blank and turns it through five consecutive strokes.
The right hand picks up spring shears, squeezes and reopens them, and
advances along the outer size mark. Both hands put their loads back on
the mat and open. Each offcut falls independently.

## Reference and scale

In local preview N0643 (source offset 221.30 s), the blue mat is visible
at 0.25 s. The operator takes the blank near 0.94 s, lifts it by 1.67 s
and turns it towards the blade at 2.88 s. Trimming continues along the
edge from about 3.3 s. This example covers the front arc only. It uses
spring shears in place of the operator's loop scissors. Picking up the
tool and putting both items down extend the visible operation.

The fixed 16:9 ego view uses the mat edges as landmarks. The contact
view follows the hands to reduce occlusion. The 281 mm blank, 89 mm
blades, 480 mm mat width and 41 mm guide radius are estimates. The
foam tapers to 4 mm at the toe. Density (148 kg/m³), shear strength
(40 kPa), grip friction and spring stiffness (0.56 N·m/rad) are model
choices. The size marks and wood grain are procedural.

## Solver scope

This offline reference runs Newton's SolverMuJoCo on CUDA. The [runner](run.py) reads the
[default configuration](../../../configs/insole_trimming.yaml) and calls
[simulate](measure.py). The [scene](geometry.py) reuses the [FR3 and
Sharpa assembly](../scissors_cutting/robot.py) for both robots. Newton's SolverMuJoCo
integrates rigid motion, gravity, joint limits, friction, the passive hinge
spring and contact reactions. The blank and shears each have a free base.

The [controller](station.py) applies torques only to arm and finger
joints. Between strokes it corrects the right wrist target using the
measured poses of the tool and blank. The printed size arc guides the
controller. It does not define the fracture surface.

The [fracture model](failure.py) divides the weaker opposing load by the
section area. A closing stroke can split the current solid along the actual
blade plane when both blades span the section and the stress exceeds the
threshold. The next stroke requires a physical reopening. Each split
preserves mass and rigid motion. Chips below 2 mm³ are unresolved.
The model approximates the contour with short straight cuts. It omits
foam bending and progressive tearing within a stroke.

The section calculation also applies to a rigid gasket strip. With the
blade plane normal to a 32 × 4 mm coupon, a 40 kPa threshold requires
5.12 N on each edge. Test the clipped volumes against the intact volume,
then move the pivot out of reach and check that no section is returned.
The split and contact bookkeeping depend on the toe geometry and
scene-specific body names. They form one task-specific fracture update.
The demo reuses the robot assembly from [Scissors cutting](../scissors_cutting/README.md)
but does not call its planar elastic sheet solver. It introduces no
separate Litchi solver ID.

## Run and verify

```bash
uv run --locked litchisim demo assets insole-trimming --fetch --verify
out=$(mktemp -d) || exit 1
uv run --locked litchisim run insole-trimming --headless --record "$out/trim"
uv run --locked python -m demos.industrial.insole_trimming.verify "$out/trim"
uv run --locked litchisim run insole-trimming --headless --control drop --record "$out/drop"
uv run --locked python -m demos.industrial.insole_trimming.verify "$out/drop" --expect-failure
```

Use a new directory for each run. To render the FR3 Collada meshes, add
`pycollada` to the recording process and point it at the
[OVRTX environment](../../../README.md#render-a-demo).

```bash
uv run --locked --with pycollada==0.9.3 litchisim demo render insole-trimming \
    --out "$out/film-trim" --renderer-python "$PWD/.venv-ovrtx/bin/python"
```

The default `--view paired` renders the wide and contact cameras from
one recording and places them side by side at native speed. Use
`--view contact`, `--view wide` or `--view ego` for a single camera.
The movie is saved as `film/demo.mp4` under the output directory.

The [verifier](verify.py) intersects the recorded fracture planes with
the final solid at mid-thickness. All five edges must remain, with gaps
below 0.2 mm, a total length over 70 mm and vertex errors below 6 mm
relative to the outer arc. It also checks the grasp, reopening, 5–10 mm
trim, falling waste and bench support after release. Compare
`--control open-left`, `--control no-squeeze` and `--strength-pa 250000`
for missed pickup, no closure and excess resistance. Use `--shift-m 0.001`
and `--hz 4000` separately to perturb the initial pose and halve the timestep.
