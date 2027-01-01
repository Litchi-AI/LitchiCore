# Arrange roses

[Watch the demonstration](../../../media/demos/arrange-roses.mp4)

Two FR3 arms with Sharpa Wave hands pass a cut rose from the lower grip
to the upper one. The right hand brings the cut end over a teal vase,
threads it between two roses, relaxes its fingers and withdraws. Both
the glass and the three stems remain free to move. The task ends when
all three flowers settle and the hands carry none of the arrangement.

## Reference and scale

The reference is the EgoLive head-camera clip from flower arranging,
episode 000006. The local 16 Hz excerpt starts at 73.945 s. The person
already holds a flower near its head. They guide it down among the
existing blooms and release it by about 80.86 s. The left hand steadies
the remaining stems near the table edge. Around 81.73 to 83.46 s the
right hand takes the next stem higher up. This exercise joins that
handoff to one placement, with its own timing. The left hand starts
with a single rose between its fingertips. Picking up the bunch and
separating a stem from it are outside the exercise.

The vase is forward and to the right of the exchange. Positive X points
right, Y away from the operator, and Z up. The 172 mm vase height,
76 mm outer lip diameter, 310 to 340 mm stems and 7.6 mm stem diameter
are estimates. The optional square ego view uses a perspective fit to
the rim, foot, shoulder width and approximate rear table corners at the
start of the excerpt. There is no calibration or distortion correction.
The robot table extends beyond the estimated coffee table footprint to
support both arm bases. The release view clears the left elbow and cuts
to the mouth during insertion. Furniture, petal surfaces and glass are
procedural. No source video or derived textures are required.

## Solver scope

[The runner](run.py) reads [flower_arranging.yaml](../../../configs/flower_arranging.yaml). [The scene](scene.py)
builds each stem as ten massive capsule sections with a free root and
two passive bending hinges per junction. Following the
[shoelace model](../../household/shoelace_knot/simulation.py), it uses
[SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py)
at setup. A transverse load F at the middle of a two-section span
produces a displacement d. The equivalent hinge stiffness is F L²/(4d)
for one section of length L. The material modulus sets both bending
and shear rigidity. The hinges include viscous damping. The supported
beam calculation is the reused physical model. It adds no constraints
to the cut ends. The segments do not stretch, twist or break.

[The offline reference](simulate.py) advances the arms, stems and loose
vase in MuJoCo. [The controller](motion.py) sets finite robot efforts via
the [bead sweeping drive](../../household/bead_sweeping/motion.py).
There is no feedback from stem pose to wrist motion. The flower receives
gravity, joint forces and frictional contacts. The vase has a solid floor
and an open, faceted wall. It contains no water.

## Petals and leaves

[Rest surfaces](botany.py) define 96 petals, 15 sepals and 12 leaflets
across the three roses. [Each blade](lamina.py) bends along its length
through three passive hinges for a petal or sepal and four for a leaflet.
The same beam calculation sets the 381 hinge stiffnesses from section
length, width, thickness, modulus and an estimate of the extra rigidity
from folds or the midrib. Sections retain their shape across the width.
They cannot wrinkle locally or tear. Material properties, masses and grip
forces are estimates without experimental calibration.

Each rose allocates 11.4 g across the blades, petioles and a central
core of radius 6 mm. A section's surface area, thickness and density
determine its mass. Small convex pieces follow the curved sections and
their free edges. Native frictional contact transmits loads to the stem.
All three roses can touch one another, the hands, the vase and the table.
Leaves can touch petals on their own stem. The nested petals and sepals
of a single bloom exclude one another and their own stem from contact
because their roots overlap. Foliage on the same stem also excludes
mutual contact. [Replay](skin.py) uses the recorded poses to bend the
visible surfaces and veins.

The carried rose has a 69 mm leaflet facing the pink flower. Its length
and orientation put its tip in the path of an outer petal during the
existing insertion motion. Neither blade receives prescribed motion.

## Room and materials

[The room](room.py) is a florist's workbench with a painted drawer run, buckets,
a kraft paper cutter and trimmings. These pieces exist only in the replay and
stay at least 13 cm from every body that moves in the default record.
[Materials](materials.py) draws the colour, normal and roughness maps into each
output directory and refers to them by relative path. Petals and leaves use
thin-wall diffuse transmission. Their texture coordinates follow root to edge
on each blade, so veins move with the bending surface. None of this feeds back
into the solver, and the vase remains empty.

`FILM` in [visual.py](visual.py) sets the frame size and samples for each view.
The contact view is 1920 × 1080 at 32 samples and 25 fps. The record has 100
poses per second, which 25 fps divides evenly. Keep the count at 32 or below,
the limit of one renderer submission for deforming meshes.

## Run and check

Use a new output directory for each run. The default camera is
`contact`. Use `--view wide` for both arms and `--view ego` for the
approximate reference camera. The default film cuts to the leaflet
during insertion. Use `--view detail` for a close-up from 4.74 to 5.93 s
at quarter speed. OVRTX can use a separate interpreter.

```bash
python -m litchisim.cli.main run flower-arranging --headless --record "$LITCHI_OUTPUT/place"
python -m demos.household.flower_arranging.verify "$LITCHI_OUTPUT/place"
python -m litchisim.cli.main run flower-arranging --out "$LITCHI_OUTPUT/movie" --renderer-python "$OVRTX_PYTHON"
```

[Verification](verify.py) checks opposed finger loads, a period of
shared support, a right-hand-only carry, downward entry through the
moving mouth and final load transfer to the vase. It also checks for
unexpected robot contact, table support of the transferred stem,
motion of the vase and residual head movement. Bending is the largest
transverse offset of a stem junction from the line joining the cut end
and bloom centre. Contacts are recorded every step. Poses are stored
at 100 Hz and replayed at 25 Hz.

In `record.npz`, `blades` names the columns of `flex`, the tip displacement
in metres in each supporting stem section's frame. Each row of `touches`
holds a step number, two blade indices (−1 for other objects), two geom
IDs, normal force in N, overlap in m, world position in m and the world
force on the second geom in N. The default material check requires
loaded leaf–petal contact, deformation on both sides, separation before
release and recovery within 300 ms. It compares each tip to its position
just before first contact in its local frame.

| Variation | Observation |
| --- | --- |
| `--control idle` | Hold the initial poses with the left fingers closed. |
| `--control open` | The right fingers stay open and cannot take the load. |
| `--control drop` | Open the right fingers in flight before reaching the vase. |
| `--control miss` | Aim the insertion 84 mm toward the operator. |
| `--young-pa 110000000` | Bend a softer stem under the same commanded motion. |
| `--blade-stiffness 1.7` | Increase blade stiffness while keeping the stem modulus and robot commands fixed. |
| `--hz 5000` | Check the handoff, entry, release and final support at half the timestep. |

The negative controls keep running through the withdrawal. Secondary
contacts can occur after a missed grasp. These are failure demonstrations.
