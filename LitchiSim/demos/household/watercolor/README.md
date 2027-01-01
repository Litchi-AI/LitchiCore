# Watercolor Painting

[Watch the flower and butterfly take shape](../../../media/demos/watercolor-painting.mp4)

Two Franka FR3 arms with Sharpa Wave hands paint a flower and butterfly on
a loose card. The left fingers steady the card. The right hand takes a wet
brush through five pans, lays down the warm colours, adds violet accents,
blots twice and picks up green. The tip retains its remaining liquid between
colours. Use `--pattern swatch` for the earlier single-pan colour test.

## Reference and scale

EgoDex test clip `paint_clean_brush/9.mp4` (local ten-second RGB excerpt,
16 fps) shows a thin blue brush working over small, pre-existing colour
tests. The left fingers rest on the near left side. Around 6.44 s the
brush lifts. At 7.06 s it reaches the tray, works the near row of red pans
around 7.69 s and leaves around 8.31 s. At 8.88 s the brush is back at the
round pink sample. The optional colour test follows this action. The flower
and butterfly, the extra dips and the two wipes extend that action into a
painting exercise. The simulation uses its own timing.
The person keeps holding the brush. Grasp acquisition and washing are outside
this episode.

The reconstruction uses a tray width of 206 mm as a scale estimate. World
+x runs along the rows to the right and +y goes away from the operator.
The 246 × 210 mm sheet is in front of the tray, with a rinse cup on the left.
The blotter sits on the right in the painting and on the left in the swatch. The collision shapes of these two props are simplified.
The reference camera uses a bounded perspective fit to the tray and sheet
corners at 6.44 s. The cup and the lower row of pans serve as checks.
There is no camera calibration in the excerpt. The presentation camera uses
fixed views of the workbench, brush and paper to keep the larger robot
fingers clear of the contact. The paper grain, tray and brush are procedural.
The painting starts with blank paper and a clean blotter. Only the swatch variant starts with old
colour tests on the sheet.

## Solver scope

[The entry point](run.py) reads [the default configuration](../../../configs/watercolor.yaml).
The [offline rigid reference](simulate.py) uses MuJoCo with the
[dual-arm model](../../industrial/insole_trimming/geometry.py) and
[effort controller](../../household/bead_sweeping/motion.py).
[Joint targets](motion.py) are defined relative to an estimated grasp.
No object pose is prescribed during the rollout. The brush, card, palette,
cup and blotter all have free joints. The brush is initially between
opposing pads. It is held by friction, with bounded finger and wrist torques.
The left hand presses the card against the table while the brush is in use.
For the longer [drawing motion](garden.py), a 100 Hz measurement of slip
from the simulated brush and wrist poses supplies a filtered Jacobian correction to arm joint
targets. This works within a 4 mm slip range and does not reposition the tool.

[Brush contact](tufts.py) reuses the symmetric half-span method of
[Toothpaste](../../household/toothpaste/tufts.py). The static
[SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py)
response supplies the transverse compliance in m/N and a bending shape.
At 2,500 Hz the 81 tuft samples project compressive contact onto the
bending plane. Bending stiffness scales with inverse length cubed.
The brush and the touched object receive equal and opposite wrenches at the
centre of pressure, including regularized sliding friction. The rigid
ferrule and the handle use native contact. The small-deflection model is
quasistatic. It omits fibre entanglement and axial buckling.

[Multi-colour transport](wash.py) uses the same
[SurfaceFilm](../../../src/litchisim/engine/backend/custom/surface_film.py)
as [Mopping](../../household/mopping/film.py) and its
[CUDA batch](../../../src/litchisim/engine/backend/custom/surface_film_batch.py).
The model runs at 500 Hz on a 0.35 mm grid. The wet footprint follows
the centre of pressure in the contacted object's frame. It uses solved
tuft forces in N and relative velocities in m/s. The single-pan test keeps
its original [two-pass transfer](color.py).

Each contacted pan starts with its own liquid film and one mass tracer.
The tip carries a 36 × 36 field with a 46 µL total capacity. On a dip, the
pan film donates water and pigment to the moving porous tip. Previously
loaded liquid reduces available capacity. The pan keeps its depleted state.
During flight, both water and pigment relax toward the same radial
distribution with a 0.31 s time constant. This approximation preserves
the integral of every tracer. No reservoir is cleared on a colour change.

For each contact with paper or tissue the tip becomes the donor. The
receiver starts with the liquid already absorbed at those locations.
The batch advances one normalized tracer per active dye under the same
velocity, saturation and pressure. These are copies of a single liquid
field. Restore each tracer's actual mass and count the water once.
The tissue has higher uptake and capacity than the paper. Both retain
the deposited pigment. The [replay](painting.py) builds paper textures
from sparse mass increments, using an approximate subtractive blend
and optical coverage that depends on the local mass per area. Only the
grasp controller sees drawing waypoints. Ink transfer has no access to
stroke names, a target image or specified paint colours.

The liquid reaction on the brush is neglected. Pigment does not return
from the paper or contaminate a donor pan. There is no resolved flow
between individual hairs, drying or subsequent wicking through paper.
The wash is initially 35 kg of pigment per cubic metre of liquid. The
dimensions, colour response and material parameters are estimates.

A rigid sheet approximates heavy card on a flat surface. This task adds
local contact and transfer boundaries using the existing beam and film
implementations.

## Run and check

Use the editable checkout and a CUDA device. Choose an empty destination
outside the checkout for each run.

```bash
python -m litchisim.cli.main run watercolor --headless --record "$LITCHI_OUTPUT/painting"
python -m demos.household.watercolor.verify "$LITCHI_OUTPUT/painting"
python -m litchisim.cli.main run watercolor --out "$LITCHI_OUTPUT/movie" --view contact
```

The default garden film uses 1920 × 1080 at 30 fps. Each exposure takes
the nearest recorded 100 Hz joint and tuft sample, along with the
corresponding brush inventory and all deposits through that instant.
The paper and blotter share the wash model's fixed concentration. Their
roughness follows the equivalent liquid depth, and the pigment blend and
edge contrast follow deposited mass and its local gradient. The studio
surroundings and spare tools are render-only. The garden replay generates
the local texture maps and `garden_light.usda` beside its USD stage.

The shared helpers keep their original contracts. `painting.frames` returns
linear RGB float32 tiles. `objects.palette` builds the plain tray without
writing textures. `lighting.render_study` keeps the 25 fps default and
reuses the caller's `desk.usda` when present. Only the garden movie selects
the high-resolution paper maps, textured pans, window lights and 30 fps
playback.

To replay an existing recording without running physics again, pass its
directory to the same movie function used by the CLI. Use an output view
that has not been rendered there yet.

```bash
python -c 'import sys; from pathlib import Path; from demos.household.watercolor.visual import movie; print(movie(Path(sys.argv[1]), "contact", None))' "$LITCHI_OUTPUT/painting"
```

The other cameras are `ego` and `wide`. Select `--renderer-python` when
OVRTX uses a separate interpreter. The recording includes free poses,
finger loads, tuft deflection, slip,
pressure footprints, brush volume, species masses and receiver-local
deposits. The verifier checks contact intervals, mass balance for each
colour, constant inventory in air and reconstruction from sparse deposits.
The coverage measurement uses a 0.10 g/m² threshold.

| Option | Expected observation |
| --- | --- |
| `--control open` | The right hand opens and drops the brush before loading. |
| `--control miss` | The brush passes above the palette, then touches paper without colour. |
| `--control dry` | An empty film gives no pigment despite physical contact. |
| `--control high` | The brush clears the card and leaves no pigment on it. |
| `--control light` | Reduce pressure by raising the target 1.25 mm for the garden or 2 mm for the swatch. |
| `--pan-depth-m 0.0001325` | Halve the initial depth of the wet pans in the painting. |
| `--control no-blot` | Carry the remaining violet into the green mixture. |
| `--control no-reload` | Skip later pickups and paint with the first load alone. |
| `--pattern swatch --control violet` | Test the alternate well on the short task. |
| `--hz 5000 --film-hz 1000` | Repeat at half the time steps to compare both contacts and deposited mass. |
