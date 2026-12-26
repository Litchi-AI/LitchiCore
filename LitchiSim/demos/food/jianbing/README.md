# Make jianbing

[Watch the demonstration](../../../media/demos/make-jianbing.mp4)

Dip a ladle into the batter, pour over an empty iron, spread with a wooden T-shaped scraper and wait for the base to set. Ladle beaten egg onto that base, spread it, then scatter scallion rings and curls, individual black sesame seeds, cilantro leaves and chili flakes from a spoon. The task ends before flipping or folding.

## Reference

[The making process of Shandong multigrain pancakes](https://commons.wikimedia.org/wiki/File:The_making_process_of_Shandong_multigrain_pancakes.webm) by Franklin Rainier (2024, CC BY 2.0) shows the first batter landing around 6 s, spreading around 8–30 s, egg cracking near 33 s, and a spoon scattering greens around 65–68 s. The roughly 27 s interval to the egg is a timing reference. Neither hardness nor iron temperature can be measured from the footage.

The robot uses beaten egg as in local stall clip N0126. The opening dip is reconstructed from the visible pour and ladle geometry. [The Kitchn's recipe](https://www.thekitchn.com/jian-bing-recipe-23789154) informs the scallion and black sesame choice. Chili is a variation. Ingredients are grouped in one spoon for the robot.

The original spread study uses local stall clip N0515 from 6.5 s, with a 576 × 324 frame at 16 Hz. Fitting the two projected iron rims with an assumed 332 mm diameter gives an approximate 53° vertical field of view. The single-station adaptation uses a 152 mm blade, a passive iron and reachable bowls. Trajectories, dimensions, friction, rheology and temperatures are estimates.

## Run

Use the project environment with MuJoCo, Newton, Warp on CUDA, NumPy, SciPy and PyYAML. Rendering also needs the project's USD export dependencies, imageio-ffmpeg and an OVRTX interpreter. Choose a fresh output folder for each run.

```sh
python -m litchisim.cli.main run jianbing --headless --record <new-folder>
python -m litchisim.cli.main run jianbing --out <new-folder> --renderer-python <ovrtx-python> --view contact
python -m litchisim.cli.main run jianbing --headless --plate-c 120 --record <cold-folder>
python -m litchisim.cli.main run jianbing --headless --control miss --record <miss-folder>
```

The default `--sequence full` supports `contact` and `wide`. The replay accelerates some actions and the thermal holds, and cuts between utensil changes. Check `simulation.json` for task success even when the command succeeds. A missed dip or a base below the setting threshold stops the episode before the egg. `--control level` keeps the batter ladle level during delivery. `--control no-sprinkle` keeps the seasoning spoon level. The pieces should stay in the spoon.

The full run writes stage measurements and trajectories under `base`, `egg` and `green`, with final film states in `base_end.npz` and `egg_end.npz`. In each liquid stage, `curve` samples the physical clock at 0.2 s intervals. Compare the set mass fraction in column 4 (zero-based) at matched times after first deposition. The timer starts at the first sample above 0.1 mL on the plate.

The sprinkle recording contains 100 Hz utensil and joint poses, food node trajectories, and egg thickness, temperature and setting fields. The spoon and pan reaction wrenches are recorded at the arm rate. To view impacts at quarter speed, use the recorded folder with a fresh replay directory.

```python
from pathlib import Path
from demos.food.jianbing.sequence import shoot

shoot(
    Path("<recorded-folder>"),
    "green",
    Path("<ovrtx-python>"),
    folder=Path("<detail-folder>"),
    detail=True,
)
```

## Solver scope

The default path runs from [`jianbing.yaml`](../../../configs/jianbing.yaml) through `run.py` and `full.py` to `kitchen_run.play`, then `garnish.sprinkle`. Existing shared solvers are unchanged. The local flow, cooking and contact adaptations belong to this task.

- Newton's SolverMuJoCo integrates two torque-controlled FR3 arms with Sharpa Wave hands at 3 kHz. The hands start each shot gripping free utensils. Friction carries the load. Feedback at 100 Hz adjusts arm targets. The cooker and vessel are free on the counter. The ladle carries the measured liquid weight and the scraper receives the film wrench with an opposite reaction on the cooker.
- `pour.py` uses immersion, a finite reservoir, the measured lowest point of the ladle rim and a weir discharge law. `cook.py` uses the shared slender jet emission and advection kernels for the falling stream. Impact volume enters a normalized patch on the plate. The liquid layer starts empty.
- `batter.py` and `cook.py` reuse the staggered shallow-water flux limiter and depth update at 1 kHz. Limited fluxes also transport heat and degree of setting. The measured blade gap and velocity determine displacing pressure and traction. Bottom drag is implicit. Material crossing the rim counts as loss.
- The shared `ParticleThermalSolver` diffuses heat through fixed iron samples. The finite heat capacities of the plate, base and egg govern local exchange. When adding egg, the previous base keeps its height while its temperature and degree of setting continue to evolve.
- The local setting variable `g` increases irreversibly towards 1. The batter rate in inverse seconds is `0.27 * clamp((T - 57) / 24, 0, 1)^2` with T in °C. Egg uses 0.32 and 61 °C. Apparent viscosity is multiplied by `1 + 350 g²`. A cell counts as set at `g >= 0.8`. The reported time to set requires 90% of the batter by mass to reach that threshold.
- `cuttings.py` builds hollow strips for scallion rings, open strips for split cuts and mid-surfaces for seeds, chili and cilantro. Each piece has independent moving nodes. The initial portion settles under gravity in the ladle. `soft_food.py` uses the shared `fiber_batch.tensile_bond` for axial tension, local compression, diagonal and bending terms, and the normal air drag kernels from `thin_film_vbd.adaptive`. There is no fracture. The local CUDA loop uses 13 substeps per 3 kHz rigid step and updates a spatial neighbor list each rigid step.
- The hollow steel bowl exchanges normal and friction forces with the food. The Newton step supplies measured motion and receives the averaged reaction wrench. Neighbor contacts act on surface patches. The griddle response samples local height, slope, film velocity, thickness and setting. The wet coating dissipates normal and tangential motion only while in contact. Integrated pressure and shear impulses feed the egg transport step. The hot substrate and egg continue exchanging heat throughout the sprinkle.
- `herbs.py` builds cut faces and skins from the recorded node positions. `sequence.py` uses the evolving egg surface under them. The separate stock inside the ingredient vessel is scenery outside the motion of the spoon.

## Evidence and limits

The evaluator checks sustained grip, unintended contacts, vessel drift, transfer balance, batter area and coverage, blade load, setting, egg overlap and seasoning retention. A missed dip should leave the iron empty. At 168 °C the default base reaches the 90% criterion about 27 s after landing. At 120 °C roughly 41% is set at the same elapsed time. This comparison tests the model's thermal response. It is an empirical estimate without a measured hardness calibration.

Ladle fill is quasi-static. The height field assumes a nearly stationary iron and omits splashing, tearing and chemical browning. Temperature near boiling limits heat uptake. The surface tint and pores are illustrative. Thermal holds continue fluid and heat steps with the arms at rest. Utensil pickup and changes, egg cracking and loading the garnish spoon are outside the simulated shots. Food stiffness, contact radii, damping and wet shear are estimates. A nodal contact patch approximates finite thickness. The film grid resolves mean pressure and shear at millimeter scale and omits individual menisci and absorption. Ingredient temperatures and wilting are outside the model.

To isolate impact loss, start identical separated cuts over the same egg height field with the spoon clear. Compare `Portion(..., wet=True)` with `wet=False` for the same initial pose and velocity. Measure the largest minimum clearance of each piece after contact, lateral drift and edge strain. The dry control retains the same initial geometry and removes wet compliance, drag and film loading.

## Original spread study

Use `--sequence spread` for the original pre-portioned mound, including `--ml 92`, the extra `ego` and `top` views, and `record.npz`. Only this study uses a fixed initial batter volume. The left hand rests on the cooker handle. `simulate.py` and `verify.py` evaluate spreading and heating without the full recipe's irreversible setting law.

The area measurement counts cells deeper than 0.25 mm. The central coverage test considers a 210 mm diameter disk. The task also checks thickness percentiles, heated area, grip, support, absence of unintended contacts, blade lift, overlap, and mass and heat balances. The heated-area criterion is a diagnostic for the simulation only.

| Run | Spread area in cm² | Median thickness in mm | Area at 60 °C or above in cm² |
| --- | ---: | ---: | ---: |
| Default | 457.0 | 2.01 | 357.6 |
| `--control high` raises the scraper 20 mm | 318.8 | 2.99 | 62.4 |
| `--control open` releases the scraper | 320.6 | 2.98 | 75.6 |
| `--plate-c 22` uses a cold iron | 527.3 | 1.74 | 0.0 |
| `--control no-relief` skips load-dependent wrist relief | 495.6 | 1.80 | 398.4 |
| `--diffusivity 0` disables lateral iron conduction | 457.2 | 2.01 | 356.1 |
| `--hz 6000 --rate 2000` halves both steps | 455.1 | 2.02 | 353.8 |
| `--hz 4000 --rate 2000 --n 180` uses a 2 mm grid | 436.4 | 2.05 | 313.6 |

The default transfers about 16.3 kJ to the batter and retains 92 mL. The minimum iron temperature rises from 133.8 °C without lateral conduction to 134.9 °C with it. Peak film load is 0.121 N with relief and 0.160 N without. The 2 mm grid gives 0.092 N. Treat forces as model estimates. The default maximum sampled volume within the blade is about 0.24 mL.

The open-hand drop checks loss of grasp and is outside the near-upright blade approximation.
