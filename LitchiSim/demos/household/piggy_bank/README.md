# Break a piggy bank

[Watch the strike and slow replay](../../../media/demos/break-a-piggy-bank.mp4)

A Franka FR3 swings a hard rubber mallet at a freestanding ceramic piggy bank. A Sharpa Wave hand already surrounds the handle when the episode starts. It tightens, lifts, strikes and withdraws. The parked arm stays away. The hand loads the free mallet through frictional contact. The intact hollow shell and all 30 coins move freely. New bodies are created only when a crack separates material.

## Reference and reconstruction

In [CORSAIR's desk clip](https://giphy.com/gifs/corsairgaming-take-my-money-corsair-piggy-bank-ZvwTFpFfLTF3o9UE25), the right hand raises a broad mallet around 3.0 s. The other hand stays at the keyboard. The pig still stands on the desk at 3.21 s. It breaks by 3.25 s and the head rises past flying debris around 3.34 s. The reference also shows folded notes. This study uses coins only and stops after the rebound. There is no tool pickup or money collection.

The uncalibrated clip guides the proportions, support, swing and camera. The 122 × 148 × 112 mm body, 2.3 mm walls, 390 g mallet, 20.4 mm coins, ceramic strength, friction and initial loose fill are estimates. The arm swing stays within the robot speed envelope. The film stands the pig on a walnut sideboard by a window instead of the clip's desk. No reference footage or audio is embedded.

## Solver scope

[The default configuration](../../../configs/piggy_bank.yaml) runs Newton's SolverMuJoCo on CUDA at 6000 Hz. [The scene](scene.py) uses the insole robot pair, [drive-nail grip](../../industrial/drive_nail/motion.py) and [bead sweeping torque controller](../../household/bead_sweeping/motion.py). Only the robot receives joint references. Native contact supplies grip, load transfer, impact response, coin motion and settling. No joint links the mallet to the hand.

[The vessel](vessel.py) starts as one free body. Its connected hollow midsurface has a coin slot. The surface polygons provide contact geometry and mass quadrature. There are no candidate seams, fragment bodies or separation times at reset. Every seed has the same initial shell, colliders, coin poses and arm trajectory.

[The local impact model](fracture.py) assigns a spatially correlated random variation in toughness and preferred direction. [The simulation](simulate.py) groups closing contacts in material coordinates, then evaluates the most energetic patch per loaded body. Normal force divided by squared thickness estimates local flexural traction. Dividing by cohesive stiffness gives an effective opening. The shared [FractureShellMaterial and cohesive_damage](../../../src/litchisim/engine/backend/custom/fracture_shell.py) supply the bilinear failure envelope. This offline coupling uses that material law only. It adds no solver ID.

At failure, the contact location and normal, unsupported span and local anisotropy select a section through the current material. Grain variation deflects it across face interiors. Both sides share the new intersection coordinates. Connectivity gives the actual fragments. Each cut consumes energy proportional to new crack length, wall thickness and local fracture energy. A fraction of the measured normal closing work supplies the budget. Branches receive only residual work and may stop. Subsequent collisions can break the remaining bodies again.

When topology changes, the contact model is rebuilt for the surviving pieces. The controller, hand, mallet and coins retain their states. The children inherit the parent's orientation, angular velocity and rigid velocity field at their own centres of mass. The mass, first moment and inertia of the children are checked before transfer. No impulse is added to scatter shards or coins.

This is a reduced brittle shell approximation. A branch completes within one physics step. The model does not resolve elastic waves, crack-tip speed or dust. The geometry has finite resolution and tiny grazing cuts are rejected. Raised mouldings stay with adjacent ceramic. The material parameters and energy partition are estimates, unsuitable for predicting real breaking loads. A different seed or strike can leave the coins inside the original footprint.

## Run and verify

Use `LitchiSim/` and `LitchiSim/src/` on PYTHONPATH, Python 3.11 with MuJoCo, Warp, NumPy, SciPy and PyYAML, and the registered robot and bench assets. Each recording needs a fresh destination. Omitting the seed samples a new 32-bit seed and records it in simulation.json. Set it explicitly for repeatable comparisons in the same environment.

```sh
python -m litchisim.cli.main demo assets piggy-bank --verify
python -m litchisim.cli.main run piggy-bank --headless --record "$LITCHI_OUTPUT/random"
python -m litchisim.cli.main run piggy-bank --seed 2 --headless --record "$LITCHI_OUTPUT/repeat"
python -m litchisim.cli.main run piggy-bank --mode tap --seed 2 --headless --record "$LITCHI_OUTPUT/tap"
python -m litchisim.cli.main run piggy-bank --mode hover --seed 2 --headless --record "$LITCHI_OUTPUT/hover"
python -m litchisim.cli.main run piggy-bank --seed 2 --renderer-python "$OVRTX_PYTHON" --record "$LITCHI_OUTPUT/movie"
```

Use `--offset-mm` to change lateral aim and `--strength` to scale material resistance. Compare initial poses and force histories up to first contact, then inspect crack sections and motion. The strike test requires opposed grip at impact, an intact vessel until impact, new fragments, direct coin contacts with the desk, a released coin centre beyond the original ellipse and final settling. The controls require a single intact shell, no spills and the expected contact state. Checks also cover joint speed, penetration depth and unexpected contacts.

The recording stores poses at 300 Hz. The ceramic tracks have a nonzero quaternion only during the life of each body. The mesh records hold the geometry actually produced at each event. The impacts array records time, parent, first child, child count, load, closing work and location. The cracks array records time, branch depth, tip, direction, section length in mm, cost and budget in joules, and intersected face count.

## Film

[The film](look.py) replays the recorded tracks and surfaces with OpenUSD and OVRTX path tracing at 1920 × 1080 and 25 fps. It shows real speed followed by a close replay slowed by up to 12×. Every picture is one recorded sample; nothing is interpolated. [Synthesized impacts](sound.py) follow the recorded events.

- [The ceramic](glaze.py) draws only recorded bodies. The outside and the coin slot are glazed and the inside is bare biscuit. A free edge made by a crack shows a thin glaze line over a dry, granular break.
- [The maps](textures.py) are baked into the film folder for each run. Hairlines and lost flakes follow the recorded cracks. If fragments break again, each break adds its own set of maps, and a fragment shows only the cracks that existed when it appeared. Walnut, coins, wear and finger marks are procedural. The bench photograph, oak maps and sky panorama come from the runtime data of [Measure a board](../../industrial/measure_board/README.md).
- [The room](room.py) adds the sideboard, wall, window and props for the picture only. They keep clear of the arms, mallet and shards, and nothing in it enters the simulation.
- [The finish material](finish.mdl) gives robot shells, rubber, paint and other parts without texture coordinates their smudges and fine relief.

`shoot` films a saved recording again without simulating. The command line uses 128 samples per pixel. The renderer takes 32 at once, and a second pass can restart without end when a robot link comes to rest, so larger counts are rendered as smaller pixels and averaged. `film` with the `bench` camera keeps the framing of the first version for like-for-like comparison.

```python
import numpy as np
from demos.household.piggy_bank.look import bench, film, shoot

data = dict(np.load("movie/record.npz"))
shoot(data, "movie/again", None, spp=128)
film(data, "movie/bench", None, 1920, 64, None, bench)
```

The feet barely touch the shell in the modelled geometry, so they look like loose balls among the shards. The film keeps them that way.
