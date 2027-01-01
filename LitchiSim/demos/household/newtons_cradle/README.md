# Newton's cradle

[Watch the demonstration](../../../media/demos/newtons-cradle.mp4)

A Franka FR3 reaches under a row of five hanging steel balls. Its Sharpa Wave index finger sweeps one or two balls to the right, then opens and clears the frame. Watch how many balls swing out at the other end. The other arm stays parked.

## Reference and scale

In [DIIMSA's five-ball desk experiment](https://giphy.com/gifs/diimsastock-science-diimsa-diimsastockcom-Q2aaVoasStzdeb8yGx), the hand holds the rightmost ball at the start. It lets go near 1.8 s. The left end swings out near 2.0 s and the right end is out again near 2.4 s. The reference guides the spacing, pendulum period and frontal view. The robot starts from rest and adds the reach and lift. Releasing a pair is an extra experiment.

This reconstruction uses 38 mm spheres, a nominal 164 mm pivot-to-centre distance, a 0.18 mm resting gap and an oak plinth on four rubber feet. The proportions, masses, material constants, hand friction and damping are estimates. The camera moves closer to show the contact and release. The film uses original geometry, the repository robot meshes and the workshop textures from [Measure a board](../../industrial/measure_board/README.md).

## Solver scope

[The default configuration](../../../configs/newtons_cradle.yaml) selects a single ball. The [offline MuJoCo reference](simulation.py) builds on the [insole robot pair](../../industrial/insole_trimming/geometry.py), the [drive-nail finger pose](../../industrial/drive_nail/motion.py) and the [bead-sweeping torque controller](../../household/bead_sweeping/motion.py). The [bounded joint drive](motion.py) commands the robot only. The hand approaches the fourth ball for a pair and uses a shorter sweep. The steel contact between the fourth and fifth balls carries the outer ball along.

[The scene](scene.py) gives the complete stand and each ball six free degrees of freedom. Each pair of massless spatial tendons limits distance between the beam and a point on the ball. They can go slack. MuJoCo handles these unilateral limits, ball orientation, finger contact and foot friction. The lines have no collision thickness in the dynamics. The renderer draws their slack from the recorded span. The trim and radiused corners are visual details.

Ball pairs use a local Hertz normal force with a closing-speed loss term. Equal and opposite forces come from instantaneous separation and velocity. The model assumes smooth spheres, neglects tangential traction between balls and approximates drag with linear damping. The 3 kHz control loop refines close approaches to 192 kHz. The frame, contacts and robot advance on the same substeps. No prescribed swing, restitution impulse, release constraint or replay state drives a ball. This task adds no shared solver ID. The offline controller sends these forces to Newton's SolverMuJoCo on CUDA. OVRTX reads the resulting poses.

## Run and verify

From the `LitchiSim/` directory, use Python 3.11 with MuJoCo, NumPy, SciPy, PyYAML, Warp and the registered robot and bench assets. Put the checkout and its src directory on PYTHONPATH. Use a fresh destination for each recording.

```sh
python -m litchisim.cli.main demo assets newtons-cradle --verify
python -m litchisim.cli.main run newtons-cradle --headless --record "$LITCHI_OUTPUT/one"
python -m litchisim.cli.main run newtons-cradle --count 2 --headless --record "$LITCHI_OUTPUT/two"
python -m litchisim.cli.main run newtons-cradle --count 2 --miss --headless --record "$LITCHI_OUTPUT/clear"
python -m litchisim.cli.main run newtons-cradle --renderer-python "$OVRTX_PYTHON" --record "$LITCHI_OUTPUT/movie"
```

[Evaluation](evaluation.py) checks the touched ball, complete release before impact, the first excursion on the left and the first return on the right. The balls are ordered left to right. The missed sweep must leave the row still with no collision impulse. Later cycles can spread motion into the inner balls as the spheres rotate and contacts move off centre.

Each record includes simulation.json and record.npz with time, poses, centre velocities, thread lengths, index loads and integrated ball-pair impulses. The first four impulse columns follow adjacent pairs from left to right. [The film](look.py) uses OpenUSD, trimesh, pycollada, imageio-ffmpeg and OVRTX at 25 fps. [The sound](sound.py) synthesizes short resonances at measured impact times. It has no effect on the dynamics.

### Film and reference view

The default film follows the sweep with a long lens on `/World/DeskCamera`. The original `/World/ReleaseCamera` is retained in the same USD for comparison. The office set and lights are render-only. Keep the film directory together when moving the USD layers and their local textures.

For 30 fps presentation from an existing 3 kHz record, pass the exact saved times to the same film function. Use a fresh output folder. The native simulation, recording rate and 25 fps CLI default are unchanged.

```python
from pathlib import Path
import sys

import numpy as np

from demos.household.newtons_cradle.look import shoot
from demos.household.newtons_cradle.sound import mix

take = Path("one")  # Directory containing the saved record.npz
with np.load(take / "record.npz") as recording:
    data = dict(recording)
times = data["time"][:-1:100]
movie = shoot(data, take / "film30", Path(sys.executable), spp=32, times=times)
print(mix(movie, data))
```
