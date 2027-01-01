# Play a digital piano

[Watch the demonstration](../../../media/demos/play-a-digital-piano.mp4)

Two torque-controlled Franka FR3 arms with Sharpa Wave hands play an eight-bar arrangement of Beethoven's Ode to Joy theme. The right hand takes the melody. The left hand plays bass notes and intervals, then a triad under the final C. Ten fingers cover ten white keys. The case rests freely on four feet on a table.

## Sources and design choices

The [performance reference](https://mixkit.co/free-stock-video/hand-of-a-musician-playing-the-keys-of-a-piano-41682/) shows the fingers close to the black-key shoulders at 0–0.4 s, moving across the upper row at 1.2–3.4 s, then flexing over the white keys at 6.7–8 s. The end-on view helps distinguish key travel from wrist motion. The side cameras show that contact in simulation. No original video frames or audio are included.

This design uses an [octave span of 165.1 mm](https://www.steingraeber.de/en/innovationen/narrow-keyboards/) and a nominal 9.85 mm front dip. The [Kawai action diagram](https://www.kawai-global.com/data/catalogue/CAx8_brochure_EN_300dpi.pdf#page=3) illustrates a pivoting key and a separate weighted hammer. Here the hammer mass decreases towards the treble. Dimensions other than the octave, mass, damping, sensor thresholds, surface compliance and tone mapping are model choices. This is an original instrument design. The page art and motions use a short arrangement for this fixed hand position. The robot does not read the printed score.

## Reproduction

Run from the `LitchiSim/` directory with the MuJoCo, SciPy, NumPy, Pillow, USD, trimesh, imageio-ffmpeg and PyYAML dependencies. Presentation uses the OVRTX interpreter. The score and nameplate use Times when available and DejaVu Serif otherwise. Choose a new destination for each command.

```sh
python -m litchisim.cli.main demo assets piano --verify
python -m litchisim.cli.main run piano --headless --record <folder>
python -m litchisim.cli.main run piano --out <movie-folder> --renderer-python <ovrtx-python>
python -m litchisim.cli.main run piano --hz 4000 --headless --record <fine-folder>
python -m litchisim.cli.main run piano --headless --lift-mm 18 --record <clear-folder>
python -m litchisim.cli.main run piano --headless --shift-mm 20 --record <offset-folder>
```

The report in `simulation.json` contains the outcome and per-strike measurements. The state record in `record.npz` includes a force trace for every key and peak contacts for all finger and key pairs. The movie combines a stereo 48 kHz track and a 1920 × 1080 OVRTX replay at 30 fps and 32 samples per pixel. Each frame uses the nearest recorded state, with at most half a solver step of timing error. The performance view cuts between the room, the finger pads, both ends of the keyboard and a view from above. Use `--view wide` for a fixed view. `--depth-mm` controls the intended fingertip excursion below the rest plane. The lifted hand control should miss every key and render silence. A sideways shift should produce different notes and fail the score.

To render an existing recording, use the same film and audio functions as the public runner. Set both folders to local paths. The film folder and the output next to the WAV must be new.

```python
from pathlib import Path
import numpy as np
from demos.household.piano.look import shoot
from demos.household.piano.sound import mux

recording = Path("recording")
with np.load(recording / "record.npz") as data:
    film = shoot(data, Path("film"), None, width=1920, spp=32)
print(mux(film, recording / "piano.wav"))
```

The window, shelf, stopped metronome and music folders are static render props. Procedural surface maps are generated alongside the USD stage. No additional artwork is required. The replay uses spatial denoising and keeps the original fingertip and key surfaces, including small compliant overlaps during strikes.

## Solver scope

The default [`piano.yaml`](../../../configs/piano.yaml) runs through `run.py` to `simulate.py`. A host controller drives a single world through Newton's SolverMuJoCo on CUDA. It reuses the insole task's arm and hand assembly and the bead sweeping task's bounded torque controller. Only the two robots receive commanded torques. Forward kinematics on the actual fingertip collision meshes places each pad, then joint splines command a sequence of strokes.

The rigid-body solver steps all 88 keys, all 88 hammer levers, the piano's free base and the hands together. Key and hammer rotate about different pivots. A capstan at the key tail lifts the hammer through unilateral contact. It can separate on rebound. Gravity returns the two levers and compliant angular limits model the stops. Concealed levers use equivalent inertias and contact pads. The white shoulders and black key caps have separate colliders. The music rest, grille and trim are outside the hand path and visual only. The demo adds no shared solver. The glockenspiel demo's free-bar modes describe a different boundary condition and are not used.

For each hammer, a rising 0.055 rad crossing actuates the voice and a falling 0.018 rad crossing releases and rearms it. The sensor is read from the completed trace. Hammer velocity controls gain and brightness. A recorded single-note sample is transposed to the struck key and decays when the hammer returns. The key sensor operates independently of the score. This models a digital piano without an acoustic string field or sustain pedal. The evaluator independently compares measured keys, timing, fingers, adjacent contact, load and travel to the arrangement, and checks release, limits and case drift. Contact peaks can depend on the time step.

[Salamander Grand Piano V2](https://github.com/Tonejs/audio/blob/master/salamander/README) by Alexander Holm is licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The [sample notice](../../../data/runtime/piano/NOTICE.md) describes the source and processing.
