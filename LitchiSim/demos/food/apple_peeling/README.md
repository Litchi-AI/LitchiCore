# Apple peeling

[Watch the film](../../../media/demos/apple-peeling.mp4) ? [Default configuration](config.yaml)

The apple and peeler have free joints. The left hand starts around the apple and the right grips the peeler. The wrist turns the fruit while the blade pivots under load. The controller commands the robot joints. Neither the apple nor the tool follows a prescribed object pose.

## Record and inspect

From the `LitchiSim/` directory, use the [standard Python environment](../../../README.md#getting-started) and a new directory for each recording.

```sh
uv run --locked litchisim demo assets apple-peeling --fetch
out=$(mktemp -d)
uv run --locked litchisim run apple-peeling --record "$out/physics"
```

The [shared rig](../../_bimanual/rig.py) uses two Franka FR3 arms and Sharpa Wave hands. Newton's SolverMuJoCo advances the robots on CUDA. The host controller couples them to the material models. It saves the model XML, JSON measurements and 25 Hz NPZ trajectory. The motion begins from a configured pose and uses limited joint actuators. Material parameters are illustrative.

## Mechanism and limits

[Contact and cutting](simulation.py) record the blade sweep in fruit coordinates at 1,500 Hz. [The strip model](skin.py) uses [cohesive damage](../../../src/litchisim/engine/backend/custom/fracture_shell.py) with penetration, normal load and forward speed. Attached material follows the fruit. Freed material stretches through [Strand.elastic_step](../../../src/litchisim/engine/backend/custom/plastic_strand.py). Transporting the transverse direction along the strip keeps the two faces continuous through bends.

Run `--trial shallow` in a separate directory to offset the blade by 10 mm. Compare `strip_mm`, `turn_deg` and `flip90` with the default. The strip length should drop to zero while the apple still turns.

The [grip check](grip.py) takes two copies of the pre-cut state, holds the actuator commands constant and removes finger contact from one copy. Compare the 120 ms drops in `grip.json`. Neither copy feeds the main simulation.

This models one pass on a spherical fruit. It approximates blade penetration, fingertip contacts with the peel and strip bending. The released strip does not push back on the rigid bodies or resolve full shell self-contact. The initial grip has a brief force transient. Interpret the force history after settling.

## Solver scope

The [skin model](skin.py) evaluates
[`cohesive_damage`](../../../src/litchisim/engine/backend/custom/fracture_shell.py)
on the blade sweep in NumPy. It also uses the axial elastic response in
[`Strand.elastic_step`](../../../src/litchisim/engine/backend/custom/plastic_strand.py).
Blade reactions depend on the apple and tool geometry. Bending, twist and fingertip
contact complete the local [strip update](skin.py). The strip uses neither plastic
flow nor strand self-contact.

## Render

The film uses Blender 4.5 with Cycles, an NVIDIA OptiX device and FFmpeg. Set `BLENDER` to the Blender executable if it is outside your search path. Select a single GPU with `CUDA_VISIBLE_DEVICES` on shared hosts.

```sh
uv run --locked litchisim demo render apple-peeling --out "$out/film"
```

The renderer runs a fresh simulation, then replays it at the recorded 25 frames per second. The film is one continuous 16:9 take. The command above makes a small preview with the settings in `config.yaml`. Add `--width 1920 --samples 256` for the full-quality film, or `--frame 50` to render one frame. `--view wide` includes both arms and `--view detail` gives a second close-up. Both keep their original camera and 4:5 frame.

[The fruit counter](kitchen.py) and [its materials](surfaces.py) are generated in Blender and need no image files. The props take no part in the physics and stay at least 20 mm outside the volume swept by the arms, hands and peeler. Skin stripes, lenticels and flesh grain use coordinates fixed to the uncut fruit, so they turn with the apple and stay in place on the strip as it bends.

The film shows the recorded state without display corrections. The strip solve uses a thinner contact shell than the drawn peel, so skin can show through it beside the blade near 4.4 s. The recorded strip also crosses the blade and its wire frame near 2.6 s and from 4.1 to 4.4 s, with a blade corner showing through now and then in between. The falling strip passes through the outer fingers near 4.6 s.
