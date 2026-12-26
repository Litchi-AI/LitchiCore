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

The renderer runs a fresh simulation. Use `--frame 50` to render one frame or `--view wide` to include both arms. Use `--view detail` for a second close-up.
