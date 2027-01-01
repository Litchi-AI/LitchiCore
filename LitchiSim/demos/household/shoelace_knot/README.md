# Shoelace knot

[Watch the film](../../../media/demos/shoelace-knot.mp4) ? [Default configuration](config.yaml)

Two loose laces hang from the eyelets of a fixed practice shoe. The laces start crossed once, with their ends resting on the table. They settle under gravity for 0.43 s before grasping. The right hand pinches the crossing, the left index finger curls around the blue lace, and the right hand releases and regrips the other end. Only the eyelets anchor the laces.

## Record and inspect

From the `LitchiSim/` directory, use the [standard Python environment](../../../README.md#getting-started) and a new directory for each recording.

```sh
uv run --locked litchisim demo assets shoelace-knot --fetch
out=$(mktemp -d)
uv run --locked litchisim run shoelace-knot --record "$out/physics"
```

The [shared rig](../../_bimanual/rig.py) uses two Franka FR3 arms and Sharpa Wave hands. Newton's SolverMuJoCo advances the robots on CUDA. The host controller couples them to the material models. It saves the model XML, JSON measurements and 25 Hz NPZ trajectory. The motion begins from a configured pose and uses limited joint actuators. Material parameters are illustrative.

## Solver scope

[The simulation](simulation.py) uses [SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py) at setup to convert a three-point bend response into joint stiffness. [Strand](../../../src/litchisim/engine/backend/custom/plastic_strand.py) supplies the segment volumes. Only the static beam response counts as solver reuse. Segment volumes and release diagnostics are geometric calculations. Newton's SolverMuJoCo advances the articulated cords, friction, self-contact and hand contacts at 750 Hz with two substeps during release.

The [release check](release.py) takes the final lace state, removes the arms and actuators and runs under gravity for three seconds. Inspect `release.json` and compare with `--trial untied`, which keeps the left index finger straight. The number of frames with [opposite crossings](crossings.py) measures persistence after release.

The laces are thickened to 10.3 mm with reinforced grasp regions. This is the first overhand knot. Projected crossings during rest cannot establish resistance to a pull or certify knot topology.

## Render

The film uses Blender 4.5 with Cycles, an NVIDIA OptiX device and FFmpeg. Set `BLENDER` to the Blender executable if it is outside your search path. Select a single GPU with `CUDA_VISIBLE_DEVICES` on shared hosts.

```sh
uv run --locked litchisim demo render shoelace-knot --out "$out/film"
```

The default close view follows the initial pinch, the transfer to the left
index finger, the regrip and the final crossing on a shoe repair bench.
The braid uses the bevel UVs of the recorded curves. The upper, tongue and
worktop use procedural textures built in memory without extra asset files.

The renderer runs a fresh simulation and keeps the native 25 Hz timing.
For a 1920 by 1080 film, add `--width 1920 --samples 64` to the render command.
Use `--frame 50` for one zero-based frame. The `--view wide` and `--view detail`
options retain their original camera paths and 5:4 framing.
