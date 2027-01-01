# Juice box straw

[Watch the film](../../../media/demos/juice-box-straw.mp4) ? [Default configuration](config.yaml)

The hands straighten an unwrapped folding straw, push the tip into a foil port and squeeze the carton. [The controller and carton](simulation.py) couple a plastic elbow, resisting seal, liquid column, flexible walls and flow through the torn port. [Cohesive damage](../../../src/litchisim/engine/backend/custom/fracture_shell.py) models loss of seal strength. Pressure pushes back on the wall. [Tube resistance](../../../src/litchisim/engine/backend/custom/hydraulics.py) limits flow up the straw. The [outlet replay](jet.py) uses the measured discharge with [slender_jet](../../../src/litchisim/engine/backend/custom/slender_jet.py).

## Record and inspect

From the `LitchiSim/` directory, use the [standard Python environment](../../../README.md#getting-started) and a new directory for each recording.

```sh
uv run --locked litchisim demo assets juice-box-straw --fetch
out=$(mktemp -d)
uv run --locked litchisim run juice-box-straw --record "$out/physics"
```

The [shared rig](../../_bimanual/rig.py) uses two Franka FR3 arms and Sharpa Wave hands. Newton's SolverMuJoCo advances the robots on CUDA. The host controller couples them to the material models. It saves the model XML, JSON measurements and 25 Hz NPZ trajectory. The motion begins from a configured pose and uses limited joint actuators. Material parameters are illustrative.

## Mechanism and limits

The contact and flow rates are sampled at 2 kHz. Compare `tear_s`, `peak_N`, `juice_ml` and `spill_ml` across recordings. Use `--trial nosqueeze` to insert the straw without squeezing, `--trial widegap` for a tenfold port area, or `--trial tough` for a stronger seal. The last case stops the insertion under resistance.

The pressure and two flow paths use a lumped model. The effective opening area is a parameter. Droplets accumulate on a flat surface and do not collide with the fingers. The flow split depends on the carton geometry and pressure.

## Solver scope

The [carton](simulation.py) uses the NumPy opening law
[`cohesive_damage`](../../../src/litchisim/engine/backend/custom/fracture_shell.py)
and [`tube_resistance`](../../../src/litchisim/engine/backend/custom/hydraulics.py).
The [jet](jet.py) uses `slender_jet.advect` for transport.
The pressure and flow split and the elbow's residual angle
are candidates for independent models. First separate the carton geometry and joint
indices, then check mass balance and the unloading torque in isolation. Sliding
friction at the torn seal and drag on the immersed shaft are local loads.

## Render

The film uses Blender 4.5 with Cycles, an NVIDIA OptiX device and FFmpeg. Set `BLENDER` to the Blender executable if it is outside your search path. Select a single GPU with `CUDA_VISIBLE_DEVICES` on shared hosts.

```sh
uv run --locked litchisim demo render juice-box-straw --out "$out/film"
```

The default close view follows the complete 25 Hz recording in four 16:9 shots at a breakfast counter. The kitchen, printed panels and foil finishes are generated in Blender without external textures. For a 1920×1080 film, append `--width 1920 --samples 64`. The wide and detail views retain their original framing and aspect ratio.

The renderer runs a fresh simulation. Use `--frame 50` to render one frame or `--view wide` to include both arms. Use `--view detail` for a second close-up.
