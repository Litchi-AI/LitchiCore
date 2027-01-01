# Yolk separation

[Watch the film](../../../media/demos/yolk-separation.mp4) ? [Default configuration](config.yaml)

The hands squeeze the bottle, bring the neck to the yolk and relax their grip. The bottle tilts during transfer so the yolk can move past the neck. The hands then position the mouth over the destination bowl.

## Record and inspect

From the `LitchiSim/` directory, use the [standard Python environment](../../../README.md#getting-started) and a new directory for each recording.

```sh
uv run --locked litchisim demo assets yolk-separation --fetch
out=$(mktemp -d)
uv run --locked litchisim run yolk-separation --record "$out/physics"
```

The [shared rig](../../_bimanual/rig.py) uses two Franka FR3 arms and Sharpa Wave hands. Newton's SolverMuJoCo advances the robots on CUDA. The host controller couples them to the material models. It saves the model XML, JSON measurements and 25 Hz NPZ trajectory. The motion begins from a configured pose and uses limited joint actuators. Material parameters are illustrative.

## Mechanism and limits

[The 2 kHz contact simulation](simulation.py) supplies wall compression and the occupied volume to [PneumaticChamber](../../../src/litchisim/engine/backend/custom/pneumatic.py). The resulting pressure difference acts on the walls and drives the low-friction [yolk model](plug.py). Its [shape](relax.py) relaxes at constant volume. The [radial shallow-water layer](albumen.py) responds to the change in displaced volume as the yolk leaves the egg white.

Run `--trial upright` in a fresh directory to keep the bottle pointing down. Inspect `inward_mm` and `land_s` in the two recordings. Tilting increases the travel into the bottle. Both trajectories can reach the destination bowl.

The yolk is a deformable axial plug with reduced drag. The albumen receives displacement in one direction. The visible meniscus and filaments approximate the surface without modelling three-dimensional flow or membrane rupture.

## Solver scope

The [chamber](../../../src/litchisim/engine/backend/custom/pneumatic.py) predicts
pressure from gas amount and volume. The local [plug motion](simulation.py) and its
[shape relaxation](relax.py) form one candidate for soft plug transport. The
[radial liquid layer](albumen.py) is a separate candidate. Both still depend on the
bottle or bowl geometry. Test plug release under a prescribed pressure history and
liquid volume under a moving displacement before counting either independently.

## Render

The film uses Blender 4.5 with Cycles, an NVIDIA OptiX device and FFmpeg. Set `BLENDER` to the Blender executable if it is outside your search path. Select a single GPU with `CUDA_VISIBLE_DEVICES` on shared hosts.

```sh
uv run --locked litchisim demo render yolk-separation --out "$out/film"
```

The renderer runs a fresh simulation. The default close view follows pickup,
transfer and release in three 16:9 shots at the recorded 25 fps. The kitchen
and surface finishes are procedural and require no additional assets. Use
`--frame 50` for one frame or `--view wide` for the original fixed 5:4 view of
both arms. For the full-resolution close film, use another fresh directory.

```sh
litchisim demo render yolk-separation --out "$out/film-hd" --width 1920 --samples 96
```
