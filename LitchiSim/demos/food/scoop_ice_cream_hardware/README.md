# Scoop ice cream from a tray

By default two Panda arms face each other across a steel tray. The near arm
drives a spoon into the ice cream, sweeps it forward, levels the bowl and
lifts a spoonful. The far gripper holds a paper cup still. The five-second
episode ends after the lift, before transfer to the cup. The separate
[paper cup demo](../scoop_ice_cream/README.md) starts with ice cream in a cup.

## Run and adjust hardness

From the `LitchiSim/` directory, fetch the robot and lighting assets and run on CUDA.

```bash
uv run --locked litchisim demo assets scoop-ice-cream-hardware --fetch
uv run --locked litchisim run scoop-ice-cream-hardware --headless
uv run --locked litchisim run scoop-ice-cream-hardware --headless --set ice_cream.hardness=0.75
```

Set `ice_cream.hardness` in [the scene config](../../../configs/scoop_ice_cream_hardware.yaml)
or override it for one run. Any number from `0.5` to `1.5` is valid.
Lower values soften the material. The default `1.0` preserves the reference
material from [the paper cup scene](../../../configs/scoop_ice_cream.yaml).

| Hardness | Young's modulus | Deviatoric yield stress | Compaction pressure |
| --- | ---: | ---: | ---: |
| 0.5 | 1.35 MPa | 8.49 kPa | 90 kPa |
| 1.0 | 2.70 MPa | 16.98 kPa | 180 kPa |
| 1.5 | 4.05 MPa | 25.47 kPa | 270 kPa |

`physics.material_spec` scales these three inputs together before constructing
the Newton material. The tensile cutoff follows the pressure through its fixed
ratio. Density, viscosity, friction, spoon adhesion, initial shape and motion
stay fixed. This is a relative mechanical control with no temperature calibration.
Use the spoon reaction to compare resistance. A prescribed path can collect
similar amounts even when the required force differs.

## Shared pedestal and dual FR3 arms

The [FR3 preset](../../../configs/scoop_ice_cream_fr3.yaml) starts with a nearly
level bed. The left arm cuts, rolls the bowl upright and carries the scoop
above the cup held by the right arm. The 5.8 s episode ends before dispensing.
Extend the duration to 7.8 s to hold the final pose for two more seconds.

```bash
cfg=configs/scoop_ice_cream_fr3.yaml
uv run --locked litchisim run scoop-ice-cream-hardware --config "$cfg" --headless
uv run --locked litchisim run scoop-ice-cream-hardware --config "$cfg" --headless --set sim.duration=7.8
```

At unit hardness the FR3 material uses a 2.8 MPa Young's modulus, 14 kPa
yield stress, 122 kPa compaction pressure and 550 Pa s viscosity. The scoop
has zero adhesion. The tray, board and cup form a fixed collision boundary.
The arm joint trajectories prescribe the moving scoop through forward
kinematics. The gripper does not respond to the weight of the cup.

The full FR3 check requires the bowl centre over the cup and at least half
the peak lifted spoonful remaining. It also checks for particles in the
steel wall at each sample. Use `--config "$cfg"` with the render command
below to select the calibrated 16:9 view. The built-in jaw and flange
meshes are simplified. For the printed hardware, set `fr3.prints` in a local
config to the three original millimetre STL paths in order of negative
gripper Y jaw, positive Y jaw and scoop flange. These visual parts leave the
spoon and cup contact surfaces unchanged.

## Render and inspect

Prepare the [OVRTX environment](../../../README.md#render-a-demo) and use
a new output directory for each recording. The default camera looks down
at the tray and matches the hardware crop. Use `--camera side` for a closer
view of the lift, or `--camera film` for a photographic view across the
counter with depth of field.

```bash
out=../LitchiHarness/output/scoop-ice-cream-hardware
uv run --locked litchisim demo render scoop-ice-cream-hardware \
  --hardness 1.5 --out "$out/firm" --python .venv-ovrtx/bin/python
uv run --locked litchisim demo render scoop-ice-cream-hardware \
  --capture "$out/firm/capture" --camera side --out "$out/firm-side" \
  --python .venv-ovrtx/bin/python
```

The default scene renders on an ice-cream freezer counter. [counter.py](counter.py)
adds the worktop, display tubs, wall, lamps and arm plinths, and
[textures.py](textures.py) writes their maps into `textures/` beside the exported
stage. These are visual only and stay clear of the moving parts. The stage and
its light layer use paths relative to that folder, so move the folder as a whole.
The FR3 preset keeps its pedestal scene, and the `render.ice_cream` values in the
config now style only that preset.

Use `--spp 1024` for a final film. At low sample counts the denoiser smears the
fine grain of the ice cream; the default of 32 is enough for a quick look.

The first command records the simulation and renders `render/demo.mp4`.
The second reuses those exact states. Changing hardness requires a fresh
recording. Each capture stores the input config, native particles and poses,
`trace.json` with samples at 15 Hz, and `audit.json` with the effective
material values in Pa and the checks. A complete run checks finite forces and
particle positions, fixed particle masses, the pan floor, tool tracking,
contact and lifted mass. Short `--duration` runs can end before contact or lift.

### Spoon reaction

`reaction.csv` records the world-frame force of the ice cream on the scoop at
the end of each native substep (720 Hz in both presets). The three components
in newtons come from the summed scoop contact impulse divided by the substep
duration. They exclude the scoop's weight and robot inertia.

- `peak_reaction_N` uses every substep. `sampled_peak_reaction_N` preserves
  the old peak over the `reaction_N` values in the frame trace.
- `reaction_50ms_N` is the magnitude of the mean force vector over the last
  50 ms, rounded to the nearest substep. `peak_reaction_50ms_N` slides that
  window one substep at a time. A shorter history uses all available substeps.

Compare forces at matching solver settings. The time step, grid spacing and
iteration budget all affect the result. The simulation has no load-cell calibration.

### Lifted mass

`in_bowl_g` counts material inside the bowl profile up to 23 mm above its rim.
`above_rim_g` counts all particles more than 5 mm above the **tray** rim.
`carried_g` estimates the lifted spoonful by keeping only groups of those
particles connected to material in the bowl. Neighbours within two initial
particle spacings are connected. This includes a tall mound and excludes
detached fragments. The estimate covers only the part above the tray cutoff.

The lift and cup checks use `carried_g`. The audit reports the peak during
the lift as `lifted_spoonful_g`, the final carried mass as `final_spoonful_g`
and the final bowl-only measurement as `final_in_bowl_g`.

## Model and limits

- `litchisim.engine.backend.newton_mpm` integrates one implicit MPM volume.
  `scoop_ice_cream.physics.IceCreamMPM` supplies the frozen material and its
  plastic hardening and softening. The default bed starts with shallow tracks.
  All subsequent deformation, separation and transport come from the particles.
- In the default scene, `litchisim.engine.robot.panda` provides joint limits and forward kinematics.
  [ServingArms](motion.py) loads the arm meshes from the same URDF. The spoon and tray are
  prescribed colliders. The grippers and receiving cup are visual geometry.
  Contact forces do not change the prescribed motion.
- The scene prepares the spoon transforms and velocities with
  `scoop_ice_cream.physics.CupAndSpoon` at setup. The boundary samples and
  MPM state live on CUDA during stepping. The scene reads back observations
  for display, recording and verification.
- [surface.py](surface.py) reconstructs the displayed ice cream from the recorded
  particles on a 0.6 mm grid. It smooths the 2.4 mm particle layers, draws single
  loose particles as grains and closes gaps up to 6 mm wide, under two solver cells.
  While the spoon lifts out, this hides its tip for about 0.2 s longer than the bare
  particles would. Crystals, pores and fine grain are texture and small relief, not
  simulated detail.
  The FR3 preset uses the paper cup demo's reconstruction. Neither affects the
  simulation or its checks.

## Solver scope

The [physics adapter](physics.py) uses Newton MPM's native material and contact
model. The tray, scoop and robot change the boundaries and loading. They introduce
no additional material update.
