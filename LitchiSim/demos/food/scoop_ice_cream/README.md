# Scoop ice cream

A dual-FR3 workcell scoops fresh vanilla soft serve from a paper cup. The
right Sharpa Wave holds a steel spoon. It enters the spiral at an angle,
sweeps across the cup, levels the bowl and lifts a portion. The spoon and
cup are kinematic boundaries. One implicit MPM volume supplies the motion
of the whole serving, including its separation from the cup.

## Run and render

Use the [OVRTX setup](../../../README.md#render-a-demo) with a separate
worker environment. Choose a fresh output directory.

```bash
uv run --locked litchisim demo assets scoop-ice-cream --fetch
uv run --locked litchisim run scoop-ice-cream --headless
uv run --locked litchisim demo render scoop-ice-cream --out outputs/scoop-review \
  --python .venv-ovrtx/bin/python --samples 24 --width 1280 --height 720
```

The renderer writes the particle and joint traces in `native_states.npz`,
the sampled reaction in `spoon_force.npy`, the effective configuration and
`capture.json`, a time-sampled USD stage and `render/demo.mp4`.
Use `--capture-only` for the simulation or `--render-only` for a saved
capture. `--camera overview` shows the workcell and both arms.
`python -m demos.food.scoop_ice_cream.tools.design_motion --out OUT`
checks reach, clearances and tracking separately from material contact.

## Material and contact

The [configuration](../../../configs/scoop_ice_cream.yaml) uses the same
constant material parameters as [the soft-serve dispenser](../dispense_soft_serve/README.md#material-sources-and-limits).
The density is 785 kg/m³, Young's modulus 116 kPa and Poisson ratio 0.445.
The deviatoric yield threshold is 2.83 kPa, with a 100 kPa pressure cap,
2 kPa tensile cutoff and viscosity 280 Pa·s. The fresh serving has zero
internal friction and no frozen-network hardening or brittle softening.
The original frozen-material options remain available to the
[tray demo](../scoop_ice_cream_hardware/README.md).

The initial fill and tapering spiral are sampled together on a jittered
1 mm lattice. This scene begins with the cup already filled. It shares the
dispenser's MPM material and appearance without simulating the valve,
extrusion or thermal history. Newton's implicit MPM advances the complete
volume at 480 Hz using a 1.6 mm grid and GIMP integration. The cup wall is
thickened to 1.8 mm for contact resolution. The board is represented by a
box at the cutting-board surface. The spoon and cup use friction 0.15 and
0.4 respectively, with no imposed adhesion. The contact checks and visual
geometry share the same definitions of the rolled rim and spoon profile.

`CupAndSpoon` prepares the kinematic boundaries and their velocities at
setup, following the same prescribed-motion approach as the tray. The
trajectory stays on CUDA during stepping. The robot is the shared
`DualWaveKinematics` carrier with the official left and right Sharpa Wave.
The spoon follows smoothed joint-space FK fitted to the approach and lift
keys. The visible arm is solved at each frame to close the calibrated
whole-hand grip on that tool pose. Contact does not feed back into the
arm torques or the fixed cup. The idle hand is clear of the serving.

## Solver scope

The [material setup](physics.py) uses Newton MPM's built-in hardening and softening
parameters. The scoop geometry and motion define the boundaries. The default uses
the native material update.

## Checks and limits

The capture records a force sample every 25 ms. The solver checks for
nonfinite states on the device at native substeps. Frame audits test
particle centers against the steel shell, cup wall and rolled rim.
Particles can travel over a centimetre between video frames, so the
capture reports ambiguous 24 Hz exits as `cup_frame_unresolved` and
tracks each particle at 480 Hz. Both samples bracketing an outward
crossing of the lip's major radius must clear the top of the bead.
Re-entry clears this crossing history. Any below-rim exit past the
configured wall tolerance without a confirmed crossing remains flagged
in `cup_escaped` for the rest of the run.

A full headless episode requires at least 3 g within the bowl outline
and cap after lifting. The 22 mm cap above the bowl includes a heaped portion.
GPU MPM can differ slightly across runs.

The contact normal neighborhood is limited to one eighth of the thinnest
wall before Newton 1.7 compiles its collision kernels. This is a process-wide
setting. Run the scene in its own process. The observed surface is an
isosurface of native particles, with texture relief anchored to their
rest positions. Replay checks for particle penetration before constraining
the smoothed surface against the steel. The motion of a portion always
comes from the simulation. The material is an approximation with no
melting, air-cell dynamics or ice-crystal evolution.

## Assets

The tracked café set uses Poly Haven CC0 textures and HDRI
(`data/runtime/sets/home_rooms/SOURCES.md`). The cup wrap is procedural.
The cutting board, FR3 and Sharpa Wave are shared workcell assets.
`python -m demos.food.scoop_ice_cream.tools.build_set` rebuilds the café set.
