# Mopping

The [surface film backend](../../../src/litchisim/engine/backend/custom/surface_film.py) transports shallow water and pigment on a horizontal grid and transfers them to a moving finite-capacity porous pad. Puddle placement, friction calibration, textures and cleaning measurements belong to this demo.

A torque-controlled Panda moves a swivelling mop through a spill in a
tiled passage beside a living room. Measured contact loads drive liquid
and pigment uptake into a finite-capacity cloth. The floor gets cleaner
while the cloth gets dirty. Renderer opacity follows the solved depth.

## Run and render

From the `LitchiSim/` directory, fetch the attributed Panda assets and run:

```bash
uv run --locked litchisim demo assets mopping --fetch
uv run --locked litchisim run mopping --headless
```

The default simulation uses CUDA. Increase the number of robots with
`--set sim.num_envs=4096` and select a GPU with `--set device=cuda:0`.
The legacy `film.batch_device` override selects the entire simulation.

[MuJoCo Warp](../../../src/litchisim/engine/backend/cuda_mj.py) integrates
float32 robot dynamics. [GPU control and coupling](gpu.py) sample the
float64 [Warp surface film](../../../src/litchisim/engine/backend/custom/surface_film_batch.py)
for wet friction and return measured loads and slip to the cloth every
step. Only the reference motion is precomputed. The visible robot and
trace are sampled at observation boundaries. The [benchmark guide](../../../benchmarks/README.md)
distinguishes full robot steps from replay of recorded pad inputs.

Record a complete native episode once from the repository root. In an
environment with the OVRTX group installed, run the following commands.

```bash
litchisim demo render mopping --out runs/mopping_take --capture-only
litchisim demo render mopping --out runs/mopping_take --render-only \
  --render-out runs/mopping_release
```

The default film is `runs/mopping_release/film/mopping.mp4`. It shows every
native observation once at 25 fps. Both the one-step and capture-only
commands record `room` and `closeup` at 960 × 720 by default. Only
`ReleaseCamera` defaults to 1920 × 1080. Explicit width and height
override those defaults. Replaying `--view both` preserves the two
cameras and the resolution saved with the take. The module entry point
`python -m demos.household.mopping.render_ovrtx` accepts the same options.

Use a fresh render directory for a changed look. For a still review, append
`--frames 0 155 840 --width 960 --height 540` to the replay command. For
long renders, `--range 0 99` and subsequent inclusive ranges in the same
render directory reuse the full film stage and maps. Each range writes
its own indexed PNGs under `film_START_END/rgb`. Include two preceding
frames when restarting the renderer and discard the overlap on assembly.

The OVRTX replay packs up to 156 native texture samples into each page.
Keeping each range within one page avoids per-frame image loads. The UV
coordinates select each tile at the original time code. Padding isolates
adjacent tiles without resizing the recorded maps.

The film shades the saved depth and pigment arrays on the existing liquid
quad. Its coverage, tint, gloss and slope vary with the measured fields.
The local pad weave carries the colour change of the saved pad texture
cells. The camera cuts, return wall, shelves, and material overrides live
only in the replay. The default asset fetch is sufficient. If the optional
home rooms set is already installed, its veneer and plaster replace
the procedural versions. The garden panorama also requires OpenCV.
Without OpenCV the window uses the procedural garden. See [material sources](SOURCE.md).

The configured defaults use 256 samples per pixel and spatial OptiX denoising,
with the native light and radiance caches disabled. Rebuilding these caches
while the tool and stain textures change can make static surroundings flicker.
Inspect consecutive frames in static furniture and wall regions as well as the
moving tool: a converged low-sample still does not establish stable animation.
`--temporal-denoise` enables temporal OptiX for comparison;
`--path-tracing-caches` restores the native caches, and `--no-denoise`
disables denoising. Changing these render settings reuses the recorded physics
and measured stain textures.
Show the playable video to the developer after each completed iteration.
Add or replace a LitchiSim README showcase only after explicit approval of that
preview, preserving the [naming and gallery rules](../../../AGENTS.md#demo-review-and-presentation).

## Physical model

The seven arm joints receive bounded torques that track a continuous,
joint-limit-checked inverse-kinematics reference. The robot base is fixed.
The shaft uses an ideal rigid grip; two passive head hinges let the mop
settle onto the floor. Ninety-six soft contact probes resolve the normal
loads used by the field model. Wetness changes their native friction.
Each integrator substep samples the contact forces that produced the
motion. The solver averages these over the film timestep, reconstructs
bilinear pressure between probe centers and integrates it over each cloth
cell. Constant edge extension preserves the total normal force. This
differs from assigning a point sample to its whole cell. The nonlinear
uptake law can produce different residual stains even with similar poses.
The film computes entrainment, pressure response and initial saturation
once per pad element on CUDA. All overlapping floor cells share those
values until the capacity check finishes. The final update accumulates
conserved totals while applying the uptake. Dry cells can still receive
incoming liquid. No minimum film depth is imposed.
Contact order and float32 rigid dynamics can also vary across repeated
episodes. Check the full batch against the configured cleaning target.
Runtime stepping never resets robot or tool positions or velocities.
The Warp model disables native and multi-contact CCD to support the
box-mesh margins. The explicit sphere-plane pad contacts remain in use.

A depth-averaged viscous surface film transports water volume and pigment
mass with gravity-driven lubrication flux and contact-driven entrainment.
A common donor limiter keeps the finite-volume update positive. Closed
domain boundaries exchange neither water nor pigment. Actual head pose,
slip and per-cell normal pressure determine uptake; each cloth cell has a
finite water capacity. Every amount removed from the floor is added to
the cloth with its pigment. A saturated cloth cannot absorb more.

The room, furniture and mop are task-authored geometry. Static furniture
collision envelopes stay outside the cleaning workspace. OVRTX replays
the saved native state and measured texture sequence without advancing
physics or erasing stains on a schedule.

## Solver scope

The
[film and pad model](../../../src/litchisim/engine/backend/custom/surface_film_batch.py)
predicts liquid and pigment transfer from surface depth, pad capacity, loads and
slip. Check total water and pigment across the grid and pad under prescribed motion.
A caller that uses only the shared face flux gets credit for that flux alone.

## Verification and scope

Field tests cover no-contact causality, saturation, pressure response,
water/pigment conservation and positivity under large transport steps.
Native checks cover contact, joint margins, tracking and penetration;
a complete default episode must remove at least the configured fraction
of pigment while loading the cloth. `task.contact_enabled: false` lifts
the mop clear; `task.absorption_enabled: false` disables uptake while
retaining transport. Both are useful causal controls.

This is a thin viscous film and porous-uptake approximation. It does not
resolve three-dimensional splashing, surface-tension curvature, individual
textile fibres, cloth deformation, wringing or redeposition. Material and
uptake parameters are illustrative. The film changes native wet friction;
no resolved hydrodynamic reaction wrench acts on the mop. See [sources](SOURCE.md).
