# Dispense soft serve

The right Sharpa Wave presses a spring-return draw lever while the left hand
catches the soft serve in a paper cup. Four shrinking circles lay stacked rings;
a pause, straight pull-down and slow presentation let the tail neck off.

[Watch the approved video](../../../media/demos/dispense-soft-serve.mp4)

[![Dispense soft serve](../../../media/demos/dispense-soft-serve.gif)](../../../media/demos/dispense-soft-serve.mp4)

## Reproduce

Run from the `LitchiSim/` directory on an NVIDIA RTX GPU, with Git LFS and ffmpeg available:

```bash
uv sync --locked
uv run --locked litchisim demo assets dispense-soft-serve --fetch
uv run --locked litchisim run dispense-soft-serve --headless
export UV_PROJECT_ENVIRONMENT=.venv-ovrtx
uv sync --locked --group ovrtx --python 3.12
uv run --locked --group ovrtx --python 3.12 litchisim demo render dispense-soft-serve \
  --out outputs/dispense_soft_serve/example
```

The asset-fetch command in this CLI is `demo assets NAME --fetch`. The OVRTX
extra is the `ovrtx` dependency group; see the repository's rendering setup.
Use a new output directory. The render command captures native states, authors
USD, and writes `render/demo.mp4`: 1920x1080, 30 fps, 495 frames cut between the
cameras of `render.cut`, graded H.264 at CRF 16. No separate encoder is needed.
`--capture-only` and `--render-only` split this same workflow; `--duration`
allows a bounded capture. Replay reads physics from the capture's config and
appearance from the current config, without advancing the solver.

Capture includes `particles.npy`, `native_states.npz`, `lever.npy`, `config.yaml`,
`capture.json` and source hashes. Audit it with:

```bash
uv run --locked python -m demos.food.dispense_soft_serve.tools.check outputs/dispense_soft_serve/example
```

Run this audit on a full capture through release and the final hold. It checks
the shared Bingham law and writes `checks.json` and `motion_checks.json` from
native particles, lever forces and recorded poses. A failed delivery limit
produces a nonzero exit code and an entry in `failed_checks`. Final coil height
is reported for visual comparison.
`python -m demos.food.dispense_soft_serve.tools.design_grips` regenerates
`robot.left_hand.q` and `tcp_cup` from the config's `grip_design` inputs and the
official collision meshes. Source mount calibration and grip transforms retain
their precision to preserve the contact trajectory; the simulation rate is
stored as exactly 240 Hz rather than a rounded timestep.

## Solver scope

- `litchisim.engine.backend.newton_mpm.NewtonMPMSolver` owns the serve's
  integration and constitutive law: 1 mm particles, a 2 mm grid, 480 Hz native
  substeps. The demo's `Machine` composes cap, inlet face, cup, left-hand convex
  hulls and tray through `MPMModelExtension`; `SoftServeMPM.emit_volume` samples
  the preallocated particles. It does not duplicate the solver.
- [Flow calibration](physics.py) inverts the shared Buckingham–Reiner law
  [`bingham_tube_flow`](../../../src/litchisim/engine/backend/custom/hydraulics.py)
  for the pressure needed to reach a target flow. The inversion and forward
  flow calculation count as a single tube-flow relation. `FlowLaw` adds
  the drops through the uncovered valve port, throat and area-equivalent
  star cap. The rated 20 g/s draw sets pressure
  to 48.545 kPa. The lever's rack travels 34 mm at its 37-degree lower stop.
- `LeverSim` follows the native MuJoCo spring/joint/stop pattern of
  `refill_a_soap_bottle`: a 0.35 N m/rad return spring preloaded 50 degrees,
  gravity, joint damping, gate friction and right-hand contact. Official hand
  solids receive FK poses and velocities; no prescribed force moves the lever.
- The cup follows the left hand with axial stick friction capped at
  `mu*N = 0.6*10 = 6 N`. Cup weight, inertia and the native MPM contact reaction
  load the grip; exceeding the cap permits slip. The 2.2 mm collision/visual
  shell exceeds one grid cell; the physical paper thickness is about 0.5 mm.
- `courier_bag.tools.previz_robot.DualWaveKinematics` supplies the official
  dual FR3 and left/right Wave workcell. Public arm coordinates, hand geometry
  poses and collision solids support posture IK and contacts. The cup uses the
  solved FK, with joint samples smoothed and spline-interpolated.
- Rendering reuses `litchisim.render.ovrtx.stage.render_usd` with an environment
  layer, and only displays the recorded states.

The inlet activates a star-shaped particle layer only after the integrated
valve flow supplies its volume and the preceding layer clears the inlet.
The fixed inlet face has surface velocity Q/A, corrected for undelivered volume,
and stops when the gate closes. Initial material fills the cap. Cold-steel
adhesion of 3 kPa retains a stub when the 2 kPa tensile strength is exceeded.
Serve forces are gravity, native elastic/plastic/viscous stresses, inlet push,
and cap, cup, hand, tray and counter contact. There are no material pins.

## Picture

The film replays the recorded states; only the display differs from the simulation:

- `serve_surface.py` draws the 1 mm particles as a smooth surface: anisotropic
  kernels (Yu and Turk 2013) on a 0.5 mm grid, with a fine relief. Crumbs under
  2.5 mm are left out and gaps under 2 mm are closed.
- `appearance.py` models the freezer, lever and paper cup. The star cap, tray top,
  cup walls and lever keep their simulated dimensions; the rest has no collision.
- `shop.py` is the set and its light, modelled only where the cameras see it. No
  part of it is simulated.
- `materials.py` and `textures.py` hold the surfaces and their procedural maps;
  `robot_look.py` splits the robot by moulding and smooths its shading normals.
- `render_ovrtx.py` path traces each frame on its own, without light caches or
  temporal denoising, then adds contrast, halation, lens falloff and grain.

## CUDA execution and checks

[LeverBatch](online.py) advances the real spring hinge and collision
solids at 2 kHz. Its per-world CUDA inputs are extra hand velocity
`actions` in m/s, `pressure` in Pa and reservoir `capacity` in m³.
Pressure loads the sliding gate through its existing dry friction
constraint. Each step inverts the Bingham relation for the three
sections at the measured opening and integrates the common flux.
The inlet consumes that integral on its own 480 Hz clock, including
the partial last lever interval. A change to pressure or hand velocity
can affect the next step. The hinge trace in `lever.npy` is recorded
for diagnostics and rendering.

The kinematic hands use the original FK trajectories. Capsule-to-mesh
contact in MuJoCo Warp admits at most one contact per pair. Contact loads
and angles can differ from the double-precision MuJoCo reference.
Use `reset(mask)` on a standalone batch to reset selected worlds with
a CUDA bool mask. Controls persist until the caller writes new inputs.
`python -m benchmarks.check_online_flow soft-serve --num-envs 4 --perturb --steps 0`
checks normal operation, zero pressure, missed contact and a small supply.
The batched controller covers hand, lever and nozzle flow. The full
particle scene couples a single lever to a single cap and cup.

`device.Inlet` integrates grip slip from the live cup reaction. The original random stream supplies stamps relative
to the current nozzle layer. Emission uses the actual dose and the
position of the preceding layer. Activation updates both Newton masks
and the material volume in place. This path requires identical masses,
radii and a uniform material without collider or proxy particles.
The native material cache layout is checked by
`python -m benchmarks.check_serve`, which also covers the valve law,
sliding friction and native MPM steps. Sparse grid and finite-state errors
are accumulated and checked at observation and verification boundaries.
Run the complete capture and delivery audit above for task acceptance.
One inlet sweep does not measure the full particle simulation.

## Material sources and limits

Density 785 kg/m3 assumes a 1.10 g/cm3 mix and 40 percent overrun. The Bingham
chord over 1-30 /s uses K = 2320 Pa s^n and n = 0.442 from a search excerpt of
[Martin et al. (2008), Applied Rheology 18:12913](https://doi.org/10.1515/arh-2008-0002):
shear yield 2 kPa and viscosity 280 Pa s. The excerpt's test temperature is
unverified. Newton's deviatoric yield is 2830 Pa. Shear modulus 40 kPa is an
estimate; bulk modulus 350 kPa follows isothermal compression of 29 percent air
(E = 116 kPa, Poisson ratio 0.445). Tensile strength, steel adhesion, steel/paper
friction (0.15/0.4), grip friction and lever spring/friction are estimates.
The 20 g/s draw lies within Taylor C606/C708/C712/C713/C722/C723 operator manuals'
5-7.5 oz per 10 s range; the cabinet is sized after a C706-class freezer.

The barrel is a reduced steady flow law: no wall slip, dasher, inertia or thermal
state. Serve properties stay constant; no melting or crystal/air microstructure
is resolved. The robot and contact boundaries are kinematic; only axial grip
slip is modeled. The surface is an observation of particles, not physics.
GPU MPM is not bit-reproducible. The accepted coil is about 37 mm above the rim,
below the original 40-60 mm target; the tip is peaked rather than a distinct curl.

## Assets

Machine, cup, lever, shop and their maps are procedural, unbranded artwork. Wood,
plaster and the HDRI outside the windows are Poly Haven CC0 (see
`data/runtime/sets/home_rooms/SOURCES.md`). FR3 and Sharpa
Wave use the shared workcell assets and their existing source/license records;
the official right hand adapter uses Sharpa revision 6eea427. All runtime payloads
are declared by the demo's entry in `data/asset_manifest.json` and fetched through
the CLI. No external run-host files are needed.

## CUDA training batch

[TrainingBatch](training.py) isolates the draw and catch with the cup
already in hand. The default robot, capture and native delivery audit
remain separate. The batch uses the original Newton hinge and pressure
dependent gate friction at 2 kHz. A rate-limited compliant pad contacts
the upper support point of the rotating ellipsoidal lever knob. The
resulting hinge angle sets rack travel. The same [three-section
inversion](online.py) integrates the valve flux from a finite supply
of 230 mL. The pad commands a position and cannot pull the lever back.

Instantiate `TrainingBatch(num_envs, device, seed=0)` on CUDA and call
`reset(None)` initially. A CUDA boolean vector selects worlds for reset.
Seeded initial cup offsets repeat on reset. Each `step(actions)` advances
80 ms. CUDA float32 actions in [-1, 1] command vertical pad displacement
(15 mm clearance to 65 mm down, zero at first contact), hand velocity
along x, y and z (100 mm/s on each axis), and grip normal force (0–10 N).
`nominal_actions()` circles the cup in response to measured flow integral,
lowers it with the growing surface and releases the pad.

The [material model](../../../src/litchisim/engine/backend/custom/extrusion_batch.py)
uses the area-equivalent cap outlet as the inlet to the exterior domain.
Every 10 ms the added volume becomes nine equal-volume samples with axial
velocity from the measured flux. Gravity advances them until they hit a
surface or miss the cup. A 12 by 12 grid of 6 mm cells resolves the tapered
inner shell, fill height and rim. Gravity and compression by the die drive
conservative Bingham spreading above yield. Material crossing the open rim
is lost. Each impact transfers vertical momentum. Load, cup and fill weight
and commanded acceleration determine the required grip force. A Coulomb
limit allows axial slip, which changes the next contact geometry. The
hydraulic integral and inventories use float64. Tool motion and stresses
use float32. This reduction omits star flutes, cap prefill, strand tension,
overhangs, individual fingers and tumbling after loss of grip.

`observe()` returns one 32-value float32 row per world. Columns 0–6 give
pressure, remaining supply, angle, angular velocity, pad travel, normal
force and flow. Columns 7–19 give dose, retained, airborne and lost volume,
support load, peak height, clearance, centroid and four quadrant totals.
Columns 20–31 give cup x, y, distance below the nozzle, velocity, slip,
required load, grip capacity, two spread measures and die load. Quantities
use task scales, with 210 mL as the dose scale.

The return tuple contains float32 reward and boolean success and failure
vectors. Reward measures changes in retained dose, quadrant coverage,
alignment, clearance, closure, lost material and grip slip. Success requires
over 189 mL and at most 231 mL captured with under 4.2 mL lost, over
16.8 mL per quadrant, material above the rim, no ongoing draw, negligible
airborne volume, a released lever near rest, more than 25 mm clearance
and a supported cup. Spill over 10.5 mL, slip of at least 2 mm, excess
volume or invalid physics fails. The caller handles the 150-step timeout
and all resets. Release the batch with `close()`.

Run the following checks from the project root with CUDA, Warp, Newton and
Torch installed. The first checks selective recovery, independent controls,
a scalar pressure comparison and failed deliveries. The second times
complete episodes with variable inputs and checks the final inventory.

```bash
python -m benchmarks.check_extrusion_training dispense-soft-serve
python -m benchmarks.check_extrusion_training dispense-soft-serve --num-envs 4096
```
