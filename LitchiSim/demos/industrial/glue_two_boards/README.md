# Glue two boards

A dual FR3 + Sharpa Wave cell edge-glues two pine boards. Board A stands edge-up in a Moxon vise. The right hand
holds a PVA squeeze bottle and runs a continuous bead along A's top edge. The left thumb and index finger pinch
board B by its upper edge, lift it off a loading shelf, carry it upright above the bead, lower it vertically onto
the joint and press lightly. The vise then opens. The same fingers lift the upper board and hold it while the
uncured joint carries the lower board. Newton implicit MPM resolves free glue. A strip model exchanges
liquid with the wet joint and the exposed edges of the lower pine board.

The [gallery recording](#known-limitations) predates the correction to wet-film support during pressing.

[![Glue two boards](../../../media/demos/glue-two-boards.gif)](../../../media/demos/glue-two-boards.mp4)

## CUDA execution

[device_transfer.py](device_transfer.py) integrates the prescribed squeeze
pressure into discrete layers with the shared nozzle resistance. The live
tip pose, velocity and direction determine the emitted state. The CUDA
reservoir selects particles in ascending slot order within each surface
or edge bin and retires them in both MPM states. Recording packs live
positions in slot order. [device_exchange.py](device_exchange.py)
keeps per-strip liquid, both wet edges, discharge remainders and outlet
particle serials on the MPM device. It uses the actual moving face
overlap and integrated flux. [device_coupling.py](device_coupling.py)
shares the live counts and poses with the sparse Newton MPM solve on
the same device. The Bingham glue has a fixed Young's modulus of 1e15 Pa, above Newton's
elasticity cutoff. Disabling the unused compliance system avoids a host flag read on every step.
Newton refreshes the transfer and material masks, active volume and maximum density on the GPU
when particles enter or leave the reservoir. The film can temporarily absorb the last particle.
An empty reservoir transmits zero load, and later outflow or a new
slab can reactivate the liquid. The code rejects negative active counts,
double retirement and capacity overflow.

[device_film.py](device_film.py) evaluates each 1 mm strip using 12-point
Gauss quadrature in double precision. It sums pressure, shear and
capillary traction in strip order. During pressing it also solves the
six-dimensional implicit impulse on CUDA. The flux uses the resulting
velocity. When the vise releases, [device_lift.py](device_lift.py)
solves for the relative twist of the free bodies on CUDA. It inverts
the joint mobility `J inv(M) J^T`, solves the regularized Bingham
opening load by a damped Newton iteration, and applies the impulse
to both free joints including the lower board's moment arm. The
residual check uses all twelve world-space components.

[device_rigid.py](device_rigid.py) uses MuJoCo Warp for the articulated
hands and boards. [device_motion.py](device_motion.py) uses the shared
FR3 device kinematics and a bounded least-squares update to track
the moving board. During pressing, the rigid contact solve uses the previous
strip reaction to estimate support under the fingers. The film solver removes
this predicted impulse before applying the new one, including when the wet
contact opens. Hand load, servo targets, jaw positions, face queries
and film impulses remain on CUDA between observations. Before each MPM
solve, remove the preceding reaction from the incoming rigid velocities.
Feed the measured impulse back to the rigid solve and correct collider
velocities before projecting the particles.

The complete scene is single-world. Setup prepares the nominal paths,
initial poses and both lift models before the press starts. A zero inverse
mass holds the lower board fixed in the fluid solve until release. The
release transfers joint positions, velocities and feedback directly on
CUDA to the wet and dry models. The wet path also enables the lower
board's mass and inertia and retains the particle and film ledger.
The dry control receives no liquid impulse.
The recorder reads positions, liquid counts, loads and diagnostics once
per frame. Keep these operations separate from the interleaved physics
steps when checking for transfers.

Run `python -m benchmarks.check_glue_link --output RUN_DIR/coupling.json`
to check moving faces, empty and refilled reservoirs, two-way force
feedback and the lift transition. The multi-world part times left-arm
IK with distinct targets. Run the complete demo to check delivery,
the joint and the wet and dry lifts.

Run `python -m benchmarks.check_reynolds --output outputs/glue_two_boards/strips.json`
to compare with the offline NumPy reference. Batch measurements cover
independent wet pressure and shear responses, the implicit press impulse
and outgoing flux. They exclude MPM, rigid contacts and the lift.

Run `python -m benchmarks.check_wet_lift --output outputs/glue_two_boards/opening.json`
to compare with the original twelve-dimensional system and check linear
and angular momentum, boundary flux and world isolation. It times
independent opening impulses with prescribed boundary states.

Run `python -m benchmarks.check_glue_exchange --output outputs/glue_two_boards/ledger.json`
to check particle discharge against stationary and moving faces and
measure the volume balance at prescribed per-strip admissions. The
timed section excludes particle classification and MPM integration.

Run `python -m benchmarks.check_glue --output outputs/glue_two_boards/inlet.json`
with an existing output directory for reservoir checks and pressure
histories up to 4096 independent inlets. This measures only the inlet.
Use the complete shot for delivered volume, film and lower-board lift.
Check `wet_joint_unmet` for the individual wet-joint criteria.

The last second of pressing is averaged over rigid substeps. `final_hand_force_z_mean_N` measures
the hand on board B in world coordinates (negative means pressing down). `final_film_force_z_mean_N`
measures the strip reaction on that board. `final_pinch_normal_mean_N` sums the compressive contact
normals across the fingers. The legacy `final_press_mean_N` samples this pinch at frame ends.
`downward_grip_integrated_s` counts rigid steps with more than 80% of normal load on the top
25 mm and more than 0.1 N of downward force. Both this measurement and the
frame-end estimate `downward_grip_duration_s` must reach three seconds.

## Reproduce

From the `LitchiSim/` directory, with the locked Newton/Warp environment, the OVRTX group and an RTX GPU:

```bash
uv sync --locked --group ovrtx --python 3.12
uv run --locked litchisim demo assets glue-two-boards --fetch
# the full 18.84 s shot from t = 0 (471 frames)
# writes record.npz, simulation.json and config.yaml
uv run --locked --group ovrtx --python 3.12 litchisim run glue-two-boards --headless \
    --set output.dir=outputs/glue_two_boards/latest
# render that record: outputs/glue_two_boards/look/glue-two-boards.mp4 (1920 x 1080, 25 fps)
uv run --locked --group ovrtx --python 3.12 litchisim demo render glue-two-boards \
    --out outputs/glue_two_boards/look --record outputs/glue_two_boards/latest
```

The default film frames the nozzle, pressed joint and lift in the workshop. To replay the original camera
positions, add `--config outputs/glue_two_boards/latest/config.yaml` to the render command. Each render
builds its pine, cap and paint maps in the new output directory and shares them across chunks.
The boards use longitudinal grain along local Y and crosscut grain only on the two short ends.

Without `--record`, `demo render` first runs the same simulation into `<out>/sim`. Render options: `--still FRAME`
(one frame to `still.png`), `--frames A:B`, `--step N` (previews), `--samples`, `--width`, `--no-render` (USD stage
only). `--duration SECONDS` on `litchisim run` gives a bounded smoke run; `--duration 2` (about 4 minutes) covers
the settle, the approach and the first 0.65 s of the bead.

`verify` fails the run on numerical or robot problems: joint margin, board penetration, arm speed, nozzle tracking,
inflow volume, the MPM/film volume ledger, glue inside the wood, and at the end board alignment, squeeze-out,
film overpacking and sub-grid wood intrusion at the end of pressing. A completed press also requires
the wet-joint gap and side coverage limits, a balanced ridge on each face and at least three seconds of
downward grip on the upper edge. Missing criteria appear under `wet_joint_unmet` in `simulation.json`
and cause a nonzero exit. Short previews that stop before the press ends omit this check.

## Solver scope

The [squeeze film](device_film.py) predicts pressure, traction and flux from the
gap, relative velocity, material and liquid volume. A prescribed closing motion
checks resisting force and volume balance. The linear solve and the
[two-board impulse](device_lift.py) are stages of this film response. The
[nozzle schedule](device_transfer.py) uses a local threshold and shared tube
resistance.

## Implementation

| File | Role |
| --- | --- |
| [`scene.py`](scene.py) | `build(cfg) -> DemoSetup`: preroll, the right-arm path, the MPM/film coupling, per-frame record, checks |
| [`cell.py`](cell.py) | MuJoCo cell on the shared robot, PD control with feed-forward, film impulse after each rigid step |
| [`motion.py`](motion.py) | Left arm: pinch pickup, edge servo while lowering, admittance press |
| [`glue.py`](glue.py) | Newton `SolverImplicitMPM` glue, nozzle inflow, two-way collider wrench on board B |
| [`film.py`](film.py) | Task-local Reynolds squeeze film and its volume exchange with MPM |
| [`lift.py`](lift.py) | Vise release, free-body wet pull and matched dry control |
| [`diagnostics.py`](diagnostics.py) | Wet-joint geometry metrics on the final frame (void, wet gap, squeeze-out per face) |
| [`render_ovrtx.py`](render_ovrtx.py) | OVRTX replay of `record.npz` |
| [`tools/`](tools/) | Asset download (`fetch_assets.py`), derived textures and label (`build_labels.py`), workshop layer (`build_set.py`) |

Reused: `engine.runner` (lifecycle and CLI); `engine.robot.dynamic_dual_sharpa` (robot assembly, actuators, IK
adapter, hand presets); `courier_bag.choreography.pinch_geometry`/`pinch_rotation` and
`courier_bag.tools.previz_robot.DualWaveKinematics` (pinch calibration on the collision meshes, visual kinematics);
the held-tool convention of `household/mopping/physics.py`; Newton `SolverImplicitMPM` with its collider coupling;
`engine.backend.custom.hydraulics.tube_resistance` (nozzle); `render.reconstruct.reconstruct_frame` and
`render.ovrtx.stage`. Newton MPM resolves the joint only down to its 0.5 mm grid, and no shared mechanism models a
sub-grid squeeze film, so `film.py` stays beside the demo. The shared reconstruction gained an optional
`grid_origin` argument (world-anchored sampling lattice; the default is unchanged).

### Glue

| Property | Value | Source |
| --- | --- | --- |
| Density | 1100 kg/m3 | [Titebond Original datasheet](https://www.titebond.com/print/product/d4d28015-603f-4dfc-a7d9-f684acc71207) |
| Viscosity | 3.2 Pa s | same datasheet |
| Shear yield stress | 40 Pa | assumption |
| Tensile strength | 30 Pa | assumption (capillary-scale cohesion of a 4 mm bead) |
| Wet adhesion / friction on wood | 300 Pa / 0.5 | assumptions |
| Surface tension / contact angle / contact-angle hysteresis (difference in cosines) | 0.05 N/m / 55 degrees / 0.75 | assumed wetting coefficients for this shot |

Free glue is native viscoplastic MPM (0.5 mm grid, 0.25 mm particle spacing, a 2 ms MPM step every ten 0.2 ms rigid
steps). Newton yields on the Frobenius norm of the deviatoric stress, which is sqrt(2) times the shear stress in
simple shear, so the solver receives sqrt(2) x 40 Pa. The bottle's contents are not simulated: a squeeze
overpressure (40 kPa from 1.35 s to 5.45 s) drives Poiseuille flow through the nozzle (1.25 mm radius, 12 mm
effective length) above the Bingham plug threshold 2 L tau_y / r, and reservoir particles are activated at the
orifice with the velocity Q/A plus the nozzle velocity. Board B is a dynamic MPM collider; the glue's impulses
return to MuJoCo as a wrench every MPM step. No material trajectory is keyframed.

Inside the joint, 1 mm longitudinal strips hold an incompressible liquid volume with a centred wet width. A
parallel strip with atmospheric pressure at both wet edges gives `F = -mu * w^3 * dy * dh/dt / h^3`; the model
integrates the actual tilted gap, adds the rotational pressure moments and the `mu*U/h` Couette shear, and so gives
a passive 6x6 viscous resistance. A wet strip also pulls on the upper board through the slit approximation
`2 gamma cos(theta) / h` integrated over its wetted area. Wood adhesion bounds the traction, and the pressure
fades when the neck becomes as narrow as the gap. Newton's SolverMuJoCo integrates the board after the combined impulse.
The force acts at the wet footprint and can exert torque. The fixed lower board carries the reaction.

Squeezing a full strip transfers its excess volume to the two outlets in proportion to the integrated edge
fluxes. At an exposed lower-board corner this feeds a ridge. A recessed outlet first discharges onto the
ledge as MPM particles. A particle must touch the wood corner or the existing wet ridge to join it.
Each ridge section supports its weight through contact-line pinning and wall shear limited by the lesser
of yield stress and adhesion. A saturated corner releases the excess as free particles under gravity.
The strip model assumes a quarter-round cross section and a contact-line prefactor of one.
The volume ledger includes particles, the joint film, both wet edges and sub-particle remainders.
See [Furmidge's inclined-drop experiments](https://doi.org/10.1016/0095-8522(62)90011-9) and
[capillary bridge measurements](https://doi.org/10.1021/acs.langmuir.3c01150) for the physical mechanisms.

### Robot

The right arm follows a precomputed IK path at 25 Hz: approach, a constant-speed bead 5 mm above the edge
(trapezoidal speed, 0.3 s ramps), lift-off and park. The left hand closes its pinch during a 1 s settle, lifts
board B 70 mm, carries it upright above the joint and lowers it vertically (11 to 13 s). Per frame, a bounded visual
servo moves only the hand reference: it keeps board B's wet bottom edge on the planned path and the board
upright (gains 0.2 and 0.5 per frame, at most 0.4 mm and 0.003 rad per frame); a few degrees of pitch in the pinch
would otherwise move the 45 mm lower edge sideways.

From 13 s the press is an admittance loop about a workcell reference. The same servo keeps the edge on the joint
line and the board upright; the reference is lowered by `press_impedance.offset` (8 mm) over a 1 s ramp, and the
admittance on the measured hand load adjusts it by at most 0.3 mm per frame (at most another 8 mm down)
toward a downward force target of `force_n` = 0.5 N. Left-arm and finger PD gains ramp to ten times the transport gains,
damping by the square root, with every shared actuator torque limit kept; finger references preserve the measured
loaded posture while the grip preload ramps to four times. Joint tracking adds gravity and reference-velocity
feed-forward to the native PD position actuators.

### Wet pull

At 17.4 s the released cell inherits the robot and upper board's joint positions, velocities and actuator
targets. The lower board starts with six free degrees of freedom. The front vise jaw retracts by 32 mm.
The hand increases its pinch preload for the combined payload, requests a 65 mm rise and holds for 0.40 s.
The native MPM solver retains its particles and constitutive state while both board colliders and the jaw move.

The seated film acts on the boards through equal and opposite forces and their moments at the wet footprint.
After release the contact solve includes the previous film reactions on both boards. The film solver
subtracts both predicted impulses and replaces them with the new pair, including when the boards separate.
Opening a connected strip draws liquid inward. Its short-time pull resistance combines Reynolds viscous
dissipation, capillary pressure and the incipient Bingham flow load based on the glue's existing shear
yield stress. A narrow neck loses traction. The assumed 10 kPa suction limit represents air entry, and a
10 µm/s regularization resolves the transition to flow. The model approximates probe tack over this brief
lift. It has no drying law or permanent bond. See the [viscous probe-tack experiments](https://pubmed.ncbi.nlm.nih.gov/15517459/)
and [planar Bingham squeeze-flow analysis](https://www.sciencedirect.com/science/article/abs/pii/S0377025715001433).

The dry control starts at the same seated poses and velocities with empty glue and film. Both trials use
the same robot controller, gravity and vise opening. The lift check measures the displacement of each board,
the lowest point of the lower board above the jaws throughout the hold, the upper grip, the load carried by
the film and any support from rigid contacts. The control must lift the upper board while the lower one
stays on the riser. Find both results under `lift` and `dry_lift` in `simulation.json`.

### Forces

- Board B: gravity (pine 480 kg/m3, 0.156 kg), native MuJoCo contact with friction (wood 0.45; finger pads 1.05,
  `solref 0.002 1`, `solimp 0.95 0.99 0.0001`, about 33 kN/m from a 2 MPa, 50 mm2, 3 mm rubber estimate that is
  not a measured Sharpa property), the MPM glue wrench, viscous resistance and wet-bridge traction.
- Board A is fixed through pressing. After release, gravity, native contacts, the MPM reaction and the wet
  film determine all six degrees of freedom.
- Glue: gravity, viscoplastic stress, adhesion and friction against the wood colliders, the nozzle inflow boundary
  and the film outflow births.
- Robot: torque-limited PD position actuators with feed-forward, contact reactions and the bottle's mass and
  inertia on the right arm (the bottle is a rigid tool fixed to the palm; its finger grasp is not modeled).

### Rendering

The stage replays `record.npz`: the robot's visual meshes posed by the recorded joints, the recorded board and
bottle poses, the glue surface reconstructed per frame from the particles (0.8 mm kernel, 0.2 mm voxels on a fixed
world lattice, Taubin smoothing with a row-normalized unique-edge Laplacian) and the film drawn as its solved
volume in the actual gap. The renderer reconstructs both side ridges from the recorded volume in each strip.
Their tapered sections preserve the recorded volume. Records from before the wet-edge model replay with their
original film and particles.
Each frame has its own immutable surface meshes. The exporter places the film and both side ridges in world
coordinates using that frame's lower-board pose. Free particles use their recorded world coordinates.
Visibility switches halfway between frame times so the correct surface is visible throughout each frame.
The camera cuts to the seam at 12 s and widens on release to show clearance over the vise. The workshop is the render-only layer
`data/runtime/glue_two_boards/workshop.usda`; assets and licences (CC0 Poly Haven maps and HDRI, an authored label
in DejaVu Sans) are listed in [SOURCES.md](../../../data/runtime/glue_two_boards/SOURCES.md).

## Known limitations

- In the original 435-frame gallery run the 95th-percentile gap was 0.389 mm (limit 0.5 mm).
  Of 4.159 mL dispensed, 3.033 mL remained in the two edge ridges, 1.012 mL in the joint film, and
  0.021 mL fell more than 20 mm below the seam. With the original outlet model that last value was 1.685 mL.
  The only unmet acceptance check was downward upper-edge grip, measured for 0.24 s against the 3 s minimum.
  The hand still held the upper board at the end of the press.
- Only the two long edges of the lower board have the wet-ridge model. The free MPM bulk has no surface tension.
- Board B briefly tips by up to about 5 degrees.
- The film uses independent depth-averaged strips with a centred wet footprint, neglecting longitudinal
  pressure flow and inertia. Its opening law approximates the onset of yield between nearly parallel faces.
  Gravity loads both rigid boards, and the fingertips grip the upper board. The sub-grid film has no
  separate rigid-body mass.
- No drying, curing, wood porosity, solvent absorption or bond strength. The bottle wall and reservoir are not
  discretized. Yield stress, tensile strength, adhesion and pad stiffness are assumptions, not measurements.
