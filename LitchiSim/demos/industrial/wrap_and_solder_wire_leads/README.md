# Wrap and solder wire leads

A dual FR3 + Sharpa Wave cell terminates three hookup leads on a terminal block. Black, white and red 22 AWG leads
come out of grommeted holes in a device's grey face plate and run forward past three tinned turret posts. For each
lead the left thumb and index finger pinch the jacket while the right hand's stainless tweezers push the stripped
end round its post and crimp the hook from above. After a camera cut the right hand holds a pencil soldering iron
and the left a stick of SAC305 solder wire: the iron heats each hook, the left hand feeds wire into the junction,
the solder melts, wets the hook and the post and freezes into a bright joint when the iron leaves.

## Reproduce

This single-world **offline reference** uses Newton on the CPU for kinematics and collision, NumPy and SciPy
for contact and motion, and CUDA for the molten solder pool. It has no production GPU or batched solver.
Recording requires explicit opt-in. Replaying an existing record with OVRTX does not run the solver.

From the `LitchiSim/` directory, with the locked Newton/Warp environment, the OVRTX group and an RTX GPU:

```bash
uv sync --locked --group ovrtx --python 3.12
git lfs pull --include="LitchiSim/data/runtime/glue_two_boards/**,LitchiSim/data/runtime/robots/dual_fr3_linker_l20/**,LitchiSim/data/runtime/robots/sharpa_wave_official/**,LitchiSim/data/runtime/sharpa_scissors/**,LitchiSim/data/runtime/sets/home_rooms/**" --exclude=""
# the whole film (wrap shot, cut, solder shot); writes record.npz, simulation.json and config.yaml
uv run --locked --group ovrtx --python 3.12 python -m demos.industrial.wrap_and_solder_wire_leads.run --headless \
    --set sim.offline_reference=true --set output.dir=outputs/wrap_and_solder_wire_leads/latest
# render that record (1920 x 1080, 30 fps): look/wrap-and-solder-wire-leads.mp4, the short cell.mp4 and poster.jpg
uv run --locked --group ovrtx --python 3.12 python -m demos.industrial.wrap_and_solder_wire_leads.render_ovrtx \
    --out outputs/wrap_and_solder_wire_leads/look --record outputs/wrap_and_solder_wire_leads/latest
```

To generate a new recording directly in `<out>/sim`, pass `--offline-reference` in place of `--record RUN_DIR`.
Frames already in `<out>/frames` are kept, so a long render can be split into `--frames START:END` ranges with the
same `--out`; the film, the short cut and the poster are each written once their frames are there. With a
short record the cut and the poster are left out where they need later frames.
`--duration SECONDS` on the recording command gives a bounded smoke run of the wrap shot's start, and
`--set film.leads=1` films one lead. `verify` fails the run on penetration over 1 mm, an arm joint closer than 15 %
of its range to a limit, an arm joint over its rated speed, and at the end on a hook under 180 degrees, a joint
without frozen solder or a cold joint (one that never got above 240 C itself).

The previews under `tools/` run each mechanism alone: `wire_test.py` (a lead hooked round a post by servoed pins,
then left to spring back and sag), `solder_test.py` (the solder physics on one wrapped joint without the robot),
`robot_wrap.py` and `robot_solder.py` (each shot in a low-resolution Newton `ViewerGL` view).

## Implementation

| File | Role |
| --- | --- |
| [`scene.py`](scene.py) | `build(cfg) -> DemoSetup`: the two shots, the cut, the per-frame record and the checks |
| [`wrap_run.py`](wrap_run.py) | Wrap shot: settle, reach, per-lead pinch and tweezers wrap with a closed-loop aim |
| [`solder_run.py`](solder_run.py) | Solder shot: the solder plan, the arms' IK tracks, robot and solder physics per frame |
| [`cell.py`](cell.py) | Workcell: the Newton model of robot, tools, fixture and leads; dynamic and posed joints; IK |
| [`model.py`](model.py) | The robot MJCF (shared assembly), Newton import with authored inertias, FK chains for IK |
| [`dynamics.py`](dynamics.py) | Implicit step on Newton's state: joints, servos, compliant contact with friction |
| [`visual_robot.py`](visual_robot.py) | Render: the robot's visual meshes posed by Newton forward kinematics |
| [`motion.py`](motion.py) | Hand poses and timelines: the left pinch, the tweezers orientation, the solder plan |
| [`choreography.py`](choreography.py) | Tool-space paths: the tweezers' approach, push arc and crimp |
| [`wire.py`](wire.py) | Elastoplastic lead (capsule links, bending law as joint forces, plastic return map) |
| [`fixture.py`](fixture.py) | Jig, device and face plate, grommets, terminal block and posts, the leads' formed shape |
| [`tweezers.py`](tweezers.py), [`soldering.py`](soldering.py) | Tweezers (sprung leaf legs, finger squeeze), iron, solder stick |
| [`solder.py`](solder.py) | Joint heat, solder wire melting, molten solder (capillary phase field), freezing |
| [`render_ovrtx.py`](render_ovrtx.py) | Render command: frames of `record.npz` with OVRTX, then the graded film, short cut and poster |
| [`replay.py`](replay.py), [`fixture_look.py`](fixture_look.py) | The recorded film as a USD stage: camera, leads, tools, solder, robot; jig, device and terminal block |
| [`set_dressing.py`](set_dressing.py) | The repair shop round the cell and its lights |
| [`surfaces.py`](surfaces.py), [`shapes.py`](shapes.py) | Procedural surface maps and materials; the boxes, rods and cables everything is drawn with |

Simulation: Newton, without MuJoCo. The cell's MJCF (robot, hands, tools, fixture and leads; MJCF only as the
file format) is imported with `newton.ModelBuilder.add_mjcf`. Newton provides the model, its state, forward
kinematics (`eval_fk`), the articulation Jacobians (`eval_jacobian`) and collision detection (`CollisionPipeline`
on the explicit shape pairs that can touch). The authored link inertias are restored after `finalize` (Newton's
validation floors principal moments near 1e-6 kg m^2; a lead link's are ~1e-12). Newton's own solvers do not fit
this cell: its VBD rods are below; SolverKamino's PADMM diverged at the first finger contact and its DVI took
194 ms a step; the explicit Featherstone and semi-implicit solvers need microsecond steps for a lead's 0.8 mm links.
The step is task-local, on Newton's state (`dynamics.py`): backward Euler written as an incremental potential in
the dynamic joints' velocities (generalized mass `J^T diag(m, I) J` from Newton's Jacobians; joint springs,
damping, Coulomb joint friction and limits; torque-limited servos; compliant contact with a smoothed Coulomb
friction potential) and minimised by Newton's method with a line search, per coupled block, at 1/3000 s. The mass
is refreshed every 10 steps and contacts are detected every 4 steps within a 1 mm gap (approach speeds to
0.75 m/s); in between, each contact's material points are followed and its distance recomputed. Velocity-product
(Coriolis, centrifugal) forces are left out; the run reports their bound `m |v| |w|` per body.
The renderer poses the robot's visual meshes with Newton's `eval_fk` of the same assembly.

Reused: `engine.runner` (lifecycle and CLI); the robot assembly of `engine.robot.dynamic_dual_sharpa` (its MJCF,
mounts, hands, excludes and joint servo gains, rebuilt in `model.py` without the MuJoCo compile); glue_two_boards'
tool centre point; `engine.backend.custom.phase_change.EnthalpySolid` (the solder wire's melting); `render.ovrtx`
(`solids`, `film`, `stage.render_usd`). Task-local, because no shared mechanism fits: the elastoplastic lead
(`plastic_strand` has no bending moment and no robot contact; Newton's VBD rods (`add_rod`, `newton_der`) were
tried and do not converge to a 22 AWG lead's bending stiffness at 3 mm links: a 67 mm cantilever sagged 31-77 mm
against 0.75 mm from beam theory, and they have no plastic flow), the molten solder (SPH and MPM have no surface
tension or wetting, which dominate at this scale) and the lumped joint heat.

## Physics

### Leads

UL1007 22 AWG hookup wire: seven 0.254 mm annealed tinned copper strands (E 117 GPa, yield 69 MPa, 8890 kg/m3;
ASM handbook values for C11000) in a 1.6 mm PVC jacket (E 20 MPa, 1350 kg/m3). Each lead is a chain of capsules
(3 mm links on the jacket, 0.8 mm on the stripped 8 mm) joined by ball joints, in the same Newton model and
implicit step as the robot, so contact with fingers and tweezers is two-way. The bending law is a joint potential
in the implicit step: the moment is the section's bending stiffness over the node's arc length times the joint's
rotation from its plastic rest orientation. Bending plasticity is a return map on that rest: a joint's elastic angle
is capped where its moment reaches the strands' fully plastic moment `n sigma_y d^3 / 6`, so a bent lead keeps its
shape and springs back by the elastic part only. Damping is the stranded conductor's loss factor (0.1 at the lead's
20 Hz fundamental), stiffness proportional. The leads are formed so that their own weight brings
them to the design shape (pre-camber). Each root is soldered 6 mm inside the device; the plate's grommet ring is
the only other support. Friction: tinned copper on brass or steel 0.5, PVC on steel 0.4.

### Tools and hands

The tweezers (115 mm, 6 mm open gap, 1 N to close at the tips) are two rigid leaf legs on hinges at the weld whose
spring is the leaf's bending stiffness referred to the hinge; each finger presses a leg 45 mm from the tip with a
force limited to a human precision pinch (8 N). The tweezers, the iron and the solder stick are part of their palm
body (a pen grip and a thumb-index pinch designed on the hand meshes); they touch the leads and the fixture only
through contact. The left hand pinches a lead's jacket by friction (closure just past pad contact). The terminal
block is a barrier strip: each jacket lies in a 2.2 mm channel between PBT ribs from 4 mm behind its post, so a
push on the stripped end bends it round the post rather than swinging the 10 cm of lead behind it. All fixture
contacts carry the leads' own contact stiffness (time constant 4 steps).

The arms track C2 splines through joint references solved offline by continuous IK, with gravity, the posed hand
joints' reaction and the reference's inertial torque as feed-forward (computed torque) on torque-limited joint
servos inside the implicit step. The hand joints other than the left thumb and index follow their references
exactly (posed: their motion is prescribed and its reaction loads the arm). The arm servo
stiffness is the FR3's own default joint impedance (libfranka `setJointImpedance`: 3000, 3000, 3000, 2500, 2500,
2000, 2000 Nm/rad), damping scaled with it and the shared torque limits kept. The wrap is closed loop: once the
left pinch has settled, the bare end's height is measured, the tweezers come down to it and the right arm is
re-solved. The push sweeps the tips 250 degrees round the post: the arm yields about a millimetre to it at its
joint impedance and the lead springs back, so the hook keeps 220-255 degrees, as a hand overbends a wrap. After
the crimp the fingers let go and the leaf springs open the tips before the tweezers rise; a lift with the tips
still closed drags the hook's end up and unwinds it.

### Solder

SAC305 (solidus 217 C, 7400 kg/m3, latent heat 64 kJ/kg, surface tension 0.5 N/m under flux, contact angle
25 degrees on fluxed tinned metal and 140 degrees on plastics). The joint (brass post 0.03 J/K and copper hook
0.01 J/K) is one heat node: heated by the 350 C iron through a 0.1 W/K tip conductance in series with the wetted
contact, cooled by conduction into the post's standoff and along the lead and by convection (0.0125 W/K, so a joint
freezes about 1.5 s after the iron leaves), and its enthalpy carries the solder's latent heat. The solder wire's
end is the shared `EnthalpySolid` on a material grid (temperature scale shifted by the solidus, exact for the
linear law); melted cells join the pool. The iron is seated on the hook as the wrap left it (the robot sees the
joint): its tip comes in at the hook's height on its side until it touches the strands. The left hand presses the
wire 0.25 mm into the tip at the tip-hook crevice, 0.1 mm off the still-cold hook (which would draw its heat), and
feeds it in by the melted volume over its cross-section, as a hand feeds by feel. The arm's track comes from a
planning pass of the same physics on the ideal poses; in the shot it is shifted along the wire by what actually
melted short of (or beyond) that plan, so the hand feeds what melts and the wire end stays at the joint. The
first molten solder bridges tip and hook and carries the heat (dry tip contact alone heats the joint ~25 K/s). The
molten solder is a volume-conserving Allen-Cahn phase field relaxed by its surface energy, wall wetting and gravity on a 40 um grid round the joint
(capillary time ~0.5 ms and Bond number ~0.1, so the liquid takes its quasi-static shape each frame); a moving tool
drags only a 0.1 mm film. Below the solidus the shape freezes.

### Forces

- Leads: gravity, bending moments at the joints (Newton joint forces; elastic up to the plastic moment, then
  plastic flow), loss-factor damping, contact with the posts, the barrier ribs, grommets, tweezers, fingers and
  their own links.
- Tweezers: hinge springs, finger forces on the legs, contact, gravity; carried by the right hand.
- Iron and solder wire: carried by the hands (part of the palm bodies); contact with the leads and the fixture. The
  wire does not bear on the iron: where it meets the tip it melts (the solder grid), which is what a 350 C tip does
  to SAC305.
- Robot: arm joint servos (FR3 joint impedance, torque limits) with computed-torque feed-forward, the left thumb
  and index servos (Sharpa gains, armature, damping, joint friction, limits), finger and tool contacts.
- Not modelled: velocity-product (Coriolis, centrifugal) forces. The run reports their bound `m |v| |w|` per body
  (3.8 N on an arm link at the wrap's peak speed, 0.06 N in the solder shot). For the arms, leaving them out of
  both the dynamics and the feed-forward is the same as the FR3 controller's own Coriolis compensation.
- Heat: iron to joint (tip conductance and wetted contact), joint to solder wire, joint losses (conduction,
  convection), latent heat of melting and freezing.
- Molten solder: surface tension, wetting on metal, gravity, volume conservation.

## Known limitations

- The tool change happens at a camera cut: the tweezers leave and the iron and solder stick are in the hands when
  the solder shot starts.
- The molten solder is quasi-static (no inertia or flow dynamics) and its heat is one lumped node per joint; flux
  is not modelled (its effect is the wetting angle).
- A pool freezes in the phase field's settled shape on the hook as it was wrapped; on a large joint that can be a
  coat that follows the strands (bumps of a strand's size) rather than one smooth fillet. The render draws it without
  creases narrower than 1.5 mm at the same volume (the surface moves 0.07 mm on average, 0.3 mm at most).
- The render's finish of the solder follows the joint's recorded liquid fraction (mirror when molten, satin when
  frozen). The shop, its wear, the offcuts, the iron waiting in its stand and the holes, printing and heat tint of the
  fixture and tools are drawn only.
- The leads' rendered strands follow a rotation-minimising frame along the simulated centreline, not the
  simulated twist.
