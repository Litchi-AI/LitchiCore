# Shovel snow

The dual FR3 + Sharpa Wave robot shovels cold, wind-packed snow from a paved front walk with an 18-inch poly
combo snow shovel: it slides the blade under one bite, lifts it so the bite breaks off, swings aside and
tips the load off the lip toward a windrow beside the cleared lane. The snow is Newton implicit MPM; the
hands move a closed shovel boundary along a path whose speed responds to snow loads.

[![Shovel snow](../../../media/demos/shovel-snow.gif)](../../../media/demos/shovel-snow.mp4)

The [gallery recording](#limitations) shows an earlier throw. The default motion now tips the right
edge of the blade down over the windrow before returning.

## Run and render

```bash
uv run --locked litchisim demo assets shovel-snow --fetch
uv run --locked litchisim run shovel-snow --headless
uv run --locked --group ovrtx --python 3.12 litchisim demo render shovel-snow \
  --out outputs/shovel_snow/run_001 --width 1920 --height 1080 --samples 32
```

`--duration <s>` shortens a run. The render writes `shovel-snow.mp4`, the capture bundle and
`verification.json`. Draw an existing capture again, without repeating the physics:

```bash
python -m demos.household.shovel_snow.render_ovrtx --render-only outputs/shovel_snow/run_001 \
  --out outputs/shovel_snow/render_002 --start 0 --end 95
```

`--start` and `--end` select an inclusive frame range; ranges rendered into the same `--out` are joined once
every frame is there. `--capture-only` stops after the record.

A full `litchisim run` exits with a nonzero status if verification fails. A short preview can end
before the last beat without satisfying the throw criteria. Captures retain `verification.json`
even when the throw misses its targets.

The `[verify]` line reports snow mass on the blade before the fling
(`carried_kg`), the fraction of it that left the blade after the fling, the median landing distance beyond
the lane edge, the peak and 95th-percentile snow load on the shovel, the bond-broken fraction, the lowest
particle height, grid validity (`out_of_grid_particles`), drive load, path time and the arm audit
(joint-limit margin as a fraction of each range, joint speed relative to the FR3 limits). Check times
and lane width are in the config's `verify` section.

## Files

| File | Role |
| --- | --- |
| [`scene.py`](scene.py) | Builds the task for the shared runner: motion plan, solver, frontends, checks. |
| [`physics.py`](physics.py) | `SnowPatchSolver`, `SinterBondDamage` and `ShovelBoundary` on the shared MPM solver. |
| [`drive.py`](drive.py) | CUDA path interpolation, motor dynamics and blade impulse reduction. |
| [`training.py`](training.py) | Optional CUDA training batch with a crushable bed, movable clods and three actuator commands. |
| [`snowpack.py`](snowpack.py) | Snow-cover height and windrow, shared by the particle sampler and the static set. |
| [`shovel.py`](shovel.py) | Procedural shovel geometry, grip frames and the prebuilt collider loader. |
| [`motion.py`](motion.py) | Shovel beats, two-hand grips, dual-arm IK with null-space joint centring. |
| [`contact.py`](contact.py) | Shovel distance queries and density masking for the surface reconstruction. |
| [`record.py`](record.py) | Records the snow, shovel and robot at solver substeps of every exposure. |
| [`render_ovrtx.py`](render_ovrtx.py) | Draws the record with OVRTX: snow, materials, shots, shutter and grade. |
| [`snow_surface.py`](snow_surface.py), [`relief.py`](relief.py) | Snow surface of a recorded state and its millimetre relief. |
| [`blade_snow.py`](blade_snow.py) | Snow frozen onto the shovel. |
| [`tools/build_collider.py`](tools/build_collider.py) | Rebuilds `shovel_collider.npz` (needs manifold3d). |
| [`tools/design_grip.py`](tools/design_grip.py) | Calibrates the power grasp (`grip.joints`, `grip.axis_in_tcp`). |
| [`tools/design_motion.py`](tools/design_motion.py) | Searches stance, start pose and grip rolls for joint margin. |
| [`tools/check_motion.py`](tools/check_motion.py) | Checks joint margins, speeds, grip closure and link clearances (needs python-fcl). |

## Physics model

**Snow.** `SnowPatchSolver` is the shared
[`NewtonMPMSolver`](../../../src/litchisim/engine/backend/newton_mpm.py) with a task-local particle volume:
the lane's cover (0.62 m x 0.54 m, 6.5 cm deep, thickness varying by about +-1 cm) with cleared near
and right faces, and a lumpy windrow of earlier shovelfuls on the cleared strip (the throw target). The
constitutive model is Newton's snow rheology (as in Newton's `example_mpm_snow_ball`): elastic response
bounded by a Drucker-Prager yield surface with cohesion, tensile cut-off and pressure cap, all scaled by
plastic compaction (`hardening`). Strength and density vary on one smooth log-normal field, so cracks run
irregularly. `SinterBondDamage` (an `MPMModelExtension`) makes fracture brittle and permanent: once a
particle's plastic volume strain `|ln(Jp / Jp0)|` exceeds `fracture_strain`, its cohesion, tensile strength
and hardening go to zero and its pressure cap is frozen, so broken pieces keep only friction and do not bond
again on re-compaction. The bottom centimetre starts bond-free and is frozen to the paving.

| Parameter ([`configs/shovel_snow.yaml`](../../../configs/shovel_snow.yaml)) | Value | Source |
| --- | --- | --- |
| Density | 375 kg/m3 (CoV 0.15) | cold, dry, wind-packed snow, 350-400 kg/m3 |
| Young's modulus, Poisson ratio | 50 MPa, 0.2 | Scapozza (2004) `E = 0.1873 exp(0.0149 rho)` MPa, within Sigrist (2006) 20-70 MPa, see [Gerling et al. 2017](https://doi.org/10.1002/2017GL075110); nu from Stomakhin et al. (2013) |
| Internal friction | tan 35 deg = 0.70 | Mellor (1975), 30-40 deg |
| Initial tensile strength | 9.4 kPa | Jamieson and Johnston (1990), `79.7 (rho / 917)^2.39` kPa |
| Initial cohesion, compressive cap | 5.4 kPa, 26.9 kPa | tensile/shear 1.75; cap about 3x tensile (Mellor 1975) |
| Strength scatter | CoV 0.20, 3 cm correlation | Jamieson and Johnston (1990), CoV 15-20 % |
| Hardening, initial `Jp` | 10, 0.975 | Stomakhin et al. (2013); Newton snow example |
| Fracture strain | 0.3 % | sinter necks break at 0.1-0.5 % (Narita 1980; Schweizer 1999) |
| Bond-free basal layer | 1 cm | faceted grains over paving (Sturm and Benson 1997) |
| Snow-paving friction, adhesion | 0.5, 1200 Pa | snow on concrete pavers; adhesion about the snow's tensile strength |
| Shovel-snow friction | 0.15 | polyethylene on cold dry snow, kinetic 0.05-0.2 (Colbeck 1992) |

Numerics: 10 mm grid with 8 particles per cell (5 mm spacing), public step 1/60 s with 20 substeps
(1/1200 s), 0.5 s settling before the motion. The sparse grid follows the material, including airborne particles.

**Shovel.** [`shovel.py`](shovel.py) builds the blade (curved sheet, rims, ribs, wear strip), shaft and
D-grip from the dimensions of 18-inch poly combo shovels (True Temper 1627200, Suncast SC135010).
`ShovelBoundary` is an `MPMModelExtension`: a kinematic body carrying the closed 5 mm blade, rims, ribs,
wear strip and lower shaft as one manifold mesh collider. Before every substep it sets the pose from the
right hand's sampled forward kinematics and the matching rigid velocity in both state buffers, because Newton's
particle projection extrapolates to the substep end. Three iterations of Newton's contact projection resolve
blade and rib corners, and a 1 mm projection clearance covers the linearized moving-boundary error. The
snow load on each blade comes from Newton's contact impulses. The drive reduces their linear
and angular components, translates the moment to the blade origin and projects both onto the
local path tangent by virtual work.

**Training control.** The shared path table samples forward kinematics at 240 Hz. Each world
has its own path time, motor speed and command. The 180 N stall load, 40 ms response and
0.20 m rotation radius are model parameters. The force-speed curve is proportional to
command minus speed. A zero command brakes with finite force. Resistance can stall the motion
and assisting loads can overcome the brake. Forward speed is capped at the audited nominal rate.
The blade moves at the realized speed. The initial idle interval is 0.2 s so that load-dependent delays
can accumulate during the stroke. Carry and throw checks still use simulation time.

Set `sim.num_envs` to create identical starting patches on separate Newton grids. For synchronized
recording, pass a CUDA float32 array of shape `(num_envs,)` as `inputs["drive"]`, with values from
zero to one. Omission retains the previous command, initially full speed. The recorder shows
world zero. Verification reports that world's metrics and the failed indices across all worlds.
A sparse-grid capacity failure invalidates the batch.

For training outside the recorder, use `setup.runtime_backend.advance(command)` and inspect
`drive.phase`, `drive.rate`, `load.linear`, `load.angular` and `damage.broken` on that backend.
The load arrays contain impulses from the last MPM substep. At an observation boundary,
call `native.check_sparse_grid_rebuild_status()` before accepting a rollout or resetting it.
`reset()` resets the whole batch or a single scene. For multi-world training,
`reset(mask)` accepts a CUDA boolean per world. It restores the authored pre-settling patch,
basal damage, material strengths, both state buffers, motor and native warm starts. Hold
the drive at zero to settle a restarted patch while its neighbors continue. The gallery
recorder and its timed scoring windows belong to one synchronized episode.

**Robot.** The dual-FR3 carrier with the official left and right Sharpa Wave hands
([`courier_bag` `DualWaveKinematics`](../courier_bag/tools/previz_robot.py)) stands on an 18 cm mobile base
turned 45 degrees clockwise. The right hand holds the shaft, the left hand the D-grip, both with one
calibrated power grasp. `motion.py` turns the shovel beats (config `motion.beats`) into hand poses, solves
both arms by IK with null-space joint centring and replays the joints with Catmull-Rom interpolation; the
shovel is then placed from the right hand's forward kinematics. The beats are a 20 cm bite, a 22 cm lift with
the lip up, a swing toward the windrow and a 0.70 s fling. Yaw turns the shovel about world
vertical. Pitch rotates it around the blade lip in that heading. Roll turns the shovel about the
shaft through the lower grip. A negative roll lowers the right edge. The blade stays tipped until
6.4 s of path time so the load can slide off before the return stroke.

## CUDA policy training

The separate [training batch](training.py) uses the same shovel dimensions, snow
cover, drive coefficients and planned shovel beats as the demo. One policy step
is 0.05 s with 12 float32 contact steps. A batch owns one CUDA block per
world, each with its own actuator and snow state. Setup samples the planned
poses in the driveway frame before arm IK and prepares an immutable seeded
density and strength field shared by all worlds. The blade starts at the
edge of the patch. Resetting a world restores that field and its initial pose.

```python
from demos.household.shovel_snow.training import TrainingBatch

batch = TrainingBatch(64, "cuda:0", seed=0)
try:
    batch.reset(None)
    actions = batch.nominal_actions()
    actions[1, 0] = -1.0  # brake
    actions[2, 1] = 1.0   # pass above the snow
    for _ in range(batch.horizon):
        reward, success, failure = batch.step(actions)
        observation = batch.observe()
        # A training wrapper can call batch.reset(success | failure | timed_out).
finally:
    batch.close()
```

Actions are float32 CUDA rows in `[-1, 1]`. The first component maps linearly
to the native drive fraction in `[0, 1]`. The remaining components target
vertical and lateral offsets of up to 12 and 15 cm. Each trim axis models a
10 kg slide with critically damped position control at 25 rad/s and a 0.7 m/s
speed limit. Travel stops keep the blade above the paving. Contact impulses
oppose or assist the motor by virtual work and load both slides. The nominal
command is `[1, 0, 0]`. A loaded blade can be stopped with `[-1, 0, 0]`.
The caller owns the 208-step horizon and passes a boolean CUDA mask to
`reset`. Stepping never resets a world.

| Observation indices | Quantity |
| --- | --- |
| 0–3 | Realized drive phase divided by 10.4 s, speed fraction, lateral and vertical trim divided by their limits |
| 4 | Equivalent fully crushed area divided by 0.1 m² |
| 5–13 | Lip centre in m, blade normal and lip velocity in m/s, each in driveway x, y, z order |
| 14–16 | Mean reaction on the blade divided by 100 N |
| 17 | Fraction of mobile clods with broken bonds |
| 18–20 | Mass ever lifted, lifted mass still in the blade box and mass settled beyond the target, in kg |
| 21–23 | Momentum of all mobile snow in kg m/s |

**Discretization.** A 16 by 14 single layer of finite-mass snow clods covers
the lane. Initial mass is local density times sampled volume above the frozen
basal layer. Overlapping the blade with a basal cell irreversibly compacts
its bed, bounded by the ice density of 917 kg/m³. Pressure times crushed
volume determines the work and resulting reaction, with the opposite impulse
taken by the paving. Adjacent intact clods exchange damped axial impulses
limited by cohesion. Extension or compression beyond a recoverable strain
of 2.5% scaled by strength contributes to fracture. Compression under
contact also reduces clod thickness, limited by the work available against
the pressure cap. Excess bond strain or absolute log volume change above
`fracture_strain` irreversibly removes cohesion. Broken clods still collide
through frictional impulses. Contact with the finite blade includes its
curved back, side rims, rigid wall velocity and Coulomb slip. All clods
persist through lift, flight, landing and return.

**Scoring.** A clod becomes eligible for a throw when blade contact has
raised it by at least 8 cm. A landed clod must be off the blade, moving
slower than 0.2 m/s and supported by the terrain or one resting clod.
Success requires at least 0.8 kg lifted, at least 80% of it landed and
at least half the landed mass 30 cm past the right lane edge. An empty or
undersized scoop carried beyond the lane by a blade half-width fails.
Non-finite motion, escaping below the pavement or excessive clod speed also
fail. A braked world can remain undecided until timeout. Reward is the change
in a potential based on crushed area, snow elevation, lifted mass, transverse
snow displacement and mass delivered. These checks use no simulation-time
gates. The gallery still uses the original timed checks in `scene.py`.

**Scope and limits.** This approximation resolves displacement, cutting
resistance, fracture and transport at clod scale. It omits the native MPM
stress field, sub-clod powder, moving windrow, ribs and shaft contact.
The windrow is a fixed sloping contact surface. Damage is per clod and
excludes the already bond-free substrate. The soft trim actuators extend the
planned stroke without a new robot reachability audit. Absolute loads, bite
mass, landing dispersion and breakage can differ from the native scene.
Validate a policy in the full simulation before interpreting its forces
or its timed throw grade.

Run `python -m benchmarks.check_shovel_training --device cuda:0` for the CUDA
regression. It checks partial reset, mixed controls, a single independent
world, irreversible material state and a per-step momentum balance. The
first nine columns of `diagnostics` are the blade reaction, its basal
contribution and the floor impulse on mobile snow, each in N s. The change
in mobile momentum equals gravity impulse plus floor impulse minus the
blade reaction after subtracting its basal contribution. Columns 9–13 give
peak resultant and drive loads in N, blade-box mass and landed mass in kg,
and the sum of clod mass times fractional volume loss in kg.

## Solver scope

[`SinterBondDamage`](physics.py) predicts irreversible changes to material strength
from plastic strain history. Apply a prescribed strain ramp to a small sample and
check the failure threshold and loss of cohesion after unloading. The engine
supplies the bulk MPM step. The optional training batch uses a task-specific
clod approximation of bond failure and blade feedback. It has no separate
solver registration and does not change the default MPM path.

## Forces

- Gravity on every snow particle (9.81 m/s2).
- Internal snow stress: elasticity bounded by the Drucker-Prager yield surface (friction, cohesion, tensile
  cut-off, pressure cap, compaction hardening); broken particles keep friction only.
- Shovel on snow: non-penetration against the closed shovel solid and Coulomb friction (0.15), no adhesion.
- Paving on snow: non-penetration against the ground, Coulomb friction (0.5) and adhesion (1200 Pa).
- Not simulated: air drag on the thrown snow, the shovel's own weight and inertia, robot dynamics and grip
  forces (the arms are kinematic and the grip is an ideal rigid hold), contact between the robot and the
  snow. The measured load feeds back into path speed. The static set snow applies no forces.

## Reused modules and shared changes

The task composes the shared `NewtonMPMSolver`, `MPMMaterialSpec`, `ParticleVolumeSpec` and
`MPMModelExtension` protocol, the workcell kinematics via
`DualWaveKinematics`, and the OVRTX `NativeCapture` and `render_usd` paths. The integrator and Newton's
contact law own every physical state update.

`newton_mpm.py` gained backward-compatible options used here: `MPMMaterialSpec` exposes Newton's
`friction`, `hardening`, `dilatancy` and `damping` (defaults equal Newton's); `NewtonMPMSolver` accepts
`grid_padding` and `max_active_cell_count` (defaults equal the previous fixed values),
`projection_iterations` (default 1, the previous single projection; this task uses 3) and
`ground_box_extents` (default `None` keeps the infinite ground plane; this task uses a closed
10 m x 10 m x 0.2 m box with its top at z = 0).

`SnowPatchSolver` selects Newton's closed-mesh SDF sign query, because averaged nearby normals
can misclassify the thin wear-strip junction. This private option is process-wide; run the demo in its own
process, as the CLI does.

## Rendering

[`record.py`](record.py) records the particles, shovel and robot at 30 fps, at four solver substeps of each
exposure (`particles.npy`, `particles.npz`, `bundle/`; 1.8 GB for the whole episode), and rejects a state with a
particle inside the closed shovel. [`render_ovrtx.py`](render_ovrtx.py) draws that record:

- **Snow.** A density splat and marching cubes give the surface of the recorded particles. Density inside the
  shovel, or bleeding through one of its walls, is masked; a surface that penetrates the shovel is rejected.
  Particles scattered on their own are drawn as crumbs with a dusting of powder, at their recorded positions.
- **Materials.** Procedural MDL ([`looks.mdl`](../../../data/runtime/shovel_snow/set/looks.mdl)), evaluated where
  the snow lay at frame 0, so that the grain travels with the snow.
- **Set.** A front yard on a clear winter morning, built by `data/runtime/shovel_snow/set/build_set.py` from `set`
  in the config. Its snow continues the simulated cover and windrow beyond the patch.
- **Shutter.** The four recorded moments of an exposure are rendered one by one and averaged, which gives motion
  blur without interpolating the simulation.

What the picture shows and the simulation does not:

- The relief of the snow ([`relief.py`](relief.py)): a wind crust on top; crumbs and strata on cut faces; clumps in
  the heaps; 1-2 cm of sagging, cracks and crumbled edges on the plate that the shovel lifts. The simulated plate
  is smoother. The relief never exceeds about a third of the local thickness of the snow.
- The shapes of the crumbs and the powder around each loose particle.
- The snow of earlier strokes frozen along the ribs and rims of the shovel ([`blade_snow.py`](blade_snow.py)), and the
  film of snow on its underside, which keeps the light it throws on the snow below nearly neutral.
- The yard, with its static snow and the robot's mobile base.

## Assets and licences

- `data/runtime/shovel_snow/shovel_collider.npz`: original project geometry under the repository licence,
  rebuilt by `tools/build_collider.py` ([SOURCES.md](../../../data/runtime/shovel_snow/SOURCES.md)).
- `data/runtime/shovel_snow/set/`: the procedural yard, sky and materials, with Poly Haven CC0 paver textures
  ([SOURCES.md](../../../data/runtime/shovel_snow/set/SOURCES.md)).
- Robot models: `data/runtime/robots/dual_fr3_linker_l20`, `data/runtime/robots/sharpa_wave_official` and
  `data/runtime/sharpa_scissors`, with their own licence and provenance files.

## Limitations

- The arms are kinematic and position-controlled and the hands hold the tool with an ideal rigid grip; the
  measured snow load is the snow's contact force only, so force feasibility for a real FR3 is an estimate.
- One constitutive model at one resolution (10 mm grid, 5 mm particles): individual crystals, re-sintering,
  melting and wetness are not modelled; bond damage is a strain threshold with one-particle resolution, not
  a fracture-energy model. Material values come from the literature for cold wind-packed snow, not from a
  calibration against one snowfall.
- The bond-free basal centimetre is an assumed layer; without it the blade lip would crush a full 10 mm cell
  of intact snow and overstate the cutting force.
- The patch's outer edges are mechanically free: the static snow beyond them supplies no stress or contact,
  and a 20 mm render overlap closes the visual seam outside the shovel workspace.
- "On the blade" is a box in the shovel frame at two check times, and landing distance is measured from the
  lane edge (half the blade width).
- Each world reserves sparse-grid storage at the same grid pitch. Newton accumulates rebuild faults.
  Verification checks that status and rejects non-finite states. State storage alone can rule out
  large batches before construction. Grid and solver workspaces can impose a lower limit.
- The throw check requires at least 80% of the measured load to leave the shovel and a median landing
  distance of at least 0.30 m beyond the lane. The [gallery recording](../../../media/demos/shovel-snow.mp4)
  falls short on both measures.
- In an earlier run about 1 kg of the 1.85 kg bite slid off the lip near the end of
  the side swing. The closing flick threw 0.84 kg (71% of what remained), landing a median 0.25 m beyond
  the lane. That motion kept the lip high, restricting the downward tilt at the left wrist.
- The shovel's 5 mm side rims are thinner than the 10 mm grid. Snow that spans both rims sees grid-level
  false adhesion: an isolated tilt test on a static blade slides 0.5 cm at 12 degrees, against 7.5 cm for
  Coulomb friction (a bite that clears the rims slides as Coulomb predicts). A collider at least one cell
  thick, or a finer grid near the shovel, removes it.
- The return stroke follows the same load-sensitive path drive, so the blade can press into snow left on the lane.
- Seen from the front, both elbows splay outward; a more human stance needs a new grip spacing and base pose.
