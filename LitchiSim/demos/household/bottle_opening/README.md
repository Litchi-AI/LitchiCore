# Bottle opening

A dynamic Panda gripper twists a plastic cap while an explicit fixture holds
the bottle. A retained tamper band resists the cap through twelve frangible
bridges. Initial turning loads the bridges and the compressed seal; continued
opening damages and separates the bridges, unloads the seal and leaves the
lower running thread friction. The cap rises along the screw lead, disengages
and is lifted clear while remaining in jaw contact.

The bottle uses Innerscene's metric 500 mL PET GLB under CC0. The inspection
views retain its original blank label and PBR materials. The published 65 x 65 x 205 mm dimensions
are preserved. See [source and adaptation details](../../../data/runtime/bottle_opening/innerscene/LICENSE.md).

## Run and render

Fetch the attributed Panda assets and run from the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets bottle-opening --fetch
uv run --locked litchisim run bottle-opening --headless
```

Use a fresh output directory for native state capture:

```bash
uv run --locked python -m demos.household.bottle_opening.render_ovrtx \
  --out outputs/bottle_opening/new_run --capture-only
```

The native overview and closeup cameras default to 960 × 720, including when
capturing and rendering in one invocation. Use `--width` and `--height` to
override the dimensions for that invocation. Replaying an existing capture
uses its recorded calibration for inspection and a separate gate for the film.

### Presentation film

The default render replays the complete capture at its recorded rate. It uses
a separate USD layer for the coffee counter, local surface finishes and lenses.
The opening macro view focuses on the loaded ties and their recorded remnants.
The final shot keeps the lifted closure and open neck together. No shot advances
the solver or invents intermediate states.

The film uses the existing [CC0 home room maps](../../../data/runtime/sets/home_rooms/SOURCES.md).
In a selective checkout, also materialize the 2K `oak_veneer_01` and
`walnut_veneer` texture folders and `hdri/residential_garden_2k.hdr` from
`data/runtime/sets/home_rooms/`. Generated textures stay in the render output.

In the [OVRTX environment](../../../README.md#render-a-demo), run:

```bash
litchisim demo render bottle-opening -- --out outputs/bottle_opening/new_run --render-only
```

The default output is `film/bottle-opening.mp4` at 1920 × 1080 with 64 samples
and spatial OptiX denoising. Use `--render-out` for a fresh root on each replay.
For a short motion check append `--start 50 --end 61` (inclusive). For a still
review append `--width 960 --height 540 --stills 0 55 56 519`. PNG ordinals
in `film/rgb/` then correspond to `sampled_frames` in `film/manifest.json`.
The still sequence is for image review only.

### Original inspection views

Replay the two captured cameras with their original studio setup:

```bash
uv run --locked --group ovrtx --python 3.12 python \
  -m demos.household.bottle_opening.render_ovrtx \
  --out outputs/bottle_opening/new_run \
  --render-only --view both --device cuda:0 --samples 32 --denoise
```

Each view writes `bottle-opening.mp4`. Review videos belong in separate run
and view directories. Use `--render-out` to select a fresh render root when
iterating on a passed capture. Show the playable result to the developer after every
iteration. Only add an approved preview to the LitchiSim README. Follow the
[demo naming and review rules](../../../AGENTS.md#demo-review-and-presentation).

## Physical model

Only the robot's seven arm and two jaw joints receive commanded forces.
Native rigid contacts transfer grip force and opening torque to the cap.
The cap is never welded to a finger or assigned a scripted pose. Robot
inertias, limits and collision shapes come from the attributed Panda URDF;
the shared contact controller bounds Cartesian orientation torque and native
joint torque. The bottle and the retained tamper band are fixed by the fixture.

Each bridge uses the displacement of its measured cap anchor relative to its
band anchor. A bilinear mixed-mode cohesive law loads elastically to a peak,
softens irreversibly and reaches zero traction at complete separation.
Unloading does not heal damage. Its force acts at the cap anchor with an
opposite bottle-fixture reaction. The traction/separation area equals the
configured per-bridge fracture energy. Fracture is driven by deformation;
there is no timed unlock or arbitrary torque reduction.

A compressed axial seal supplies a preload and a state-dependent Coulomb
torque limit. Its compression decreases as the cap rises. Native dry thread
friction remains after the seal and bridges cease resisting. The opening
torque curve therefore follows the state of these physical elements.

While engaged, a passive equality couples axial feed to spin by
`rise = pitch * angle / (2*pi)`. It represents aligned thread guidance, not
resolved flank collisions. At the configured physical engagement length,
guidance is disabled without changing position or velocity. All six cap
degrees of freedom then continue under gravity, contact and robot motion.
Near the measured end of thread engagement, the controller retains its grip
and requests a bounded final wrist turn instead of starting another regrasp.
Only physical thread disengagement starts the lift, whose reference continues
from the measured wrist position and orientation.
The hollow shell collision panels leave the neck bore open during removal.
Rendering records those solved states and visible bridge remnants; it does
not rerun physics or advance damage.

## Solver scope

The [bridges](bridges.py) implement bilinear damage locally. Their vector forces and
the [seal preload](physics.py) describe this closure. Keep the local damage
calculation with the cohesive model and give it no shared implementation credit.
Compare the unloading curve and rupture threshold before substituting a common law.

## Verification and scope

Tests cover irreversible bridge damage and fracture energy, subcritical and
supercritical native torque loading, thread release continuity, zero-input
stability and dependency-light discovery. Full-episode admission requires
all bridges broken, thread disengagement, a retained grasp and cap clearance,
alongside finite state, bounded penetration and thread residual.

`task.grip_enabled: false`, `task.turn_enabled: false` and lower
`robot.rotation_torque_limit_Nm` support causal controls. Direct cap torque is
available only to robot-disabled mechanism tests and is rejected in a robot
episode. Material values are illustrative, with no commercial-cap calibration.
The model does not resolve individual thread flanks, cross-threading, plastic
neck deformation, liquid pressure or a second hand stabilizing the bottle.

The mechanism distinction between seal breakaway and tamper-band rupture is
described in [US8807360B2](https://patents.google.com/patent/US8807360B2/en).
Its description is a mechanism reference, not measured material data. The
passive lead uses MuJoCo's [joint equality constraints](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-joint).
