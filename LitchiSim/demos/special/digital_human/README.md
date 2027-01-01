# Digital human

A clothed, textured human walks 2.8 m, turns and waves. A passive 2 kg box in
the walking path is moved by native rigid-body contact. The approved showcase
combines a walk/wave episode and a separate box-contact episode. Both use the
same scene; the latter is the default configuration.

## Fetch and run

Run from the `LitchiSim/` directory with the locked Newton 1.9.0 environment and an
NVIDIA GPU. Runtime inputs are selected through the standard asset manifest:

```bash
uv run --locked litchisim demo assets digital-human --fetch
uv run --locked litchisim demo assets digital-human --verify
uv run --locked litchisim demo show digital-human
uv run --locked litchisim run digital-human --headless
```

For a short native smoke, add `--duration 0.2`. To walk and wave without the
box, add `--set task.box.enabled=false`. An interactive preview uses
`--frontend rerun --live`. No developer-specific paths or model environment
variables are required for the default demo.

## Render

Use the maintained [OVRTX environment](../../../README.md#render-a-demo):

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render digital-human \
  --out outputs/digital_human/run_001 --width 1280 --height 720 --samples 32
```

The task captures solved body poses and skinned vertices, exports a
time-sampled USD, and renders `render/demo.mp4`. `verification.json` and the
resolved `config.yaml` accompany the bundle. Use a fresh output directory;
`--capture-only` omits RGB rendering and `--duration` bounds the episode.
`--python` selects a separately managed OVRTX interpreter. Generic rigid-only
bundle replay does not preserve the character's changing vertices; use this
demo render entry point. A custom YAML passed through `--config` can select
the box-free variant for rendering.

The textured episodes use a warehouse cross aisle by default. The render
command writes a separate USD layer and procedural maps to the requested
bundle. The original camera and geometry remain in `bundle/episode.usdc`.
Light and radiance reuse stay off, since they make whole frames flash here.
An explicit `render.ovrtx.environment` takes precedence. The native capture
and interactive views keep the source framing.

For 1080p playback use `--width 1920 --height 1080 --samples 32`. The default
episode includes the carton. To render the other shot of the showcase, pass
a copy of the YAML with `task.box.enabled: false` through `--config`. At 30 fps
the showcase uses frames 0-330 of that walk and wave, then frames 0-225 of
the default episode. The body can tip the carton by walking into it. The
collision proxies allow visible overlap at some contacts.

## Model and control

The runtime character is a rigged NVIDIA People asset with shoes, jeans,
shirt, vest and skin material groups. UVs, albedo, smooth normals and source
material tints are retained. Source and converted-content terms, checksums
and provenance are beside the runtime files under `data/runtime/digital_human/`.

Newton `SolverMuJoCo` integrates a 22-body, 69-coordinate articulation with
gravity, joint position targets and ground/object contacts. The frame rate is
60 Hz with eight integration substeps. Reference idle/walk/wave clips provide
joint targets; linear blend skinning uses the **simulated** body frames.

The pelvis has explicit six-axis position assistance, representing an external
support. This is not an unassisted balancing policy. Body masses, joint limits
and capsule/box/ellipsoid collision proxies are approximations. Human
self-collision is disabled. Facial, finger and twist helpers follow their
nearest simulated ancestor; cloth, hair, muscles and skin elasticity are not
separate physical systems.

The box has a free joint, mass and inertia, ground friction and contact with
the human. It has no actuator, pose trajectory, grasp constraint or position
reset during stepping. This is a contact demonstration, not a trained pushing
or grasping skill. The assisted human can supply external energy to the box.

Verification checks finite states, pelvis height, assisted root tracking and
complete-episode displacement. Box episodes additionally require human/box
contact and at least 0.15 m of horizontal box displacement. Reports distinguish
human/box contacts from ground contacts; these checks do not establish natural
gait, autonomous balance or manipulation success.

### GPU execution

With `sim.execution: auto`, a CUDA run uses [Warp kernels](device.py) for
control targets, skinning and verification. The [physics step](physics.py)
uses the same Newton MuJoCo backend, model and integration settings as the
reference path. Select `gpu` to require CUDA. For an offline comparison,
`reference` computes controls and skinning on the host while retaining the
configured physics device.

```bash
uv run --locked litchisim run digital-human --headless --set sim.execution=gpu
uv run --locked litchisim run digital-human --headless --set sim.execution=reference
```

Call `step(t)` at consecutive times starting at zero. Each call advances one
`dt`. Even substep counts use a CUDA graph. Odd counts launch the kernels
directly. Headless runs skip mesh snapshots and read the contact and tracking
metrics at verification. Nonfinite states and contact or constraint capacity
overflows fail verification. Rerun and USD capture read the skinned surface
at snapshot boundaries.

### Contact solver options

The default native optimizer is Newton. To run conjugate gradient with
a higher iteration limit, use the same demo and inputs.

```bash
uv run --locked litchisim run digital-human --headless \
  --set sim.solver.solver=cg --set sim.solver.iterations=100
```

The optional `sim.solver` mapping accepts `solver`, `iterations`,
`ls_iterations`, `njmax`, `nconmax`, `jacobian`, `tolerance` and `ls_tolerance`.
Verification reports the execution path and solver options. Compare complete
episodes using tracking error, human and box contact counts and box displacement.
Floating-point trajectories can differ between optimizers.

## Solver scope

Newton's MuJoCo backend advances the body and boxes in the
[physics step](physics.py). The pose targets and controller set the motion inputs.
The default scene uses native dynamics and contact.

## Rebuild external source inputs

Offline conversion belongs to the task's tools package. Acquire the exact
external NVIDIA sources identified in `data/runtime/digital_human/PROVENANCE.json`
under their upstream terms, then run:

```bash
uv run --locked python -m demos.special.digital_human.tools.prepare_character \
  --character /external/Characters/F_Business_02/F_Business_02.usd \
  --biped /external/Characters/biped_demo/biped_demo_meters.usd \
  --animations /external/Animations \
  --texture /external/Characters/F_Business_02/textures/female_adult_business_02_BaseColor.png \
  --out outputs/digital_human/new_assets
```

The converter performs no network access. Running the demo requires the
tracked runtime pack, not the source USDs or a separate Isaac Sim installation.

An optional earlier SMPL/SMPL-H path remains available by setting
`assets.character_pack=null` and supplying `assets.model` or
`LITCHISIM_SMPL_MODEL` with an existing licensed numeric NPZ. It accepts 24-joint
SMPL and 52-joint SMPL-H and evaluates shape/pose blend shapes and skinning.
Those coefficients are not distributed. SMPL: Loper et al., ACM TOG 2015;
SMPL+H: Romero et al., ACM TOG 2017, Max Planck Institute for Intelligent Systems.
