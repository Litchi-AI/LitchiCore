# Nut threading

A native, torque-controlled Franka Panda uses its parallel gripper to turn an
already engaged M20 nut. Each stroke closes the rubber jaw inserts, turns the
nut clockwise, opens, lifts clear, returns the wrist and approaches again.
Three 120-degree strokes advance approximately one revolution. Nut motion
comes from rigid finger contact; only robot joints receive commanded forces.
The final release and hold continue to integrate physics.

Run from the `LitchiSim/` directory with the maintained environment:

```bash
uv run --locked litchisim run screw-nut --headless
```

`configs/screw_nut.yaml` controls the stroke timing, count, pitch, dry thread
friction, grip force, material friction and cameras. Public simulation steps
contain Newton SolverMuJoCo substeps on CUDA. Meshes, inertials, transforms and joint limits
come from the attributed Panda URDF in `data/runtime/robots/franka_panda/`.
Rubber inserts are visible collision boxes attached to the dynamic jaws.
Generated native assets go to `assets.cache_dir` under `outputs/`.

## OVRTX capture and replay

Capture native robot/workpiece states without a GPU renderer:

```bash
uv run --locked python -m demos.industrial.screw_nut.render_ovrtx \
  --out outputs/screw_nut/example/capture --capture-only
```

Replay a passed capture using an environment containing OVRTX and matching
OvStage. Rendering requires an NVIDIA GPU and the OVRTX optional runtime; see
[the rendering workflow](../../../README.md#render-a-demo).
`--python` selects a separate rendering interpreter. `--oidn-library` can select
an installed Open Image Denoise shared library instead of native OptiX denoising.

```bash
uv run --locked --group ovrtx --python 3.12 python -m demos.industrial.screw_nut.render_ovrtx \
  --out outputs/screw_nut/example/capture --render-only \
  --view both --device cuda:0 --samples 32
```

For the 1920×1080 inspection-bench film, replay the same capture with the
default view. A fresh output directory without `--render-only` captures and
renders in one invocation.

```bash
litchisim demo render screw-nut --out outputs/screw_nut/example/capture --render-only
```

The film uses the recorded frame rate (25 fps by default), 64 samples per
pixel, spatial denoising and a separate USD lighting layer. The camera cuts
between macro views of the three turns and a wider view of the unloaded return.
The workshop, finishes and texture maps are generated beside the replay stage.
No mesh points or recorded poses are edited. The output is
`film/take/demo.mp4`. Use `--frame-range START END` for an inclusive range
saved to `film/frames_SSSS_EEEE/`. Ranges reuse the first range's stage and
textures, so use a fresh output for a new look. The original calibrated
`--view overview`, `--view closeup` and `--view both` remain available.

The bundle contains calibrated cameras and actual rigid transforms; the
capture also saves native `qpos`/`qvel`, observations, configuration and source
hashes. Each view exports time-sampled USD and renders MP4 independently.
Physics is never rerun or modified during replay. Existing capture/render
outputs are not overwritten. Admission checks cover finite states, thread
residual, joint limits, penetration, tracking, contact-driven rotation and a
stable released hold.

For the generic versioned recorder and its diagnostic analyzer:

```bash
uv run --locked litchisim run screw-nut --headless \
  --frontend recorder --record outputs/screw_nut/example/recording.npz
uv run --locked --extra procedural-pilot python -m demos.industrial.screw_nut.tools.analyze_cache \
  --cache outputs/screw_nut/example/recording.npz --body nut \
  --out-dir outputs/screw_nut/example/diagnostics
```

## Physical scope

The bolt and its pedestal are fixed. A passive helical equality couples the
nut's axial and angular coordinates; native dry joint friction resists turning.
The nut starts aligned and engaged. Lateral motion and tilt are constrained by
this idealized thread model. Individual thread-flank contact, initial insertion,
cross-threading, thread damage, final seating/preload and calibrated fastener
strength are outside this demonstration. The nut's convex contact hull is used
only against the robot; its detailed mesh retains the visible bore and threads.
Robot self-contact and separate robot/bolt-surface contact are not enabled;
robot/table and robot/pedestal contacts are enabled. The demonstrated trajectory
keeps the jaws outside the bolt shaft.
This is a scripted physical demonstration, not a trained policy or a measured
hardware task-success result.

Set `task.grip_enabled: false` or `task.turn_enabled: false` for causal controls.
The corresponding full-task rotation admission check is omitted in those
explicit controls; numerical and geometric checks still apply. A shortened run
reports `complete: false` and is not accepted by the full-task renderer.

## Solver scope

The [scene](scene.py) couples rotation and translation through an MJCF
joint constraint. Pitch sets the axial advance per turn. The gripper strokes supply
the load and the travel check measures the result.
