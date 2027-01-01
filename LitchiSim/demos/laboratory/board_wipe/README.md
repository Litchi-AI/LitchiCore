# Chalkboard wiping

A gantry gripper wipes chalk from a slate board with a felt eraser. This is an
independent laboratory demo with default config `configs/board_wipe.yaml`.
Whiteboard wiping has its own [demo entry](../board_wipe_whiteboard/README.md).

[![Chalkboard wiping rendered with NVIDIA OVRTX](../../../media/demos/chalkboard-wiping.gif)](../../../media/demos/chalkboard-wiping.mp4)

The video shows the full chalk wipe at normal speed; the preview runs at twice
that speed. Measured per-cell felt contact drives chalk pickup, redistribution
and dust, so wiped regions can retain chalk residue. The Panda arm is visual;
the gantry gripper drives the physical contact.

## Solver scope

[`ChalkField`](../_board_wipe/chalk.py) predicts transfer between loose chalk,
surface pores and felt from normal load and sliding motion. Replay prescribed loads
and slip on a board patch to check chalk removal and retention independently of the
gripper. The dry-erase model uses different material states.

## Reproduce

### Simulate

Simulation requires CUDA and the locked Newton 1.9 / Warp 1.20.1 / MuJoCo Warp
4.1 environment. Run commands from the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets board-wipe --fetch
uv run --locked litchisim run board-wipe --headless
uv run --locked litchisim run board-wipe --headless --duration 0.1
```

`board-wipe` requires `medium: chalk`. Use `board-wipe-whiteboard` for marker
configurations. The runner verifies grip drift, tray containment and chalk
transfer during a sufficiently long wipe; a short smoke checks initialization
and contact stability.

### Render with OVRTX

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render board-wipe \
  --out outputs/board_wipe/run_001
```

The run writes `bundle/` and `render/demo.mp4`. Use `--capture-only` to
export the solved bundle without rendering. The default film lights the
recorded scene in a classroom. Four fixed views follow the three passes
and the release. Use `--source-view` to keep the configured comparison camera.
The classroom layout and cuts are designed for the default chalkboard plan.

Replay a capture without simulating again in an activated OVRTX environment.

```bash
litchisim demo render board-wipe --bundle outputs/board_wipe/run_001/bundle \
  --out outputs/board_wipe/replay
```

Use a fresh output directory for each run. `--range FIRST LAST` takes
inclusive zero-based source frames and can be repeated. `--png` keeps
lossless frames. For a quick still sheet, add
`--stills 0 204 382 488 --width 960 --height 540 --samples 24` to produce
four PNGs in `render/rgb/`. The film uses 64 samples per pixel and spatial
OptiX denoising. At this setting each camera warms up separately and the
native H.264 segments are joined without re-encoding.

The USD environment adds only scenery, lighting, lens settings and surface
finishes. The 2400 × 1800 writing patch and the working face of the felt
keep the recorded albedo sequences. Slate grain, the wool edge and the
wood finish are static in local coordinates. No wipe masks or airborne
particles are added during rendering.

See the [shared implementation](../_board_wipe/README.md) for configuration and
model boundaries and [SOURCE.md](../_board_wipe/SOURCE.md) for attribution.
