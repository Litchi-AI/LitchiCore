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
export the solved bundle without rendering.

See the [shared implementation](../_board_wipe/README.md) for configuration and
model boundaries and [SOURCE.md](../_board_wipe/SOURCE.md) for attribution.
