# Whiteboard wiping

A gantry gripper wipes dry-erase marker from a meeting-room whiteboard with a
felt eraser. This is an independent laboratory demo with default config
`configs/board_wipe_whiteboard.yaml`.

[![Whiteboard wiping rendered with NVIDIA OVRTX](../../../media/demos/whiteboard-wiping.gif)](../../../media/demos/whiteboard-wiping.mp4)

The video shows the full marker wipe at normal speed; the preview runs at twice
that speed. Per-cell felt contact drives ink pickup, wet smearing and residual
haze. The plan wipes selected notes while leaving the title and other regions
visible. The Panda arm is visual; the gantry gripper drives physical contact.

## Solver scope

[`InkField`](../_board_wipe/ink.py) predicts transfer and drying across the board
and felt from load and slip. Vary drying time and a prescribed wiping motion to
check residue independently of the gripper. This model tracks wet and dry ink
separately from the chalk transport model.

## Reproduce

### Simulate

Simulation requires CUDA and the locked Newton 1.9 / Warp 1.20.1 / MuJoCo Warp
4.1 environment. Run commands from the `LitchiSim/` directory:

```bash
uv run --locked litchisim demo assets board-wipe-whiteboard --fetch
uv run --locked litchisim run board-wipe-whiteboard --headless
uv run --locked litchisim run board-wipe-whiteboard --headless --duration 0.1
```

This entry requires `medium: marker`; chalk belongs to the separate
[chalkboard demo](../board_wipe/README.md). Its runner verifies grip drift, tray
containment, board material loss and felt uptake once wiping has begun.

### Render with OVRTX

```bash
uv run --locked --group ovrtx --python 3.12 litchisim demo render board-wipe-whiteboard \
  --out outputs/board_wipe_whiteboard/run_001
```

The run writes `bundle/` and `render/demo.mp4`. Use `--capture-only` to
export the solved bundle without rendering.

See the [shared implementation](../_board_wipe/README.md) for configuration and
model boundaries and [SOURCE.md](../_board_wipe/SOURCE.md) for attribution.
