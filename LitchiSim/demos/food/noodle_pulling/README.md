# Noodle pulling

The [GPU strand backend](../../../src/litchisim/engine/backend/custom/strand_batch.py) advances an extensible centreline with plastic rest lengths, conserved segment volumes and finite-radius self-contact. The demo supplies the tapered initial profile, floor and moving grip constraints.

Two Panda arms pull and fold a short dough log over a work surface. The
first arm receives both bundles of ends while the second catches the
solved bends. Four folds produce sixteen visible spans of the same strand.
[Hand-pulled noodle technique](https://pacificasiamuseum.usc.edu/wp-content/uploads/2024/06/Crossroads-Gallery-_Final-Text.pdf)

An extensible centreline represents the dough. A coupled implicit solve
minimises the inertial and axial elastic energy at each substep. Tensile strain
beyond the yield point increases the rest lengths, and strain hardening
limits local thinning.
Every segment retains its material volume. Its current length determines
its cross-section, including in the OVRTX surface mesh. Finite-radius
segment contact and worktop contact constrain the moving strand.

The controller gathers the previous grips and attaches to the actual
positions of the new bends within the catching reach. The grip attachments
preserve the material indices and current positions at each handoff.
Panda inverse kinematics tracks the prescribed grips at each capture frame.
The demo uses kinematic grip constraints, a centreline material model and
illustrative parameters. The final bends remain connected.

```bash
uv run --locked litchisim demo assets noodle-pulling --fetch
uv run --locked litchisim run noodle-pulling --headless
uv run --locked python -m demos.food.noodle_pulling.render_ovrtx \
  --out outputs/noodle_pulling/new_run \
  --python .venv-ovrtx/bin/python
```

The native scene requires CUDA, including single-world runs. Set
`sim.device` and `sim.num_envs` to choose the device and batch size.
The [grip controller](gpu.py) uses the prescribed phase durations and
computes catches from each solved centreline. A block-tridiagonal Newton
solve, energy search and capsule contact run in float64. Contact order
and reductions can change individual fold shapes. Compare handoff reach,
crossings, gap and diameter in addition to reviewing the recording.
The SciPy implementation in `control.Pulling` is an offline reference.
`observe()` refreshes the first world's host mirror. `verify()` checks the
whole batch and reports the first world's sequence.

Before moving a grip, the controller checks the furthest point in the
bundle against that world's reach. A miss leaves the old pins in place,
holds the hands still and lets the strand continue to move under load.
The device records the first missed substep per world in `m.missed`.
Verification rejects any miss and reports the fold, time and distance.
Run `python -m benchmarks.check_noodle_grasp` to exercise missed handoffs,
missed catches, isolation and reset. Reach is a geometric capture model.
It does not resolve jaw contact pressure or slip.

The run writes `record.npz` (the solved centreline at every step, segment volumes,
grips and arm joints), `observations.json` (fold events and measured diameters), the
film `render/noodle-pulling.mp4` and a short loop, `render/noodle-pulling-loop.mp4`.
`--capture-only` and `--render-only` split the run; `--take 0:64` renders only those
film frames.

## Film

[look/](look/) replays the record in a noodle shop. Geometry, maps and lights are
generated; the shots are listed in the [configuration](../../../configs/noodle_pulling.yaml).
Motion blur averages 3 to 14 renders inside a 1/60 s shutter, with positions
interpolated between neighbouring 10 ms solver states.

The picture differs from the simulation in these ways:

- The dough skin passes through every solved node and keeps the segment volumes. Its
  4% ripple and its flour pattern are drawn on.
- The solver pins the gripped nodes and ignores the plates, so `jaw_half_gap` spans the
  pinned nodes only and jumps at each hand-over. The film [recomputes the
  opening](look/robots.py) from the dough between the plates and smooths it.
- The solver has no contact between the dough and the hands. While the receiving hand
  slides down to the loop, its wrist grazes the hanging dough; the film shows most of
  those moments from the side.
- The arms keep their recorded joints and show Franka's FR3 covers, whose bounds match
  the Panda links to within 4 mm.

## Solver scope

The [strand model](../../../src/litchisim/engine/backend/custom/strand_batch.py)
couples implicit axial elasticity, plastic flow and segment self-contact. Count
self-contact with the strand update. A task using only the axial elastic step gets
credit for that response alone. A tension test below yield isolates it from flow and
contact.
