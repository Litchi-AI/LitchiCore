# Meat cutting

A chef's knife presses and draws through a pork loin on a cutting board.
A Panda starts with its padded parallel jaws closed around the handle.
The seven-joint arm uses bounded inverse kinematics and the shared Panda URDF.
Forward kinematics supply reachable edge targets to the force-limited drive.
The Newton body combines the gripper and knife masses under a rigid grasp
with fixed orientation. Blade contact and cutting resistance affect this body.
The arm links follow the solved grasp pose by inverse kinematics at capture.
This reduction assumes no jaw slip and omits independent finger and arm dynamics.
When a section separates, the blade nudges the slice before lifting clear.

Run from the LitchiSim directory. The second command shifts the knife 14 mm
to the left on identical stock.

```bash
uv run --locked litchisim run meat-cutting --headless
uv run --locked litchisim run meat-cutting --headless --set knife.offset_x_m=-0.014
```

`meat.slice_thickness_m` sets the nominal target measured from the right
end of the loin. `knife.offset_x_m` shifts that target. Neither changes the
stock mesh. Set `meat.cut_enabled: false` to press and release the intact
loin and measure elastic recovery.

## Solver scope

[Newton VBD](https://newton-physics.github.io/newton/latest/solvers/vbd.html)
integrates a tetrahedral mesh with a stable Neo-Hookean material and a
softer fat cap. The [mesh](geometry.py) has `meat.cells[0]` equal-width
slabs. Every internal section has coincident pairs of vertices with
area-weighted cohesive springs. Each vertex retains the mass of its incident
tetrahedra and its solved velocity through fracture. The board provides
normal support and friction.

In [physics.py](physics.py) each pair samples the material between the
midpoints of its two adjacent, deforming cells. When the finite knife edge
overlaps that interval the intact pair bears against the underside. Newton
reports the local compressive load at the final contact iterate. During a
draw, the local load and bevel slope limit cutting resistance, which
saturates at the bond's fracture energy divided by a 1.2 mm process length.
The relative edge displacement against the two vertices determines the
work. Equal and opposite tractions act on the vertices and dynamic knife
in the next substep. An unloaded region accrues no work.
At `meat.fracture_j_m2` times the local reference area the spring and its
damping release permanently. The blade then pushes the two sides apart
along the bevel. A triangle becomes visible when all three corners release.
See also [DiSECt](https://arxiv.org/abs/2105.12244).

The material parameters are illustrative. Fracture is restricted to
mesh-aligned transverse sections with a fixed blade orientation. The default
spacing is 11.25 mm. The actual edge can load material between planes and
each released vertex can move, but a cut is resolved to the local section.
Near a cell boundary an angled or drifting path can damage neighboring
sections and leave a bridge. The default verification requires one complete
progressive cut, a median opening over 8 mm and positive element volumes.

## CUDA execution

`sim.num_envs` selects independent Newton VBD worlds. They share the
reference mesh and nominal drive knots. The force-limited
`custom.impedance` drive, vertex state, contact loads, bond histories,
section counts and separation decisions remain on the selected CUDA
device. `samples.py` reduces per-world deformation statistics.
Single-precision ordering can affect the exact separation time.

Run the mixed control and reset check and a full-episode benchmark with
an existing output directory.

```bash
python -m benchmarks.check_meat_cut --output "$OUT/meat-control.json"
python -m benchmarks.impedance_cut --num-envs 1 --output "$OUT/meat-1.json"
```

The control check changes the drive after graph capture, tests displaced,
shallow, airborne and disabled strokes, then permutes the worlds on replay.
The [benchmark guide](../../../benchmarks/README.md) describes the
synchronized timing windows. A successful full cut releases one section's
worth of bonds. `total_bonds` counts the complete stock.

## Capture

Capture and render into a fresh output directory.

```bash
uv run --locked python -m demos.food.meat_cutting.render_ovrtx \
  --out "$OUT/meat_capture" --python .venv-ovrtx/bin/python
```

The run archives sampled positions and velocities, tetrahedra, knife poses,
Panda joint angles, world-frame drive forces and bond failure times in
`states.npz`. Drive forces include gravity compensation. `seam_pairs` lists
all material pairs in section order. The default film shows the solved motion of world zero
at a butcher's prep station in 1920 × 1080 at the recorded frame rate.
[The presentation code](look) builds the set and replays the recorded
nodes, bond failures, knife and arm poses. Use `--capture-only` to skip rendering.

The station film is written to `station/<key>/meat-cutting.mp4`. The key
depends on the recording, frame size, sample count and drawing code.
Rerunning with `--render-only` fills missing frames. Each renderer run
keeps its scene and maps in a separate `take-*` directory. To replay
the plain `bundle/episode.usdc` at the capture resolution, select
`--look studio`. That preset writes `render/meat-cutting.mp4`.

```bash
python -m demos.food.meat_cutting.render_ovrtx --out "$OUT/meat_capture" --render-only
python -m demos.food.meat_cutting.render_ovrtx --out "$OUT/meat_capture" --render-only --still 8 62
python -m demos.food.meat_cutting.render_ovrtx --out "$OUT/meat_capture" --render-only --look studio
```
