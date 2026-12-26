# Meat cutting

A chef's knife presses and draws through a pork loin on a cutting board.
A Panda starts with its padded parallel jaws closed around the handle.
The seven-joint arm uses bounded inverse kinematics and the shared Panda URDF.
Forward kinematics supply reachable edge targets to the force-limited drive.
The Newton body combines the gripper and knife masses under a rigid grasp
with fixed orientation. Blade contact and cutting resistance affect this body.
The arm links follow the solved grasp pose by inverse kinematics at capture.
This reduction assumes no jaw slip and omits independent finger and arm dynamics. After the slice detaches, the
blade pushes it sideways before lifting clear.

Newton VBD integrates a volumetric tetrahedral mesh with a stable
Neo-Hookean material and a softer fat cap. The fixed slicing plane contains
coincident nodes joined by area-weighted cohesive bonds. Near the engaged
edge, each bond resists relative blade travel with equal and opposite forces
on the knife and its paired nodes. The work over the 1.2 mm process distance
pays the area-weighted `meat.fracture_j_m2` budget before the bond releases.
The paired nodes retain their mass and velocity as the cut opens.
The cut surface appears as the bonds at its triangle corners release.
The model uses illustrative elastic parameters and one mesh-aligned slice.
[Newton VBD](https://newton-physics.github.io/newton/latest/solvers/vbd.html)
[DiSECt](https://arxiv.org/abs/2105.12244)

Run the scene headlessly from the `LitchiSim/` directory.

```bash
uv run --locked litchisim run meat-cutting --headless
```

Capture and render into a fresh output directory.

```bash
uv run --locked python -m demos.food.meat_cutting.render_ovrtx \
  --out outputs/meat_cutting/new_run \
  --python .venv-ovrtx/bin/python
```

The run archives sampled positions and velocities, tetrahedra, knife poses,
Panda joint angles, world-frame drive forces, and bond failure times in `states.npz`. Drive forces
include the controller's gravity compensation. OVRTX replays the solved exterior and
cut surfaces from `bundle/episode.usdc` and writes `render/meat-cutting.mp4`.
Use `--capture-only` to omit rendering. Set `meat.cut_enabled: false` for a
press-and-release control that measures compression and recovery with the
bonds retained.

## Solver scope

The candidate in [the cutting model](physics.py) is the traction and bond release
response to blade work. The bevel normal correction belongs to that contact model.
Isolate the bond layout and tool input before comparing work to separation across
materials.

## CUDA execution

`sim.num_envs` selects independent Newton VBD worlds. They share the
reference mesh and prescribed paths. Positions, contacts, seam state,
drive forces and the separation decision remain on the selected CUDA
device. `custom.impedance` supplies the force-limited drive.
`samples.py` reduces per-world contact and volume measurements and
evaluates the slice gap on device. Single-precision ordering can affect
the exact separation time. Rendering samples world zero.

Run `python -m benchmarks.impedance_cut --num-envs 4 --controls --output "$OUT/control.json"`
for alternating cutting and press-only worlds followed by a reset and
full replay. The [benchmark guide](../../../benchmarks/README.md)
describes the full episode sweep.
