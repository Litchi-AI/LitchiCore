# Fracture of a deformable shell

[`DeviceFractureShell`](../../fracture_shell.py) predicts how a thin shell
bends and tears. Neighbouring triangles have separate corners joined by
cohesive bonds and bending hinges. Extended position-based dynamics (XPBD)
solves their motion under loads and contact.

The solver uses bond forces and hinge moments to estimate how far each
interface opens. As the maximum opening increases beyond the onset of damage,
the interface loses strength until it breaks. Unloading cannot heal a broken
bond. Cracks follow mesh edges.

During acquisition, a spherical pad can capture corners under positive
normal load. Each spring has a finite share of the pad force budget.
For a sliding grip, callers can run [`slide_patch`](../../fracture_shell_grip.py)
after a command step. At the friction limit, excess tangential displacement
moves the anchor along the sphere. Corners that leave the original capture
region escape. Keep the slip vector per corner and clear it on release.
The last substep's pad and grip multipliers divided by the squared substep
duration give the loads for coupling to a dynamic tool.

Particle self-contact uses a CUDA radix sort of spatial cells. Each
world has its own range of cell keys. Cells wrap within one world and
use a distance test in physical coordinates to discard distant aliases.
Separated copies of a shared rest vertex use their own contact test.
The model omits edge and face continuous collision detection.
