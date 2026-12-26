# Fracture of a deformable shell

[`DeviceFractureShell`](../../fracture_shell.py) predicts how a thin shell
bends and tears. Neighbouring triangles have separate corners joined by
cohesive bonds and bending hinges. Extended position-based dynamics (XPBD)
solves their motion under loads and contact.

The solver uses bond forces and hinge moments to estimate how far each
interface opens. As the maximum opening increases beyond the onset of damage,
the interface loses strength until it breaks. Unloading cannot heal a broken
bond. Cracks follow mesh edges.
