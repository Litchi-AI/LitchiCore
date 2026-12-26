# Layered solid deformation and fracture

[`DeviceLayeredFEM`](../../layered_fem.py) predicts deformation and
separation in a layered solid. It removes each tetrahedron's rigid
rotation before computing elastic stress. It then balances inertia,
elasticity, interface forces and contact.

The solver samples opening and sliding at several depths across each
interface. A bent strip can open on one side while the other stays
compressed. Pure normal compression causes no opening damage. Damage
can only increase, and the solver recomputes motion with the weakened
interfaces.
