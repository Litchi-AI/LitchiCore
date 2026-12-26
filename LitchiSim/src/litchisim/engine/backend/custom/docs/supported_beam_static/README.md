# Static response of a supported beam

[`SupportedBeam.solve`](../../beam.py) finds how far a loaded Timoshenko beam
deflects and how much force each support carries. Each section can rotate and
move transversely. The supports fix displacement but allow rotation. The
stiffness matrix balances bending and shear against the applied loads.

For a prescribed depth, the [load response](../../beam_batch.py) uses the
deflection under a unit force to find the force needed beyond preload. A 2 N
central load on a symmetric, simply supported beam gives a 1 N reaction at
each end.
