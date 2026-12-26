# Viscous squeeze flow in a strip joint

[`StripSolver`](../../../../../../../demos/industrial/glue_two_boards/device_film.py)
predicts how a thin glue layer resists board motion. Each wet strip
contributes squeeze pressure from the Reynolds equation, shear from sliding
and attraction from its liquid bridge. The strips share one board velocity,
which determines the force, torque and flow out of the joint. At fixed wet
width and closing speed, halving the gap multiplies the viscous squeeze force
by eight.
