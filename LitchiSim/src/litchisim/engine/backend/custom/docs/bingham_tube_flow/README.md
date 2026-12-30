# Bingham tube flow

[`bingham_tube_flow`](../../hydraulics.py) predicts how fast a yield-stress
fluid flows through a tube of radius `r` and length `L`. The pressure drop
`Δp` produces wall shear stress `τw = abs(Δp) r / (2 L)`. Flow starts only
when `τw` exceeds the yield stress `τy`. A central plug then moves with the
surrounding fluid. With `a = τy / τw`, the flow is the Newtonian tube flow at
the plastic viscosity times `1 - 4a/3 + a⁴/3`. Reversing the pressure drop
reverses the flow.

[`bingham_tube_flow_batch`](../../hydraulics_batch.py) evaluates one tube
per CUDA world in float64. The device function `bingham_tube_flow` uses
`(1 - a)² (3 + 2a + a²) / 3` to preserve small rates near yield. Cake
piping uses this function to build its shared 5 Pa lookup table on the
device. Its pressure and discharged volume remain independent per world.

[Toothpaste](../../../../../../../demos/household/toothpaste/online.py)
uses the signed law at a one-way outlet. The pressure comes from the
squeeze joint's displaced volume less the dose, plus a gravity head.
The floor on the driving pressure models discharge to air. Pressure
loads the wall, and the jet momentum and falling contents' weight
change the load on the carried tube. The independent reservoir states
support a CUDA reset mask. The coupled single-scene material path
admits only complete particle layers and accounts for the residual
volume at the die.

[Soft serve](../../../../../../../demos/food/dispense_soft_serve/online.py)
solves a common flux through three Bingham sections on CUDA. A rack
translates the contact-driven hinge angle to open area. The solver
sums the sections' pressure drops at a trial flux. Each section
has resistance `R` and yield pressure `y`. Its pressure above yield is
bounded by `R Q + sqrt(y R Q / 2)` for a positive flux `Q`. The solver
inverts the summed bound for a starting flux, then uses the derivative
of the common pressure drop for four Newton corrections. The pressure also sets dry friction
on the gate. An exhausted reservoir, closed gate or sub-yield driving
pressure stops admission. The cup load comes from native MPM impulses.
The multi-world hinge model ends at the nozzle.

Use [check_online_flow.py](../../../../../../../benchmarks/check_online_flow.py)
for rigid contact and hydraulic stepping. Run the full demos for
particle transport, deposition and retention.
