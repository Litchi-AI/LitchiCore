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
