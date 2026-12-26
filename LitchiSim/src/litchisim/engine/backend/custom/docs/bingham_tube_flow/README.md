# Bingham tube flow

[`bingham_tube_flow`](../../hydraulics.py) predicts how fast a yield-stress
fluid flows through a tube of radius `r` and length `L`. The pressure drop
`Δp` produces wall shear stress `τw = abs(Δp) r / (2 L)`. Flow starts only
when `τw` exceeds the yield stress `τy`. A central plug then moves with the
surrounding fluid. With `a = τy / τw`, the flow is the Newtonian tube flow at
the plastic viscosity times `1 - 4a/3 + a⁴/3`. Reversing the pressure drop
reverses the flow.
