# Valve discharge with line resistance

[`liquid_orifice_flow`](../../hydraulics.py)
computes the flow through a valve and its supply tube. Both carry the same
flow. The tube's pressure loss grows linearly with the flow rate. At a fixed
opening, the valve's loss grows with the square of the flow rate. The solver
finds the flow whose two losses add up to the available pressure drop. Closing
the aperture stops flow. Reversing the pressure difference reverses the flow.

[`liquid_orifice_flow_batch`](../../hydraulics_batch.py) evaluates independent
CUDA valves in float64. For positive aperture `A` and coefficient `Cd`,
the signed flow `Q` satisfies
`Δp = R Q + ρ Q abs(Q) / (2 (Cd A)²)`.
The linear resistance `R` can come directly from `tube_resistance_batch`.
The faucet's host controller still calls the scalar function through
[`outlet.py`](../../../../../../../demos/household/run_and_shut_a_faucet/outlet.py).
