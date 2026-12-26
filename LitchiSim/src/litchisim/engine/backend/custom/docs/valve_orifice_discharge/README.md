# Valve discharge with line resistance

[`liquid_orifice_flow`](../../../../../../../demos/household/run_and_shut_a_faucet/outlet.py)
computes the flow through a valve and its supply tube. Both carry the same
flow. The tube's pressure loss grows linearly with the flow rate. At a fixed
opening, the valve's loss grows with the square of the flow rate. The solver
finds the flow whose two losses add up to the available pressure drop. Closing
the aperture stops flow. Reversing the pressure difference reverses the flow.
