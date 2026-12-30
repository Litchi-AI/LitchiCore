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

The [faucet](../../../../../../../demos/household/run_and_shut_a_faucet/gpu.py)
evaluates the device function after each MuJoCo Warp hand and
cartridge contact step. The aperture follows the measured angle.
The outlet discharges into air, so a nonpositive pressure difference
emits no water. The fixture carries the jet reaction of magnitude
`ρ Q² / A_out`. Water parcels reach a horizontal drain plane after
ballistic flight. Independent queues retain their mass, launch speed
and arrival time across closure and reopening. A CUDA mask resets
selected fixtures including all parcels still in flight.

[check_online_flow.py](../../../../../../../benchmarks/check_online_flow.py)
can run a full faucet controller with zero pressure and failed regrasp
controls. The separate SPH replay resolves basin impact and runoff.
