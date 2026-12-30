# Circular tube resistance

[`tube_resistance`](../../hydraulics.py) gives the pressure drop needed
per unit volume flow through a straight circular tube. For steady,
fully developed laminar flow of a Newtonian fluid, the resistance is
`R = 8 μ L / (π r⁴)`, where `μ` is dynamic viscosity, `L` is tube length
and `r` is the **inner radius**. Divide the pressure drop by `R` to get
flow in m³/s with SI inputs. Doubling the radius cuts resistance by a
factor of 16.

[`tube_resistance_batch`](../../hydraulics_batch.py) writes one float64
resistance per CUDA world. Supply vectors of viscosity, length and radius
and a preallocated output vector. Pass a zeroed int32 status vector to
retain invalid inputs across launches until reset. A valve can use the
output and status directly in the same stream.
