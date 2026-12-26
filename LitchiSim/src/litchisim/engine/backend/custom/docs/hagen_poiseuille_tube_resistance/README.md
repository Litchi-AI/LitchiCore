# Circular tube resistance

[`tube_resistance`](../../hydraulics.py) gives the pressure drop needed
per unit volume flow through a straight circular tube. For steady,
fully developed laminar flow of a Newtonian fluid, the resistance is
`R = 8 μ L / (π r⁴)`, where `μ` is dynamic viscosity, `L` is tube length
and `r` is the **inner radius**. Divide the pressure drop by `R` to get
flow in m³/s with SI inputs. Doubling the radius cuts resistance by a
factor of 16.
