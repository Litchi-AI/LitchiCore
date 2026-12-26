# Temperature transport on particles

[`ParticleThermalSolver`](../../particle_thermal.py) carries temperature
with each moving particle. Nearby particles exchange heat in proportion
to their temperature difference, with less exchange at greater distance
and none beyond the support radius. Each step also adds prescribed
heating and cooling toward ambient temperature.

Two isolated particles within range, with no external heating or
cooling, undergo equal and opposite temperature changes. This model
covers temperature diffusion without phase change.
