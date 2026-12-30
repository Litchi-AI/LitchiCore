# Temperature transport on particles

[`ParticleThermalSolver`](../../particle_thermal.py) carries temperature
with each moving particle. Nearby particles exchange heat in proportion
to their temperature difference, with less exchange at greater distance
and none beyond the support radius. Each step also adds prescribed
heating and cooling toward ambient temperature.

Two isolated particles within range, with no external heating or
cooling, undergo equal and opposite temperature changes. This model
covers temperature diffusion without phase change.


The forward-only CUDA path accepts `stream_worlds=N` for equal-size
worlds in contiguous ranges. Positions and temperature are packed in
cell order after sorting. This lets adjacent threads read contiguous
neighbour samples. Each thread writes the temperature of one stable
particle ID. Inner thermal substeps refresh the sorted temperature field
while holding positions fixed. The model checks world-local neighbour
capacity, stability and finite state at the validation boundary.
