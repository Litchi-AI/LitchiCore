# Irreversible loss of snow bonds

[`SinterBondDamage`](../../../../../../../demos/household/shovel_snow/physics.py)
compares each particle's plastic volume ratio `Jp` with its initial value
`Jp0`. If `abs(log(Jp / Jp0))` exceeds the fracture threshold, the particle
loses cohesion and tensile strength but retains friction and a pressure
response. Both compression and expansion can break a bond. Restoring the
original volume cannot heal it.

The shovel task keeps damage per particle on separate MPM grids. The load
returned by each blade controls its own drive speed. An explicit reset
restores the selected worlds' authored basal layer and strength fields.
Run `python -m benchmarks.check_material_feedback` for the strain and brake
checks, and `python -m benchmarks.check_snow_drive` for the coupled reset.
