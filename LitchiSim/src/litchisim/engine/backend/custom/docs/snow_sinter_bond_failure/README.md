# Irreversible loss of snow bonds

[`SinterBondDamage`](../../../../../../../demos/household/shovel_snow/physics.py)
compares each particle's plastic volume ratio `Jp` with its initial value
`Jp0`. If `abs(log(Jp / Jp0))` exceeds the fracture threshold, the particle
loses cohesion and tensile strength but retains friction and a pressure
response. Both compression and expansion can break a bond. Restoring the
original volume cannot heal it.
