# Bilinear opening damage

[`cohesive_damage` and `_damage_value`](../../fracture_shell.py) turn an
interface opening `x` into a damage fraction. Damage is zero up to the
onset `d0` and reaches one at complete separation `df`. In between,
`D = df (x - d0) / (x (df - d0))` makes the remaining traction
`(1 - D) k x` fall linearly from its peak, where `k` is the initial
interface stiffness.

For onset at 1 mm and failure at 3 mm, a 2 mm opening gives 75% damage.
The caller retains the largest opening or damage to prevent healing
on unloading.
