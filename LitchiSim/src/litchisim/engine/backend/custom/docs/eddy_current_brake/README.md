# Eddy current braking

[`LinearEddyBrake.force_N`](../../eddy_current.py) models the drag on
a conductor moving slowly through a magnetic field. If a fraction `a` of
its length is in the field, the force is `F = -c a v`, where `c` is the
full-coverage damping coefficient and `v` is the signed relative velocity.

The [device calculation](../../eddy_current_batch.py) gives zero drag
outside the field and half the full drag at half coverage. Reversing
motion reverses the force while energy still dissipates.
