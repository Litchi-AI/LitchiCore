# Opening damage in a tensile bond

[`tensile_bond`](../../fiber_batch.py) predicts the axial force and
damage of a stretched fibre. Damage starts at 48% of the failure
extension and can only increase. For extension `u` and separation speed
`v`, the force along an intact or partly damaged bond is
`k (1 - D) u + c v`. Damage `D` weakens the spring of stiffness `k`.
The damping coefficient `c` stays fixed. Slack and broken bonds carry
no force. A broken bond stays force-free on reloading.

[`fiber_forces`](../../fibers.py) models an intact network. Its springs
and dampers act in both tension and compression and carry no damage
history.
