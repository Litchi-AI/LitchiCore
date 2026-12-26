"""Force-limited translational impedance actuation in world SI coordinates."""
import warp as wp


@wp.func
def impedance_force(
    position: wp.vec3,
    velocity: wp.vec3,
    target: wp.vec3,
    stiffness: wp.vec3,
    damping: wp.vec3,
    feedforward: wp.vec3,
    force_limit: float,
):
    """Diagonal PD plus feedforward, with a spherical total-force limit."""
    force = wp.cw_mul(stiffness, target - position) - wp.cw_mul(damping, velocity) + feedforward
    size = wp.length(force)
    if size > force_limit:
        force *= force_limit / size
    return force
