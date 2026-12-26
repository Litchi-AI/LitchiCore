"""Longitudinal fiber traction for independent CUDA worlds."""

import warp as wp

from .fracture_shell import _damage_value


@wp.func
def tensile_bond(delta: wp.vec3, relative_velocity: wp.vec3, rest: float,
                 stiffness: float, damping: float, limit: float, previous: float):
    """Force on the first endpoint and irreversible opening damage.

    The second endpoint receives the opposite force. A slack or broken
    attachment exerts no force, including no viscous force.
    """
    length = wp.length(delta)
    extension = length - rest
    damage = wp.max(previous, _damage_value(wp.max(0.0, extension), 0.48 * limit, limit))
    force = wp.vec3()
    if extension > 0.0 and damage < 1.0:
        axis = delta / wp.max(length, 1.0e-12)
        speed = wp.dot(relative_velocity, axis)
        force = (stiffness * (1.0 - damage) * extension + damping * speed) * axis
    return force, damage
