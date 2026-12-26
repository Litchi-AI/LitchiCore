"""Normal penalty diagnostics for VBD films, using Newton's contact feature ownership."""

import warp as wp
from newton._src.geometry.soft_contacts_mesh import (
    _make_soft_contact_filter_data,
    _soft_contact_force_enabled,
    _SoftContactFilterData,
)


@wp.kernel(enable_backward=False)
def _contact_load(
    count: wp.array(dtype=int), contact_filter: _SoftContactFilterData,
    indices: wp.array(dtype=wp.vec3i), barycentric: wp.array(dtype=wp.vec3),
    shape: wp.array(dtype=int), body_pos: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float), margin: wp.array(dtype=float),
    shape_body: wp.array(dtype=int), body_q: wp.array(dtype=wp.transform), group_of: wp.array(dtype=int),
    first: int, soft_ke: float, shape_ke: wp.array(dtype=float),
    load: wp.array(dtype=float), touching: wp.array(dtype=int), deepest: wp.array(dtype=float),
    reaction: wp.array(dtype=wp.vec3),
):
    k = wp.tid()
    if k >= count[0]:
        return
    s = shape[k]
    corners = indices[k]
    if s < 0 or corners[0] < first:
        return
    group = group_of[s]
    if group < 0:
        return
    # Full-surface collision retains redundant triangle candidates for recovery.
    if not _soft_contact_force_enabled(k, contact_filter):
        return

    # VBD evaluates each vertex, edge or face once at its barycentric point.
    weights = barycentric[k]
    p = weights[0] * q[corners[0]]
    r = radius[corners[0]]
    for j in range(1, 3):
        i = corners[j]
        if i >= 0:
            p += weights[j] * q[i]
            r = wp.max(r, radius[i])
    body = shape_body[s]
    x = body_pos[k]
    if body >= 0:
        x = wp.transform_point(body_q[body], x)
    gap = wp.dot(normal[k], p - x)
    overlap = r + margin[s] - gap
    if overlap > 0.0:
        ke = 0.5 * (soft_ke + shape_ke[s])
        force = ke * overlap
        if reaction:
            wp.atomic_add(reaction, group, -normal[k] * force)
        wp.atomic_add(load, group, force)
        wp.atomic_add(touching, group, 1)
        if deepest:
            wp.atomic_max(deepest, group, margin[s] - gap)


def measure_normal_load(model, state, contacts, group_of, load, touching, *, first=0, deepest=None, surface=None):
    """Overwrite normal penalty (N) and loaded contact count per shape group at the last substep.

    Ignore negative groups and particles before the film. The optional surface tuple records the full normal
    sum, count and reaction on the rigid shape in world axes (N), without friction or damping.
    The optional deepest output measures reach into the film mid-surface past the skin (m).
    """
    load.zero_()
    touching.zero_()
    if deepest is not None:
        deepest.fill_(-1.0)
    reaction = None
    if surface is not None:
        reaction = surface[2]
        reaction.zero_()
    c = contacts
    contact_filter = _make_soft_contact_filter_data(model, c, state.particle_q, state.body_q)
    wp.launch(
        _contact_load, dim=c.soft_contact_max, device=state.particle_q.device,
        inputs=[c.soft_contact_count, contact_filter, c.soft_contact_indices, c.soft_contact_barycentric,
                c.soft_contact_shape, c.soft_contact_body_pos, c.soft_contact_normal, state.particle_q,
                model.particle_radius, model.shape_margin, model.shape_body, state.body_q, group_of, first,
                model.soft_contact_ke, model.shape_material_ke, load, touching, deepest, reaction],
    )
    if surface is not None:
        # Record the same unrounded readings used by the grip controller.
        wp.copy(surface[0], load)
        wp.copy(surface[1], touching)
