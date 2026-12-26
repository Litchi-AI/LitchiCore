"""Blender-only continuity for physically coincident peel boundary vertices."""
from __future__ import annotations

import math


def validate_seam_pair_spacing(body_points_m, peel_points_m, *, max_gap_m=.0001,
                               eligible=None):
    """Reject a merge when selected points from different pairs are too close.

    Inputs contain corresponding boundary points, optionally over a complete
    trajectory. MergeByDistance may operate globally only after this check
    proves that every point in range belongs to its designated partner.
    """
    import numpy as np

    body, peel = (np.asarray(x, dtype=np.float64) for x in (body_points_m, peel_points_m))
    if body.ndim == 2:
        body, peel = body[None], peel[None]
    if (body.ndim != 3 or body.shape != peel.shape or body.shape[2] != 3
            or not body.shape[1] or not np.isfinite(body).all() or not np.isfinite(peel).all()
            or not math.isfinite(max_gap_m) or not 0 < max_gap_m <= .0001):
        raise ValueError('seam spacing requires finite corresponding boundary trajectories')
    mask = np.ones(body.shape[:2], dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if mask.ndim == 1:
        mask = mask[None]
    if mask.shape != body.shape[:2]:
        raise ValueError('seam eligibility must match the trajectory pairs')
    minimum = math.inf
    for frame_index, (a, b, active) in enumerate(zip(body, peel, mask)):
        a, b = a[active], b[active]
        if len(a) < 2:
            continue
        points = np.concatenate((a, b))
        pairs = np.tile(np.arange(len(a)), 2)
        distance = np.linalg.norm(points[:, None] - points[None], axis=2)
        value = float(distance[pairs[:, None] != pairs[None]].min())
        if value <= max_gap_m:
            raise ValueError(f'nonpartner seam points enter merge range at sample {frame_index}: {value} m')
        minimum = min(minimum, value)
    return {'checked_frames': len(body), 'merge_distance_m': max_gap_m,
            'minimum_nonpartner_gap_m': None if math.isinf(minimum) else minimum}


def add_closed_seam_render_surface(body, peel, body_vertex_ids, peel_vertex_ids, *,
                                   max_gap_m=.0001, opening_frames=None):
    """Share shading at closed seams; stop sharing after their first opening.

    The solver/cache meshes remain separate. Only explicitly selected exterior
    boundary points enter the render merge, excluding the core. A seam may be
    welded only within ``max_gap_m``; optional per-pair opening frames disable
    it irreversibly. Evaluate this modifier in render mode, keeping the source
    viewport geometry available for cache and collision identity checks.
    Validate the entire cached trajectory with ``validate_seam_pair_spacing``
    before installation; this function also checks the current evaluated pose.
    """
    import bpy

    scale = tuple(body.matrix_world.to_scale())
    if (any(not math.isfinite(x) or x <= 0 for x in scale)
            or max(scale)-min(scale) > 1e-6 * max(scale)):
        raise ValueError('closed seam render merge requires a positive uniform body scale')
    gram = body.matrix_world.to_3x3().transposed() @ body.matrix_world.to_3x3()
    if any(abs(gram[i][j]) > 1e-6 * scale[0]**2 for i in range(3) for j in range(3) if i != j):
        raise ValueError('closed seam render merge cannot use a sheared body transform')

    body_ids, peel_ids = tuple(body_vertex_ids), tuple(peel_vertex_ids)
    if (body.type != 'MESH' or peel.type != 'MESH' or body == peel
            or not body_ids or len(body_ids) != len(peel_ids)
            or len(set(body_ids)) != len(body_ids) or len(set(peel_ids)) != len(peel_ids)
            or not math.isfinite(max_gap_m) or not 0 < max_gap_m <= .0001):
        raise ValueError('closed seam requires matching unique exterior pairs and a gap <= 0.1 mm')
    for ids, obj in ((body_ids, body), (peel_ids, peel)):
        if any(not isinstance(i, int) or i < 0 or i >= len(obj.data.vertices) for i in ids):
            raise ValueError('closed seam vertex is outside the source mesh')
    if opening_frames is not None:
        opening_frames = tuple(opening_frames)
        if len(opening_frames) != len(body_ids) or any(math.isnan(x) or x == -math.inf for x in opening_frames):
            raise ValueError('closed seam opening frames must match the source pairs')

    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj, ids in ((body, body_ids), (peel, peel_ids)):
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if max(ids) >= len(mesh.vertices):
            evaluated.to_mesh_clear()
            raise ValueError('evaluated seam lost source vertex IDs')
        points.append([tuple(evaluated.matrix_world @ mesh.vertices[i].co) for i in ids])
        evaluated.to_mesh_clear()
    active = ([True] * len(body_ids) if opening_frames is None else
              [bpy.context.scene.frame_current < x for x in opening_frames])
    validate_seam_pair_spacing(*points, max_gap_m=max_gap_m, eligible=active)

    attribute_name = 'banana_closed_seam'
    opening_name = 'banana_seam_opening_frame'
    for obj, ids in ((body, body_ids), (peel, peel_ids)):
        if obj.data.attributes.get(attribute_name) or obj.data.attributes.get(opening_name):
            raise ValueError('closed seam render surface already exists')
        obj.data.attributes.new(attribute_name, 'BOOLEAN', 'POINT')
        obj.data.attributes.new(opening_name, 'FLOAT', 'POINT')
        # Adding a layer may reorder CustomData and invalidate an earlier RNA
        # layer reference. Reacquire both after allocation before writing.
        attribute = obj.data.attributes[attribute_name]
        opening = obj.data.attributes[opening_name]
        for offset, vertex_id in enumerate(ids):
            attribute.data[vertex_id].value = True
            opening.data[vertex_id].value = (
                float(opening_frames[offset]) if opening_frames is not None
                and math.isfinite(opening_frames[offset]) else 1e9)

    group = bpy.data.node_groups.new('Physical closed exterior continuity', 'GeometryNodeTree')
    group.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    group.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    original = group.nodes.new('NodeGroupInput')
    result = group.nodes.new('NodeGroupOutput')
    strip = group.nodes.new('GeometryNodeObjectInfo')
    strip.inputs['Object'].default_value = peel
    strip.transform_space = 'RELATIVE'
    strip.inputs['As Instance'].default_value = False
    join = group.nodes.new('GeometryNodeJoinGeometry')
    selected = group.nodes.new('GeometryNodeInputNamedAttribute')
    selected.data_type = 'BOOLEAN'
    selected.inputs['Name'].default_value = attribute_name
    opening = group.nodes.new('GeometryNodeInputNamedAttribute')
    opening.data_type = 'FLOAT'
    opening.inputs['Name'].default_value = opening_name
    time = group.nodes.new('GeometryNodeInputSceneTime')
    intact = group.nodes.new('FunctionNodeCompare')
    intact.data_type = 'FLOAT'
    intact.operation = 'LESS_THAN'
    eligible = group.nodes.new('FunctionNodeBooleanMath')
    eligible.operation = 'AND'
    merge = group.nodes.new('GeometryNodeMergeByDistance')
    merge.inputs['Mode'].default_value = 'All'
    merge.inputs['Distance'].default_value = max_gap_m / scale[0]
    # Solidify duplicates point attributes onto the inner sheet. Keep that
    # sheet out of the exterior seam selection, preserving source ID order.
    index = group.nodes.new('GeometryNodeInputIndex')
    original_point = group.nodes.new('FunctionNodeCompare')
    original_point.data_type = 'INT'
    original_point.operation = 'LESS_THAN'
    original_a = next(x for x in original_point.inputs if x.name == 'A' and x.type == 'INT')
    original_b = next(x for x in original_point.inputs if x.name == 'B' and x.type == 'INT')
    original_b.default_value = len(peel.data.vertices)
    outer_selected = group.nodes.new('FunctionNodeBooleanMath')
    outer_selected.operation = 'AND'
    exterior = group.nodes.new('GeometryNodeStoreNamedAttribute')
    exterior.data_type = 'BOOLEAN'
    exterior.domain = 'POINT'
    exterior.inputs['Name'].default_value = attribute_name
    smooth = group.nodes.new('GeometryNodeSetShadeSmooth')
    smooth.domain = 'FACE'
    group.links.new(original.outputs['Geometry'], join.inputs['Geometry'])
    group.links.new(strip.outputs['Geometry'], exterior.inputs['Geometry'])
    group.links.new(index.outputs['Index'], original_a)
    group.links.new(original_point.outputs['Result'], outer_selected.inputs[0])
    group.links.new(selected.outputs['Attribute'], outer_selected.inputs[1])
    group.links.new(outer_selected.outputs['Boolean'], exterior.inputs['Value'])
    group.links.new(exterior.outputs['Geometry'], join.inputs['Geometry'])
    group.links.new(join.outputs['Geometry'], merge.inputs['Geometry'])
    group.links.new(time.outputs['Frame'], intact.inputs['A'])
    group.links.new(opening.outputs['Attribute'], intact.inputs['B'])
    group.links.new(selected.outputs['Attribute'], eligible.inputs[0])
    group.links.new(intact.outputs['Result'], eligible.inputs[1])
    group.links.new(eligible.outputs['Boolean'], merge.inputs['Selection'])
    group.links.new(merge.outputs['Geometry'], smooth.inputs['Geometry'])
    group.links.new(smooth.outputs['Geometry'], result.inputs['Geometry'])
    modifier = body.modifiers.new('Physical closed exterior continuity', 'NODES')
    modifier.node_group = group
    modifier.show_viewport = False
    modifier.show_render = True
    modifier['merge_distance_world_m'] = max_gap_m
    modifier['body_uniform_world_scale'] = scale[0]
    peel.hide_render = True
    return modifier
