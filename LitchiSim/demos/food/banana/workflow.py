"""Control/replay examples for the banana asset, independent of a peel solver."""
from litchisim import blender as api
from .bindings import build_binding


def edit_example(source, *, output, frames="complete", blender=None):
    """Edit one arm joint and finger; keep authored shape animation unchanged."""
    binding = build_binding(take_over_hand_controls=True)
    motion = api.read_motion(source, binding=binding, frames=frames, blender=blender)
    frame = motion.frames[0]
    joint = motion.get_dofs("right_arm")["joint_1"][0]
    motion.set_dofs("right_arm", frames=[frame], values={"joint_1": joint + .01})
    motion.set_dofs("right_hand", frames=[frame], values={"index_MCP_FE": .1})
    resolved = api.resolve_motion(source, binding=binding, motion=motion, blender=blender)
    return api.apply(source, binding=binding, motion=resolved, output=output, blender=blender)


def replay(source, prepared, positions, *, output, blender=None):
    """Replay world-metre arrays from a caller's solver in the source vertex order.

    prepare_simulation requires an explicitly calibrated binding. The two
    meshes have different vertex counts; shape keys are replaced by the arrays.
    """
    updates = prepared.mesh_updates()
    for alias, vertices in positions.items():
        updates.set_vertices(alias, positions=vertices)
    return api.apply(source, binding=prepared.motion.motion.binding, motion=prepared.motion,
                     meshes=updates, output=output, blender=blender)
