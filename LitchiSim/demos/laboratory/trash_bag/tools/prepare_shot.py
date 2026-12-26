"""Blender worker: prepare the trash-bag shot for LitchiSim's evaluated USD export, in the same process.

    blender --background --factory-startup SHOT.blend --python tools/prepare_shot.py \
        --python src/litchisim/blender/usd_export.py -- --output shot.usdc --start 1 --end 216 --camera CAM_main

- The parts the simulation replaces are hidden, their mesh caches off: the bag (TB_bag), its hem channel
  (TB_hem_flap) and the contents proxy the Blender cloth collided with (TB_contents). The drawstrings stay;
  export_replay.py snaps their hem part into the simulated hem.
- Curves (cables, the mug handle, scribbles) become meshes of their evaluated, bevelled geometry.
- Each Sharpa hand part skinned to a single bone is parented to that bone (at the rest pose, keeping its
  transform) and loses its armature modifier: it exports as an animated rigid transform, like the arm links,
  instead of an evaluated mesh baked per frame.
- The set linked from set_lab.blend is made local (the export renames every material, and linked data is
  read-only), and its collection instances become real objects: otherwise its curves (cables, scribbles)
  export as bare splines, 2 m wide, instead of their bevelled geometry.
"""
import bpy

HIDDEN = ("TB_bag", "TB_hem_flap", "TB_contents")


def make_local():
    linked = sum(1 for m in bpy.data.materials if m.library)
    if linked:
        bpy.ops.object.make_local(type="ALL")
    left = [m.name for m in bpy.data.materials if m.library]
    if left:
        raise RuntimeError(f"linked materials stayed linked: {left[:5]}")
    return linked


def realize_instances(scene):
    count = 0
    for _ in range(4):  # instances inside instances
        empties = [o for o in scene.objects if o.instance_type == "COLLECTION" and o.instance_collection]
        if not empties:
            return count
        with bpy.context.temp_override(selected_objects=empties, selected_editable_objects=empties,
                                       active_object=empties[0], object=empties[0]):
            bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
        count += len(empties)
    raise RuntimeError("collection instances nest deeper than 4 levels")


def hide_simulated(scene):
    for name in HIDDEN:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise KeyError(f"the shot has no {name}")
        obj.hide_render = obj.hide_viewport = True
        obj.hide_set(True)
        for modifier in obj.modifiers:
            if modifier.type == "MESH_CACHE":
                modifier.show_render = modifier.show_viewport = False


def curves_to_meshes(scene):
    """Curves become meshes of their evaluated geometry; one without any renders nothing and is hidden."""
    deps = bpy.context.evaluated_depsgraph_get()
    converted = 0
    for obj in [o for o in scene.objects if o.type == "CURVE" and not o.hide_render]:
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(deps))
        if len(mesh.vertices):
            copy = bpy.data.objects.new(obj.name + "_mesh", mesh)
            copy.matrix_world = obj.matrix_world.copy()
            scene.collection.objects.link(copy)
            converted += 1
        obj.hide_render = obj.hide_viewport = True
    return converted


def parent_single_bone_parts(scene):
    rigid = []
    for obj in [o for o in scene.objects if o.type == "MESH" and not o.hide_render]:
        mods = [m for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None]
        if len(mods) != 1:
            continue
        rig = mods[0].object
        names = {g.index: g.name for g in obj.vertex_groups}
        bones = {names.get(g.group) for v in obj.data.vertices for g in v.groups if g.weight > 1e-3}
        bones &= set(rig.data.bones.keys())
        if len(bones) == 1:
            rigid.append((obj, mods[0], rig, bones.pop()))
    rigs = {rig for _, _, rig, _ in rigid}
    for rig in rigs:
        rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    for obj, mod, rig, bone in rigid:
        world = obj.matrix_world.copy()
        obj.modifiers.remove(mod)
        obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", bone
        bpy.context.view_layer.update()
        obj.matrix_world = world
    for rig in rigs:
        rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return len(rigid)


scene = bpy.context.scene
scene.frame_set(scene.frame_start)
localized = make_local()
realized = realize_instances(scene)
hide_simulated(scene)
converted = curves_to_meshes(scene)
print(f"prepared the trash-bag shot: {localized} linked materials made local, {realized} collection instances "
      f"made real, {converted} curves made meshes, {parent_single_bone_parts(scene)} single-bone parts parented "
      "to their bones", flush=True)
