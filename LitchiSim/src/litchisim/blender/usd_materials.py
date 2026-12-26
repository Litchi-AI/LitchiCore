"""Bake grouped release shaders to portable PBR textures before USD export.

This evaluates material textures only. Final camera RGB is rendered by OVRTX.
"""
from pathlib import Path

import bpy


def isolate_object_material(object_name: str, material_name: str) -> str:
    """Give a generated-coordinate material its own object-specific UV bake."""
    obj = bpy.data.objects.get(object_name)
    material = bpy.data.materials.get(material_name)
    if obj is None or obj.type != 'MESH' or material is None:
        raise ValueError(f'missing release object/material: {object_name}, {material_name}')
    slots = [i for i, slot in enumerate(obj.material_slots) if slot.material == material]
    if not slots:
        raise ValueError(f'{object_name} does not use material {material_name}')
    # A copied data block preserves geometry and modifiers while keeping shared
    # meshes/materials on other objects unchanged. Never save the source scene.
    obj.data = obj.data.copy()
    portable = material.copy()
    portable.name = f'OVRTX_{object_name}_{material_name}'
    for index in slots:
        obj.material_slots[index].link = 'DATA'
        obj.material_slots[index].material = portable
    return portable.name


def prepare_materials(scene, directory: Path, frame: int, material_names=None) -> list[dict]:
    allowed = set()
    def collect(collection):
        if collection.exclude or collection.collection.hide_render:
            return
        allowed.update(o.name for o in collection.collection.objects)
        for child in collection.children:
            collect(child)
    collect(bpy.context.view_layer.layer_collection)
    used = {m for o in scene.objects if o.name in allowed and o.type == 'MESH'
            for m in o.data.materials if m and m.use_nodes}
    if material_names is not None:
        used = {m for m in used if m.name in material_names}
        missing = set(material_names) - {m.name for m in used}
        if missing:
            raise ValueError(f'requested release materials are missing: {sorted(missing)}')
    grouped = {m for m in used if any(n.type == 'GROUP' for n in m.node_tree.nodes)}
    if not used:
        return []
    # The grouped lychee rind shares a procedural coordinate system with its
    # flesh. Bake both instead of silently replacing either with a grey shader.
    targets = set(grouped)
    for material in used:
        for node in material.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                color = node.inputs.get('Base Color')
                if color and color.is_linked and color.links[0].from_node.type not in ('TEX_IMAGE', 'RGB'):
                    targets.add(material)
    directory.mkdir(parents=True, exist_ok=True)
    scene.frame_set(frame)
    previous_engine = scene.render.engine
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.render.bake.margin = 8
    area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
    previous_area_type = area.type
    area.type = 'NODE_EDITOR'
    area.spaces.active.tree_type = 'ShaderNodeTree'
    area.spaces.active.shader_type = 'OBJECT'
    report = []
    try:
        for material in sorted(targets, key=lambda m: m.name):
            objects = [o for o in scene.objects if o.name in allowed and o.type == 'MESH' and not o.hide_render
                       and material in o.data.materials.values()]
            if not objects:
                continue
            uv_objects = [o for o in objects if o.data.uv_layers]
            if not uv_objects:
                if material in grouped:
                    raise ValueError(f'UVs required for grouped material baking: {material.name}')
                # Untextured procedural backdrops retain the exporter's base
                # colour. Their generated coordinates have no portable UV map.
                continue
            objects = uv_objects
            dg = bpy.context.evaluated_depsgraph_get()
            representative = None
            for candidate in objects:
                evaluated = candidate.evaluated_get(dg)
                slots = {i for i, m in enumerate(evaluated.data.materials)
                         if m and (m == material or m.original == material)}
                if any(p.material_index in slots for p in evaluated.data.polygons):
                    representative = candidate
                    break
            if representative is None:
                continue
            bpy.context.view_layer.objects.active = representative
            representative.active_material_index = next(i for i, m in enumerate(representative.data.materials) if m == material)
            tree = material.node_tree
            area.spaces.active.pin = False
            area.spaces.active.path.start(tree)
            region = next(r for r in area.regions if r.type == 'WINDOW')
            with bpy.context.temp_override(area=area, region=region):
                for _ in range(32):
                    groups = [n for n in tree.nodes if n.type == 'GROUP']
                    if not groups:
                        break
                    for n in tree.nodes:
                        n.select = False
                    groups[0].select = True
                    tree.nodes.active = groups[0]
                    if bpy.ops.node.group_ungroup() != {'FINISHED'}:
                        raise RuntimeError(f'could not flatten material group: {material.name}')
                else:
                    raise RuntimeError(f'material group nesting too deep: {material.name}')
            output = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
            if not output.inputs['Surface'].is_linked:
                raise ValueError(f'material has no surface: {material.name}')
            surface = output.inputs['Surface'].links[0].from_socket
            shader = surface.node
            if shader.type != 'BSDF_PRINCIPLED':
                raise ValueError(f'grouped release material needs a Principled surface: {material.name}')
            surface_parameters = {
                key: float(shader.inputs[name].default_value)
                for key, name in [('ior', 'IOR'), ('metallic', 'Metallic'),
                                  ('subsurface_weight', 'Subsurface Weight'),
                                  ('coat_weight', 'Coat Weight'), ('coat_roughness', 'Coat Roughness')]
            }
            # Freeze evaluated geometry only for the UV bake. Animation and its
            # modifiers on the source objects remain intact for USD export.
            dg = bpy.context.evaluated_depsgraph_get()
            mesh = bpy.data.meshes.new_from_object(representative.evaluated_get(dg),
                                                  preserve_all_data_layers=True, depsgraph=dg)
            if not mesh.uv_layers:
                raise ValueError(f'UVs required for material baking: {representative.name}')
            slots = {i for i, m in enumerate(mesh.materials)
                     if m and (m == material or m.original == material)}
            import bmesh
            edit = bmesh.new()
            edit.from_mesh(mesh)
            bmesh.ops.delete(edit, geom=[f for f in edit.faces if f.material_index not in slots], context='FACES')
            edit.to_mesh(mesh)
            edit.free()
            if not mesh.polygons:
                bpy.data.meshes.remove(mesh)
                continue
            mesh.materials.clear()
            mesh.materials.append(material)
            for polygon in mesh.polygons:
                polygon.material_index = 0
            temporary = bpy.data.objects.new('OVRTX_MaterialBake', mesh)
            scene.collection.objects.link(temporary)
            temporary.matrix_world = representative.matrix_world.copy()
            temporary.color = representative.color
            for obj in bpy.context.selected_objects:
                obj.select_set(False)
            temporary.select_set(True)
            bpy.context.view_layer.objects.active = temporary
            maps = {}
            emitter = tree.nodes.new('ShaderNodeEmission')
            try:
                for channel in ('base_color', 'roughness', 'normal'):
                    image = bpy.data.images.new(f'OVRTX_{material.name}_{channel}', width=1024, height=1024)
                    image.colorspace_settings.name = 'sRGB' if channel == 'base_color' else 'Non-Color'
                    texture = tree.nodes.new('ShaderNodeTexImage')
                    texture.image = image
                    for node in tree.nodes:
                        node.select = False
                    texture.select = True
                    tree.nodes.active = texture
                    if channel != 'normal':
                        source = shader.inputs['Base Color' if channel == 'base_color' else 'Roughness']
                        for link in list(emitter.inputs['Color'].links):
                            tree.links.remove(link)
                        if source.is_linked:
                            tree.links.new(source.links[0].from_socket, emitter.inputs['Color'])
                        elif channel == 'base_color':
                            emitter.inputs['Color'].default_value = source.default_value
                        else:
                            emitter.inputs['Color'].default_value = (source.default_value,) * 3 + (1.0,)
                        tree.links.new(emitter.outputs['Emission'], output.inputs['Surface'])
                        bake_type = 'EMIT'
                    else:
                        tree.links.new(surface, output.inputs['Surface'])
                        bake_type = 'NORMAL'
                    bpy.ops.object.bake(type=bake_type, normal_space='TANGENT', use_clear=True)
                    path = directory / f'{bpy.path.clean_name(material.name)}_{channel}.png'
                    image.filepath_raw, image.file_format = str(path), 'PNG'
                    image.save()
                    maps[channel] = (texture, str(path))
                tree.links.new(maps['base_color'][0].outputs['Color'], shader.inputs['Base Color'])
                tree.links.new(maps['roughness'][0].outputs['Color'], shader.inputs['Roughness'])
                normal = tree.nodes.new('ShaderNodeNormalMap')
                tree.links.new(maps['normal'][0].outputs['Color'], normal.inputs['Color'])
                tree.links.new(normal.outputs['Normal'], shader.inputs['Normal'])
                tree.links.new(surface, output.inputs['Surface'])
                report.append({'material': material.name, 'frame': frame, 'resolution': [1024, 1024],
                               'maps': {k: v[1] for k, v in maps.items()},
                               'principled_defaults': surface_parameters})
                print(f'Baked portable PBR textures: {material.name}', flush=True)
            finally:
                tree.nodes.remove(emitter)
                bpy.data.objects.remove(temporary, do_unlink=True)
                bpy.data.meshes.remove(mesh)
    finally:
        area.type = previous_area_type
        scene.render.engine = previous_engine
    return report
