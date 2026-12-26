"""Render evaluated, time-sampled USD animation through native OVRTX.

This path preserves deforming release geometry and authored USD materials.
``render_bundle_usd`` also renders capture bundles here, including v2 per-frame
albedo maps that the Isaac Lab bundle worker does not support.
"""
from __future__ import annotations

import json
import math
from numbers import Integral
from pathlib import Path
import subprocess
import sys

TEXTURE_LOAD_PRODUCT = '/Render/TextureLoad'


def _camera_fill_lights(stage, camera_path, light_scale=1.0):
    """Illuminate the visible work area even inside an authored backdrop."""
    from pxr import Gf, Sdf, UsdGeom

    for name, position, size, intensity in (
        ('OVRTXKey', (-0.5, 0.7, 0.05), 1.0, 800.0),
        ('OVRTXFill', (0.6, 0.2, 0.1), 1.4, 250.0),
    ):
        light = stage.DefinePrim(camera_path.AppendChild(name), 'RectLight')
        for attribute, value in (('intensity', intensity * light_scale), ('width', size), ('height', size)):
            light.CreateAttribute(f'inputs:{attribute}', Sdf.ValueTypeNames.Float, custom=False).Set(value)
        light.CreateAttribute('inputs:normalize', Sdf.ValueTypeNames.Bool, custom=False).Set(False)
        light.CreateAttribute('inputs:color', Sdf.ValueTypeNames.Color3f, custom=False).Set(Gf.Vec3f(1.0))
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*position))


def _apply_render_visibility(stage, original, metadata):
    """Restore Blender render visibility on geometry, without hiding children."""
    from pxr import Gf, Tf, UsdGeom

    objects = metadata.get('object_visibility', {})
    names = {}
    for name in objects:
        names.setdefault(Tf.MakeValidIdentifier(name), []).append(name)
    matched = set()
    transformed = set()
    for prim in original.Traverse():
        if prim.GetTypeName() not in ('Mesh', 'BasisCurves', 'Points'):
            continue
        # An explicit source ID is authoritative even when a mesh or bone-data
        # name aliases another object. Search the entire chain before using
        # identifier fallback for older cached exports.
        ancestor = prim
        candidates = []
        while ancestor and not ancestor.IsPseudoRoot():
            source_id = ancestor.GetAttribute('userProperties:litchisim_source_object')
            source_name = source_id.Get(original.GetStartTimeCode()) if source_id else None
            if source_name in objects:
                candidates = [source_name]
                break
            ancestor = ancestor.GetParent()
        if not candidates:
            # Blender's mesh-data prim is separately named from its object.
            ancestor = prim.GetParent()
            while ancestor and not ancestor.IsPseudoRoot():
                candidates = names.get(ancestor.GetName(), [])
                if candidates:
                    break
                ancestor = ancestor.GetParent()
        if not candidates:
            continue
        if len(candidates) != 1:
            raise ValueError(f'ambiguous exported object name: {ancestor.GetPath()}')
        name = candidates[0]
        matched.add(name)
        poses = metadata.get('visibility_transforms', {}).get(name, [])
        if poses and ancestor.GetPath() not in transformed:
            def matrix(rows):
                return Gf.Matrix4d(*[float(v) for row in rows for v in row]).GetTranspose()
            # An initially hidden Blender object can have an unevaluated
            # identity pose until its first visible frame. Calibrating against
            # that identity applies the exported object transform twice when
            # the real pose arrives (notably the tea cloth cache handoff).
            reference_frame = next((f for f, visible in objects[name] if visible), poses[0][0])
            reference_pose = next(pose for f, pose in poses if f == reference_frame)
            # Preserve the exporter's fixed coordinate/unit conversion while
            # supplying evaluated motion for initially hidden constrained props.
            conversion = (matrix(reference_pose).GetInverse() *
                          UsdGeom.XformCache(reference_frame).GetLocalToWorldTransform(ancestor))
            xform = UsdGeom.Xformable(stage.OverridePrim(ancestor.GetPath()))
            op = xform.MakeMatrixXform()
            xform.SetResetXformStack(True)
            for frame, pose in poses:
                op.Set(matrix(pose) * conversion, frame)
            transformed.add(ancestor.GetPath())
        samples = objects[name]
        imageable = UsdGeom.Imageable(stage.OverridePrim(prim.GetPath()))
        for frame, visible in samples:
            imageable.CreateVisibilityAttr().Set('inherited' if visible else 'invisible', frame)
    missing = [name for name, samples in objects.items() if len(samples) > 1 and name not in matched]
    if missing:
        raise ValueError(f'animated visibility objects missing from USD: {missing}')


def _apply_material_assignments(stage, original, metadata, replacements=None):
    """Give changing material partitions independently bound animated meshes.

    The pinned native bridge caches GeomSubset membership when populating a
    mesh. Time-sampling subset indices therefore does not fix material changes
    after a topology update. Separate geometry streams keep material bindings
    fixed while preserving the original evaluated faces, points and UVs.
    """
    from pxr import Tf, UsdGeom, UsdShade

    assignments = metadata.get('material_assignments', {})
    matched = set()
    for prim in original.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        ancestor = prim
        name = None
        while ancestor and not ancestor.IsPseudoRoot():
            attr = ancestor.GetAttribute('userProperties:litchisim_source_object')
            name = attr.Get(original.GetStartTimeCode()) if attr else None
            if name in assignments:
                break
            # Older exports predate source IDs; accept unambiguous object names.
            candidates = [n for n in assignments if Tf.MakeValidIdentifier(n) == ancestor.GetName()]
            if len(candidates) == 1:
                name = candidates[0]
                break
            ancestor = ancestor.GetParent()
        if name not in assignments:
            continue
        matched.add(name)
        mesh = UsdGeom.Mesh(prim)
        samples = assignments[name]
        if all(sample['partitions'] == samples[0][1]['partitions'] for _, sample in samples):
            continue
        for frame, sample in assignments[name]:
            if (len(mesh.GetFaceVertexCountsAttr().Get(frame)) != sample['face_count'] or
                    len(mesh.GetPointsAttr().Get(frame)) != sample['point_count']):
                raise ValueError(f'render mesh topology differs from USD: {name}, frame {frame}')
        # Keep this geometry in a binary layer; a text render-settings layer
        # should not duplicate hundreds of frames of positions and UVs.
        from pxr import Sdf, Usd
        layer_path = Path(stage.GetRootLayer().realPath).parent / (Tf.MakeValidIdentifier(name) + '_materials.usdc')
        layer = Sdf.Layer.CreateNew(str(layer_path))
        stage.GetRootLayer().subLayerPaths.insert(0, str(layer_path))
        with Usd.EditContext(stage, layer):
            material_names = sorted({m for _, sample in samples for m, ids in sample['partitions'].items() if ids})
            streams = {}
            transforms = {}
            for material_name in material_names:
                identifier = Tf.MakeValidIdentifier(metadata.get('material_names', {}).get(material_name, material_name))
                material = (replacements or {}).get(material_name) or UsdShade.Material(
                    original.GetPrimAtPath('/World/_materials/' + identifier))
                if not material:
                    raise ValueError(f'missing exported material: {material_name}')
                # Keep each stream independent of the source object's material
                # ancestry. Preserve placement with composed world poses below.
                path = Sdf.Path('/World/OVRTX' + str(prim.GetPath()).replace('/', '_') + '_material_' + identifier)
                stream = UsdGeom.Mesh.Define(stage, path)
                if original.GetPrimAtPath(path):
                    raise ValueError(f'material geometry path already exists: {path}')
                stream.CreateSubdivisionSchemeAttr('none')
                stream.CreateOrientationAttr(mesh.GetOrientationAttr().Get())
                stream.CreateDoubleSidedAttr(mesh.GetDoubleSidedAttr().Get())
                UsdShade.MaterialBindingAPI.Apply(stream.GetPrim()).Bind(material)
                xform = UsdGeom.Xformable(stream)
                xform.SetResetXformStack(True)
                transforms[material_name] = xform.AddTransformOp()
                # Preserve render visibility before hiding the source mesh.
                for attribute in stage.GetPrimAtPath(prim.GetPath()).GetAttributes():
                    if attribute.GetName() != 'visibility':
                        continue
                    dest = stream.GetPrim().CreateAttribute(attribute.GetName(), attribute.GetTypeName(), custom=False)
                    if attribute.Get() is not None:
                        dest.Set(attribute.Get())
                    for time in attribute.GetTimeSamples():
                        dest.Set(attribute.Get(time), time)
                if material_name in metadata.get('fully_transparent_materials', []):
                    # Untinted Transparent BSDF contributes no surface or
                    # shadow. Blender exports it as an empty USD material;
                    # leaving those faces visible creates a grey fallback cap.
                    visibility = stream.CreateVisibilityAttr()
                    visibility.Clear()
                    visibility.Set('invisible')
                streams[material_name] = stream
            sample_index = 0
            primvars = UsdGeom.PrimvarsAPI(mesh).GetPrimvars()
            def selected(values, interpolation, faces, corners):
                indices = corners if interpolation == 'faceVarying' else faces if interpolation == 'uniform' else None
                return values if indices is None else type(values)([values[i] for i in indices])
            for frame in range(int(original.GetStartTimeCode()), int(original.GetEndTimeCode()) + 1):
                while sample_index + 1 < len(samples) and samples[sample_index + 1][0] <= frame:
                    sample_index += 1
                partitions = samples[sample_index][1]['partitions']
                counts = mesh.GetFaceVertexCountsAttr().Get(frame)
                indices = mesh.GetFaceVertexIndicesAttr().Get(frame)
                offsets = [0]
                for count in counts:
                    offsets.append(offsets[-1] + count)
                world = UsdGeom.XformCache(frame).GetLocalToWorldTransform(stage.GetPrimAtPath(prim.GetPath()))
                for material_name, stream in streams.items():
                    transforms[material_name].Set(world, frame)
                    faces = partitions.get(material_name, [])
                    corners = [i for face in faces for i in range(offsets[face], offsets[face + 1])]
                    stream.CreatePointsAttr().Set(mesh.GetPointsAttr().Get(frame), frame)
                    stream.CreateFaceVertexCountsAttr().Set([counts[i] for i in faces], frame)
                    stream.CreateFaceVertexIndicesAttr().Set([indices[i] for i in corners], frame)
                    normals = mesh.GetNormalsAttr().Get(frame)
                    if normals is not None:
                        interpolation = mesh.GetNormalsInterpolation()
                        stream.SetNormalsInterpolation(interpolation)
                        stream.CreateNormalsAttr().Set(selected(normals, interpolation, faces, corners), frame)
                    for pv in primvars:
                        values = pv.ComputeFlattened(frame)
                        if values is None:
                            continue
                        interpolation = pv.GetInterpolation()
                        target = UsdGeom.PrimvarsAPI(stream).CreatePrimvar(
                            pv.GetPrimvarName(), pv.GetTypeName(), interpolation, pv.GetElementSize())
                        target.Set(selected(values, interpolation, faces, corners), frame)
        layer.Save()
        # Visibility was authored in the stronger render-settings layer above.
        # Clear those samples there before hiding the superseded source mesh.
        visibility = UsdGeom.Imageable(stage.OverridePrim(prim.GetPath())).CreateVisibilityAttr()
        visibility.Clear()
        visibility.Set('invisible')
    if assignments.keys() - matched:
        raise ValueError(f'animated material objects missing from USD: {sorted(assignments.keys() - matched)}')


def _apply_open_surface_materials(stage, metadata):
    """Use an opaque dielectric approximation for highly scattering open streams.

    Material-separated meshes are not closed volumes. Keep the baked tissue
    color/roughness/normal in a clean surface-only graph. This is an explicit
    dielectric approximation; it does not implement Cycles volumetric SSS.
    """
    from pxr import Gf, Sdf, Tf, UsdShade

    separated = {name for samples in metadata.get('material_assignments', {}).values()
                 if any(s['partitions'] != samples[0][1]['partitions'] for _, s in samples)
                 for _, sample in samples for name in sample['partitions']}
    approximations = []
    replacements = {}
    for baked in metadata.get('baked_materials', []):
        parameters = baked.get('principled_defaults', {})
        name = baked['material']
        if name not in separated or parameters.get('subsurface_weight', 0) <= 0.5:
            continue
        identifier = Tf.MakeValidIdentifier(metadata.get('material_names', {}).get(name, name))
        if not stage.GetPrimAtPath('/World/_materials/' + identifier):
            raise ValueError(f'missing open-surface material: {name}')
        material = UsdShade.Material.Define(stage, '/World/_materials/' + identifier + '_OpenSurface')
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        for key, value in {
            'metallic': parameters['metallic'], 'roughness': 0.17, 'ior': parameters['ior'],
            'clearcoat': parameters['coat_weight'], 'clearcoatRoughness': parameters['coat_roughness'],
            'opacity': 1.0,
        }.items():
            shader.CreateInput(key, Sdf.ValueTypeNames.Float).Set(value)
        uv = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('UV'))
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
        uv.CreateOutput('result', Sdf.ValueTypeNames.Float2)
        for channel, parameter, output, value_type in [
            ('base_color', 'diffuseColor', 'rgb', Sdf.ValueTypeNames.Color3f),
            ('roughness', 'roughness', 'r', Sdf.ValueTypeNames.Float),
            ('normal', 'normal', 'rgb', Sdf.ValueTypeNames.Normal3f),
        ]:
            path = Path(baked['maps'][channel])
            if not path.is_file():
                raise FileNotFoundError(path)
            texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild(channel))
            texture.CreateIdAttr('UsdUVTexture')
            texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path.resolve())))
            texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB' if channel == 'base_color' else 'raw')
            texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
            if channel == 'normal':
                texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2))
                texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1))
            texture.CreateOutput(output, Sdf.ValueTypeNames.Color3f if output == 'rgb' else Sdf.ValueTypeNames.Float)
            shader.CreateInput(parameter, value_type).ConnectToSource(texture.ConnectableAPI(), output)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        replacements[name] = material
        approximations.append({'material': name, 'mode': 'opaque dielectric for open material streams',
                               'source_subsurface_weight': parameters['subsurface_weight']})
    return replacements, approximations


def _restore_transparent_materials(stage, metadata):
    """Give Blender's pure, untinted Transparent BSDF a portable USD terminal."""
    from pxr import Sdf, Tf, UsdShade

    restored = []
    for name in metadata.get('fully_transparent_materials', []):
        identifier = Tf.MakeValidIdentifier(metadata.get('material_names', {}).get(name, name))
        material = UsdShade.Material(stage.GetPrimAtPath('/World/_materials/' + identifier))
        if not material:
            continue
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('BlenderTransparency'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        restored.append(name)
    return restored


def _apply_normal_strengths(stage, metadata, strengths):
    """Tune baked tangent-space slopes without changing geometry or motion."""
    from pxr import Gf, Sdf, Tf, UsdShade

    adjustments = []
    for name, strength in (strengths or {}).items():
        if not math.isfinite(strength) or strength < 0:
            raise ValueError(f'normal strength must be finite and nonnegative: {name}')
        identifier = metadata.get('material_names', {}).get(name, Tf.MakeValidIdentifier(name))
        material = UsdShade.Material(stage.GetPrimAtPath('/World/_materials/' + identifier))
        surface = material.ComputeSurfaceSource()[0] if material else None
        normal = surface.GetInput('normal') if surface else None
        connection = normal.GetConnectedSource() if normal else None
        texture = UsdShade.Shader(connection[0].GetPrim()) if connection else None
        if not texture or texture.GetIdAttr().Get() != 'UsdUVTexture':
            raise ValueError(f'normal strength requires a baked normal texture: {name}')
        scale = texture.GetInput('scale').Get() or Gf.Vec4f(1)
        bias = texture.GetInput('bias').Get() or Gf.Vec4f(0)
        # Scale signed X/Y slopes; retain Z and normalize in the surface shader.
        texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(scale[0] * strength, scale[1] * strength, scale[2], scale[3]))
        texture.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(bias[0] * strength, bias[1] * strength, bias[2], bias[3]))
        adjustments.append({'material': name, 'normal_slope_strength': strength,
                            'geometry_changed': False})
    return adjustments


def environment_options(cfg: dict) -> dict:
    """Return ``render_usd`` keywords for an optional ``render.ovrtx.environment`` block.

    The block names a render-only USD ``layer`` (relative paths resolve from the
    LitchiSim directory) and may set ``studio_lights`` (default false) and
    ``background_color`` (default none, so a visible dome shows). An absent block
    keeps the neutral studio presentation.
    """
    spec = ((cfg.get('render') or {}).get('ovrtx') or {}).get('environment')
    if not spec:
        return {}
    if isinstance(spec, str):
        spec = {'layer': spec}
    unknown = set(spec) - {'layer', 'studio_lights', 'background_color'}
    if unknown or 'layer' not in spec:
        raise ValueError(f'render.ovrtx.environment needs layer; unknown keys: {sorted(unknown)}')
    layer = Path(spec['layer']).expanduser()
    if not layer.is_absolute():
        root = Path(__file__).resolve().parents[4]
        layer = (root if (root / 'pyproject.toml').is_file() else Path.cwd()) / layer
    if not layer.is_file():
        raise FileNotFoundError(layer)
    colour = spec.get('background_color')
    return dict(environment=layer, studio_lights=bool(spec.get('studio_lights', False)),
                background_color=None if colour is None else tuple(float(v) for v in colour))


def render_usd(
    source: Path,
    output: Path,
    *,
    start: int,
    end: int,
    fps: float,
    resolution: tuple[int, int],
    samples: int = 128,
    max_bounces: int = 6,
    denoise: bool = False,
    temporal_denoise: bool = False,
    path_tracing_caches: bool = True,
    texture_streaming: bool = True,
    oidn_library: Path | None = None,
    light_scale: float = 1.0,
    camera_name: str = 'ReleaseCamera',
    device: str = 'cuda:0',
    python: Path | None = None,
    ffmpeg: Path | None = None,
    normal_strengths: dict[str, float] | None = None,
    write_png: bool = False,
    environment: Path | None = None,
    studio_lights: bool = True,
    background_color: tuple[float, float, float] | None = (0.04, 0.05, 0.06),
) -> Path:
    """Render an inclusive source-frame range to MP4 in an isolated worker.

    ``write_png`` also keeps every frame as ``output/rgb/NNNNNN.png``.
    ``environment`` is a render-only USD layer (static set dressing, its own
    lights, a dome texture, camera lens overrides) composed above ``source``;
    it never changes the simulated animation. ``studio_lights=False`` omits the
    neutral OVRTX studio and camera softboxes so the environment's lights
    illuminate the scene. ``background_color=None`` leaves the background to
    the renderer, so a visible textured DomeLight shows behind the scene.
    ``path_tracing_caches=False`` disables native light and radiance reuse,
    which can introduce temporal fluctuations in changing textured scenes.
    ``texture_streaming=False`` keeps every texture at full resolution; the
    streamer may drop to a coarse mip level for a frame when the GPU is crowded,
    which changes the colour of a texture used as a lookup table.
    ``temporal_denoise`` opts into native OptiX motion-aware denoising and
    requires ``denoise=True``. Neither option changes the source animation.
    """
    if temporal_denoise and not denoise:
        raise ValueError('temporal denoising requires native OptiX denoising')
    if isinstance(max_bounces, bool) or not isinstance(max_bounces, Integral) or not 0 < max_bounces <= 0xFFFFFFFF:
        raise ValueError('max_bounces must be a positive uint32 integer')
    max_bounces = int(max_bounces)
    from pxr import Gf, Sdf, Usd, UsdGeom
    from litchisim.render.video import _ffmpeg_executable

    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    width, height = resolution
    if end < start or fps <= 0 or samples <= 0:
        raise ValueError('invalid frame range, frame rate or sample count')
    if not math.isfinite(light_scale) or light_scale <= 0:
        raise ValueError('light scale must be positive and finite')
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError('H.264 resolution must contain positive even dimensions')
    if not device.startswith('cuda:') or not device[5:].isdigit():
        raise ValueError('OVRTX device must be cuda:INDEX')
    if not source.is_file():
        raise FileNotFoundError(source)
    if environment is not None:
        environment = Path(environment).expanduser().resolve()
        if not environment.is_file():
            raise FileNotFoundError(environment)
    if background_color is not None and (len(background_color) != 3 or not all(
            math.isfinite(float(value)) and value >= 0 for value in background_color)):
        raise ValueError('background colour must be three finite non-negative values')
    if oidn_library is not None and not oidn_library.expanduser().is_file():
        raise FileNotFoundError(oidn_library)
    if denoise and oidn_library is not None:
        raise ValueError('choose either OptiX or OIDN denoising')
    # The source stage itself may live in the output directory (render_bundle_usd).
    if output.exists() and any(path != source for path in output.iterdir()):
        raise FileExistsError(f'refusing to overwrite OVRTX output: {output}')
    original = Usd.Stage.Open(str(source))
    if original is None:
        raise ValueError(f'cannot open USD stage: {source}')
    # Frames after a time-sampled texture swap would otherwise show OVRTX's
    # loading placeholder; see TEXTURE_LOAD_PRODUCT below.
    texture_swaps = any(prim.GetAttribute('inputs:file').GetNumTimeSamples() > 1
                        for prim in original.Traverse() if prim.HasAttribute('inputs:file'))
    cameras = [p for p in original.Traverse() if p.IsA(UsdGeom.Camera)
               and (p.GetName() == camera_name or p.GetParent().GetName() == camera_name)]
    metadata_path = source.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    orthographic = not cameras and metadata.get('camera_projection') == 'ORTHO'
    if len(cameras) != 1 and not orthographic:
        raise ValueError(f'expected one camera named {camera_name!r}, found {len(cameras)}')
    if abs(original.GetTimeCodesPerSecond() - fps) > 1e-6:
        raise ValueError('USD timeCodesPerSecond must match the requested source FPS')
    if start < original.GetStartTimeCode() or end > original.GetEndTimeCode():
        raise ValueError('requested frames are outside the exported USD animation')
    camera_path = Sdf.Path(f'/World/{camera_name}/Lens') if orthographic else cameras[0].GetPath()
    if orthographic and not original.GetPrimAtPath(camera_path.GetParentPath()):
        raise ValueError('exported orthographic camera transform is missing')
    output.mkdir(parents=True, exist_ok=True)
    layer = output / 'render.usda'
    stage = Usd.Stage.CreateNew(str(layer))
    # The environment layer is stronger than the source, so it may also
    # override source materials and camera lens attributes.
    stage.GetRootLayer().subLayerPaths = ([str(environment)] if environment else []) + [str(source)]
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    _apply_render_visibility(stage, original, metadata)
    adjustments = _apply_normal_strengths(stage, metadata, normal_strengths)
    (output / 'material-adjustments.json').write_text(json.dumps(adjustments, indent=2) + '\n')
    transparent = _restore_transparent_materials(stage, metadata)
    (output / 'fully-transparent-materials.json').write_text(json.dumps(transparent, indent=2) + '\n')
    replacements, approximations = _apply_open_surface_materials(stage, metadata)
    _apply_material_assignments(stage, original, metadata, replacements)
    (output / 'material-approximations.json').write_text(json.dumps(approximations, indent=2) + '\n')
    # These releases mix Workbench-only studio lighting and Blender light
    # power conventions. Use one explicit OVRTX studio instead of converting
    # those incompatible light rigs implicitly.
    for prim in original.Traverse():
        if prim.GetTypeName().endswith('Light'):
            stage.OverridePrim(prim.GetPath()).SetActive(False)
    if studio_lights:
        key = stage.DefinePrim('/OVRTXStudio/Key', 'DistantLight')
        key.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float, custom=False).Set(1600.0 * light_scale)
        key.CreateAttribute('inputs:angle', Sdf.ValueTypeNames.Float, custom=False).Set(10.0)
        key.CreateAttribute('inputs:color', Sdf.ValueTypeNames.Color3f, custom=False).Set(Gf.Vec3f(1.0))
        UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(25.0, -35.0, -20.0))
        fill = stage.DefinePrim('/OVRTXStudio/Fill', 'DomeLight')
        fill.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float, custom=False).Set(120.0 * light_scale)
        fill.CreateAttribute('inputs:color', Sdf.ValueTypeNames.Color3f, custom=False).Set(Gf.Vec3f(1.0))
    # Blender represents constant-radius periodic Bezier curves with varying
    # widths. OVRTX 0.4's periodic endpoint packing indexes beyond that array.
    # Express the same radius with USD's constant interpolation instead.
    for prim in original.Traverse():
        if not prim.IsA(UsdGeom.BasisCurves):
            continue
        curve = UsdGeom.BasisCurves(prim)
        times = curve.GetWidthsAttr().GetTimeSamples() or [float(start)]
        values = [(t, curve.GetWidthsAttr().Get(t)) for t in times]
        if values and all(w is not None and len(w) and all(v == w[0] for v in w) for _, w in values):
            fixed = UsdGeom.BasisCurves(stage.OverridePrim(prim.GetPath()))
            fixed.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            for t, widths in values:
                fixed.CreateWidthsAttr().Set([float(widths[0])], t)
    if orthographic:
        # Blender 5.0 exports an orthographic camera's animated Xform without
        # its lens. Complete that standard USD lens explicitly.
        lens = UsdGeom.Camera.Define(stage, camera_path)
        lens.CreateProjectionAttr(UsdGeom.Tokens.orthographic)
        aspect = float(metadata['source_aspect_ratio'])
        scale = float(metadata['source_unit_scale_m'])
        for sample in metadata['camera_samples']:
            frame = float(sample['frame'])
            span = float(sample['ortho_scale']) * scale
            horizontal, vertical = (span, span / aspect) if aspect >= 1 else (span * aspect, span)
            lens.CreateHorizontalApertureAttr().Set(horizontal * 10, frame)
            lens.CreateVerticalApertureAttr().Set(vertical * 10, frame)
            lens.CreateClippingRangeAttr().Set(Gf.Vec2f(sample['clip_start'] * scale,
                                                        sample['clip_end'] * scale), frame)
        camera = lens.GetPrim()
    else:
        camera = stage.OverridePrim(camera_path)
    camera.AddAppliedSchema('OmniSensorGenericCameraCoreAPI')
    # CameraCore defaults to 30 Hz. A 24/25-Hz PT submission otherwise
    # sometimes produces two sensor frames, resetting accumulation.
    camera.CreateAttribute('omni:sensor:frameRate', Sdf.ValueTypeNames.Double2,
                            custom=False).Set(Gf.Vec2d(fps, 1.0))
    if studio_lights:
        _camera_fill_lights(stage, camera_path, light_scale)
    # The camera product waits for loading only on its first request; waiting
    # on every request restarts accumulation at every submission. A swapped
    # texture loads asynchronously, so a 1-spp product with the same view,
    # which waits on every request, is rendered once per frame before the
    # camera accumulates.
    products = [('/Render/Camera', samples, denoise, ['AllLoadingFinished', 'OnlyOnFirstRequest'])]
    if texture_swaps:
        products.append((TEXTURE_LOAD_PRODUCT, 1, False, ['AllLoadingFinished']))
    for path, product_samples, product_denoise, events in products:
        product = stage.DefinePrim(path, 'RenderProduct')
        for schema in ('OmniRtxSettingsCommonAPI_1', 'OmniRtxSettingsCommonAdvancedAPI_1',
                       'OmniRtxSettingsPtAPI_1', 'OmniRtxSettingsPtAdvancedAPI_1'):
            product.AddAppliedSchema(schema)
        for name, kind, value in (
            ('omni:rtx:rendermode', Sdf.ValueTypeNames.Token, 'PathTracing'),
            ('omni:rtx:pt:samplesPerPixel', Sdf.ValueTypeNames.UInt, product_samples),
            ('omni:rtx:pt:samplesPerIteration', Sdf.ValueTypeNames.Int, product_samples),
            ('omni:rtx:pt:denoising:enabled', Sdf.ValueTypeNames.Bool, product_denoise),
            ('omni:rtx:pt:denoising:optix:temporal', Sdf.ValueTypeNames.Bool,
             temporal_denoise and product_denoise),
            ('omni:rtx:pt:lightCache:enabled', Sdf.ValueTypeNames.Bool, path_tracing_caches),
            ('omni:rtx:pt:radianceCache:enabled', Sdf.ValueTypeNames.Bool, path_tracing_caches),
            ('omni:rtx:pt:limits:maxBounces', Sdf.ValueTypeNames.UInt, max_bounces),
        ):
            product.CreateAttribute(name, kind, custom=False).Set(value)
        # Accumulation submissions advance the renderer's clock. Keep material
        # evaluation at the published source time throughout each source frame.
        product.CreateAttribute('omni:rtx:materials:time:useWallClock',
                                Sdf.ValueTypeNames.Bool, custom=False).Set(False)
        material_time = product.CreateAttribute('omni:rtx:materials:time:override',
                                                 Sdf.ValueTypeNames.Float, custom=False)
        for frame in range(start, end + 1):
            material_time.Set(frame / fps, frame)
        # usd-exchange ships the core USD libraries without the UsdRender Python
        # wrapper. Author its standard prims/attributes through the core API.
        product.CreateAttribute('resolution', Sdf.ValueTypeNames.Int2, custom=False).Set(Gf.Vec2i(width, height))
        if background_color is not None:
            product.CreateAttribute('omni:rtx:background:source:type', Sdf.ValueTypeNames.Token,
                                    custom=False).Set('color')
            product.CreateAttribute('omni:rtx:background:source:color', Sdf.ValueTypeNames.Color3f,
                                    custom=False).Set(Gf.Vec3f(*map(float, background_color)))
        product.CreateAttribute('omni:rtx:waitForEvents', Sdf.ValueTypeNames.TokenArray, custom=False).Set(events)
        product.CreateRelationship('camera', custom=False).SetTargets([camera_path])
        color = stage.DefinePrim(f'{path}/LdrColor', 'RenderVar')
        color.CreateAttribute('sourceName', Sdf.ValueTypeNames.String, custom=False).Set('LdrColor')
        product.CreateRelationship('orderedVars', custom=False).SetTargets([color.GetPath()])
    stage.GetRootLayer().Save()
    (output / 'render_settings.json').write_text(json.dumps(dict(
        max_bounces=max_bounces, samples_per_pixel=samples,
        native_denoising=denoise, temporal_denoising=temporal_denoise,
        path_tracing_caches=path_tracing_caches, texture_streaming=texture_streaming,
        environment=str(environment) if environment else None, studio_lights=studio_lights,
        background_color=list(background_color) if background_color is not None else None),
        indent=2) + '\n')
    # Never import OVRTX here: its native USD runtime lives in the subprocess.
    command = [str(python or sys.executable), str(Path(__file__).with_name('usd_worker.py')),
               '--stage', str(layer), '--output', str(output),
               '--start', str(start), '--end', str(end), '--fps', str(fps),
               '--width', str(width), '--height', str(height),
               '--samples', str(samples),
               '--light-scale', str(light_scale),
               '--device-index', device[5:], '--ffmpeg', _ffmpeg_executable(ffmpeg)]
    if denoise:
        command.append('--denoise')
    if temporal_denoise:
        command.append('--temporal-denoise')
    if not path_tracing_caches:
        command.append('--no-path-tracing-caches')
    if not texture_streaming:
        command.append('--no-texture-streaming')
    if oidn_library is not None:
        command.extend(['--oidn-library', str(oidn_library.expanduser().resolve())])
    if write_png:
        command.append('--png')
    if texture_swaps:
        command.extend(['--texture-load-product', TEXTURE_LOAD_PRODUCT])
    subprocess.run(command, check=True)
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['frames'] != end - start + 1:
        raise RuntimeError('OVRTX output frame count does not match the requested animation')
    return output / manifest['video']


def render_bundle_usd(
    bundle: Path,
    output: Path,
    *,
    camera: str | None = None,
    resolution: tuple[int, int] | None = None,
    start: int = 0,
    end: int | None = None,
    **render_options,
) -> Path:
    """Render a v1/v2 capture bundle through the native time-sampled USD path.

    Writes ``output/animation.usdc`` (poses, camera and, for v2, per-frame
    albedo maps) and renders it into ``output`` (``demo.mp4``, and ``rgb/``
    with ``write_png``). ``render_options`` are passed to :func:`render_usd`.
    """
    import h5py

    from .bundle import load_bundle
    from .usd import write_animation_stage

    manifest, root = load_bundle(bundle)
    output = output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'refusing to overwrite OVRTX output: {output}')
    cameras = {item['name']: item for item in manifest['cameras']}
    spec = cameras[camera or manifest['default_camera']]
    with h5py.File(root / manifest['trajectory'], 'r') as data:
        object_poses = data['world_from_object_xyzw'][:]
        camera_poses = data['world_from_camera_xyzw'][:, int(spec['index'])]
        texture_index = data['texture_index'][:] if 'texture_index' in data else None
    output.mkdir(parents=True, exist_ok=True)
    stage = output / 'animation.usdc'
    write_animation_stage(stage, root, manifest, object_poses, camera_poses, spec, texture_index)
    return render_usd(
        stage, output,
        start=start, end=len(object_poses) - 1 if end is None else end,
        fps=float(manifest['fps']),
        resolution=resolution or (int(spec['width']), int(spec['height'])),
        camera_name=spec['prim_name'], **render_options,
    )
