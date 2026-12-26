"""Display-only surface reconstruction of recorded native pour particles."""
from __future__ import annotations

import json
import math
import hashlib
import importlib.util
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import trimesh
import yaml

from .ovrtx_contract import validate_glass_exterior


DEFAULT_MAX_GRID_CELLS = 20_000_000
MAX_GRID_CELL_BUDGET = 160_000_000
# Native fixed buffers round cells to 512 and reserve 15 int32 indices/cell.
MAX_NATIVE_GRID_CELLS = (np.iinfo(np.int32).max // 15 // 512) * 512


def _max_grid_cells(value):
    """Validate an explicit display allocation budget, never a physics setting."""
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not 1 <= value <= MAX_GRID_CELL_BUDGET):
        raise ValueError(f'max_grid_cells must be an integer in [1, {MAX_GRID_CELL_BUDGET}]')
    return int(value)


def _native_surface_options(cfg, options):
    """Fixed official normalized-density preset; only voxel and sparse cap vary."""
    if (not isinstance(options, dict) or options.get('mode') != 'newton_particle_density'
            or set(options)-{'mode', 'voxel_m', 'max_grid_cells'}):
        raise ValueError('newton_particle_density accepts mode with optional voxel_m and max_grid_cells only')
    spacing = float(cfg['particles']['grid_spacing'])
    radius = float(cfg['particles']['radius'])
    voxel = float(options.get('voxel_m', .25*spacing))
    if (isinstance(options.get('voxel_m'), (bool, np.bool_))
            or not all(math.isfinite(x) and x > 0 for x in (spacing, radius, voxel))):
        raise ValueError('native surface spacing, recorded radius and voxel_m must be finite and positive')
    cap = options.get('max_grid_cells')
    if cap is not None:
        if (isinstance(cap, (bool, np.bool_)) or not isinstance(cap, (int, np.integer))
                or not 0 < cap <= MAX_NATIVE_GRID_CELLS):
            raise ValueError('native max_grid_cells must be None for exact sparse allocation or '
                             f'a positive active-cell cap <= {MAX_NATIVE_GRID_CELLS} (native int32 mesh-index limit)')
        cap = int(cap)
    parameters = dict(voxel_size=voxel,kernel_radius=3*spacing,threshold=.25,smooth_lambda=0.,
        anisotropic=True,anisotropy_ratio=16.,kernel_scale=.3,anisotropy_scale=4.,
        anisotropy_min_neighbors=25,anisotropy_binning=False,anisotropy_strength=.95,padding=2,
        field_smooth_iterations=1,field_smooth_radius=2,mesh_smooth_iterations=1,mesh_smooth_lambda=1.,
        redistance_iterations=0,particle_sdf_band=2.,max_grid_cells=cap,world_count=1,
        surface_method='density',field_mode='density',particle_sdf_radius_scale=1.)
    return dict(mode='newton_particle_density',voxel_m=voxel,max_grid_cells=cap,
        require_center_coverage=False,center_coverage_policy='observation_only',
        particle_radius_m=radius,native_parameters=parameters)


def resolve_surface(cfg):
    """Resolve observation parameters; an absent block preserves legacy meshes."""
    options = cfg.get('render', {}).get('surface')
    if options is None:
        return dict(mode='legacy', voxel_m=.0018, sigma_m=.002, iso=.30,
                    require_center_coverage=False, max_grid_cells=DEFAULT_MAX_GRID_CELLS)
    if isinstance(options, dict) and options.get('mode') == 'newton_particle_density':
        return _native_surface_options(cfg, options)
    if not isinstance(options, dict) or options.get('mode') not in ('legacy', 'particle_scale'):
        raise ValueError('render.surface.mode must be legacy, particle_scale or newton_particle_density')
    allowed = {'mode', 'iso', 'max_grid_cells'}
    if options['mode'] == 'legacy':
        allowed |= {'voxel_m', 'sigma_m'}
        voxel, sigma = float(options.get('voxel_m', .0018)), float(options.get('sigma_m', .002))
    else:
        allowed |= {'voxel_spacing_ratio', 'sigma_spacing_ratio'}
        spacing = float(cfg['particles']['grid_spacing'])
        voxel = spacing*float(options.get('voxel_spacing_ratio', .4))
        sigma = spacing*float(options.get('sigma_spacing_ratio', .5))
    if set(options)-allowed:
        raise ValueError('unknown render.surface parameters: '+str(sorted(set(options)-allowed)))
    iso = float(options.get('iso', .30))
    if not all(math.isfinite(x) for x in (voxel,sigma,iso)) or not 0 < voxel <= sigma or not 0 < iso < 1:
        raise ValueError('invalid resolved render.surface parameters')
    return dict(mode=options['mode'],voxel_m=voxel,sigma_m=sigma,iso=iso,
                require_center_coverage=options['mode']=='particle_scale',
                max_grid_cells=_max_grid_cells(options.get('max_grid_cells', DEFAULT_MAX_GRID_CELLS)))


def resolve_appearance(cfg, *, override=None):
    """Resolve installed OmniGlass without importing the OVRTX native runtime."""
    options = cfg.get('render', {}).get('appearance') if override is None else override
    if options is None or options == {'mode': 'legacy'}:
        return dict(mode='legacy')
    if (not isinstance(options, dict) or set(options)-{'mode', 'mdl_asset'}
            or options.get('mode') != 'refractive_water'):
        raise ValueError('render.appearance requires mode=refractive_water with optional mdl_asset, or mode=legacy')
    if 'mdl_asset' in options:
        if not isinstance(options['mdl_asset'], str) or not options['mdl_asset']:
            raise ValueError('render.appearance.mdl_asset must name the installed OmniGlass.mdl')
        asset = Path(options['mdl_asset']).expanduser().resolve()
    else:
        spec = importlib.util.find_spec('ovrtx')
        locations = [] if spec is None else list(spec.submodule_search_locations or [])
        if len(locations) != 1:
            raise RuntimeError('refractive_water requires one installed OVRTX package directory; install the pinned runtime or set render.appearance.mdl_asset')
        asset = (Path(locations[0])/'bin/library/mdl/Base/OmniGlass.mdl').resolve()
    if not asset.is_file():
        raise FileNotFoundError('installed OVRTX OmniGlass.mdl is missing: '+str(asset))
    if asset.name != 'OmniGlass.mdl' or 'export material OmniGlass' not in asset.read_text():
        raise ValueError('render.appearance requires the installed OmniGlass material module')
    dependencies = (asset.with_name('OmniGlass_Opacity.mdl'), asset.with_name('OmniPBRBase.mdl'))
    for dependency in dependencies:
        if not dependency.is_file():
            raise FileNotFoundError('installed OmniGlass dependency is missing: '+str(dependency))
    common = dict(glass_color=[1.,1.,1.], reflection_color=[1.,1.,1.],
        thin_walled=False, depth=0., enable_opacity=False, cutout_opacity=1.)
    return dict(mode='refractive_water', mdl_asset=str(asset),
        mdl_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        mdl_source_asset='OmniGlass.mdl', mdl_subidentifier='OmniGlass',
        mdl_dependency_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in dependencies},
        mdl_lookup='built-in template identifier; replay must use the same OVRTX installation',
        water=dict(common, glass_ior=1.333, frosting_roughness=.005),
        glass=dict(common, glass_ior=1.5, frosting_roughness=.01),
        boundary='Display-only thick clear dielectric with Fresnel reflection/refraction; opacity disabled, no bulk absorption or calibrated water optics claim')


def _refractive_material(stage, name, appearance, kind):
    from pxr import UsdShade
    from litchisim.render.ovrtx.usd import set_mdl_surface
    material = UsdShade.Material.Define(stage, '/World/Looks/'+name)
    set_mdl_surface(material, str(material.GetPath())+'/Surface', appearance['mdl_source_asset'],
                    appearance['mdl_subidentifier'], appearance[kind])
    return material


def _density_field(points, particle_volume_m3, voxel_m, sigma_m, iso, *,
                   max_grid_cells=DEFAULT_MAX_GRID_CELLS):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('surface requires nonempty finite recorded particle positions')
    if (not all(math.isfinite(x) for x in (voxel_m,sigma_m,iso,particle_volume_m3))
            or not 0 < voxel_m <= sigma_m or not 0 < iso < 1 or particle_volume_m3 <= 0):
        raise ValueError('invalid surface reconstruction parameters')
    max_grid_cells = _max_grid_cells(max_grid_cells)
    pad = 4*sigma_m+voxel_m
    lo = np.floor((points.min(0)-pad)/voxel_m)*voxel_m
    shape = np.ceil((points.max(0)+pad-lo)/voxel_m)+1
    if not np.isfinite(shape).all() or np.any(shape > max_grid_cells):
        raise ValueError('particle spread exceeds declared max_grid_cells before allocation')
    shape = shape.astype(int)
    grid_cells = math.prod(shape.tolist())
    if grid_cells > max_grid_cells:
        raise ValueError(f'display density grid {tuple(shape)} has {grid_cells} cells, exceeds max_grid_cells={max_grid_cells}')
    coordinate = (points-lo)/voxel_m
    lower = np.floor(coordinate).astype(int); fraction = coordinate-lower
    density = np.zeros(shape, np.float32)
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                bit = np.array([x, y, z]); index = lower+bit
                weights = np.prod(np.where(bit, fraction, 1-fraction), axis=1)*particle_volume_m3/voxel_m**3
                np.add.at(density, tuple(index.T), weights)
    density = gaussian_filter(density, sigma_m/voxel_m, mode='constant')
    return density, lo, coordinate


def surface_with_audit(points, particle_volume_m3, *, voxel_m=.0018, sigma_m=.002, iso=.30,
                       require_center_coverage=False, max_grid_cells=DEFAULT_MAX_GRID_CELLS,
                       require_closed_surface=False, display_kernel=None):
    """Reconstruct display geometry and test every recorded particle center.

    Center coverage measures geometric representation, not camera visibility or
    volume accuracy. A Gaussian isosurface can substantially shrink a lone drop.
    The optional display kernel modifies only the sampled scalar field. The
    original Gaussian integral, center count and mesh checks are independent.
    """
    density, lo, coordinate = _density_field(points,particle_volume_m3,voxel_m,sigma_m,iso,
                                             max_grid_cells=max_grid_cells)
    splat_volume = float(density.sum(dtype=np.float64)*voxel_m**3)
    if display_kernel is not None:
        display_stats = display_kernel(density, lo, coordinate, voxel_m, sigma_m, iso)
    sampled = map_coordinates(density,coordinate.T,order=1,mode='constant',prefilter=False)
    missing = np.flatnonzero(sampled < iso)
    if require_center_coverage and len(missing):
        raise ValueError(f'{len(missing)} recorded particle centers have no display isosurface coverage')
    if density.max() <= iso:
        raise ValueError('recorded particles have no resolvable display surface')
    # A saddle can produce four incident faces on an edge. Keep the same
    # samples and iso value, changing only the ambiguity lookup if necessary.
    methods = ("lewiner", "lorensen") if require_closed_surface else ("lewiner",)
    for method in methods:
        vertices, faces, _, _ = marching_cubes(
            density, iso, spacing=(voxel_m,) * 3, gradient_direction="ascent", method=method
        )
        vertices += lo
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        if not require_closed_surface or (mesh.is_watertight and mesh.is_winding_consistent):
            break
    else:
        raise ValueError("the recorded density field has no closed display surface")
    # Separable Gaussian convolution and trilinear splat/sample attain the
    # single-particle minimum at fraction(.5,.5,.5). Other particles only add
    # nonnegative density. This is a display-kernel bound, not fluid physics.
    kernel_radius = int(4*sigma_m/voxel_m+.5)
    offsets = np.arange(-kernel_radius,kernel_radius+1,dtype=float)
    kernel = np.exp(-.5*(offsets/(sigma_m/voxel_m))**2); kernel /= kernel.sum()
    self_min = particle_volume_m3/voxel_m**3*((kernel[kernel_radius]+kernel[kernel_radius+1])/2)**3
    audit = dict(density_grid_shape=list(density.shape), density_grid_cells=int(density.size),
        density_grid_float32_bytes=int(density.nbytes), max_grid_cells=_max_grid_cells(max_grid_cells),
        estimated_gaussian_input_output_float_bytes=2*int(density.nbytes),
        memory_boundary='Float32 field and Gaussian input/output estimate only; mesh, marching-cubes, coordinates and USD memory are additional. Sequential frame processing retains the declared per-frame grid cap.',
        sampled_particle_count=len(sampled),contributing_particle_count=len(sampled),
        covered_particle_centers=int(len(sampled)-len(missing)),uncovered_particle_ids=missing.tolist(),
        center_field_quantiles=np.quantile(sampled,[0,.01,.5,.99,1]).tolist(),
        minimum_center_field_particle_id=int(sampled.argmin()),field_peak=float(density.max()),
        isolated_particle_center_field_lower_bound=float(self_min),
        splat_integral_volume_m3=splat_volume,
        surface_volume_m3=float(abs(mesh.volume)),mass_rest_volume_m3=particle_volume_m3*len(sampled),
        signed_surface_volume_m3=float(mesh.volume),watertight=bool(mesh.is_watertight),
        winding_consistent=bool(mesh.is_winding_consistent),
        orientation='outward marching-cubes ascent; density, vertices and threshold are unchanged',
        volume_boundary='Gaussian threshold observation; mesh volume is not a measured physical water volume')
    if require_closed_surface:
        audit["triangulation"] = method
    if display_kernel is not None:
        for key in ("isolated_particle_center_field_lower_bound", "orientation",
                    "volume_boundary", "centers_requiring_compact_support", "kernel"):
            audit[key] = display_stats[key]
    return mesh,audit


def surface(points, particle_volume_m3, *, voxel_m=.0018, sigma_m=.002, iso=.30,
            max_grid_cells=DEFAULT_MAX_GRID_CELLS):
    """Legacy-compatible mesh API; paths and particle populations are unchanged."""
    return surface_with_audit(points,particle_volume_m3,voxel_m=voxel_m,sigma_m=sigma_m,iso=iso,
                              max_grid_cells=max_grid_cells)[0]


def camera(stage, eye, target, resolution=(960, 720), fov=34):
    from pxr import Gf, UsdGeom
    eye = np.asarray(eye, float); forward = np.asarray(target)-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
    q = Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward))).as_quat()
    lens = UsdGeom.Camera.Define(stage, '/World/Camera')
    lens.AddTranslateOp().Set(Gf.Vec3d(*eye.tolist()))
    lens.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3].tolist())))
    lens.CreateHorizontalApertureAttr(20.955)
    vertical = 20.955*resolution[1]/resolution[0]
    lens.CreateVerticalApertureAttr(vertical)
    lens.CreateFocalLengthAttr(vertical/(2*math.tan(math.radians(fov)/2)))
    lens.CreateClippingRangeAttr(Gf.Vec2f(.005, 20))


def export(capture, destination, view='closeup', indices=None, *, surface_override=None,
           appearance_override=None, surface_device='cpu'):
    """Replay recorded state; explicit reconstruction overrides affect display only."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    from litchisim.render.ovrtx.usd import safe_prim_name
    capture, destination = Path(capture).resolve(), Path(destination).resolve()
    report = json.loads((capture/'capture.json').read_text())
    if report['status'] != 'passed':
        raise ValueError('export requires a passed native capture')
    if view not in ('overview', 'closeup'):
        raise ValueError('unknown pour camera view')
    if destination.exists():
        raise FileExistsError(destination)
    cfg = yaml.safe_load((capture/'config.yaml').read_text())
    validate_glass_exterior(cfg)
    captured_observation = resolve_surface(cfg)
    captured_appearance = resolve_appearance(cfg)
    appearance = resolve_appearance(cfg, override=appearance_override)
    observation = dict(captured_observation)
    if isinstance(surface_override, dict) and surface_override.get('mode') == 'newton_particle_density':
        observation = _native_surface_options(cfg, surface_override)
        surface_override = {name:observation[name] for name in surface_override}
    elif observation['mode'] == 'newton_particle_density' and surface_override is not None:
        if (not isinstance(surface_override, dict) or not surface_override
                or set(surface_override)-{'voxel_m', 'max_grid_cells'}):
            raise ValueError('native surface overrides accept voxel_m and/or max_grid_cells only')
        observation = _native_surface_options(cfg, dict(mode='newton_particle_density',
            voxel_m=surface_override.get('voxel_m',observation['voxel_m']),
            max_grid_cells=surface_override.get('max_grid_cells',observation['max_grid_cells'])))
        surface_override = {name:observation[name] for name in surface_override}
    elif surface_override is not None:
        if (not isinstance(surface_override, dict) or not surface_override
                or set(surface_override)-{'voxel_m', 'max_grid_cells'}):
            raise ValueError('surface_override requires voxel_m and/or max_grid_cells only')
        normalized_override = {}
        if 'voxel_m' in surface_override:
            voxel = float(surface_override['voxel_m'])
            if not math.isfinite(voxel) or not 0 < voxel <= observation['sigma_m']:
                raise ValueError('surface_override.voxel_m must be finite, positive and no larger than sigma_m')
            normalized_override['voxel_m'] = voxel
        if 'max_grid_cells' in surface_override:
            normalized_override['max_grid_cells'] = _max_grid_cells(surface_override['max_grid_cells'])
        observation.update(normalized_override)
        surface_override = normalized_override
    if observation['mode'] == 'newton_particle_density':
        import re
        if not isinstance(surface_device,str) or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?',surface_device):
            raise ValueError('surface_device must be cpu, cuda or cuda:N for native reconstruction')
    indices = list(range(report['frames'])) if indices is None else list(indices)
    if (not indices or any(isinstance(index,bool) or not isinstance(index,(int,np.integer))
            or not 0 <= index < report['frames'] for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('export indices must be distinct recorded frame indices')
    stage = Usd.Stage.CreateNew(str(destination))
    stage.SetTimeCodesPerSecond(report['fps']); stage.SetFramesPerSecond(report['fps'])
    stage.SetInterpolationType(Usd.InterpolationTypeHeld)
    stage.GetRootLayer().customLayerData = dict(surface_observation=json.dumps(dict(
        captured_surface=captured_observation,surface_override=surface_override,
        effective_surface=observation,captured_appearance=captured_appearance,
        appearance_override=appearance if appearance_override is not None else None,
        effective_appearance=appearance),sort_keys=True))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    def material(name, color, glass=False):
        mat = UsdShade.Material.Define(stage, '/World/Looks/'+name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath())+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(x) for x in color]))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.15 if glass else .26)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
        if glass:
            shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.16)
            shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        return mat
    if appearance['mode'] == 'refractive_water':
        water = _refractive_material(stage, 'Water', appearance, 'water')
        glass = _refractive_material(stage, 'Glass', appearance, 'glass')
    else:
        water = material('Water', (.025, .31, .56))
        water_shader = UsdShade.Shader(stage.GetPrimAtPath('/World/Looks/Water/Surface'))
        water_shader.GetInput('roughness').Set(.10)
        water_shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.333)
        water_shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.80)
        water_shader.CreateInput('clearcoat', Sdf.ValueTypeNames.Float).Set(.5)
        water_shader.CreateInput('clearcoatRoughness', Sdf.ValueTypeNames.Float).Set(.04)
        glass = material('Glass', (.73, .87, .92), True)
    fluid = UsdGeom.Mesh.Define(stage, '/World/Water')
    fluid.CreateSubdivisionSchemeAttr('none'); fluid.CreateDoubleSidedAttr(True)
    fluid.SetNormalsInterpolation('vertex')
    UsdShade.MaterialBindingAPI.Apply(fluid.GetPrim()).Bind(water)
    audit=[]; used=set(); transforms={}
    with h5py.File(capture/'state.h5') as data:
        names = json.loads(data.attrs['visual_names_json'])
        for index, name in enumerate(names):
            if view == 'closeup' and name not in ('source_cup', 'dest_cup', 'work_table'):
                continue
            spec = data['visuals'][name]
            path = '/World/'+safe_prim_name(name, used)
            root = UsdGeom.Xform.Define(stage, path)
            transforms[index] = (root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
                                 root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble))
            mesh = UsdGeom.Mesh.Define(stage, path+'/Geometry')
            vertices, faces = spec['vertices'][:], spec['faces'][:]
            if appearance['mode'] == 'refractive_water' and name in ('source_cup', 'dest_cup'):
                solid = trimesh.Trimesh(vertices, faces, process=False)
                if not solid.is_watertight or not solid.is_winding_consistent or solid.volume <= 0:
                    raise ValueError('refractive glass requires a closed outward-oriented solid: '+name)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
            mesh.CreateSubdivisionSchemeAttr('none'); mesh.CreateDoubleSidedAttr(True)
            if 'normals' in spec:
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.array(spec['normals'], np.float32)))
                mesh.SetNormalsInterpolation('vertex')
            if name in ('source_cup', 'dest_cup'):
                mat = glass
            else:
                color = np.array(spec['color'])[:3]
                mat = material(safe_prim_name(name+'_material', used), tuple(color))
                if 'vertex_colors' in spec:
                    rgb = np.array(spec['vertex_colors'], np.float32)[:, :3]
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray, 'vertex').Set(Vt.Vec3fArray.FromNumpy(rgb))
                    reader = UsdShade.Shader.Define(stage, str(mat.GetPath())+'/Colors')
                    reader.CreateIdAttr('UsdPrimvarReader_float3')
                    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
                    UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath())+'/Surface')).GetInput('diffuseColor').ConnectToSource(reader.ConnectableAPI(), 'result')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        rest_volume = (2*float(cfg['particles']['radius']))**3
        if len(data['particle_mass_kg']) != report['particle_count']:
            raise ValueError('native particle masses and capture population disagree')
        for ordinal, source in enumerate(indices):
            state = data['frames'][str(source)]
            points = state['positions'][:]
            if len(points) != report['particle_count']:
                raise ValueError('display export requires the complete recorded particle population')
            if observation['mode'] == 'newton_particle_density':
                from ._native_surface import surface_with_audit as native_surface_with_audit
                mesh, surface_audit = native_surface_with_audit(points, observation['particle_radius_m'],
                    data['particle_mass_kg'][:], observation=observation, device=surface_device)
            else:
                mesh, surface_audit = surface_with_audit(points, rest_volume,
                    **{name:observation[name] for name in ('voxel_m','sigma_m','iso','require_center_coverage','max_grid_cells')})
            if appearance['mode'] == 'refractive_water':
                if not surface_audit['watertight'] or not surface_audit['winding_consistent']:
                    raise ValueError('refractive liquid requires a closed consistently oriented density surface')
                if mesh.volume <= 0:
                    raise ValueError('refractive liquid requires a positive outward-oriented volume')
            vertices, faces = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)
            fluid.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), ordinal)
            fluid.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)), ordinal)
            fluid.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()), ordinal)
            fluid.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertex_normals, np.float32)), ordinal)
            fluid.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([vertices.min(0), vertices.max(0)], np.float32)), ordinal)
            poses=state['visual_poses'][:]
            for index, (translate, orient) in transforms.items():
                pose=poses[index]; q=np.array(pose[3:],np.float64)
                if not np.isfinite(pose).all() or np.linalg.norm(q) < 1e-12:
                    raise ValueError('recorded visual pose must be finite with nonzero quaternion')
                q /= np.linalg.norm(q)
                translate.Set(Gf.Vec3d(*pose[:3].tolist()), ordinal)
                orient.Set(Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3].tolist())), ordinal)
            audit.append(dict(source_frame=int(source),source_time_s=float(state.attrs['time_s']),
                vertices=len(vertices),triangles=len(faces),**surface_audit))
    native_metadata = {}
    if observation['mode'] == 'newton_particle_density':
        sources = audit[0]['native_reconstruction_sources']
        if any(row['native_reconstruction_sources'] != sources for row in audit):
            raise ValueError('native reconstruction sources changed during export')
        native_metadata = dict(native_surface_device=surface_device,native_reconstruction_sources=sources,
            native_frame_status=[dict(source_frame=row['source_frame'],actual_device=row['native_actual_device'],
                active_particle_count=row['native_active_particle_count'],mesh_counts=row['native_mesh_counts'],
                sparse_status=row['native_sparse_per_world_status'],exact_allocation=row['native_exact_allocation'],
                covered_particle_centers=row['covered_particle_centers'],
                outside_count=row['all_center_coverage']['outside_count'],
                ambiguous_count=row['all_center_coverage']['ambiguous_count'],
                all_centers_inside=row['all_center_coverage']['all_centers_inside'],
                outside_nearest_surface_distance_stats_m=row['all_center_coverage']['outside_nearest_surface_distance_stats_m'],
                center_coverage_policy='observation_only') for row in audit])
        stage.GetRootLayer().customLayerData = dict(stage.GetRootLayer().customLayerData,
            native_particle_surface=json.dumps(native_metadata,sort_keys=True))
    camera(stage, [.78, -.70, .46] if view == 'closeup' else [1.12, -1.20, .90],
        [.35, -.10, .225] if view == 'closeup' else [.16, 0, .36], fov=38 if view == 'closeup' else 43)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(indices)-1)
    stage.GetRootLayer().Save()
    destination.with_suffix('.surface.json').write_text(json.dumps(dict(view=view, source_frames=indices,
        presentation_boundary=(
            'display-only official Newton normalized anisotropic particle-density isosurface; every recorded ACTIVE particle contributes unchanged; every original center is classified with outside/ambiguous IDs and nearest-surface distances retained as display observations, not an all-centers-inside requirement; no motion editing, mesh repair, input filtering or collider extrapolation; the normalized display field and mesh volume are not physical density or volume calibration'
            if observation['mode'] == 'newton_particle_density' else
            'display-only Gaussian density isosurface; every native particle contributes; no motion editing or droplet deletion; center coverage is not camera visibility or physical volume calibration'),
        visual_quaternion='float64 normalized before Gf orientation conversion',
        reconstruction_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        capture_config_sha256=hashlib.sha256((capture/'config.yaml').read_bytes()).hexdigest(),
        native_capture_report_sha256=hashlib.sha256((capture/'capture.json').read_bytes()).hexdigest(),
        captured_surface=captured_observation,surface_override=surface_override,
        effective_surface=observation,
        captured_appearance=captured_appearance,
        appearance_override=appearance if appearance_override is not None else None,
        effective_appearance=appearance,
        **observation, **native_metadata, observations=audit), indent=2))
    return destination
