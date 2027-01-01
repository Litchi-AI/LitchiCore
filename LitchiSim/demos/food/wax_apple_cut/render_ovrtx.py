"""Capture the existing cooperative cut and render its changing topology in OVRTX."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from litchisim.engine.frontend.base import Frontend
from .appearance import platter, surface_shading


class WaxAppleStage(Frontend):
    """Write scene meshes, including per-frame cut topology and surface colors.

    Sensor markers and camera frusta remain diagnostic frontend data. Scalar
    observations are recorded alongside the rendered scene in capture.json.
    """

    def __init__(self, path: Path, fps: float, cfg: dict, resolution):
        from pxr import Usd, UsdGeom

        self.path = path
        self.assets = path.parent / 'assets'
        self.assets.mkdir(exist_ok=True)
        self.stage = Usd.Stage.CreateNew(str(path))
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/World').GetPrim())
        self.meshes = {}
        self.asset_keys = {}
        self.used_names = set()
        self.scalars = {}
        self.samples = []
        flesh = np.asarray(cfg['render'].get('flesh_color', [1.0, 0.94, 0.68]))
        self.flesh_color = self._linear_skin_colors('wax_apple/', flesh)
        overview = cfg['render']['camera']
        self._camera('CutCamera', overview, resolution)
        fruit = np.asarray(cfg['fruit']['position'], dtype=float)
        closeup = dict(position=fruit + [0.32, 0.32, 0.16],
                       look_target=fruit + [0, -0.005, 0.01], vertical_fov_deg=40)
        self._camera('CutCloseup', closeup, resolution)

    def _camera(self, name, spec, resolution):
        from pxr import Gf, UsdGeom

        position = np.asarray(spec['position'], dtype=float)
        direction = np.asarray(spec['look_target'], dtype=float) - position
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, spec.get('up', [0, 0, 1]))
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        quat = Rotation.from_matrix(np.column_stack((right, up, -direction))).as_quat()
        camera = UsdGeom.Camera.Define(self.stage, '/World/' + name)
        camera.AddTranslateOp().Set(Gf.Vec3d(*position.tolist()))
        camera.AddOrientOp().Set(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3].tolist())))
        horizontal = 20.955
        vertical = horizontal * resolution[1] / resolution[0]
        camera.CreateHorizontalApertureAttr(horizontal)
        camera.CreateVerticalApertureAttr(vertical)
        camera.CreateFocalLengthAttr(vertical / (2 * math.tan(math.radians(spec.get('vertical_fov_deg', 38))/2)))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20))

    @staticmethod
    def _mesh_normals(name, vertices, faces, colors=None, flesh_color=None):
        if name.startswith('wax_apple/') and colors is not None and flesh_color is not None:
            return surface_shading(vertices, faces, colors, flesh_color)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        return np.asarray(mesh.vertex_normals, dtype=np.float32)

    @staticmethod
    def _linear_skin_colors(name, colors):
        # Baked PNG samples (including the flesh palette) are sRGB, while USD
        # displayColor/UsdPreviewSurface inputs contain scene-linear values.
        if colors is not None and name.startswith('wax_apple/'):
            colors = np.where(colors <= 0.04045, colors / 12.92,
                              ((colors + 0.055) / 1.055) ** 2.4).astype(np.float32)
        return colors

    @staticmethod
    def _geometry(vertices, indices, colors=None):
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError('invalid cut scene vertices')
        if indices.ndim != 2 or indices.shape[1] != 3 or indices.size == 0:
            raise ValueError('cut scene needs nonempty triangle geometry')
        if indices.min() < 0 or indices.max() >= len(vertices):
            raise ValueError('cut scene triangle index out of bounds')
        if colors is not None:
            colors = np.ascontiguousarray(colors, dtype=np.float32)[:, :3]
            if colors.shape != vertices.shape or not np.isfinite(colors).all():
                raise ValueError('cut scene vertex colors must match geometry')
        return vertices, indices, colors

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), **kwargs):
        from pxr import UsdGeom, UsdShade
        from litchisim.render.ovrtx.usd import mesh_asset_key, safe_prim_name, write_mesh_asset

        vertices, faces, colors = self._geometry(vertices, indices, kwargs.get('vertex_colors'))
        colors = self._linear_skin_colors(name, colors)
        normals = kwargs.get('normals')
        if normals is None:
            normals = self._mesh_normals(name, vertices, faces)
        data = dict(vertices=vertices, faces=faces, color=np.asarray(color, dtype=np.float32),
                    solid=bool(kwargs.get('solid', True)), normals=np.asarray(normals, dtype=np.float32),
                    vertex_colors=colors, texcoords=kwargs.get('texcoords'),
                    albedo_texture=kwargs.get('albedo_texture'))
        identifier = safe_prim_name(name, self.used_names)
        key = mesh_asset_key(data)
        if key not in self.asset_keys:
            asset = self.assets / (identifier + '.usdc')
            write_mesh_asset(asset, identifier, data)
            self.asset_keys[key] = asset
        asset = self.asset_keys[key]
        root = UsdGeom.Xform.Define(self.stage, '/World/' + identifier)
        root.GetPrim().GetReferences().AddReference('./assets/' + asset.name)
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(str(root.GetPath()) + '/Geometry'))
        surface = UsdShade.Shader(self.stage.GetPrimAtPath(str(root.GetPath()) + '/Looks/Material/Surface'))
        surface.GetInput('roughness').Set(0.24 if name == 'knife' else (0.29 if name.startswith('wax_apple/') else 0.55))
        surface.GetInput('metallic').Set(0.85 if name == 'knife' else 0.0)
        self.meshes[name] = dict(mesh=mesh, vertices=vertices, faces=faces, colors=colors,
                                 dynamic=False, translate=root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
                                 orient=root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
                                 pose=np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=float))

    def add_deformable_mesh(self, name, vertices, indices, **kwargs):
        self.add_mesh(name, vertices, indices, **kwargs)
        self.meshes[name]['dynamic'] = True

    def update_pose(self, name, pos, quat):
        self.meshes[name]['pose'] = np.r_[pos, quat].astype(float)

    def update_dynamic_mesh(self, name, vertices, indices, normals=None, vertex_colors=None):
        del normals
        vertices, faces, colors = self._geometry(vertices, indices, vertex_colors)
        colors = self._linear_skin_colors(name, colors)
        self.meshes[name].update(vertices=vertices, faces=faces, colors=colors, dynamic=True)

    def update_scalar(self, name, value):
        if not math.isfinite(value):
            raise ValueError(f'nonfinite cut observation: {name}')
        self.scalars[name] = float(value)

    def frame(self, t):
        from pxr import Gf, Sdf, UsdGeom, Vt

        frame = len(self.samples)
        for name, item in self.meshes.items():
            pose = item['pose']
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-5):
                raise ValueError('invalid cut scene rigid pose')
            item['translate'].Set(Gf.Vec3d(*pose[:3].tolist()), frame)
            item['orient'].Set(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame)
            if not item['dynamic']:
                continue
            mesh, vertices, faces = item['mesh'], item['vertices'], item['faces']
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), frame)
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)), frame)
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()), frame)
            fruit = name.startswith('wax_apple/') and item['colors'] is not None
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying if fruit else UsdGeom.Tokens.vertex)
            normals = self._mesh_normals(name, vertices, faces,
                item['colors'] if fruit else None, self.flesh_color if fruit else None)
            mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals), frame)
            mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([vertices.min(0), vertices.max(0)], dtype=np.float32)), frame)
            if item['colors'] is not None:
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray,
                    UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(item['colors']), frame)
        self.samples.append(dict(time_s=float(t), **self.scalars))

    def close(self):
        if self.samples:
            self.stage.SetStartTimeCode(0)
            self.stage.SetEndTimeCode(len(self.samples)-1)
            self.stage.GetRootLayer().Save()


def export_sequence(cfg, config_path, output, fps, resolution):
    from .scene import build

    setup = build(cfg, config_path)
    stride = round(1/(setup.dt*fps))
    if stride < 1 or not math.isclose(stride*setup.dt*fps, 1, rel_tol=1e-6):
        raise ValueError('render FPS must divide the simulation step rate')
    frontend = WaxAppleStage(output, fps, cfg, resolution)
    try:
        setup.register(frontend)
        steps = round(setup.duration/setup.dt)
        for i in range(steps):
            setup.step(i*setup.dt, {})
            if i % stride == 0:
                setup.snapshot(frontend, (i+1)*setup.dt)
                frontend.frame((i+1)*setup.dt)
        setup.verify()
    except Exception as error:
        (output.parent/'failure.json').write_text(json.dumps(dict(
            physical_verification='failed',error=repr(error),samples=frontend.samples),indent=2)+'\n')
        raise
    finally:
        frontend.close()
        setup.close()
    samples = frontend.samples
    return dict(physical_verification='passed', physics_backend='Newton_rigid_contact_and_Warp_cut_volume',
                grasp_predicate='sustained_opposing_fruit_contact_forces',
                maximum_hand_contact_force_N=setup.contact_world.max_hand_force,
                maximum_knife_contact_force_N=setup.contact_world.max_knife_force,
                maximum_right_hand_fruit_contact_force_N=setup.contact_world.max_right_fruit_force,
                knife_support='free_rigid_body_with_solved_hand_contacts',
                split_transfer=setup.contact_world.split_transfer,
                physics_parameters_changed=False, frames=len(samples), fps=fps, simulation_steps=steps,
                source_duration_s=setup.duration, samples=samples, visual_meshes=len(frontend.meshes),
                unique_mesh_assets=len(frontend.asset_keys),
                first_damage_time_s=next(s['time_s'] for s in samples if s['cut/damaged_voxels']>0),
                first_separation_time_s=next(s['time_s'] for s in samples if s['cut/separated']>0),
                final_piece_separation_m=samples[-1]['cut/piece_separation_m'],
                minimum_blade_hand_clearance_m=min(s['task/blade_hand_clearance_m'] for s in samples))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3]/'configs/wax_apple_cut.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=25)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--view', choices=('overview', 'closeup', 'both'), default='both')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--second-device', help='GPU for closeup when rendering both views')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--ffmpeg', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--capture-only', action='store_true')
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0 or args.samples < 1:
        parser.error('FPS and samples must be positive')
    if min(args.width, args.height)<1 or args.width%2 or args.height%2:
        parser.error('resolution must contain positive even dimensions')
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'refusing to overwrite nonempty output: {output}')
    config = args.config.expanduser().resolve()
    cfg = yaml.safe_load(config.read_text())
    if cfg.get('rl', {}).get('enabled', False):
        parser.error('this preview uses the scripted demonstration; disable rl.enabled')
    output.mkdir(parents=True, exist_ok=True)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    report = export_sequence(cfg, config, output/'wax_apple.usdc', args.fps, (args.width, args.height))
    report['config_sha256'] = hashlib.sha256(config.read_bytes()).hexdigest()
    (output/'capture.json').write_text(json.dumps(report, indent=2)+'\n')
    if args.capture_only:
        print(output/'wax_apple.usdc')
        return 0
    from litchisim.render.ovrtx.stage import render_usd
    from .counter import counter

    flesh = np.asarray(cfg['render'].get('flesh_color', [1., .94, .68]))
    flesh = WaxAppleStage._linear_skin_colors('wax_apple/', flesh)
    surroundings = counter(output, output/'wax_apple.usdc', report['frames'], args.fps, flesh)
    platter(surroundings, output/'wax_apple.usdc', flesh)

    views = ['overview', 'closeup'] if args.view == 'both' else [args.view]

    def render(view):
        return render_usd(output/'wax_apple.usdc', output/view, start=0, end=report['frames']-1,
                          fps=args.fps, resolution=(args.width, args.height), samples=args.samples,
                          environment=surroundings, studio_lights=False,
                          denoise=args.oidn_library is None, path_tracing_caches=False, texture_streaming=False,
                          camera_name='CutCamera' if view=='overview' else 'CutCloseup',
                          device=args.second_device if view=='closeup' and args.second_device else args.device,
                          python=args.python, ffmpeg=args.ffmpeg, oidn_library=args.oidn_library)

    if len(views)>1 and args.second_device and args.second_device!=args.device:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, views))
    else:
        videos = [render(view) for view in views]
    print(json.dumps(dict(zip(views, map(str, videos))), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
