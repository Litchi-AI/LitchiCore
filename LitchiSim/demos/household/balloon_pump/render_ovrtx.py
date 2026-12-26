"""Render the physical inflate/vent sequence as animated USD through OVRTX."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

from litchisim.engine.frontend.base import Frontend


class BalloonStage(Frontend):
    """Capture this demo's rigid parts, deforming membrane and hose in USD."""

    def __init__(self, path: Path, fps: float, camera: dict, resolution: tuple[int, int]):
        from pxr import Usd, UsdGeom

        self.path = path
        self.fps = fps
        self.stage = Usd.Stage.CreateNew(str(path))
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, '/World').GetPrim())
        self.meshes: dict[str, dict] = {}
        self.lines: dict[str, dict] = {}
        self.scalars: dict[str, float] = {}
        self.samples: list[dict] = []
        self.used_names: set[str] = set()
        self._camera(camera, resolution)

    def _camera(self, spec: dict, resolution: tuple[int, int]) -> None:
        from pxr import Gf, UsdGeom
        from scipy.spatial.transform import Rotation

        camera = UsdGeom.Camera.Define(self.stage, '/World/BalloonCamera')
        translation = camera.AddTranslateOp()
        rotation = camera.AddOrientOp()
        focal = camera.CreateFocalLengthAttr()
        horizontal = 20.955
        vertical = horizontal * resolution[1] / resolution[0]
        camera.CreateHorizontalApertureAttr(horizontal)
        camera.CreateVerticalApertureAttr(vertical)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))

        def pose(lens, frame=None):
            position = np.asarray(lens['position'], dtype=float)
            direction = np.asarray(lens['look_target'], dtype=float) - position
            direction /= np.linalg.norm(direction)
            right = np.cross(direction, lens.get('up', [0, 0, 1]))
            right /= np.linalg.norm(right)
            up = np.cross(right, direction)
            quat = Rotation.from_matrix(np.column_stack((right, up, -direction))).as_quat()
            fov = math.radians(float(lens.get('vertical_fov_deg', 38)))
            when = () if frame is None else (frame,)
            translation.Set(Gf.Vec3d(*position.tolist()), *when)
            rotation.Set(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3].tolist())), *when)
            focal.Set(vertical / (2 * math.tan(fov / 2)), *when)

        pose(spec)
        previous, last = spec, 0
        for cut in spec.get('cuts', ()):
            index = round(float(cut['start_s']) * self.fps)
            if index <= last:
                raise ValueError('camera cuts must fall on successive, distinct frames')
            pose(previous, index - 1)
            previous, last = {**spec, **cut}, index
            pose(previous, index)

    def _material(self, prim, name: str, color, vertex_colors=False) -> None:
        from pxr import Gf, Sdf, UsdShade

        material = UsdShade.Material.Define(self.stage, f'/World/Looks/{name}')
        shader = UsdShade.Shader.Define(self.stage, f'/World/Looks/{name}/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in color]))
        if vertex_colors:
            reader = UsdShade.Shader.Define(self.stage, f'/World/Looks/{name}/DisplayColor')
            reader.CreateIdAttr('UsdPrimvarReader_float3')
            reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
            shader.GetInput('diffuseColor').ConnectToSource(reader.ConnectableAPI(), 'result')
        roughness = 0.28 if name == 'balloon' else (0.8 if name == 'pump_hose' else 0.5)
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        metal = name in ('pump_shaft', 'pump_nozzle') or (
            name.startswith('hose_stand_') and name not in ('hose_stand_base', 'hose_stand_liner'))
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.75 if metal else 0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), **kwargs):
        from pxr import Sdf, UsdGeom, Vt
        from litchisim.render.ovrtx.usd import safe_prim_name

        colors = kwargs.get('vertex_colors')
        identifier = safe_prim_name(name, self.used_names)
        root = UsdGeom.Xform.Define(self.stage, '/World/' + identifier)
        mesh = UsdGeom.Mesh.Define(self.stage, root.GetPath().AppendChild('Geometry'))
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.ascontiguousarray(indices, dtype=np.int32)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)[:, :3]
            if colors.shape != vertices.shape or not np.isfinite(colors).all():
                raise ValueError(f'invalid vertex colors for {name}')
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                'displayColor', Sdf.ValueTypeNames.Color3fArray,
                UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors))
        self._material(mesh.GetPrim(), identifier, color, colors is not None)
        self.meshes[name] = dict(mesh=mesh, faces=faces, vertices=vertices,
                                 translate=root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
                                 orient=root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
                                 pose=np.asarray([0, 0, 0, 0, 0, 0, 1], dtype=float), deformable=False)

    def add_deformable_mesh(self, name, vertices, indices, **kwargs):
        self.add_mesh(name, vertices, indices, **kwargs)
        self.meshes[name]['deformable'] = True

    def add_lines(self, name, n_strips, points_per_strip, color=(0.08, 0.08, 0.09), radius=0.004):
        from pxr import UsdGeom, Vt
        from litchisim.render.ovrtx.usd import safe_prim_name

        identifier = safe_prim_name(name, self.used_names)
        curve = UsdGeom.BasisCurves.Define(self.stage, '/World/' + identifier)
        curve.CreateTypeAttr(UsdGeom.Tokens.cubic)
        curve.CreateBasisAttr(UsdGeom.Tokens.bspline)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        # Repeated end controls clamp the B-spline to the physical connectors.
        curve.CreateCurveVertexCountsAttr(Vt.IntArray([points_per_strip + 4] * n_strips))
        curve.CreateWidthsAttr(Vt.FloatArray([2 * radius]))
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self._material(curve.GetPrim(), identifier, color)
        self.lines[name] = dict(curve=curve, shape=(n_strips, points_per_strip, 3), positions=None)

    def update_pose(self, name, pos, quat):
        self.meshes[name]['pose'] = np.concatenate((pos, quat)).astype(float)

    def update_mesh(self, name, vertices, normals=None):
        del normals
        values = np.ascontiguousarray(vertices, dtype=np.float32)
        if values.shape != self.meshes[name]['vertices'].shape or not np.isfinite(values).all():
            raise ValueError(f'invalid membrane vertices for {name}')
        self.meshes[name]['vertices'] = values

    def update_lines(self, name, positions):
        values = np.ascontiguousarray(positions, dtype=np.float32)
        if values.shape != self.lines[name]['shape'] or not np.isfinite(values).all():
            raise ValueError(f'invalid hose geometry for {name}')
        self.lines[name]['positions'] = np.pad(values, ((0, 0), (2, 2), (0, 0)), mode='edge').reshape(-1, 3)

    def update_scalar(self, name, value):
        if not math.isfinite(value):
            raise ValueError(f'nonfinite pneumatic value: {name}')
        self.scalars[name] = float(value)

    def frame(self, t):
        from pxr import Gf, Vt

        frame = len(self.samples)
        for item in self.meshes.values():
            pose = item['pose']
            if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1e-5):
                raise ValueError('invalid rigid pose')
            item['translate'].Set(Gf.Vec3d(*pose[:3].tolist()), frame)
            item['orient'].Set(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame)
            vertices = item['vertices']
            if item['deformable']:
                item['mesh'].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices), frame)
            if frame == 0 or item['deformable']:
                normals = trimesh.Trimesh(vertices=vertices, faces=item['faces'], process=False).vertex_normals
                values = Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32))
                attr = item['mesh'].CreateNormalsAttr()
                if item['deformable']:
                    attr.Set(values, frame)
                else:
                    attr.Set(values)
            item['mesh'].CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray([vertices.min(axis=0), vertices.max(axis=0)], dtype=np.float32)), frame)
        for item in self.lines.values():
            if item['positions'] is None:
                raise ValueError('hose positions were not supplied')
            item['curve'].CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(item['positions']), frame)
        self.samples.append(dict(time_s=float(t), **self.scalars))

    def close(self):
        if not self.samples:
            raise ValueError('cannot export an empty balloon sequence')
        self.stage.SetStartTimeCode(0)
        self.stage.SetEndTimeCode(len(self.samples) - 1)
        self.stage.GetRootLayer().Save()


def export_sequence(cfg: dict, output: Path, fps: float, resolution: tuple[int, int]) -> dict:
    from .scene import build

    setup = build(cfg)
    stride = round(1.0 / (setup.dt * fps))
    if stride < 1 or not math.isclose(setup.dt * stride * fps, 1.0, rel_tol=1e-6):
        raise ValueError('render FPS must divide the simulation step rate')
    frontend = BalloonStage(output, fps, cfg['render']['camera'], resolution)
    try:
        setup.register(frontend)
        steps = int(round(setup.duration / setup.dt))
        for index in range(steps):
            time_s = index * setup.dt
            setup.step(time_s, {})
            if index % stride == 0:
                setup.snapshot(frontend, time_s + setup.dt)
                frontend.frame(time_s + setup.dt)
        metrics = setup.verify()
        frontend.close()
    finally:
        setup.close()
    samples = frontend.samples
    pressures = [s['pneumatic/gauge_pressure_pa'] for s in samples]
    ratios = [s['balloon/volume_ratio'] for s in samples]
    full_sequence = setup.duration >= float(cfg.get('verification', {}).get('full_sequence_duration_s', 6.0))
    return dict(stage=str(output), frames=len(samples), fps=fps, simulation_steps=steps,
                source_time_range_s=[samples[0]['time_s'], samples[-1]['time_s']],
                physical_verification='passed' if full_sequence else 'full_sequence_skipped_for_short_duration',
                verification=metrics,
                maximum_gauge_pressure_pa=max(pressures),
                maximum_volume_ratio=max(ratios), final_gauge_pressure_pa=pressures[-1],
                final_volume_ratio=ratios[-1], samples=samples,
                hose=setup._hose_solver.verify(), robot=setup._robot.verify(),
                initial_volume_m3=setup._initial_volume_m3,
                taut_volume_m3=setup._reference_volume_m3,
                initial_volume_fraction=setup._initial_volume_m3/setup._reference_volume_m3)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--python', type=Path, help='OVRTX worker interpreter, defaults to this Python')
    parser.add_argument('--ffmpeg', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--capture-only', action='store_true')
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0 or args.samples <= 0:
        parser.error('FPS and samples must be positive')
    if min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error('resolution must contain positive even dimensions')
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'refusing to overwrite nonempty output: {output}')
    config = args.config or Path(__file__).resolve().parents[3] / 'configs/balloon_pump.yaml'
    config = config.expanduser().resolve()
    cfg = yaml.safe_load(config.read_text())
    cfg['sim']['device'] = args.device
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    report = export_sequence(cfg, output / 'balloon.usdc', args.fps, (args.width, args.height))
    report.update(config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                  physics_backend=('Panda_MuJoCo_Warp_contact' if cfg['robot'].get('contact') else 'FR3_FK')
                  + '_pump_plus_ideal_gas_slack_membrane_and_Newton_VBD_hose',
                  pneumatic_parameters_changed=True)
    (output / 'capture.json').write_text(json.dumps(report, indent=2) + '\n')
    if not args.capture_only:
        from litchisim.render.ovrtx.stage import render_usd

        video = render_usd(output / 'balloon.usdc', output / 'render', start=0,
                           end=report['frames'] - 1, fps=args.fps, resolution=(args.width, args.height),
                           samples=args.samples, device=args.device, camera_name='BalloonCamera',
                           python=args.python, ffmpeg=args.ffmpeg, oidn_library=args.oidn_library,
            denoise=args.oidn_library is None, path_tracing_caches=False)
        manifest_path = output / 'render/manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['physics'] = 'Recorded pneumatic inflate/hold/vent simulation; renderer does not advance physics.'
        manifest['capture'] = '../capture.json'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(video)
    else:
        print(output / 'balloon.usdc')
    return 0


if __name__ == '__main__':
    sys.exit(main())
