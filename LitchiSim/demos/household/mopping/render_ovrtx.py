"""Record native mopping, then replay measured textures and poses through OVRTX."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend
from .scene import build


class Capture(OVRTXCaptureFrontend):
    def add_view(self, name, spec, resolution):
        width, height = resolution
        eye = np.asarray(spec['position'], float)
        forward = np.asarray(spec['look_target'], float)-eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
        q = Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward))).as_quat()
        fy = .5*height/np.tan(np.deg2rad(spec['vertical_fov_deg'])/2)
        self.add_camera(name, width=width, height=height,
                        intrinsic_matrix=np.array([[fy, 0, width/2], [0, fy, height/2], [0, 0, 1]]),
                        horizontal_aperture=20.955, vertical_aperture=20.955*height/width,
                        focal_length=fy*20.955/width, clipping_range_m=(.01, 25))
        self.update_camera_pose(name, eye, q)


def capture(cfg, output, resolution):
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg)
    w = setup.runtime_backend
    fps = 1/(setup.dt*setup.every)
    frontend = Capture(output/'bundle', default_camera='room', meta=dict(demo='mopping', fps=fps,
        physics='Newton SolverMuJoCo articulated robot, swivelling mop contact and conserved surface film'))
    for view in ('room', 'closeup'):
        frontend.add_view(view, cfg['render'][view], resolution)
    qpos, qvel, depths, pigment = [], [], [], []
    try:
        setup.register(frontend)
        def record():
            timestamp = w.gpu.ticks * setup.dt
            setup.snapshot(frontend, timestamp)
            frontend.frame(timestamp)
            qpos.append(w.data.qpos.copy()); qvel.append(w.data.qvel.copy())
            depths.append(w.film.h.astype(np.float32)); pigment.append(w.film.pigment.astype(np.float32))
        record()
        for step in range(round(setup.duration/setup.dt)):
            setup.step(step*setup.dt, {})
            if (step+1) % setup.every == 0:
                record()
            if (step+1) % 400 == 0:
                w.observe()
                print(json.dumps(w.trace[-1]), flush=True)
                (output/'progress.json').write_text(json.dumps(w.trace[-1], indent=2))
            if setup.should_stop() and (step+1) % setup.every == 0:
                break
        result = w.verify()
        if not result['complete']:
            raise RuntimeError('review requires a complete mopping episode')
    except Exception as error:
        (output/'failure.json').write_text(json.dumps(dict(error=repr(error), observations=w.trace), indent=2))
        raise
    finally:
        frontend.close(); setup.close()
        np.savez_compressed(output/'native_states.npz', qpos=qpos, qvel=qvel, times=frontend._times)
        (output/'scene.xml').write_text(w.model_xml)
    np.savez_compressed(output/'surface_states.npz', depth_m=depths, pigment_kg_m2=pigment,
                        dx_m=w.film.dx, dy_m=w.film.dy)
    report = dict(status='passed', frames=len(qpos), fps=fps, resolution=list(resolution), final=result,
                  observations=w.trace, model_boundary='native torque-controlled Panda; an ideal fixed shaft grip; '
                  'passive mop swivel and measured per-cell floor contact; depth-averaged viscous liquid with '
                  'finite-volume mass transport and finite-capacity porous uptake; not full 3D splashing or calibrated textiles')
    (output/'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    sources = list(Path(__file__).parent.glob('*.py'))+[Path('configs/mopping.yaml'), Path('src/litchisim/engine/robot/panda_contact.py')]
    (output/'provenance.json').write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
    return report


def animation(bundle, destination, view):
    from pxr import Sdf, Usd, UsdShade
    from litchisim.render.ovrtx.bundle import load_bundle
    from litchisim.render.ovrtx.usd import write_animation_stage
    manifest, root = load_bundle(bundle)
    camera = next(c for c in manifest['cameras'] if c['name'] == view)
    with h5py.File(root/manifest['trajectory'], 'r') as data:
        poses = data['world_from_object_xyzw'][:]
        cameras = data['world_from_camera_xyzw'][:, int(camera['index'])]
        textures = data['texture_index'][:] if 'texture_index' in data else None
    destination.parent.mkdir(parents=True, exist_ok=False)
    write_animation_stage(destination, root, manifest, poses, cameras, camera, textures)
    stage = Usd.Stage.Open(str(destination))
    for item in manifest['objects']:
        metadata = item.get('metadata', {})
        surface_path = '/World/'+item['prim_name']+'/Looks/Material/Surface'
        surface = UsdShade.Shader(stage.GetPrimAtPath(surface_path))
        if not surface:
            continue
        for key, value in metadata.get('pbr', {}).items():
            surface.CreateInput(key, Sdf.ValueTypeNames.Float).Set(float(value))
        if metadata.get('fluid_layer'):
            texture = UsdShade.Shader(stage.GetPrimAtPath('/World/'+item['prim_name']+'/Looks/Material/Albedo'))
            texture.CreateOutput('a', Sdf.ValueTypeNames.Float)
            surface.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), 'a')
            surface.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    return camera['prim_name']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/mopping.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--render-out', type=Path)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--view', choices=('room', 'closeup', 'both'), default='both')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--denoise', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--temporal-denoise', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--path-tracing-caches', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--python', type=Path)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    settings = cfg['render'].get('ovrtx', {})
    args.samples = args.samples if args.samples is not None else settings.get('samples', 256)
    args.denoise = args.denoise if args.denoise is not None else settings.get('denoise', True)
    args.temporal_denoise = (args.temporal_denoise if args.temporal_denoise is not None else
                            args.denoise and settings.get('temporal_denoise', False))
    args.path_tracing_caches = (args.path_tracing_caches if args.path_tracing_caches is not None else
                               settings.get('path_tracing_caches', False))
    if args.temporal_denoise and not args.denoise:
        parser.error('temporal denoising requires native OptiX denoising')
    if args.capture_only and args.render_only:
        parser.error('capture-only and render-only are mutually exclusive')
    if min(args.width, args.height, args.samples) < 1 or args.width % 2 or args.height % 2:
        parser.error('positive samples and positive even dimensions are required')
    output = args.out.expanduser().resolve()
    report = (json.loads((output/'capture.json').read_text()) if args.render_only else
              capture(cfg, output, (args.width, args.height)))
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return
    if report['status'] != 'passed' or not report['final']['complete']:
        raise ValueError('OVRTX review requires a passed complete capture')
    render_root = args.render_out.expanduser().resolve() if args.render_out else output/'render'
    from litchisim.render.ovrtx.stage import render_usd
    for view in (('room', 'closeup') if args.view == 'both' else (args.view,)):
        folder = render_root/view
        camera = animation(output/'bundle', folder/'animation.usdc', view)
        video = render_usd(folder/'animation.usdc', folder, start=0, end=report['frames']-1, fps=report['fps'],
                           resolution=tuple(report['resolution']), samples=args.samples, denoise=args.denoise,
                           temporal_denoise=args.temporal_denoise,
                           path_tracing_caches=args.path_tracing_caches,
                           camera_name=camera, device=args.device, python=args.python, write_png=True)
        name = video.with_name('mopping.mp4'); video.rename(name)
        manifest_path = folder/'manifest.json'; manifest = json.loads(manifest_path.read_text())
        manifest['video'] = name.name; manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        print(name, flush=True)


if __name__ == '__main__':
    main()
