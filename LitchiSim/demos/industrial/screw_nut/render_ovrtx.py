"""Capture native contact-driven nut threading, then replay it with OVRTX."""
from __future__ import annotations

import argparse
import copy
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
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        q = Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward))).as_quat()
        fy = .5*height/np.tan(np.deg2rad(spec['vertical_fov_deg'])/2)
        self.add_camera(name, width=width, height=height,
                        intrinsic_matrix=np.array([[fy, 0, width/2], [0, fy, height/2], [0, 0, 1]]),
                        horizontal_aperture=20.955, vertical_aperture=20.955*height/width,
                        focal_length=fy*20.955/width, clipping_range_m=(.005, 20))
        self.update_camera_pose(name, eye, q)


def capture(cfg, output, resolution=(960, 720)):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(cfg)
    cfg['assets']['cache_dir'] = str(output/'native_assets')
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg)
    world = setup.runtime_backend
    steps = round(setup.duration/setup.dt)
    if not np.isclose(steps*setup.dt, setup.duration) or steps % setup.every:
        raise ValueError('capture duration must contain an integral number of snapshot intervals')
    fps = 1/(setup.dt*setup.every)
    frontend = Capture(output/'bundle', default_camera='overview', meta={'demo': 'screw-nut', 'fps': fps})
    for name in ('overview', 'closeup'):
        frontend.add_view(name, cfg['render']['camera' if name == 'overview' else name], resolution)
    qpos, qvel = [], []
    try:
        setup.register(frontend)
        def record():
            setup.snapshot(frontend, float(world.data.time))
            frontend.frame(float(world.data.time))
            qpos.append(world.data.qpos.copy())
            qvel.append(world.data.qvel.copy())
        record()
        for step in range(steps):
            setup.step(step*setup.dt, {})
            if (step+1) % setup.every == 0:
                record()
            if (step+1) % 500 == 0:
                print(json.dumps(world.trace[-1]), flush=True)
        result = setup.verify()
    except Exception as error:
        (output/'failed.json').write_text(json.dumps(dict(error=repr(error), observations=world.trace), indent=2))
        raise
    finally:
        frontend.close()
        setup.close()
    np.savez_compressed(output/'native_states.npz', qpos=qpos, qvel=qvel, fps=fps)
    report = dict(status='passed', final=result, frames=len(qpos), fps=fps, observations=world.trace,
                  model_boundary='native articulated Panda and finger/nut contact; initially engaged, '
                  'axis-aligned passive helical joint with dry friction, unresolved thread flanks; '
                  'not insertion, cross-threading or final preload simulation')
    (output/'capture.json').write_text(json.dumps(report, indent=2))
    sources = [Path(__file__), Path(__file__).with_name('scene.py'), Path(__file__).with_name('robot.py')]
    sources += [Path(cfg['assets'][name]) for name in ('robot', 'nut', 'bolt')]
    (output/'provenance.json').write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
    return report


def animation(bundle, destination, view):
    return _animation(bundle, destination, view, frames=None)


def _animation(bundle, destination, view, frames):
    from pxr import Usd, UsdShade
    from litchisim.render.ovrtx.usd import write_animation_stage
    bundle, destination = Path(bundle).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle/'manifest.json').read_text())
    recorded_view = 'closeup' if view == 'film' else view
    camera = next(item for item in manifest['cameras'] if item['name'] == recorded_view)
    with h5py.File(bundle/'trajectory.h5') as data:
        poses = data['world_from_object_xyzw'][:]
        cameras = data['world_from_camera_xyzw'][:, int(camera['index'])]
    if frames is not None:
        poses, cameras = poses[frames], cameras[frames]
    write_animation_stage(destination, bundle, manifest, poses, cameras, camera, None)
    stage = Usd.Stage.Open(str(destination))
    if view == 'film':
        from .workbench import dress

        dress(stage, manifest, destination.parent, frames)
        stage.GetRootLayer().Save()
        return 'ReleaseCamera'
    for item in manifest['objects']:
        if item['name'] not in ('bolt', 'nut'):
            continue
        prim = stage.GetPrimAtPath('/World/'+item['prim_name']+'/Geometry')
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        shader = material.ComputeSurfaceSource()[0]
        shader.GetInput('metallic').Set(.8)
        shader.GetInput('roughness').Set(.3)
    stage.GetRootLayer().Save()
    return camera['prim_name']


def render_film(bundle, output, report, *, samples, device='cuda:0', python=None,
                oidn_library=None, width=1920, frames=None, span=None):
    """Render the native poses. An explicit frame list is for still comparisons."""
    from litchisim.render.ovrtx.stage import render_usd

    count = len(frames) if frames is not None else report['frames']
    start, end = span if span is not None else (0, count-1)
    if not 0 <= start <= end < count:
        raise ValueError('invalid inclusive film frame range')
    source = output/'animation.usdc'
    # Ranges share one immutable stage and its local texture set.
    if span is None or not source.exists():
        output.mkdir(parents=True, exist_ok=False)
        _animation(bundle, source, 'film', frames)
    take = output/(f'frames_{start:04d}_{end:04d}' if span is not None else 'take')
    return render_usd(source, take, start=start, end=end,
                      environment=output/'lights.usdc', studio_lights=False, background_color=None,
                      path_tracing_caches=False, texture_streaming=False,
                      denoise=oidn_library is None, write_png=True,
                      fps=report['fps'], resolution=(width, width*9//16), samples=samples,
                      camera_name='ReleaseCamera', device=device, python=python, oidn_library=oidn_library)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/screw_nut.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--view', choices=('film', 'overview', 'closeup', 'both'), default='film')
    parser.add_argument('--samples', type=int)
    parser.add_argument('--frame-range', type=int, nargs=2, metavar=('START', 'END'),
                        help='inclusive source frames for segmented film rendering')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    args = parser.parse_args(argv)
    if args.capture_only and args.render_only:
        parser.error('--capture-only and --render-only are mutually exclusive')
    if args.frame_range and (args.view != 'film' or args.capture_only):
        parser.error('--frame-range requires film rendering')
    if args.samples is None:
        args.samples = 64 if args.view == 'film' else 32
    if args.samples <= 0:
        parser.error('--samples must be positive')
    if args.oidn_library is not None and not args.oidn_library.is_file():
        parser.error('--oidn-library must exist')
    if args.render_only:
        report = json.loads((args.out/'capture.json').read_text())
        if report['status'] != 'passed' or not report['final']['complete']:
            raise ValueError('rendering requires a passed full-task capture')
    else:
        report = capture(yaml.safe_load(args.config.read_text()), args.out)
    print(json.dumps({key: report[key] for key in ('status', 'frames', 'fps', 'final')}, indent=2), flush=True)
    if args.capture_only:
        return
    if not report['final']['complete']:
        raise ValueError('rendering requires a passed full-task capture')
    if args.view == 'film':
        video = render_film(args.out/'bundle', args.out/'film', report, samples=args.samples,
                            device=args.device, python=args.python, oidn_library=args.oidn_library,
                            span=args.frame_range)
        print(video)
        return
    from litchisim.render.ovrtx.stage import render_usd
    for view in (('overview', 'closeup') if args.view == 'both' else (args.view,)):
        output = args.out/view
        camera = animation(args.out/'bundle', output/'animation.usdc', view)
        render_usd(output/'animation.usdc', output, start=0, end=report['frames']-1,
                   fps=report['fps'], resolution=(960, 720), samples=args.samples, camera_name=camera,
                   device=args.device, python=args.python, oidn_library=args.oidn_library)


if __name__ == '__main__':
    main()
