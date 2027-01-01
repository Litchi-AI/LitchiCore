"""Capture solved bottle opening and render task-named OVRTX review videos."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from litchisim.render.ovrtx.native_capture import NativeCapture
from .scene import build


def restore_source_wrapping(path):
    """glTF's default REPEAT sampler must survive the USD material export."""
    from pxr import Sdf, Usd, UsdShade
    stage = Usd.Stage.Open(str(path))
    for name in ('bottle', 'bottle_label', 'label_edges', 'cap'):
        shader = UsdShade.Shader(stage.GetPrimAtPath('/World/envs/env_0/'+name+'/Looks/Material/Albedo'))
        if shader:
            shader.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            shader.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
    stage.GetRootLayer().Save()


class Capture(NativeCapture):
    def __init__(self, output, fps):
        super().__init__(output, fps)
        self.meta.update(physics='MuJoCo', demo='bottle-opening')
        self.default_camera = 'overview'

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


def capture(cfg, output, resolution):
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg)
    world = setup.runtime_backend
    fps = 1/(setup.dt*setup.every)
    frontend = Capture(output/'bundle', fps)
    for name in ('overview', 'closeup'):
        frontend.add_view(name, cfg['render']['camera' if name == 'overview' else name], resolution)
    qpos, qvel = [], []
    try:
        setup.register(frontend)
        def record():
            setup.snapshot(frontend, world.data.time)
            frontend.frame(world.data.time)
            qpos.append(world.data.qpos.copy())
            qvel.append(world.data.qvel.copy())
        record()
        for step in range(round(setup.duration/setup.dt)):
            setup.step(step*setup.dt, {})
            if (step+1) % setup.every == 0:
                record()
            if (step+1) % 250 == 0:
                print(json.dumps(world.trace[-1]), flush=True)
                (output/'progress.json').write_text(json.dumps(world.trace[-1], indent=2))
            if setup.should_stop() and (step+1) % setup.every == 0:
                break
        result = world.verify()
        if not result['complete'] or not world.released or world.observations()['rise_m'] < .04:
            raise RuntimeError('OVRTX review requires full cap separation and lift')
    except Exception as error:
        (output/'failure.json').write_text(json.dumps(dict(error=repr(error), observations=world.trace), indent=2))
        np.savez_compressed(output/'failure_states.npz', qpos=qpos, qvel=qvel,
                            time_s=np.asarray(frontend._times))
        (output/'scene.xml').write_text(world.model_xml)
        raise
    finally:
        frontend.close()
        setup.close()
    stage = frontend.export_animation(fps)
    restore_source_wrapping(stage)
    np.savez_compressed(output/'native_states.npz', qpos=qpos, qvel=qvel,
                        time_s=np.asarray(frontend._times))
    (output/'scene.xml').write_text(world.model_xml)
    report = dict(status='passed', fps=fps, frames=len(qpos), resolution=list(resolution),
                  final=result, observations=world.trace, stage=str(stage),
                  model_boundary='contact-driven dynamic Panda; fixed bottle and retained band; '
                  'irreversible mixed-mode cohesive bridges; state-dependent liner friction; '
                  'initially aligned passive lead constraint, released at measured axial overlap; '
                  'illustrative material parameters and unresolved thread flanks')
    (output/'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    sources = list(Path(__file__).parent.glob('*.py')) + [Path('configs/bottle_opening.yaml'),
                  Path('src/litchisim/engine/robot/panda_contact.py'), Path(cfg['assets']['robot'])]
    if cfg['assets'].get('bottle'):
        sources.append(Path(cfg['assets']['bottle']))
    (output/'provenance.json').write_text(json.dumps(
        {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
    return report


def still_layer(source, look, frames, fps):
    """Batch a contact sheet in one OVRTX session, sampling only exact source frames."""
    from pxr import Usd
    path = look.with_name('stills.usdc')
    layer = Usd.Stage.CreateNew(str(path))
    layer.SetTimeCodesPerSecond(fps)
    layer.GetRootLayer().subLayerPaths = [str(look)]
    # Static values (including mesh topology and material bindings) compose
    # normally. Read the poses, deformations and lens at the same time codes.
    for stage_path in (source, look):
        stage = Usd.Stage.Open(str(stage_path))
        for prim in stage.Traverse():
            for attr in prim.GetAuthoredAttributes():
                if not attr.GetNumTimeSamples():
                    continue
                override = layer.OverridePrim(prim.GetPath()).CreateAttribute(attr.GetName(), attr.GetTypeName(),
                                                                            custom=attr.IsCustom())
                for ordinal, frame in enumerate(frames):
                    override.Set(attr.Get(frame), ordinal)
    layer.GetRootLayer().Save()
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/bottle_opening.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--render-out', type=Path, help='fresh render root for a new view/sample iteration')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--view', choices=('film', 'overview', 'closeup', 'both'), default='film')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--stills', type=int, nargs='+', help='sample exact film frames for a contact sheet')
    parser.add_argument('--start', type=int, default=0, help='first recorded frame (inclusive)')
    parser.add_argument('--end', type=int, help='last recorded frame (inclusive)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--denoise', action='store_true', help='native OVRTX OptiX denoising')
    args = parser.parse_args(argv)
    if args.capture_only and args.render_only:
        parser.error('capture-only and render-only are mutually exclusive')
    output = args.out.expanduser().resolve()
    report = json.loads((output/'capture.json').read_text()) if args.render_only else None

    def dimensions(default):
        return (default[0] if args.width is None else args.width,
                default[1] if args.height is None else args.height)

    # The inspection lenses are calibrated at capture, independently of the film gate.
    native = dimensions(report['resolution'] if report else (960, 720))
    resolution = dimensions((1920, 1080)) if args.view == 'film' else native
    width, height = resolution
    if args.samples is None:
        args.samples = 64 if args.view == 'film' else 24
    if min(width, height, args.samples) < 1 or width % 2 or height % 2:
        parser.error('use positive samples and positive even dimensions')
    if args.denoise and args.oidn_library:
        parser.error('choose native denoising or OIDN, not both')
    if report is None:
        report = capture(yaml.safe_load(args.config.read_text()), output, native)
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return
    if report['status'] != 'passed' or not report['final']['complete']:
        raise ValueError('rendering requires a passed complete capture')
    end = report['frames'] - 1 if args.end is None else args.end
    if not 0 <= args.start <= end < report['frames']:
        parser.error('invalid recorded frame range')
    if args.stills:
        if args.view != 'film' or args.start or args.end is not None or min(args.stills) < 0 or max(args.stills) > end:
            parser.error('use --stills with valid film frame numbers and no range')
        end = len(args.stills) - 1
    if args.view != 'film' and list(resolution) != report['resolution']:
        parser.error('render resolution must match the captured cameras')
    from litchisim.render.ovrtx.stage import render_usd
    source = output/'bundle'/'episode.usdc'
    views = ('overview', 'closeup') if args.view == 'both' else (args.view,)
    render_root = args.render_out.expanduser().resolve() if args.render_out else output
    for view in views:
        render_dir = render_root/view
        options = {}
        camera = 'camera_' + view
        if view == 'film':
            from .counter import environment
            render_root.mkdir(parents=True, exist_ok=True)
            layer = environment(source, render_root, report['frames'], report['fps'])
            if args.stills:
                layer = still_layer(source, layer, args.stills, report['fps'])
            camera = 'camera_closeup'
            options = dict(environment=layer, studio_lights=False, background_color=None,
                           path_tracing_caches=False, texture_streaming=False, max_bounces=10)
        video = render_usd(source, render_dir, start=args.start, end=end, fps=report['fps'],
                           resolution=resolution, samples=args.samples,
                           camera_name=camera, device=args.device, python=args.python,
                           denoise=args.denoise or (view == 'film' and not args.oidn_library),
                           oidn_library=args.oidn_library, write_png=True, **options)
        named = video.with_name('stills.mp4' if args.stills else 'bottle-opening.mp4')
        video.rename(named)
        manifest_path = render_dir/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['video'] = named.name
        if view == 'film':
            manifest['lighting'] = 'coffee counter window daylight, garden dome, shelf light and return'
        if args.stills:
            manifest['sampled_frames'] = args.stills
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
        print(named, flush=True)


if __name__ == '__main__':
    main()
