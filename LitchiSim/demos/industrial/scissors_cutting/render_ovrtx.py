"""Solve arbitrary scissors cutting and render the recorded changing topology."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

import h5py
import numpy as np
import yaml

from .scene import build
from .stage import CuttingStage, harden_blade_normals


def capture(cfg, output, resolution=(960, 720)):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = copy.deepcopy(cfg)
    cfg['assets']['cache_dir'] = str(output/'assets')
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg)
    world = setup.runtime_backend
    fps = 1/(setup.dt*setup.every)
    frontend = CuttingStage(output/'episode.usdc', fps, cfg, resolution)
    poses = []
    with h5py.File(output/'sheet_states.h5', 'w') as states:
        def record():
            setup.snapshot(frontend, float(world.data.time))
            frontend.frame(float(world.data.time))
            poses.append(world.data.qpos.copy())
            frame = states.create_group(str(len(poses)-1))
            frame.attrs['time_s'] = float(world.data.time)
            sheet = world.card.sheet
            for name, values in [('positions', sheet.x), ('material_uv', sheet.uv),
                                 ('velocities', sheet.v), ('triangles', sheet.faces), ('masses', sheet.mass)]:
                frame.create_dataset(name, data=values, compression='gzip')
            frame.create_dataset('component_labels', data=sheet.labels, compression='gzip')
        try:
            setup.register(frontend)
            record()
            for step in range(round(setup.duration/setup.dt)):
                setup.step(step*setup.dt, {})
                world.observe()  # Explicit full-rate diagnostics for the capture trace.
                if (step+1) % setup.every == 0:
                    record()
                if (step+1) % 125 == 0:
                    print(json.dumps(world.metrics()), flush=True)
            result = world.verify()
            result['status'] = 'passed'
        except Exception as error:
            (output/'failed.json').write_text(json.dumps(dict(error=repr(error), observations=world.trace), indent=2))
            raise
        finally:
            frontend.close()
            setup.close()
    np.savez_compressed(output/'native_states.npz', qpos=np.asarray(poses), fps=fps)
    report = dict(final=result, frames=len(poses), fps=fps, severed_time_s=world.card.severed_time,
                  maximum_tool_position_error_m=max(s['tool_position_error_m'] for s in world.trace),
                  peak_grip_force_N=world.peak_grip_force, maximum_finger_torque_Nm=world.robot.maximum_torque,
                  observations=world.trace, model_boundary='elastic triangular thin sheet, dynamic finite-kerf mesh surgery, '
                  'work-limited passive scissor shear, two-way convex blade contacts; uncalibrated isotropic material')
    (output/'capture.json').write_text(json.dumps(report, indent=2))
    harden_blade_normals(output/'episode.usdc')
    return report


def load_report(record, allow_failed):
    """Describe an existing capture. A failed one must be requested explicitly and keeps its failure."""
    if (record/'capture.json').is_file():
        return json.loads((record/'capture.json').read_text())
    failure = json.loads((record/'failed.json').read_text())
    if not allow_failed:
        raise SystemExit(f"{record} failed verification ({failure['error']}); pass --allow-failed to render it anyway")
    from pxr import Usd
    stage = Usd.Stage.Open(str(record/'episode.usdc'))
    return dict(final=dict(status='failed', error=failure['error']), fps=stage.GetTimeCodesPerSecond(),
                frames=int(stage.GetEndTimeCode())+1)


def content_key(files, *settings):
    """Digest of file contents and settings. It names output directories, so different inputs never share one."""
    digest = hashlib.sha256(json.dumps(settings).encode())
    for path in files:
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return digest.hexdigest()[:16]


def render_film(episode, environment, output, report, frames, height, render):
    """Render the missing film frames at twice the size, reduce them and encode once the film is complete.

    The first frame of a renderer session comes out slightly darker, so each run starts one frame early and drops it.
    Every run renders into its own directory; finished files are moved into place and nothing is deleted.
    """
    import cv2
    rgb, film, token = output/'rgb', output/'film.mp4', uuid.uuid4().hex[:8]
    rgb.mkdir(parents=True, exist_ok=True)
    missing = [f for f in frames if not (rgb/f'{f:06d}.png').is_file()]
    size = (height*16//9, height)
    for run in np.split(missing, np.flatnonzero(np.diff(missing) != 1)+1) if missing else ():
        part = output/f'part_{run[0]:06d}_{run[-1]:06d}_{token}'
        render(episode, part, start=max(int(run[0])-1, 0), end=int(run[-1]), fps=report['fps'], resolution=(2*size[0], 2*size[1]),
               camera_name='camera_overview', environment=environment, denoise=True, write_png=True)
        for f in run:
            image = cv2.imread(str(part/f'rgb/{f:06d}.png'))
            reduced = part/f'{f:06d}.png'
            cv2.imwrite(str(reduced), cv2.resize(image, size, interpolation=cv2.INTER_AREA))
            reduced.rename(rgb/reduced.name)
    if not film.is_file() and all((rgb/f'{f:06d}.png').is_file() for f in range(report['frames'])):
        encoded = output/f'encoding_{token}.mp4'
        subprocess.run([shutil.which('ffmpeg') or 'ffmpeg', '-hide_banner', '-loglevel', 'error',
                        '-framerate', f"{report['fps']:g}", '-i', str(rgb/'%06d.png'), '-c:v', 'libx264', '-preset', 'slow',
                        '-crf', '15', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-pix_fmt', 'yuv420p',
                        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                        '-movflags', '+faststart', str(encoded)], check=True)
        encoded.rename(film)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3]/'configs/scissors_cutting.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--record', type=Path, help='render this existing capture instead of solving a new one')
    parser.add_argument('--allow-failed', action='store_true', help='accept a --record that failed task verification')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--view', choices=('overview', 'closeup', 'both', 'film'), default='both')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--film-height', type=int, default=1080, help='height of the 16:9 film view')
    parser.add_argument('--film-frames', type=int, nargs='+', help='render only these film frames; later runs add the rest')
    args = parser.parse_args(argv)
    if args.samples <= 0:
        parser.error('--samples must be positive')
    if args.oidn_library is not None and not args.oidn_library.expanduser().is_file():
        parser.error('--oidn-library must name an existing shared library')
    if not args.capture_only and args.python is not None and not args.python.expanduser().is_file():
        parser.error('--python must name an existing renderer interpreter')
    if args.film_height <= 0 or args.film_height % 18:
        parser.error('--film-height must be a positive multiple of 18')
    if args.record is None:
        cfg = yaml.safe_load(args.config.read_text())
        report = capture(cfg, args.out)
    elif args.capture_only:
        parser.error('--record already names a capture')
    else:
        report = load_report(args.record, args.allow_failed)
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return
    from litchisim.render.ovrtx import stage
    from . import look as dressing
    out, record = args.out.resolve(), (args.record or args.out).resolve()
    frames, fps, episode = report['frames'], report['fps'], record/'episode.usdc'
    out.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(dict(episode=os.path.relpath(episode, out), frames=frames, fps=fps,
                              verification=report['final']), indent=2)+'\n'
    if not (out/'render.json').is_file():
        (out/'render.json').write_text(summary)
    elif (out/'render.json').read_text() != summary:
        raise SystemExit(f'{out} already describes another capture; choose a new --out')
    here = Path(__file__).resolve().parent
    key = content_key([episode, record/'sheet_states.h5', *sorted((record/'visual_assets').glob('*')),
                       *(here/name for name in ('render_ovrtx.py', 'look.py', 'textures.py')),
                       *sorted(Path(stage.__file__).parent.glob('*.py')), *sorted(dressing.ROOMS.glob('*/*.jpg')),
                       dressing.DATA/'measure_board/shop.hdr'], frames, fps)
    look = out/f'look-{key}'
    if not look.is_dir():
        # Finished in place by a rename: an interrupted build never passes for a complete look.
        unfinished = out/f'{look.name}.unfinished-{uuid.uuid4().hex[:8]}'
        layer = dressing.build_look(unfinished, episode, record/'sheet_states.h5', frames, fps)
        for view in ('overview', 'closeup', 'film'):
            dressing.view_layer(unfinished, layer, view, frames, fps)
        unfinished.rename(look)

    def render(source, target, **options):
        stage.render_usd(source, target, samples=args.samples, python=args.python, device=args.device, studio_lights=False,
                         background_color=None, **options)
    for view in (('overview', 'closeup') if args.view == 'both' else (args.view,)):
        environment = look/f'{view}.usda'
        if view == 'film':
            wanted = range(frames) if args.film_frames is None else sorted(set(args.film_frames) & set(range(frames)))
            film = out/f'film-{content_key([], look.name, args.samples, args.film_height, str(args.python))}'
            render_film(episode, environment, film, report, wanted, args.film_height, render)
            print(film, flush=True)
        else:
            render(episode, out/view, start=0, end=frames-1, fps=fps, resolution=(960, 720), camera_name='camera_'+view,
                   oidn_library=args.oidn_library, environment=environment)


if __name__ == '__main__':
    main()
