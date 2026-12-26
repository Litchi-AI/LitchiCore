"""Simulate the pull once, then film the recorded action in a noodle shop with OVRTX."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from .run import DEFAULT_CONFIG


def capture(cfg, output):
    """Write ``record.npz``: the strand at every simulation step, the arm joints at ``render.fps``."""
    from .gpu import DevicePulling
    from .robot import Arm

    output.mkdir(parents=True, exist_ok=False)
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    world = DevicePulling(cfg)
    arms = [Arm(cfg['robot'], side) for side in range(2)]
    every = round(1/(cfg['render']['fps']*world.dt))
    strand, joints, samples = [], [], []

    def observe(step):
        world.observe()
        gaps = [world.jaw_half_gap(side) for side in range(2)]
        strand.append((world.time, world.strand.q.copy(), world.hands.copy(), gaps))
        if step % every == 0:
            openings = [arm.solve(world.hands[i], gaps[i]) for i, arm in enumerate(arms)]
            joints.append((world.time, [arm.joints.copy() for arm in arms], openings))
            samples.append(world.measure())

    observe(0)
    for step in range(1, round(world.duration/world.dt)+1):
        world.step()
        observe(step)
    final = world.verify()
    final['robot_position_error_m'] = [arm.position_error for arm in arms]
    final['robot_angle_error_rad'] = [arm.angle_error for arm in arms]
    time_s, centreline, grips, gaps = zip(*strand)
    arm_time, angles, openings = zip(*joints)
    np.savez_compressed(output/'record.npz', time_s=time_s, centreline_m=centreline, grips_m=grips,
                        jaw_half_gap_m=gaps, segment_volume_m3=world.strand.volume,
                        arm_time_s=arm_time, arm_joints_rad=angles, finger_joint_m=openings)
    (output/'observations.json').write_text(json.dumps(samples, indent=2))
    (output/'capture.json').write_text(json.dumps(final, indent=2, allow_nan=False))
    return final


def author(folder, cfg, record, film, frames, maps):
    """Write one take to USD, with the action and camera sampled at every shutter time of ``frames``."""
    from litchisim.render.ovrtx.film import film_camera
    from .look import dough, robots, shop
    from .robot import Arm

    shutil.rmtree(folder, ignore_errors=True)       # left over from an interrupted run
    folder.mkdir(parents=True)
    shutter = [(frame, time) for frame in frames for time in film.shutter(frame)]
    times = np.array([time for _, time in shutter])
    scene = shop.build(folder, maps, len(times), film.fps)
    robots.add(scene, record, times, [Arm(cfg['robot'], side) for side in range(2)], cfg['motion'])
    dough.add(scene, record, times, maps)
    film_camera(scene.stage, '/World/FilmCamera', *map(np.array, zip(*(film.view(*sample) for sample in shutter))))
    scene.save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--samples', type=int)
    parser.add_argument('--take', metavar='FIRST:LAST', help='render only these film frames')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--capture-only', action='store_true')
    mode.add_argument('--render-only', action='store_true', help='film the record already in OUT')
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    look = cfg['render']['film']
    for name in ('width', 'height', 'samples'):
        if getattr(args, name) is not None:
            look[name] = getattr(args, name)
    if min(look['width'], look['height'], look['samples']) < 1 or look['width'] % 2 or look['height'] % 2:
        parser.error('even positive resolution and positive samples required')
    out = args.out.expanduser().resolve()
    if not args.render_only:
        cfg['sim']['device'] = args.device
        print(json.dumps(capture(cfg, out), indent=2), flush=True)
    if args.capture_only:
        return

    from litchisim.render.ovrtx.stage import render_usd
    from .look.film import Film, develop, encode

    record = dict(np.load(out/'record.npz'))
    film = Film(look, record)
    first, last = map(int, args.take.split(':')) if args.take else (0, film.frames)
    folder = out/'render'
    for start in range(first, min(last, film.frames), look['take_frames']):
        frames = range(start, min(start+look['take_frames'], last, film.frames))
        take = folder/f'take_{start:04d}'
        author(take, cfg, record, film, frames, out/'maps')
        render_usd(take/'stage.usdc', take/'render', start=0, end=sum(len(film.shutter(k)) for k in frames)-1,
                   fps=film.fps, resolution=(look['width'], look['height']), samples=look['samples'], denoise=True,
                   path_tracing_caches=False, camera_name='FilmCamera', device=args.device, python=args.python,
                   write_png=True, environment=take/'lights.usda', studio_lights=False)
        develop(take/'render/rgb', folder/'frames', film, frames, look['grade'])
        shutil.rmtree(take)
    images = sorted((folder/'frames').glob('*.png'))
    if len(images) == film.frames:
        loop = [images[k] for k in film.loop()]
        for name, pictures in (('noodle-pulling', images), ('noodle-pulling-loop', loop)):
            print(encode(pictures, folder/f'{name}.mp4', film.fps, look['print']), flush=True)


if __name__ == '__main__':
    main()
