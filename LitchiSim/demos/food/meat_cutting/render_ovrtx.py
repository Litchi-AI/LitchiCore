"""Record Newton tetrahedra and render the same samples with OVRTX."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.render.ovrtx.native_capture import NativeCapture

from .run import DEFAULT_CONFIG
from .scene import build


def capture(cfg, output, resolution):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg, resolution=resolution)
    world = setup.runtime_backend
    fps = 1 / (setup.dt * setup.every)
    frontend = NativeCapture(output / 'bundle', fps)
    positions, velocities, knife_poses, observations, joints = [], [], [], [], []

    def record():
        setup.snapshot(frontend, world.time)
        frontend.frame(world.time)
        positions.append(world.state.particle_q.numpy())
        velocities.append(world.state.particle_qd.numpy())
        joints.append(world.arm.joints.copy())
        knife_poses.append(world.state.body_q.numpy()[0])
        observations.append(world.measure())

    try:
        setup.register(frontend)
        record()
        for step in range(round(setup.duration / setup.dt)):
            setup.step(step*setup.dt, {})
            if (step+1) % setup.every == 0:
                record()
            if (step+1) % round(1/setup.dt) == 0:
                print(json.dumps(world.measure()), flush=True)
        result = setup.verify()
    finally:
        frontend.close()
        setup.close()
        np.savez_compressed(output / 'states.npz', points_m=positions, velocities_m_s=velocities,
            knife_poses=knife_poses, panda_q_rad=joints, times_s=[row['time_s'] for row in observations],
            knife_drive_force_n=[row['drive_force_n'] for row in observations],
            rest_m=world.mesh.points, tets=world.mesh.tets, seam_pairs=world.mesh.pairs,
            cut_time_s=world.cut_time.numpy())
        (output / 'observations.json').write_text(json.dumps(observations, indent=2))
    stage = frontend.export_animation(fps)
    report = dict(final=result, grip_error_m=world.arm.grip_error, frames=len(positions), fps=fps, resolution=resolution, stage=str(stage))
    (output / 'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--render-device')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--capture-only', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    args = parser.parse_args(argv)
    if min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error('resolution must be positive and even')
    output = args.out.expanduser().resolve()
    if args.render_only:
        cfg = yaml.safe_load((output / 'config.yaml').read_text())
        report = json.loads((output / 'capture.json').read_text())
    else:
        cfg = yaml.safe_load(args.config.read_text())
        cfg['sim']['device'] = args.device
        report = capture(cfg, output, (args.width, args.height))
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return

    from litchisim.render.ovrtx.stage import render_usd

    folder = output / 'render'
    video = render_usd(Path(report['stage']), folder, start=0, end=report['frames']-1,
        fps=report['fps'], resolution=tuple(report['resolution']), samples=cfg['render']['ovrtx']['samples'],
        denoise=True, path_tracing_caches=False, camera_name='camera_source',
        device=args.render_device or args.device, python=args.python, write_png=True)
    destination = video.with_name('meat-cutting.mp4')
    video.rename(destination)
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['video'] = destination.name
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(destination, flush=True)


if __name__ == '__main__':
    main()
