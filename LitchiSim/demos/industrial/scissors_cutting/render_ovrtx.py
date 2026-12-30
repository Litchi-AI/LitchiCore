"""Solve arbitrary scissors cutting and render the recorded changing topology."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[3]/'configs/scissors_cutting.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--view', choices=('overview', 'closeup', 'both'), default='both')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--oidn-library', type=Path)
    args = parser.parse_args(argv)
    if args.samples <= 0:
        parser.error('--samples must be positive')
    if args.oidn_library is not None and not args.oidn_library.expanduser().is_file():
        parser.error('--oidn-library must name an existing shared library')
    if not args.capture_only and args.python is not None and not args.python.expanduser().is_file():
        parser.error('--python must name an existing renderer interpreter')
    cfg = yaml.safe_load(args.config.read_text())
    report = capture(cfg, args.out)
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.ovrtx.task_sets import build_set
    surroundings = build_set(args.out, 'snip', report['frames'], aspect=4/3)
    for view in (('overview', 'closeup') if args.view == 'both' else (args.view,)):
        render_usd(args.out.resolve()/'episode.usdc', args.out.resolve()/view,
                   start=0, end=report['frames']-1, fps=report['fps'], resolution=(960, 720),
                   samples=args.samples, camera_name='camera_'+view, python=args.python, device=args.device,
                   oidn_library=args.oidn_library, environment=surroundings)


if __name__ == '__main__':
    main()
