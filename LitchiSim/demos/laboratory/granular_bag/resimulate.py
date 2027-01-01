"""Simulate the granular bag with Newton and render solved state directly with OVRTX.

Adapted from LitchiSim granular_bag (56e0b6f746aa678a94474abf3ad30083b150f37b)
and the 2026-10-10 B3 bag-shape variant.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import yaml

from .geometry import GeometrySpec, build_bag
from .motion import MotionSpec


def main(argv=None, *, prog=None):
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--output-dir', '--output', '--out', type=Path, required=True,
                        help='New directory for simulation.npz, episode.usdc and the optional video')
    parser.add_argument('--config', type=Path,
                        help='Defaults to config_mpm_vbd.yaml')
    parser.add_argument('--no-export', '--headless', action='store_true', help='Simulate without exporting or rendering')
    parser.add_argument('--no-render', action='store_true', help='Export solved USD without rendering RGB')
    parser.add_argument('--renderer', '--frontend', choices=('ovrtx',), default='ovrtx',
                        help='Renderer for the newly simulated replay (default: OVRTX)')
    parser.add_argument('--render-python', type=Path, help='Separate OVRTX worker interpreter')
    parser.add_argument('--render-device', help='OVRTX CUDA device (defaults to the simulation GPU, or cuda:0)')
    parser.add_argument('--render-width', type=int, default=1280)
    parser.add_argument('--render-samples', type=int, default=128)
    parser.add_argument('--kernel-cache-dir', type=Path, help='Reuse a task-local Warp compilation cache')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--end-s', type=float, help='Shorten the run; must land on a recording frame')
    args = parser.parse_args(argv)
    if args.render_width <= 0 or args.render_width % 2 or args.render_samples <= 0:
        parser.error('render width must be positive/even and render samples must be positive')
    if args.config is None:
        args.config = Path(__file__).with_name('config_mpm_vbd.yaml')
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    motion = MotionSpec(**config['motion'])
    motion.validate()
    fps, substeps = config['recording']['fps'], config['recording']['substeps']
    end = motion.end_s if args.end_s is None else args.end_s
    if (type(fps) is not int or fps < 1 or type(substeps) is not int or substeps < 1
            or not np.isfinite(end) or not 0 < end <= motion.end_s
            or not np.isclose(end * fps, round(end * fps))):
        parser.error('Use positive integer fps/substeps and --end-s on a frame within the configured timeline')
    if not args.no_export:
        from litchisim.assets.portable_scene import PortableScene
        PortableScene(root / 'data/runtime/granular_bag/scene.npz')
        display = root / 'data/runtime/granular_bag/soybeans.npz'
        if not display.is_file() or display.stat().st_size < 256:
            parser.error('Missing soybean display inputs; run litchisim demo assets granular-bag --fetch')
    import warp as wp
    from .mpm_vbd import CouplingSpec, MPMVBDBagSystem, require_granular_bag_runtime
    try:
        require_granular_bag_runtime()
    except RuntimeError as exc:
        parser.error(str(exc))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Keep compilation and temporary files with this run, including on fresh machines.
    os.environ['TEMP'] = os.environ['TMP'] = str(output)
    wp.config.kernel_cache_dir = str((args.kernel_cache_dir or output / 'warp-cache').resolve())
    # Avoid NVRTC's private temporary PCH directories on restricted Windows runs.
    wp.config.use_precompiled_headers = False
    from .physics import PhysicsSpec

    started = time.perf_counter()
    bag = build_bag(GeometrySpec(**config['geometry']))
    spec = PhysicsSpec(**config['physics'], dt_s=1 / (fps * substeps))
    system = MPMVBDBagSystem(bag, spec, CouplingSpec(**config.get('coupling', {})), device=args.device)
    system.inlet.configure(motion, round(end * fps) * substeps)
    snapshots, feedback, jaws, released, demand = [], [], [], [], []
    split = len(bag.grip_left_vertex_ids)
    for frame in range(round(end * fps) + 1):
        if frame:
            for _ in range(substeps):
                system.step()
        snapshot = system.snapshot()
        if not all(np.isfinite(getattr(snapshot, k)).all() for k in
                   ('cloth_positions', 'grain_positions', 'grain_quaternions')):
            raise FloatingPointError(f'Nonfinite simulation state at frame {frame + 1}')
        snapshots.append(snapshot)
        pads = system._pin_positions.numpy()
        jaws.append(np.stack([pads[:split].mean(0), pads[split:].mean(0)]))
        released.append(system.grip.released.numpy().copy())
        demand.append(system.grip.demand.numpy().copy())
        forces = system.feedback_forces()
        if not np.isfinite(forces).all():
            raise FloatingPointError(f'Nonfinite coupling forces at frame {frame + 1}')
        feedback.append(forces)
        if frame % fps == 0:
            print(f't={snapshot.time_s:.2f}s grains={snapshot.active.sum()} wall={time.perf_counter()-started:.1f}s', flush=True)
    np.savez_compressed(
        output / 'simulation.npz', fps=fps, solver='mpm-vbd', triangles=bag.triangles,
        rest_vertices=bag.rest_vertices_world_m,
        grip_left=bag.grip_left_vertex_ids, grip_right=bag.grip_right_vertex_ids,
        times=np.array([s.time_s for s in snapshots]),
        jaw_centres=np.asarray(jaws), grip_released=np.asarray(released), grip_load_n=np.asarray(demand),
        **{k: np.stack([getattr(s, k) for s in snapshots]) for k in
           ('cloth_positions', 'grain_positions', 'grain_quaternions', 'active')})
    if feedback:
        np.savez_compressed(output / 'coupling.npz', cloth_feedback_n=np.stack(feedback))
    import newton
    (output / 'metadata.json').write_text(json.dumps({
        'solver': 'mpm-vbd', 'newton': newton.__version__, 'warp': wp.__version__,
        'device': str(system.device), 'dt_s': system.dt, 'steps': system.steps,
        'emitted_count': int(system.active.sum()),
        'grip_released': system.grip.released.numpy().astype(bool).tolist(),
        'peak_grip_load_n': system.grip.peak.numpy().tolist(),
        'material_point_volume_m3': (2*spec.radius_m)**3,
        'grain_radius_m': spec.radius_m,
        'grain_appearance': 'soybean',
        'grain_display_dimensions_m': [0.0066, 0.0056, 0.0046],
        'grain_contact_model': ('substepped finite-radius normal penalty contacts; no independent rolling torque'
            if config.get('coupling', {}).get('grain_contact_ke_n_m', 0) > 0 else None),
        'grain_display_rest_orientation': '32 fixed seeded mesh orientations',
        'grain_orientation': 'native material-frame polar rotation; not rigid rolling',
    }, indent=2), encoding='utf-8')
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    print(f'Simulation: {len(snapshots)} frames, {len(bag.rest_vertices_world_m)} cloth vertices, {time.perf_counter()-started:.1f}s', flush=True)
    if args.no_export:
        return
    from .export_native import export
    exported = export(output)
    print(f"Exported native USD: {exported['stage']}", flush=True)
    if not args.no_render:
        from litchisim.render.ovrtx.stage import render_usd
        from litchisim.assets.portable_scene import PortableScene
        camera = PortableScene(root / 'data/runtime/granular_bag/scene.npz').meta['camera']
        source_width, source_height = camera['resolution']
        height = max(2, 2*round(args.render_width*source_height/source_width/2))
        from .counter import presentation
        shot, settings = presentation(exported['stage'])
        video = render_usd(shot, output / 'render', start=0,
            end=exported['frames']-1, fps=fps, resolution=(args.render_width,height),
            samples=args.render_samples,
            device=args.render_device or (args.device if args.device.startswith('cuda:') else 'cuda:0'),
            python=args.render_python, **settings)
        print(f'Rendered the new Newton simulation: {video}', flush=True)


if __name__ == '__main__':
    main()
