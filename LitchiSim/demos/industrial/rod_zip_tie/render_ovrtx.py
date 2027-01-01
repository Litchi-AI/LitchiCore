"""Record the robotic pull or earlier two-arm route, then replay in OVRTX.

The pinch uses FK skin contact and a quasi-static beam model. The older
Panda route visualizes prescribed endpoint drivers with colored connectors.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from .geometry import ROD_COLORS
from .ovrtx_stage import ZipTieStage, head_mesh, robot_parts, strap_mesh, tube_mesh, workpiece_view_stage
from .physics import RodZipTiePhysics


def source_hashes():
    """SHA-256 of the code behind a recording and its pictures."""
    package = Path(__file__).resolve().parent
    root = package.parents[2]
    paths = [*package.glob('*.py'), *(package / 'look').glob('*.py'),
             *(root / 'src/litchisim/render' / name for name in (
                 'finish.py', 'video.py', 'ovrtx/film.py', 'ovrtx/solids.py',
                 'ovrtx/stage.py', 'ovrtx/usd.py', 'ovrtx/usd_worker.py')),
             root / 'src/litchisim/engine/robot/panda.py',
             root / 'src/litchisim/engine/robot/panda_contact.py',
             root / 'src/litchisim/engine/robot/panda_hand.py',
             root / 'src/litchisim/engine/robot/dexterous_hand.py']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def record(cfg, output):
    """Always solve at sim.dt; render FPS never changes the dynamics step."""
    from .audit import enclosed_rods
    if cfg.get('mode') != 'physics':
        raise ValueError('OVRTX capture requires mode=physics, not a storyboard')
    source = RodZipTiePhysics(cfg)
    if source._arm_collisions_enabled():
        raise ValueError('this endpoint-driven capture does not support arm collision projection')
    if not source._gripper_driven_motion():
        raise ValueError('OVRTX capture requires physics.motion_model=gripper_driven')
    bound = .5 * math.hypot(cfg['zip_tie']['strap_width'], cfg['zip_tie']['strap_thickness'])
    if source._zip_rod_radius() < bound:
        raise ValueError('rod_collision_radius must bound the full rectangular strap cross-section')
    count = round(source.duration / source.dt)
    times = np.arange(count + 1, dtype=np.float64) * source.dt
    frames, diagnostics = [], []
    started = time.monotonic()
    for i, t in enumerate(times):
        frame = source.frame(float(t))
        frames.append(frame)
        diagnostics.append(frame.diagnostics)
        if i % 120 == 0:
            enclosed = int(np.count_nonzero(abs(enclosed_rods(frame.zip_points, frame.rods)) == 1))
            print(f'physics {t:.2f}/{source.duration:.2f}s '
                  f'({time.monotonic() - started:.1f}s elapsed), '
                  f'enclosed={enclosed}, length_residual='
                  f'{frame.diagnostics.get("zip_length_residual", 0):.4g}', flush=True)
    recording = dict(times=times, rods=np.stack([f.rods for f in frames]),
        zip_points=np.stack([f.zip_points for f in frames]),
        rigid_names=np.array(source.rigid_names),
        rigid_pos=np.array([[f.rigid_poses[n].pos for n in source.rigid_names]
                            for f in frames]),
        rigid_quat=np.array([[f.rigid_poses[n].quat_xyzw for n in source.rigid_names]
                             for f in frames]))
    np.savez_compressed(output / 'recording.npz', **recording)
    (output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
    return recording, diagnostics


def audit_recording(recording, diagnostics, cfg):
    """Measure geometric results independently of the timeline's phase labels."""
    from .audit import enclosed_rods, result_checks
    from .curve_kernels import nearest_segments
    source = RodZipTiePhysics(cfg)
    times, rods, strap = (recording[k] for k in ('times', 'rods', 'zip_points'))
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('recording times must be strictly increasing')
    if not np.isfinite(rods).all() or not np.isfinite(strap).all():
        raise ValueError('recording contains nonfinite solver geometry')
    rows = []
    for i, t in enumerate(times):
        entry, throat, pull = source.storyboard.lock_points_at(strap[i, 0], float(t))
        axis = np.asarray(pull - throat, dtype=float)
        axis /= np.linalg.norm(axis)
        progress = float((strap[i, -1] - throat) @ axis)
        radial = np.linalg.norm(strap[i, -1] - throat - progress * axis)
        # Sample each physical strap edge, including its endpoints.
        u = np.linspace(0, 1, 9)
        query = ((1 - u[None, :, None]) * strap[i, :-1, None]
                 + u[None, :, None] * strap[i, 1:, None]).reshape(-1, 3)
        _, _, distances = nearest_segments(query,
            rods[i, :, :-1].reshape(-1, 3), rods[i, :, 1:].reshape(-1, 3))
        _, side, normal = source._flat_strap_frames(strap[i])
        vertices, faces = strap_mesh(strap[i], side, normal,
            cfg['zip_tie']['strap_width'], cfg['zip_tie']['strap_thickness'])
        rings = vertices.reshape(-1, 4, 3)
        surface_samples = np.concatenate([vertices,
            ((rings[:-1] + rings[1:]) * .5).reshape(-1, 3),
            vertices[faces].mean(axis=1)])
        _, _, surface_distances = nearest_segments(surface_samples,
            rods[i, :, :-1].reshape(-1, 3), rods[i, :, 1:].reshape(-1, 3))
        rows.append(dict(time_s=float(t), tail_progress_m=progress,
            tail_radial_m=float(radial),
            enclosed_rods=int(np.count_nonzero(abs(enclosed_rods(strap[i], rods[i])) == 1)),
            ribbon_surface_gap_m=float(surface_distances.min() - cfg['rods']['radius']),
            rod_surface_gap_m=float(distances.min() - cfg['rods']['radius']
                - .5 * cfg['zip_tie']['strap_thickness']),
            strap_length_m=float(np.linalg.norm(np.diff(strap[i], axis=0), axis=1).sum())))
    rest = np.linalg.norm(np.diff(strap[0], axis=0), axis=1)
    current = np.linalg.norm(np.diff(strap, axis=1), axis=2)
    after_feed = [row for row in rows if row['time_s'] >= cfg['timeline']['feed_lock_end']]
    anchor_error = float(np.max(np.linalg.norm(
        rods[:, :, [0, -1]] - rods[0][:, [0, -1]], axis=-1)))
    checks = result_checks(rows, cfg, anchor_error)
    checks['sampled_ribbon_surface_nonpenetration'] = min(r['ribbon_surface_gap_m'] for r in rows) >= -1e-6
    max_segment_error = float(np.max(abs(current / rest - 1)))
    checks['strap_segment_length_residual'] = max_segment_error <= .10
    checks['strap_total_length_residual'] = max(
        abs(r['strap_length_m'] / rows[0]['strap_length_m'] - 1) for r in rows) <= .01
    report = dict(
        finite=True, samples=len(times),
        checks=checks, geometric_checks_passed=all(checks.values()),
        max_fixed_rod_endpoint_error_m=anchor_error,
        max_strap_segment_relative_length_error=max_segment_error,
        initial_strap_length_m=rows[0]['strap_length_m'],
        final_strap_length_m=rows[-1]['strap_length_m'],
        minimum_sampled_rod_surface_gap_m=min(r['rod_surface_gap_m'] for r in rows),
        minimum_sampled_ribbon_surface_gap_m=min(r['ribbon_surface_gap_m'] for r in rows),
        slot_capture_observed=any(d.get('lock_slot_captured', False) for d in diagnostics),
        final_tail_progress_m=rows[-1]['tail_progress_m'],
        final_tail_radial_m=rows[-1]['tail_radial_m'],
        max_tail_radial_after_feed_m=max((r['tail_radial_m'] for r in after_feed), default=None),
        rows=rows,
        limitations=[
            'Prescribed kinematic endpoint grasps; Panda IK is visualization.',
            'Reduced projection model with scaled gravity and curve stabilization.',
            'Idealized aperture and one-way ratchet; no resolved pawl/tooth contact.',
            'Geometric measurements do not establish physical task success or calibration.',
        ])
    return report


CAMERAS = dict(
    ZipTieCamera=dict(eye=[1.30, -1.35, 1.0], target=[0., 0., .19], vertical_fov_deg=44.),
    ZipTieCloseup=dict(eye=[.62, -.32, .37], target=[0., 0., .105], vertical_fov_deg=34.),
)


def export_stage(recording, cfg, output, fps, resolution):
    """Add render surfaces around raw nodes, without smoothing their trajectory."""
    times = np.asarray(recording['times'], dtype=float)
    dt = float(cfg['sim']['dt'])
    stride = round(1 / (fps * dt))
    if stride < 1 or abs(stride * fps * dt - 1) > 1e-4:
        raise ValueError('capture FPS must divide the native simulation frequency')
    indices = np.arange(0, len(times), stride)
    source = RodZipTiePhysics(cfg)
    # This preserves the established demo's kinematic IK path and explicit
    # grasp offsets. Colored connectors show the idealized endpoint coupling.
    robot_q, fingers = source._build_arm_trajectories(times[indices])
    np.savez_compressed(output / 'robot_ik.npz',
        **{f'q_{k}': v for k, v in robot_q.items()},
        **{f'finger_{k}': v for k, v in fingers.items()})
    stage = ZipTieStage(output / 'episode.usdc', fps, resolution,
                        cfg.get('ovrtx', {}).get('cameras', CAMERAS))
    rigid_names = list(recording['rigid_names'])
    zcfg, rcfg = cfg['zip_tie'], cfg['rods']
    for spec in source.rigid_specs:
        if spec.name not in ('left_block', 'right_block'):
            continue
        mesh = trimesh.creation.box(extents=2 * np.array(spec.half_extents))
        stage.add(spec.name, mesh.vertices, mesh.faces, spec.color, metallic=.45)
    table = trimesh.creation.box(extents=[1.35, 1.6, .05])
    stage.add('worktop', table.vertices, table.faces, [.30, .34, .38], roughness=.65)
    stage.pose('worktop', [0, 0, -.025], [0, 0, 0, 1], 0)
    for side in ('left', 'right'):
        mesh = trimesh.creation.box(extents=[.09, .19, .03])
        stage.add(side + '_fixture_base', mesh.vertices, mesh.faces, [.14, .16, .18])
        stage.pose(side + '_fixture_base', [rcfg[side + '_block_center'][0], 0, .015],
                   [0, 0, 0, 1], 0)
    colors = dict(arm_a=(.08, .27, .9), arm_b=(.82, .10, .08))
    parts = robot_parts(cfg['arms']['urdf'])
    for arm in source.arms:
        for name, link, local, vertices, faces, vertex_colors in parts:
            color = colors[arm.name] if 'finger' in link else (.65, .68, .7)
            stage.add(arm.name + '_' + name, vertices, faces, color,
                      colors=vertex_colors if 'finger' not in link else None)
        vertices, faces = tube_mesh(np.array([[0, 0, 0], [0, 0, .01]]), .0015, 8)
        stage.add(arm.name + '_grasp_constraint', vertices, faces, colors[arm.name], dynamic=True)
    head_vertices, head_faces = head_mesh(cfg)
    stage.add('zip_head', head_vertices, head_faces, zcfg['material_base_color'], roughness=.62)
    initial_rods, initial_strap = recording['rods'][0], recording['zip_points'][0]
    for i, rod in enumerate(initial_rods):
        vertices, faces = tube_mesh(rod, rcfg['radius'])
        stage.add(f'rod_{i}', vertices, faces, ROD_COLORS[i % len(ROD_COLORS)], dynamic=True)
    _, side, normal = source._flat_strap_frames(initial_strap)
    vertices, faces = strap_mesh(initial_strap, side, normal,
                                 zcfg['strap_width'], zcfg['strap_thickness'])
    stage.add('strap', vertices, faces, zcfg['material_base_color'], dynamic=True, roughness=.62)
    maximum_ik_error = 0.
    for k, index in enumerate(indices):
        for name in ('left_block', 'right_block', 'zip_head'):
            j = rigid_names.index(name)
            stage.pose(name, recording['rigid_pos'][index, j],
                       recording['rigid_quat'][index, j], k)
        for i, rod in enumerate(recording['rods'][index]):
            vertices, _ = tube_mesh(rod, rcfg['radius'])
            stage.deform(f'rod_{i}', vertices, k)
        points = recording['zip_points'][index]
        _, side, normal = source._flat_strap_frames(points)
        vertices, _ = strap_mesh(points, side, normal,
                                 zcfg['strap_width'], zcfg['strap_thickness'])
        stage.deform('strap', vertices, k)
        for arm in source.arms:
            transforms = arm.urdf.fk(robot_q[arm.name][k], fingers[arm.name][k],
                                     arm.base_transform)
            for name, link, local, *_ in parts:
                transform = transforms[link] @ local
                stage.pose(arm.name + '_' + name, transform[:3, 3],
                           Rotation.from_matrix(transform[:3, :3]).as_quat(), k)
            endpoint = points[0 if arm.name == 'arm_a' else -1]
            ee = arm.urdf.grip_center_pos(robot_q[arm.name][k], fingers[arm.name][k],
                                           arm.base_transform)
            vertices, _ = tube_mesh(np.array([ee, endpoint]), .0015, 8)
            stage.deform(arm.name + '_grasp_constraint', vertices, k)
            t = float(times[index])
            active = (source.timeline.a_grasp_start <= t < source.timeline.a_release_start
                if arm.name == 'arm_a' else t > max(source.timeline.tail_under_end,
                    source.timeline.b_grasp_end - float(source._pcfg.get('zip_tail_grasp_start_offset', .32))))
            stage.visible(arm.name + '_grasp_constraint', active, k)
            targets, _ = source._targets_for_arm(arm.name, times[indices[k:k + 1]], arm)
            maximum_ik_error = max(maximum_ik_error, float(np.linalg.norm(ee - targets[0])))
        if k % 60 == 0:
            print(f'USD {k + 1}/{len(indices)}', flush=True)
    stage.close(len(indices))
    assets = [Path(cfg['arms']['urdf']), Path(zcfg['asset_visual'])]
    return dict(stage=str(stage.path.resolve()), frames=len(indices), fps=fps,
        source_indices=indices.tolist(), resolution=list(resolution),
        maximum_robot_ik_target_error_m=maximum_ik_error,
        robot_coupling='Prescribed endpoints with visual IK and explicit constraint connectors',
        geometry='Raw solver nodes; no export-cache presentation or clearance passes',
        asset_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in assets},
        source_hashes=source_hashes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/rod_zip_tie.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=30., help='reference views, set at capture')
    parser.add_argument('--width', type=int, default=960, help='reference views, set at capture')
    parser.add_argument('--height', type=int, default=540, help='reference views, set at capture')
    parser.add_argument('--samples', type=int, default=32, help='reference views')
    parser.add_argument('--duration', type=float)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--second-device', help='reference views')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--oidn-library', type=Path, help='reference views')
    parser.add_argument('--view', choices=('film', 'reference'), default='film',
                        help='film: the 1080p assembly-bench film of a cinch capture (default); '
                             'reference: the plain overview and close-up')
    parser.add_argument('--film-width', type=int, default=1920, help='16:9 film width in pixels')
    parser.add_argument('--film-samples', type=int, default=24, help='path-tracing samples per shutter sample')
    parser.add_argument('--take', metavar='FIRST:LAST', help='render only these film frames')
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0 or args.samples < 1:
        parser.error('FPS and samples must be positive')
    if min(args.width, args.height) < 1 or args.width % 2 or args.height % 2:
        parser.error('resolution must contain positive even dimensions')
    if args.capture_only and args.render_only:
        parser.error('capture-only and render-only are mutually exclusive')
    if args.film_width < 16 or args.film_width % 32 or args.film_samples < 1:
        parser.error('film width must be a positive multiple of 32 and film samples positive')
    output = args.out.expanduser().resolve()
    if args.render_only:
        report = json.loads((output / 'capture.json').read_text())
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'refusing to overwrite nonempty output: {output}')
        output.mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load(args.config.read_text())
        if args.duration is not None:
            cfg['sim']['duration'] = args.duration
        dt, duration = (float(cfg['sim'][k]) for k in ('dt', 'duration'))
        if not all(math.isfinite(x) and x > 0 for x in (dt, duration)):
            parser.error('simulation step and duration must be positive and finite')
        if duration < dt:
            parser.error('duration must include at least one simulation step')
        stride = round(1 / (args.fps * dt))
        if stride < 1 or abs(stride * args.fps * dt - 1) > 1e-4:
            parser.error('capture FPS must divide the native simulation frequency')
        os.environ.setdefault('WARP_CACHE_PATH', str(output / 'warp_cache'))
        (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        (output / 'recording_source.json').write_text(json.dumps(source_hashes(), indent=2))
        if cfg['mode'] == 'cinch':
            from .cinch_setup import capture
            report = capture(cfg,output,args.fps,(args.width,args.height))
        else:
            recording, diagnostics = record(cfg, output)
            audit = audit_recording(recording, diagnostics, cfg)
            (output / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
            complete = duration >= float(cfg['timeline']['tighten_end'])
            if complete and not audit['geometric_checks_passed']:
                failed = [k for k, value in audit['checks'].items() if not value]
                raise RuntimeError('geometric audit failed; retained diagnostic recording: '
                                   + ', '.join(failed))
            report = export_stage(recording, cfg, output, args.fps, (args.width, args.height))
            report['complete_episode'] = complete
            report['geometric_checks'] = audit['checks']
        (output / 'capture.json').write_text(json.dumps(report, indent=2) + '\n')
    if args.capture_only:
        return 0
    if args.view == 'film' and report.get('mode') == 'cinch':
        from .look.film import shoot
        frames = range(*map(int, args.take.split(':'))) if args.take else None
        video = shoot(output, frames, width=args.film_width, samples=args.film_samples,
                      device=args.device, python=args.python)
        print(json.dumps([str(video)] if video else []))
        return 0
    from litchisim.render.ovrtx.stage import render_usd

    def render(view):
        source = Path(report['stage'])
        if view == 'closeup' and report.get('mode') != 'cinch':
            source = workpiece_view_stage(source, output / 'workpiece.usda')
        return render_usd(source, output / view, start=0,
            end=report['frames'] - 1, fps=report['fps'],
            resolution=tuple(report['resolution']), samples=args.samples,
            camera_name='ZipTieCamera' if view == 'overview' else 'ZipTieCloseup',
            device=args.device if view == 'overview' else args.second_device or args.device,
            python=args.python, oidn_library=args.oidn_library, write_png=True,
            light_scale=2.4 if report.get('mode') == 'cinch' else 1.,
            denoise=report.get('mode') == 'cinch' and args.oidn_library is None)

    if args.second_device:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, ('overview', 'closeup')))
    else:
        videos = list(map(render, ('overview', 'closeup')))
    print(json.dumps(list(map(str, videos))))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
