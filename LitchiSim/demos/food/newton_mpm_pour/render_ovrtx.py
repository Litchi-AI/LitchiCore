"""Capture the split service or a dynamic-cup experiment and replay in OVRTX."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
import warp as wp
import yaml

from litchisim.engine.frontend.base import Frontend
from .scene import build, _quat_to_mat3
from .ovrtx_contract import split_service, validate_glass_exterior
from .water_metrics import equilibrium_options, measure_equilibrium, check_equilibrium


class Observations(Frontend):
    """Capture registered visual meshes without modifying the native model."""

    def __init__(self):
        self.meshes = {}
        self.poses = {}

    def add_mesh(self, name, vertices, indices, color=(.8, .8, .85), solid=False,
                 normals=None, vertex_colors=None, texcoords=None, albedo_texture=None):
        self.meshes[name] = dict(vertices=np.array(vertices, np.float32), faces=np.array(indices, np.int32),
            color=np.array(color, np.float32), solid=bool(solid), normals=normals,
            vertex_colors=vertex_colors, texcoords=texcoords, albedo_texture=albedo_texture)
        self.poses[name] = np.array([0., 0., 0., 0., 0., 0., 1.])

    def update_pose(self, name, pos, quat):
        self.poses[name] = np.r_[pos, quat].astype(np.float64)

    def update_mesh(self, name, vertices, normals=None):
        if not np.allclose(vertices, self.meshes[name]['vertices'], atol=1e-7):
            raise ValueError('OVRTX pour capture requires pose-based exact robot visuals')

    def frame(self, time_s):
        pass


def _inside(points, pose, collision):
    local = (points-pose[:3]) @ _quat_to_mat3(pose[3:])
    bottom, height = collision['bottom_thickness'], collision['height']
    fraction = np.clip((local[:, 2]-bottom)/(height-bottom), 0., 1.)
    radius = collision['inner_radius_bottom']+fraction*(collision['inner_radius_top']-collision['inner_radius_bottom'])
    return ((local[:, 2] >= bottom) & (local[:, 2] <= height)
            & (np.linalg.norm(local[:, :2], axis=1) <= radius))


def capture(cfg, output, device='cuda:0', every=4):
    """Record physical particle IDs, native material history, and actual glass poses."""
    output = Path(output).resolve()
    cfg = copy.deepcopy(cfg)
    validate_glass_exterior(cfg)
    water_options = equilibrium_options(cfg)
    dt, duration = float(cfg['sim']['dt']), float(cfg['sim']['duration'])
    steps = round(duration/dt)
    if every < 1 or steps % every or not np.isclose(steps*dt, duration):
        raise ValueError('duration must contain an integral number of capture intervals')
    if water_options and (dt*every > .1 or duration < water_options['window_s']):
        raise ValueError('water equilibrium requires capture intervals <=0.1s and a complete final window')
    if not cfg['cups']['source'].get('dynamic') or not cfg['robot'].get('exact_robot_visual', {}).get('enabled'):
        raise ValueError('this capture requires the dynamic source cup and exact robot visual model')
    output.mkdir(parents=True, exist_ok=False)
    cfg['robot']['prepared_mjcf_cache'] = str(output/'mounted_robot.xml')
    (output/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    traces = []
    water_samples = []
    water_receiver_reference = []
    water_start = (every*np.floor((duration-water_options['window_s'])/(dt*every)+1e-8)*dt
                   if water_options else duration+dt)
    with wp.ScopedDevice(device):
        setup = build(cfg)
        native = setup.runtime_backend
        frontend = Observations()
        try:
            setup.register(frontend)
            names = list(frontend.meshes)
            masses = native.model.particle_mass.numpy()
            initial_mass = float(masses.sum())
            with h5py.File(output/'state.h5', 'w') as data:
                data.attrs['schema'] = 'litchisim.newton-mpm-pour-capture/v1'
                data.attrs['fps'] = 1/(dt*every)
                data.create_dataset('particle_mass_kg', data=masses)
                frames = data.create_group('frames')
                def record(frame, time_s):
                    setup.snapshot(frontend, time_s)
                    state = native.state()
                    points = state.particle_q.numpy()
                    velocity = state.particle_qd.numpy()
                    body_q = state.body_q.numpy()
                    source_pose = body_q[native.source_cup_body]
                    destination_pose = (body_q[native.destination_cup_body] if native.destination_cup_body >= 0
                                        else np.r_[cfg['cups']['dest']['pos_zup'], 0., 0., 0., 1.])
                    values = dict(positions=points, velocity=velocity, source_pose=source_pose,
                        destination_pose=destination_pose, visual_poses=np.array([frontend.poses[name] for name in names]),
                        elastic_strain=state.mpm.particle_elastic_strain.numpy(),
                        velocity_gradient=state.mpm.particle_qd_grad.numpy(), plastic_volume=state.mpm.particle_Jp.numpy())
                    if native.thermal_sensor is not None:
                        values['temperature_c'] = native.thermal_sensor.temperature.numpy()
                    for name, array in values.items():
                        if not np.isfinite(array).all():
                            raise RuntimeError(f'nonfinite native {name} at {time_s}')
                    group = frames.create_group(str(frame)); group.attrs['time_s'] = time_s
                    for name, array in values.items():
                        group.create_dataset(name, data=array, compression='gzip')
                    in_source = _inside(points, source_pose, cfg['cups']['collision'])
                    in_destination = _inside(points, destination_pose, cfg['cups']['collision'])
                    if water_options and time_s >= water_start-1e-8:
                        rotation = _quat_to_mat3(destination_pose[3:])
                        if not np.allclose(rotation[:, 2], [0., 0., 1.], atol=1e-4):
                            raise ValueError('water equilibrium supports an upright static receiver')
                        receiver_transform = np.r_[destination_pose[:3], rotation.ravel()]
                        if water_receiver_reference:
                            if not np.allclose(receiver_transform, water_receiver_reference[0],
                                               atol=1e-7, rtol=0.):
                                raise ValueError('receiving-cup pose changed during equilibrium observation')
                        else:
                            water_receiver_reference.append(receiver_transform.copy())
                        if native.destination_cup_body >= 0:
                            if np.linalg.norm(state.body_qd.numpy()[native.destination_cup_body]) > 1e-6:
                                raise ValueError('water equilibrium supports a static receiver')
                        observation = measure_equilibrium(
                            (points[in_destination]-destination_pose[:3])@rotation,
                            velocity[in_destination]@rotation, water_options)
                        water_samples.append(dict(time_s=time_s, **observation))
                    row = dict(time_s=time_s, source_fraction=float(masses[in_source].sum()/initial_mass),
                        destination_fraction=float(masses[in_destination].sum()/initial_mass),
                        outside_both_fraction=float(masses[~(in_source | in_destination)].sum()/initial_mass),
                        destination_mass_kg=float(masses[in_destination].sum()),
                        speed_max_m_s=float(np.linalg.norm(velocity, axis=1).max()),
                        elastic_strain_max=float(np.abs(values['elastic_strain']).max()),
                        velocity_gradient_max_s_inv=float(np.abs(values['velocity_gradient']).max()),
                        plastic_volume_min=float(values['plastic_volume'].min()),
                        plastic_volume_max=float(values['plastic_volume'].max()),
                        position_min_m=points.min(0).tolist(), position_max_m=points.max(0).tolist(),
                        mass_kg=float(native.model.particle_mass.numpy().sum()))
                    traces.append(row)
                    admission = cfg.get('render', {}).get('ovrtx_admission', {})
                    if admission:
                        if (np.any(points < np.asarray(admission['position_min_m']))
                                or np.any(points > np.asarray(admission['position_max_m']))):
                            raise RuntimeError(f'physical particle left the admitted workcell at {time_s}')
                        if row['speed_max_m_s'] > admission['max_speed_m_s']:
                            raise RuntimeError(f'particle speed exceeds the admitted bound at {time_s}')
                        if (row['plastic_volume_min'] < admission['min_plastic_volume']
                                or row['plastic_volume_max'] > admission['max_plastic_volume']):
                            raise RuntimeError(f'plastic volume leaves the admitted range at {time_s}')
                    if frame % 15 == 0:
                        print(json.dumps(row), flush=True)
                data.attrs['visual_names_json'] = json.dumps(names)
                record(0, 0.)
                for i in range(steps):
                    setup.step(i*dt, {})
                    if (i+1) % every == 0:
                        record((i+1)//every, (i+1)*dt)
                setup.verify()
                visuals = data.create_group('visuals')
                for name, spec in frontend.meshes.items():
                    group = visuals.create_group(name)
                    for field, value in spec.items():
                        if value is not None:
                            group.create_dataset(field, data=value, compression='gzip' if np.ndim(value) > 0 else None)
            if not np.isclose(traces[-1]['mass_kg'], initial_mass, rtol=0, atol=1e-10):
                raise RuntimeError('particle mass changed during the pour')
            minimum = float(cfg.get('verification', {}).get('min_destination_fraction', .35))
            admission = cfg.get('render', {}).get('ovrtx_admission', {})
            if admission and traces[-1]['outside_both_fraction'] > admission['max_outside_fraction']:
                raise RuntimeError('too much water remains outside both cups after the complete pour')
            if traces[-1]['destination_fraction'] < minimum:
                raise RuntimeError('measured receiving-cup mass did not pass the task criterion')
            water_report = None
            if water_options:
                water_report = check_equilibrium(water_samples, water_options, end_time_s=duration)
                (output/'water_equilibrium.json').write_text(json.dumps(water_report, indent=2))
                if water_report['status'] != 'passed':
                    raise RuntimeError('receiving water did not reach equilibrium: '+str(water_report['errors']))
            report = dict(status='passed', fps=1/(dt*every), frames=len(traces), duration_s=duration,
                particle_count=len(masses), mass_kg=initial_mass, final=traces[-1], observations=traces,
                model_boundary='finite-mass XPBD source cup driven by a compliant pose wrench; '
                    'static kinematic dual-FR3/Sharpa robot; Newton implicit MPM water and particle thermal transport; '
                    'nominal-exterior cup mesh and project_outside wall treatment; one-way liquid boundary coupling; '
                    'measured liquid reactions are not applied to the cup; no grasp controller or robot task success',
                presentation_boundary='liquid surface reconstructed only from measured stable-ID particles; '
                    'display materials do not affect physics', water_equilibrium=water_report,
                numerical_diagnostics=native.numerical_diagnostics())
            (output/'capture.json').write_text(json.dumps(report, indent=2))
            import newton
            sources = [Path(__file__), Path(__file__).with_name('scene.py'),
                Path(__file__).with_name('water_metrics.py'), Path(cfg['motion']['path']),
                Path(cfg['cups']['visual']['asset']), Path(newton.__file__).parent/'_src/solvers/implicit_mpm/solver_implicit_mpm.py']
            if float(cfg.get('fluid', {}).get('volume_recovery_fraction', 0.0)) > 0.0:
                from .volume_recovery import volume_recovery_source_paths
                sources.extend(volume_recovery_source_paths())
            (output/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))
            return report
        except Exception as exc:
            (output/'failed.json').write_text(json.dumps(dict(error=repr(exc), observations=traces,
                numerical_diagnostics=native.numerical_diagnostics()), indent=2))
            raise
        finally:
            setup.close()


def resolve_max_bounces(cfg, override=None):
    """Resolve explicit CLI, recorded render setting, then the unchanged default."""
    value = override if override is not None else cfg.get('render', {}).get('max_bounces', 6)
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 < value <= 0xFFFFFFFF:
        raise ValueError('max_bounces must be a positive uint32 integer')
    return int(value)


def resolve_denoise(cfg, override=None):
    """Resolve explicit CLI, recorded native-denoising setting, then False."""
    value = override if override is not None else cfg.get('render', {}).get('denoise', False)
    if not isinstance(value, bool):
        raise ValueError('render.denoise must be a boolean')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('demos/food/newton_mpm_pour/configs/ovrtx.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--every', type=int, default=2)
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--view', choices=('overview', 'closeup', 'both'), default='closeup')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--max-bounces', type=int,
        help='explicit render-only path-depth override; recorded YAML remains unchanged')
    parser.add_argument('--denoise', action=argparse.BooleanOptionalAction, default=None,
        help='override recorded native denoising; mutually exclusive with OIDN')
    parser.add_argument('--no-pch', action='store_true')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--oidn-library', type=Path)
    parser.add_argument('--surface-voxel-m', type=float,
        help='explicit display-only voxel override in metres; native recording is unchanged')
    args = parser.parse_args(argv)
    if args.capture_only and args.render_only:
        parser.error('capture-only and render-only are mutually exclusive')
    if args.samples <= 0:
        parser.error('samples must be positive')
    if args.max_bounces is not None and args.capture_only:
        parser.error('max-bounces requires rendering')
    if args.denoise is not None and args.capture_only:
        parser.error('denoise/no-denoise requires rendering')
    if args.surface_voxel_m is not None:
        if args.capture_only:
            parser.error('surface-voxel-m requires rendering')
        if not np.isfinite(args.surface_voxel_m) or args.surface_voxel_m <= 0:
            parser.error('surface-voxel-m must be finite and positive')
    cfg = yaml.safe_load((args.out/'config.yaml' if args.render_only else args.config).read_text())
    try:
        max_bounces = resolve_max_bounces(cfg, args.max_bounces)
        denoise = resolve_denoise(cfg, args.denoise)
    except ValueError as error:
        parser.error(str(error))
    if denoise and args.oidn_library is not None:
        parser.error('native denoising and OIDN are mutually exclusive')
    if args.no_pch:
        wp.config.use_precompiled_headers = False
    # The registry selects the two-receiver preset. Its verified HDF5 has
    # a 960 Hz contact trace and uses a different exporter from state.h5.
    if split_service(cfg):
        from . import cradle_capture, cradle_stage

        if args.every != 2 or args.surface_voxel_m is not None or args.view != 'closeup':
            parser.error('the split service uses the recorded 30 Hz frames, audited surface and service camera')
        if not args.render_only:
            cradle_capture.capture(args.config, args.out, args.device)
        if args.capture_only:
            return
        render = cfg.get('render', {})
        if args.max_bounces is None and 'max_bounces' not in render:
            max_bounces = 12
        if args.denoise is None and 'denoise' not in render:
            denoise = args.oidn_library is None
        cradle_stage.export(args.out)
        cradle_stage._render_service(
            args.out, args.python, args.samples, device=args.device, write_png=True,
            max_bounces=max_bounces, denoise=denoise, oidn_library=args.oidn_library,
        )
        return
    if args.render_only:
        validate_glass_exterior(cfg)
    report = json.loads((args.out/'capture.json').read_text()) if args.render_only else capture(
        cfg, args.out, args.device, args.every)
    if report['status'] != 'passed':
        raise ValueError('OVRTX export requires a passed native capture')
    print(json.dumps({k:report[k] for k in ('status', 'fps', 'frames', 'final')}, indent=2), flush=True)
    if args.capture_only:
        return
    from .stage import export
    from litchisim.render.ovrtx.stage import render_usd
    override = None if args.surface_voxel_m is None else dict(voxel_m=args.surface_voxel_m)
    for view in (('overview', 'closeup') if args.view == 'both' else (args.view,)):
        suffix = '' if override is None else '_voxel_'+format(args.surface_voxel_m,'.9g').replace('.','p')
        path = args.out/('stage_'+view+suffix+'.usdc')
        if not path.exists():
            export(args.out, path, view, surface_override=override, surface_device=args.device)
        render_name = view+suffix+('' if max_bounces == 6 else '_bounces_'+str(max_bounces))
        if denoise:
            render_name += '_denoise'
        render_usd(path, args.out/render_name, start=0, end=report['frames']-1, fps=report['fps'],
            resolution=(960, 720), samples=args.samples, max_bounces=max_bounces, camera_name='Camera', device=args.device,
            python=args.python, denoise=denoise, oidn_library=args.oidn_library, write_png=False)


if __name__ == '__main__':
    main()
