"""Capture native states and render their display surfaces through the demo CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.format import open_memmap
from PIL import Image
from pxr import Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
import yaml

from demos.household.courier_bag.export_replay import _xform_samples
from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
from litchisim.render.finish import LUMA, encode_frames
from litchisim.render.ovrtx.film import film_camera, new_stage, omni_surface, set_points, write_mesh
from litchisim.render.ovrtx.solids import smoothstep
from litchisim.render.ovrtx.stage import render_usd

from . import shop, textures
from .appearance import cup_parts, lever_parts, machine_parts
from .machine import FlowPath
from .lever import LeverSim, lever_frame, rack_radius
from .materials import TILE, machine_looks
from .physics import FlowLaw, build_solver, flow_measures, particle_mass
from .robot import SoftServeRobot
from .online import LeverBatch
from .robot_look import robot_meshes
from .serve_surface import ServeSurface

ROOT = Path(__file__).resolve().parents[3]


def lever_opening(cfg, rows):
    """Gate travel (m) as a function of shot time from the recorded hinge angle."""
    t, angle = rows[:, 0], np.clip(rows[:, 1], 0., None)
    s = rack_radius(cfg)*angle
    return lambda shot_t: float(np.interp(shot_t, t, s))


class Audit:
    """Per-frame measures on the recorded state. Substep checks run on CUDA."""

    def __init__(self, cfg, solver, opening):
        self.cfg = cfg
        self.machine = solver.machine
        self.opening = opening

    def frame(self, points, shot_t):
        m, cfg = self.machine, self.cfg
        cup = cfg['cup']
        T = m.cup_T(m.time)
        local = (points-T[:3, 3]) @ T[:3, :3]
        r, z = np.hypot(local[:, 0], local[:, 1]), local[:, 2]
        slope = (cup['top_radius']-cup['bottom_radius'])/cup['height']
        outer = cup['bottom_radius']+slope*np.clip(z, 0, cup['height'])
        inner = outer-cup['collider_wall']
        tol = cfg['audit']['penetration_m']
        # Depth below the nearest wall face, the rim's flat top included (serve rests on it).
        in_wall = (z > 0) & (np.minimum.reduce([r-inner, outer-r, cup['height']-z]) > tol)
        in_floor = (r < outer) & (z > 0) & (z < cup['collider_wall']-tol)
        outside_below_rim = (z < cup['height']) & (r > outer)
        n = points-m.origin
        rn = np.hypot(n[:, 0], n[:, 1])
        in_cap = (n[:, 2] > tol) & (n[:, 2] < m.flow.z_cap[1]) & (rn > m.flow.star_radius(np.arctan2(n[:, 1], n[:, 0]))+tol) \
            & (rn < m.flow.r_port+cfg['machine']['flow']['wall'])
        below_cap = points[:, 2] < m.origin[2]
        rim = np.r_[local[(r < outer+.01) & below_cap, 2], 0.].max()
        return dict(t=round(shot_t, 4), opening_mm=self.opening(shot_t)*1e3, q_ml_s=m.flow_rate*1e6,
                    pending_ml=m.pending_volume*1e6, active=m.emitted,
                    cup_fz=float(m.cup_force[2]), grip_ratio=m.max_grip_ratio, slip_mm=m.slip*1e3,
                    in_cup_wall=int(in_wall.sum()), in_cup_floor=int(in_floor.sum()),
                    outside_cup_below_rim=int(outside_below_rim.sum()), in_cap_wall=int(in_cap.sum()),
                    peak_above_rim_mm=float((rim-cup['height'])*1e3), finite=bool(np.isfinite(points).all()),
                    **flow_measures(points, cfg, m))


def capture(cfg, out, *, device='cuda:0'):
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    sources = sorted(Path(__file__).parent.glob('*.py'))
    provenance = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    robot = SoftServeRobot(cfg)
    warm, fps = cfg['sim']['warmup_seconds'], cfg['render']['fps']
    frames = int(round(cfg['sim']['duration']*fps))+1
    times = np.arange(frames)/fps
    # The lever moves only through the hand's contact (MuJoCo); the gate follows it through the rack.
    law = FlowLaw(cfg, FlowPath(cfg['machine']['flow']))
    trace = LeverBatch(LeverSim(cfg, robot.kin, law.pressure), law, 0., cfg['sim']['duration'],
                       robot.set_time, device=device)
    solver = build_solver(cfg, trace, lambda t: robot.cup_pose(t-warm), device=device, law=law,
                          hand=(robot.left_hand_hulls(), lambda t: robot.left_hand_poses(t-warm)))
    m = solver.machine
    audit = Audit(cfg, solver, lambda t: rack_radius(cfg)*max(0., trace.angle(t)))
    dt = solver.dt
    every = round(1/(fps*dt))
    if not np.isclose(every*dt*fps, 1.):
        raise ValueError('the capture frame rate must divide the simulation rate')
    for _ in range(round(warm/dt)):
        solver.step()
    capacity = solver.n_particles
    particles = open_memmap(out/'particles.npy', mode='w+', dtype=np.float32, shape=(frames, capacity, 3))
    record = dict(times=times, left_q=[], right_q=[], cup=[], lever=[], emitted=[])
    rows = []
    start = time.time()
    for i in range(frames):
        if i:
            for _ in range(every):
                solver.step()
        m.observe()
        shot_t = m.time-warm
        p = solver.particles_np()
        particles[i] = np.where((np.arange(capacity) < m.emitted)[:, None], p, np.nan)
        left, right = robot.arm_q(shot_t)
        record['left_q'].append(left)
        record['right_q'].append(right)
        record['cup'].append(m.cup_T(m.time))
        record['lever'].append(trace.angle(shot_t))
        record['emitted'].append(m.emitted)
        rows.append(audit.frame(p[:m.emitted], shot_t))
        if i % 30 == 0:
            r = rows[-1]
            print(f'frame {i}/{frames-1} t {shot_t:.2f} q {r["q_ml_s"]:.1f} ml/s active {m.emitted} '
                  f'disp {r["dispensed_kg"]*1e3:.1f} g valve {r["valve_kg"]*1e3:.1f} g peak {r["peak_above_rim_mm"]:.1f} mm '
                  f'slip {r["slip_mm"]:.2f} grip {r["grip_ratio"]:.2f} wall {time.time()-start:.0f}s', flush=True)
    particles.flush()
    trace.validate()
    np.save(out/'lever.npy', trace.trace[:trace.cursor].numpy())
    record = {k: np.asarray(v) for k, v in record.items()}
    record.update(left_hand_q=robot.left_hand_q, right_hand_q=robot.right_hand_q, initial=m.initial,
                  spacing=m.spacing, layer=len(m.layer))
    np.savez_compressed(out/'native_states.npz', **record)
    report = dict(fps=fps, frames=frames, robot=robot.limits(), capacity=capacity, initial=m.initial,
                  pressure_kpa=law.pressure/1e3, particle_mass_mg=particle_mass(cfg)*1e6, final=rows[-1],
                  max_slip_mm=max(r['slip_mm'] for r in rows), max_grip_ratio=rows[-1]['grip_ratio'],
                  max_in_cup_wall=max(r['in_cup_wall'] for r in rows), max_in_cap_wall=max(r['in_cap_wall'] for r in rows),
                  rows=rows)
    (out/'capture.json').write_text(json.dumps(report, indent=1))
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != provenance[p.name] for p in sources):
        raise RuntimeError('sources changed during capture')
    (out/'provenance.json').write_text(json.dumps(provenance, indent=1))
    return report


def material_coordinates(rec, particles, nozzle):
    """Each particle's coordinate in the extruded rope, the anchor of the display relief: its nozzle-frame x, y when
    first recorded and z = minus the rope length extruded before it entered. Particles enter in index order."""
    spacing, layer, initial = float(rec['spacing']), int(rec['layer']), int(rec['initial'])
    capacity = particles.shape[1]
    rest = np.zeros((capacity, 3))
    done = 0
    for i, n in enumerate(rec['emitted']):
        n = int(n)
        if n > done:
            rest[done:n, :2] = np.asarray(particles[i, done:n, :2], float)-nozzle[:2]
            done = n
    index = np.arange(capacity)
    rest[:, 2] = -np.where(index < initial, 0., (index-initial)//layer*spacing)
    return rest


def author(out, cfg, rec, particles, frames, maps, device):
    """Write the recorded ``frames`` of the machine, cup, robot and serve as one USD animation."""
    render = cfg['render']
    path = out/'episode.usdc'
    stage = new_stage(path, frames=len(frames), fps=render['fps'])
    for name, shot in render['cameras'].items():
        film_camera(stage, f'/World/{name}', shot['position'], shot['target'], shot['focus'], shot['focal_length_mm'],
                    shot['f_stop'])
    looks = {name: omni_surface(stage, f'/World/Looks/{name}', **inputs) for name, inputs in machine_looks(maps).items()}

    def add(prim, part, look):
        write_mesh(stage, prim, *part, looks[look], tile=TILE.get(look, 1.))

    for name, part, look in machine_parts(cfg):
        add(f'/World/Machine/{name}', part, look)
    lever = np.tile(np.eye(4), (len(frames), 1, 1))             # the recorded hinge angle turns it about its y axis
    lever[:, :3, :3] = lever_frame(cfg) @ Rotation.from_rotvec(np.outer(rec['lever'][frames], [0., 1., 0.])).as_matrix()
    lever[:, :3, 3] = cfg['lever']['pivot']
    xf = _xform_samples(stage, '/World/Lever', lever, range(len(frames)))
    for name, part, look in lever_parts(cfg['lever']):
        add(f'{xf.GetPath()}/{name}', part, look)
    xf = _xform_samples(stage, '/World/Cup', rec['cup'][frames], range(len(frames)))
    for name, part, look in cup_parts(cfg['cup']):
        add(f'{xf.GetPath()}/{name}', part, look)

    kin = DualWaveKinematics(cfg['robot'])
    kin.set_dual_hand_q(rec['left_hand_q'], rec['right_hand_q'])
    poses = np.tile(np.eye(4), (len(frames), len(kin.all_visual_parts), 1, 1))
    for row, i in zip(poses, frames):
        kin.set_dual_arm_q(rec['left_q'][i], rec['right_q'][i])
        for T, part in zip(row, kin.all_visual_parts):
            T[:3, 3], quaternion = kin.visual_pose(part)
            T[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    for k, name, part, look in robot_meshes(kin.all_visual_parts):
        xf = _xform_samples(stage, f'/World/Robot/{name}', poses[:, k], range(len(frames)))
        add(f'{xf.GetPath()}/mesh', part, look)

    nozzle = np.asarray(cfg['machine']['nozzle'], float)
    rest = material_coordinates(rec, particles, nozzle)
    reconstruct = ServeSurface(render['serve'], float(rec['spacing']), device)
    serve = None
    for k, i in enumerate(frames):
        p = np.asarray(particles[i, :int(rec['emitted'][i])])
        shown = p[:, 2] < nozzle[2]+.004                        # the cap hides the serve inside its bore
        v, f, n = reconstruct(p[shown], rest[:len(p)][shown], rec['cup'][i][:3, 3])
        if serve is None:
            serve = write_mesh(stage, '/World/Serve', v, f, n, material=looks['serve'])
            serve.CreateDoubleSidedAttr(False)
        serve.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(f), 3), k)
        serve.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()), k)
        set_points(serve, v, n, k)
        if k % 30 == 0:
            print(f'surface {k}/{len(frames)} verts {len(v)}', flush=True)
    stage.GetRootLayer().Save()
    return path


def graded(rgb, frame):
    """The finishing pass on one uint8 image: halation, a gentle contrast curve, lens falloff and fine film grain."""
    x = rgb.astype(np.float32)/255
    h, w = x.shape[:2]
    bright = gaussian_filter(np.clip(x[::4, ::4]-.78, 0, 1), (h*.0025, h*.0025, 0))
    glow = np.dstack([Image.fromarray(channel).resize((w, h), Image.BILINEAR) for channel in np.moveaxis(bright, 2, 0)])
    x = 1-(1-x)*(1-.10*glow)
    luma = x @ LUMA
    x += .12*(smoothstep(x)-x)
    x = .006+.994*x
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x *= (1-.12*(((xx-w/2)**2+(yy-h/2)**2)/(w*w/4+h*h/4))**1.3)[..., None]
    grain = gaussian_filter(np.random.default_rng(1000+frame).standard_normal((h, w), np.float32), .55*h/1080)
    x += (.008*grain/grain.std()*(1-.6*np.abs(2*luma-1)))[..., None]
    return np.round(np.clip(x, 0, 1)*255).astype(np.uint8)


def render(out, config, device):
    """Film the capture in ``out``: its physics comes from its own config, the picture from the current one."""
    cfg = yaml.safe_load((out/'config.yaml').read_text())
    cfg['render'] = look = yaml.safe_load(config.read_text())['render']
    rec = dict(np.load(out/'native_states.npz'))
    particles = np.load(out/'particles.npy', mmap_mode='r')
    frames = list(range(len(rec['times'])-1))                   # the terminal state is not a video frame
    work = out/'render'
    maps = textures.build(work/'maps')
    environment = shop.build(work/'shop.usdc', maps, cfg['cup'])
    source = author(work, cfg, rec, particles, frames, maps, device)
    images = []
    for k, cut in enumerate(look['cut']):
        first, end = (min(round(cut[edge]*look['fps']), len(frames)) for edge in ('start', 'end'))
        if first == end:
            break
        shot = work/f'shot_{k}_{cut["camera"]}'
        render_usd(source, shot, start=first, end=end-1, fps=look['fps'], resolution=(1920, 1080), samples=look['samples'],
                   max_bounces=look['max_bounces'], camera_name=cut['camera'], device=device, denoise=True, write_png=True,
                   path_tracing_caches=False,     # they reuse light between frames and make the steel flicker
                   environment=environment, studio_lights=False, background_color=None)
        images += sorted((shot/'rgb').glob('*.png'))
    encode_frames((graded(np.asarray(Image.open(png).convert('RGB')), k) for k, png in enumerate(images)), work/'demo.mp4',
                  look['fps'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/dispense_soft_serve.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true', help='replay an existing capture in OUT')
    parser.add_argument('--duration', type=float, help='simulated seconds (default sim.duration)')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if not args.render_only:
        cfg = yaml.safe_load(args.config.read_text())
        if args.duration:
            cfg['sim']['duration'] = args.duration
        report = capture(cfg, out, device=args.device)
        print(json.dumps({k: v for k, v in report.items() if k != 'rows'})[:3000], flush=True)
    if not args.capture_only:
        render(out, args.config, args.device)


if __name__ == '__main__':
    main()
