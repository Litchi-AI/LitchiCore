"""Record the native ice cream and robot states, author a time-sampled USD replay and render it with OVRTX.

    python -m demos.food.scoop_ice_cream.render_ovrtx --out OUT                 # capture + author + render
    python -m demos.food.scoop_ice_cream.render_ovrtx --out OUT --capture-only
    python -m demos.food.scoop_ice_cream.render_ovrtx --out OUT --render-only --render-out OUT/render_b

Replay never advances physics: the ice cream surface is a display-only isosurface of the recorded MPM particles
(with a fine relief anchored to the material's rest coordinates); the spoon replays its recorded poses and the robot
its recorded joints through the same FK.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .geometry import bowl_depth, bowl_radius, in_bowl_shell, spoon_bowl_mesh, spoon_handle_mesh
from .physics import Audit, build_solver, scoop_measures
from .robot import ScoopRobot

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- capture

def capture(cfg, out, *, device='cuda:0'):
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    sources = sorted(Path(__file__).parent.glob('*.py'))
    provenance = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    robot = ScoopRobot(cfg)
    warm = cfg['sim']['warmup_seconds']
    fps = cfg['render']['fps']
    frames = int(round(cfg['sim']['duration']*fps))+1
    times = np.arange(frames)/fps
    record = dict(times=times, right_q=np.stack([robot.right_q(t) for t in times]), left_q=robot.left_q,
                  left_hand_q=robot.left_hand_q, right_hand_q=robot.right_hand_q, tcp_spoon=robot.tcp_spoon,
                  spoon=np.stack([robot.spoon_pose(t) for t in times]))
    solver = build_solver(cfg, lambda t: robot.spoon_pose(t-warm), device=device)
    audit = Audit(cfg, solver)
    forces = []
    solver.boundary.audit = lambda state, t: audit_substep(audit, state, t, forces)
    dt = solver.dt
    every = round(1/(fps*dt))
    if not np.isclose(every*dt*fps, 1.):
        raise ValueError('the capture frame rate must divide the simulation rate')
    for _ in range(round(warm/dt)):
        solver.step()
    mass0 = solver.model.particle_mass.numpy().sum(dtype=np.float64)
    rest = solver.particles_np().copy()
    particles, rows = [rest.astype(np.float32)], []
    start = time.time()
    for i in range((frames-1)*every):
        solver.step()
        if (i+1) % every == 0:
            T = solver.boundary.pose(solver.boundary.time)
            row = audit.record(solver.state_0, solver.boundary.time)
            row.update(scoop_measures(solver.particles_np(), cfg, T))
            rows.append(row)
            particles.append(solver.particles_np().astype(np.float32))
            if len(particles) % 24 == 0:
                print(f'frame {len(particles)-1}/{frames-1} held {row["held_mass_g"]:.2f} g '
                      f'pen {row["spoon_penetrating"]} speed {row["max_speed"]:.3f} m/s '
                      f'wall {time.time()-start:.0f}s', flush=True)
    mass1 = solver.model.particle_mass.numpy().sum(dtype=np.float64)
    record.update(particles=np.stack(particles), rest=rest.astype(np.float32))
    forces = np.asarray(forces)
    peak = int(np.argmax(np.linalg.norm(forces[:, 1:], axis=1)))
    report = dict(fps=fps, frames=frames, robot=robot.limits(), particles=solver.n_particles, mass_kg=float(mass0),
                  mass_change_kg=float(mass1-mass0), final=rows[-1],
                  max_spoon_penetrating=max(r['spoon_penetrating'] for r in rows),
                  max_cup_escaped=max(r['cup_escaped'] for r in rows), held_mass_g_end=rows[-1]['held_mass_g'],
                  rim_audit_hz=cfg['sim']['substeps']/dt,
                  max_cup_frame_unresolved=max(r['cup_frame_unresolved'] for r in rows),
                  max_cup_spilled_over_rim=max(r['cup_spilled_over_rim'] for r in rows),
                  spoon_force_peak_n=float(np.linalg.norm(forces[peak, 1:])), spoon_force_peak_time_s=float(forces[peak, 0]),
                  rows=rows)
    np.save(out/'spoon_force.npy', forces)
    np.savez_compressed(out/'native_states.npz', **record)
    (out/'capture.json').write_text(json.dumps(report, indent=1))
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != provenance[p.name] for p in sources):
        raise RuntimeError('sources changed during capture')
    (out/'provenance.json').write_text(json.dumps(provenance, indent=1))
    return report


def audit_substep(audit, state, t, forces):
    """Observe [t, Fx, Fy, Fz] of the native spoon reaction at 25 ms intervals."""
    dt = audit.cfg['sim']['dt']/audit.cfg['sim']['substeps']
    if t > 0 and audit.solver.boundary.index % max(1, round(.025/dt)) == 0:
        forces.append(np.r_[t-audit.cfg['sim']['warmup_seconds'], audit.spoon_force(state, dt)])


# ---------------------------------------------------------------- display surfaces

def replay_voxel_size(particle_frames, look):
    """Choose one display resolution for the shot, including detached crumbs."""
    extent = np.maximum.reduce([np.ptp(points, axis=0) for points in particle_frames]).astype(float)
    h = float(look['voxel_m'])
    if not np.isfinite(extent).all() or not np.isfinite(h) or h <= 0:
        raise ValueError('replay needs finite particle bounds and a positive voxel size')
    while np.prod(np.ceil((extent + 8 * max(h, look['smooth_m'])) / h) + 1) > 64_000_000:
        h *= 1.05
    return h


def ice_cream_surface(points, rest, cfg, spoon_pose=None, *, voxel_m=None):
    """Display-only isosurface of the particles; the relief is a noise of the material (rest) coordinates."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes
    look = cfg['render']['ice_cream']
    h = look['voxel_m'] if voxel_m is None else voxel_m
    spacing = cfg['solver']['voxel_size']/cfg['solver']['particles_per_cell']
    # Pad by the smoothing kernel's physical support so the density never clips into open mesh edges.
    padding = 4*max(h, look['smooth_m'])
    lo = points.min(0)-padding
    shape = np.ceil((points.max(0)+padding-lo)/h).astype(int)+1
    if np.prod(shape) > 64_000_000:
        raise RuntimeError('particle surface exceeds the 64M-cell display reconstruction capacity')
    density = np.zeros(shape, np.float32)
    np.add.at(density, tuple(np.rint((points-lo)/h).astype(int).T), 1.)
    density = gaussian_filter(density, look['smooth_m']/h, mode='constant')*spacing**3/h**3
    v, f, _, _ = marching_cubes(density, look['iso'], spacing=(h, h, h))
    v = v+lo
    # Suppress particle-scale pits without changing the recorded material state.
    # Alternating shrink/expand passes preserve the broad torn shape and avoid
    # the systematic volume loss of ordinary Laplacian smoothing.
    if look.get('taubin_iterations', 0):
        import trimesh
        surface = trimesh.Trimesh(v, f, process=False)
        trimesh.smoothing.filter_taubin(surface, lamb=.5, nu=.53,
                                       iterations=look['taubin_iterations'])
        v = surface.vertices.copy()
    if np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() < 0:
        f = f[:, ::-1]      # outward winding (positive enclosed volume) for the subsurface shader
    n = np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], n)
    n = vn/np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    _, idx = cKDTree(points).query(v, k=4)
    anchor = rest[idx].mean(axis=1)
    rng = np.random.default_rng(11)
    relief = np.zeros(len(v))
    for scale, amp in look['relief']:
        dirs = rng.normal(size=(6, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        phase = rng.random(6)*2*np.pi
        relief += amp*np.sin(anchor @ dirs.T*2*np.pi/scale+phase).mean(axis=1)
    v = v+n*relief[:, None]
    if spoon_pose is not None:
        # Gaussian support can cross a thin spoon even when the particles do
        # not. Constrain only the display surface, to the side occupied by
        # its nearest native sample; never conceal a particle intersection.
        R, p = spoon_pose[:3, :3], spoon_pose[:3, 3]
        spoon = cfg['spoon']
        native = (points-p) @ R
        if in_bowl_shell(native, spoon).any():
            raise RuntimeError('cannot constrain a surface while native particles penetrate the spoon')
        local = (v-p) @ R
        source = native[idx[:, 0]]
        u, source_u = bowl_radius(local, spoon), bowl_radius(source, spoon)
        inner = -bowl_depth(spoon, np.minimum(u, 1.))
        source_inner = -bowl_depth(spoon, np.minimum(source_u, 1.))
        above = source[:, 2] >= source_inner
        below = source[:, 2] <= source_inner-spoon['thickness']
        in_outline = u < 1.
        mask = in_outline & above
        local[mask, 2] = np.maximum(local[mask, 2], inner[mask]+.000025)
        mask = in_outline & below
        local[mask, 2] = np.minimum(local[mask, 2], inner[mask]-spoon['thickness']-.000025)
        # Samples beside the rolled edge belong to the outside of the outline.
        mask = in_outline & ~above & ~below
        local[mask, :2] *= (1.002/np.maximum(u[mask], 1e-12))[:, None]
        v = local @ R.T+p
    return v.astype(np.float32), f.astype(np.int32)


def cup_visual(cup, sections=160):
    """Paper cup: printed outer wall, white inner wall, a rolled lip; (name, vertices, faces, st) in the cup frame."""
    import trimesh
    rb, rt, h, w = cup['bottom_radius'], cup['top_radius'], cup['height'], cup['wall']
    th = np.linspace(0., 2*np.pi, sections+1)
    def wall(r0, r1, z0, z1, rows, outward):
        z = np.linspace(z0, z1, rows)
        r = r0+(r1-r0)*(z-z0)/(z1-z0)
        V = np.stack(np.meshgrid(th, z, indexing='xy'), -1)
        P = np.stack([np.repeat(r[:, None], len(th), 1)*np.cos(V[..., 0]), np.repeat(r[:, None], len(th), 1)*np.sin(V[..., 0]), V[..., 1]], -1)
        st = np.stack([V[..., 0]/(2*np.pi), (V[..., 1]-z0)/(z1-z0)], -1)
        F = []
        for i in range(rows-1):
            for j in range(len(th)-1):
                a, b, c, d = i*len(th)+j, i*len(th)+j+1, (i+1)*len(th)+j+1, (i+1)*len(th)+j
                F += [(a, b, c), (a, c, d)] if outward else [(a, c, b), (a, d, c)]
        return P.reshape(-1, 3), np.asarray(F), st.reshape(-1, 2)
    outer = wall(rb, rt, .0015, h, 24, True)
    inner = wall(rb-w+(rt-rb)*cup['floor']/h, rt-w, cup['floor'], h, 24, False)
    lip = trimesh.creation.torus(rt-w/2+.0004, .0011, major_sections=sections, minor_sections=16)
    lip.apply_translation([0, 0, h-.0004])
    base = trimesh.creation.cylinder(radius=rb-.0004, height=.0015, sections=sections)
    base.apply_translation([0, 0, .00075])
    floor = trimesh.creation.cylinder(radius=rb-w, height=.0006, sections=sections)
    floor.apply_translation([0, 0, cup['floor']-.0003])
    return [('outer', *outer), ('inner', *inner), ('lip', lip.vertices, lip.faces, None),
            ('base', base.vertices, base.faces, None), ('floor', floor.vertices, floor.faces, None)]


def cup_texture(path, size=(2048, 512)):
    """A plain printed paper-cup wrap: warm white board, a strawberry band and fine dots (no brand)."""
    from PIL import Image, ImageDraw, ImageFilter
    W, H = size
    img = Image.new('RGB', size, (244, 238, 228))
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(H*.18), W, int(H*.52)], fill=(226, 120, 138))
    d.rectangle([0, int(H*.52), W, int(H*.56)], fill=(250, 246, 240))
    d.rectangle([0, int(H*.56), W, int(H*.585)], fill=(150, 88, 70))
    rng = np.random.default_rng(5)
    for x, y in zip(rng.random(900)*W, H*.2+rng.random(900)*H*.3):
        d.ellipse([x-3, y-3, x+3, y+3], fill=(246, 214, 220))
    for k in range(8):
        cx = (k+.5)*W/8
        d.ellipse([cx-46, H*.66, cx+46, H*.66+92], outline=(214, 120, 135), width=7)
    noise = (rng.random((H, W))*14-7).astype(np.int16)
    a = np.clip(np.asarray(img, np.int16)+noise[..., None], 0, 255).astype(np.uint8)
    Image.fromarray(a).filter(ImageFilter.GaussianBlur(.6)).save(path)


# ---------------------------------------------------------------- USD

def omni_ice_cream(stage, path, look):
    from pxr import Gf, Sdf, UsdShade
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path+'/Shader')
    s.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    s.SetSourceAsset(Sdf.AssetPath('OmniSurface.mdl'), 'mdl')
    s.SetSourceAssetSubIdentifier('OmniSurface', 'mdl')
    f, c3 = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Color3f
    for key, value in look['omni'].items():
        if isinstance(value, list):
            s.CreateInput(key, c3).Set(Gf.Vec3f(*value))
        else:
            s.CreateInput(key, f).Set(float(value))
    m.CreateSurfaceOutput('mdl').ConnectToSource(s.ConnectableAPI(), 'out')
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), 'out')
    return m


def author(out, cfg, rec, frames, fps):
    from pxr import Gf, Usd, UsdGeom, Vt
    from scipy.spatial.transform import Rotation
    from demos.household.courier_bag.export_replay import _material, _mesh, _points, _vertex_normals, _xform_samples
    from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
    from litchisim.assets.workcell import load_board_visual
    path = out/'episode.usdc'
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetTimeCodesPerSecond(fps); stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(frames)-1)
    for name, cam in cfg['render']['cameras'].items():
        camera = UsdGeom.Camera.Define(stage, f'/World/{name}')
        camera.CreateHorizontalApertureAttr(36.); camera.CreateVerticalApertureAttr(20.25)
        camera.CreateFocalLengthAttr(float(cam['focal_length_mm']))
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 30.))
        eye, target = np.asarray(cam['position'], float), np.asarray(cam['target'], float)
        if cam.get('f_stop'):
            # USD lens lengths are tenths of a scene unit (metres here): the aperture focal/fStop must come out in
            # the same units, so a photographic f-number is scaled by 100.
            camera.CreateFStopAttr(float(cam['f_stop'])*100.)
            camera.CreateFocusDistanceAttr(float(np.linalg.norm(np.asarray(cam.get('focus', target))-eye)))
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())

    cup = cfg['cup']
    cup_T = np.eye(4); cup_T[:3, 3] = cup['position']
    tex = out/'cup_wrap.png'
    cup_texture(tex)
    printed = _material(stage, 'CupPrint', textures=dict(albedo=(tex, None, None)), roughness=.55)
    board_white = _material(stage, 'CupInside', color=(.93, .92, .89), roughness=.5)
    cupx = _xform_samples(stage, '/World/Cup', [cup_T], [0])
    for name, v, f, st in cup_visual(cup):
        m = _mesh(stage, f'{cupx.GetPath()}/{name}', f, printed if name == 'outer' else board_white,
                  np.asarray(v), st=st, normals=_vertex_normals(np.asarray(v, float), np.asarray(f)))
    board = load_board_visual(ROOT/'data/runtime/workcell/cutting_board/cutting_board_visual.npz',
                              ROOT/'data/runtime/workcell/cutting_board/cutting_board_texture0.png')
    from PIL import Image
    Image.fromarray(board.texture).save(out/'board.png')
    wood = _material(stage, 'Board', textures=dict(albedo=(out/'board.png', None, None)), roughness=.6)
    board_T = np.eye(4); board_T[:3, 3] = cfg['board']['center']
    bx = _xform_samples(stage, '/World/Board', [board_T], [0])
    _mesh(stage, f'{bx.GetPath()}/mesh', board.faces, wood, board.vertices, st=board.uvs, normals=board.normals)

    steel = _material(stage, 'Steel', color=(.86, .86, .87), roughness=.11, metallic=1.)
    spoon = _xform_samples(stage, '/World/Spoon', rec['spoon'][frames], range(len(frames)))
    for name, m in (('bowl', spoon_bowl_mesh(cfg['spoon'], rings=28, sectors=128)), ('handle', spoon_handle_mesh(cfg['spoon']))):
        _mesh(stage, f'{spoon.GetPath()}/{name}', m.faces, steel, m.vertices, normals=m.vertex_normals)

    kin = DualWaveKinematics(cfg['robot'])
    kin.set_dual_hand_q(rec['left_hand_q'], rec['right_hand_q'])
    white = _material(stage, 'FR3_white', color=(.9, .9, .89), roughness=.33, clearcoat=.25)
    dark = _material(stage, 'FR3_dark', color=(.05, .05, .055), roughness=.45)
    base = _material(stage, 'Carrier', color=(.2, .2, .21), roughness=.4, metallic=.5)
    shell = _material(stage, 'Hand_shell', color=(.8, .81, .82), roughness=.42)
    rubber = _material(stage, 'Hand_rubber', color=(.035, .035, .04), roughness=.7)
    poses = []
    for i in frames:
        kin.set_dual_arm_q(rec['left_q'], rec['right_q'][i])
        row = []
        for part in kin.all_visual_parts:
            p, q = kin.visual_pose(part)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(q).as_matrix(); T[:3, 3] = p
            row.append(T)
        poses.append(row)
    poses = np.asarray(poses)
    for k, part in enumerate(kin.all_visual_parts):
        c = np.asarray(part.vertex_colors[0][:3], float) if len(part.vertex_colors) else np.ones(3)
        if 'elastomer' in part.name or (c[1] > .9 and c[0] < .3):
            mat = rubber
        elif '_sharpa/' in part.name:
            mat = shell if c.mean() > .3 else dark
        elif 'dual_arm_base' in part.name:
            mat = base
        else:
            mat = white if c.mean() > .5 else dark
        name = part.name.replace('robot/', '').replace('/', '_')
        moving = np.ptp(poses[:, k, :3, 3], axis=0).max() > 1e-6
        xf = _xform_samples(stage, f'/World/Robot/{name}', poses[:, k] if moving else poses[:1, k],
                            range(len(frames)) if moving else [0])
        _mesh(stage, f'{xf.GetPath()}/mesh', part.faces, mat, part.vertices)

    ice = omni_ice_cream(stage, '/World/Looks/IceCream', cfg['render']['ice_cream'])
    mesh = None

    voxel_m = replay_voxel_size(rec['particles'], cfg['render']['ice_cream'])

    def surface_at(i):
        return ice_cream_surface(rec['particles'][i], rec['rest'], cfg, rec['spoon'][i], voxel_m=voxel_m)
    # Independent CPU reconstructions; USD writes stay serial and ordered.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, (v, f) in enumerate(pool.map(surface_at, frames)):
            if mesh is None:
                mesh = _mesh(stage, '/World/IceCream', f, ice)
                mesh.CreateDoubleSidedAttr(False)
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), k)
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()), k)
            _points(mesh, v, _vertex_normals(v.astype(float), f), k)
            if k % 24 == 0:
                print(f'surface {k}/{len(frames)} verts {len(v)}', flush=True)
    stage.GetRootLayer().Save()
    return path


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/scoop_ice_cream.yaml')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--render-out', type=Path, help='render directory (default OUT/render)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--render-only', action='store_true', help='replay an existing capture in OUT')
    parser.add_argument('--duration', type=float, help='simulated seconds (default sim.duration)')
    parser.add_argument('--python', type=Path, help='OVRTX worker interpreter')
    parser.add_argument('--camera', default='camera')
    parser.add_argument('--stride', type=int, default=1, help='render every n-th recorded frame')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--write-png', action='store_true', help='keep lossless frames for final encoding')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if not args.render_only:
        cfg = yaml.safe_load(args.config.read_text())
        if args.duration:
            cfg['sim']['duration'] = args.duration
        report = capture(cfg, out, device=args.device)
        print(json.dumps({k: v for k, v in report.items() if k != 'rows'})[:2000], flush=True)
    if args.capture_only:
        return
    cfg = yaml.safe_load((out/'config.yaml').read_text())
    rec = dict(np.load(out/'native_states.npz'))
    frames = list(range(0, len(rec['times']), args.stride))
    source = out/f'episode_s{args.stride}.usdc'
    if not source.exists():
        author(out, cfg, rec, frames, cfg['render']['fps']/args.stride).rename(source)
    from litchisim.render.ovrtx.stage import environment_options, render_usd
    render_usd(source, args.render_out or out/'render', start=0, end=len(frames)-1, fps=cfg['render']['fps']/args.stride,
               resolution=(args.width, args.height), samples=args.samples, camera_name=args.camera,
               device=args.device, python=args.python, denoise=True, write_png=args.write_png, **environment_options(cfg))


if __name__ == '__main__':
    main()
