"""A human-shaped Newton demo: walk to a marker, turn, then wave."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend.headless import HeadlessFrontend
from .model import HumanModel
from .control import Behavior
from .physics import ArticulatedHuman


def camera_pose(position, target):
    position, target = np.asarray(position, float), np.asarray(target, float)
    back = position-target
    back /= np.linalg.norm(back)
    right = np.cross((0., 0., 1.), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return position, Rotation.from_matrix(np.column_stack((right, up, back))).as_quat()


def build(cfg, config_path=None):
    if cfg.get('assets', {}).get('character_pack'):
        from .textured_scene import build_textured
        return build_textured(cfg, config_path)
    sim = cfg.get('sim', {})
    dt, duration = float(sim.get('dt', 1/60)), float(sim.get('duration', 9.))
    fps = float(cfg.get('render', {}).get('fps', 30.))
    if not all(np.isfinite(v) and v > 0 for v in (dt, duration, fps)):
        raise ValueError('dt, duration and render.fps must be positive and finite')
    every = round(1/(dt*fps))
    if every < 1 or not np.isclose(every*dt*fps, 1.):
        raise ValueError('render.fps must divide the simulation frame rate')
    model_path = cfg.get('assets', {}).get('model') or os.environ.get('LITCHISIM_SMPL_MODEL')
    if not model_path:
        raise ValueError('set assets.model or LITCHISIM_SMPL_MODEL to a licensed SMPL/SMPL-H NPZ')
    path = Path(model_path).expanduser()
    if not path.is_absolute():
        path = (Path(config_path).resolve().parent if config_path else Path.cwd()) / path
    human = HumanModel(path, cfg.get('human', {}).get('betas', []))
    behavior = Behavior(human, cfg.get('task', {}).get('distance', 1.6))
    physics = ArticulatedHuman(
        human, behavior, device=cfg.get('device', 'cuda:0'), dt=dt,
        substeps=sim.get('substeps', 8),
        execution=sim.get('execution', 'auto'),
        solver_options=sim.get('solver'),
        assistance=float(cfg.get('control', {}).get('pelvis_assistance', 1.)))

    static = []
    def box(name, size, center, color):
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(center)
        static.append((name, mesh, color))
    box('floor', (8., 8., .08), (0., 0., -.045), (.35, .39, .40))
    box('walkway', (1.1, 3.6, .008), (0., -.1, -.001), (.22, .28, .30))
    for i in range(11):
        box(f'path_{i}', (.018, .08, .009), (.48, .95-i*.22, .003), (.33, .65, .65))
    goal_y = behavior.start_y-behavior.distance
    ring = trimesh.creation.annulus(r_min=.27, r_max=.3, height=.008, sections=64)
    ring.apply_translation((0., goal_y, .006))
    static.append(('goal', ring, (.24, .65, .53)))
    box('goal_tick', (.06, .12, .012), (.38, goal_y, .005), (.24, .65, .53))

    eyes = []
    head = human.rest[human.weights[:, 15] > .5]
    top, front = head[:, 2].max(), head[:, 1].min()
    for side in (-1, 1):
        center = np.array((human.joints[15, 0]+side*.03, front+.018, top-.112))
        for part, scale, shift, color in (
            ('white', (.011, .007, .006), 0., (.65, .61, .55)),
            ('iris', (.004, .003, .004), -.005, (.035, .025, .018)),
        ):
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.)
            mesh.vertices *= np.asarray(scale)
            mesh.vertices += center+np.array((0., shift, 0.))-human.joints[15]
            eyes.append((f'eye_{side}_{part}', mesh, color))

    render = cfg.get('render', {})
    camera = render.get('camera', {})
    position, orientation = camera_pose(camera.get('position', (2.6, -4.5, 2.05)),
                                        camera.get('look_target', (0., -.1, .9)))
    width, height = 960, 540
    aperture, lens = 36., 40.
    focal = lens*width/aperture

    def register(fe):
        if isinstance(fe, HeadlessFrontend):
            return
        fe.add_deformable_mesh('human', physics.surface()[0], human.faces,
                               vertex_colors=human.colors, solid=True)
        fe.set_source_metadata('human', {'role': 'human', 'dynamic': True,
            'model_type': 'SMPL-H' if human.count == 52 else 'SMPL',
            'model_sha256': human.sha256, 'pbr': {'roughness': .8}})
        fe.set_sequence_metadata({'pelvis_assistance': physics.assistance,
                                  'unassisted_balance': False, 'physical_fingers': False})
        for name, mesh, color in static+eyes:
            fe.add_mesh(name, np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32),
                        color=color, solid=True)
        for name in ('human/phase', 'human/pelvis_height', 'human/root_tracking_error'):
            fe.add_scalar(name)
        fe.add_camera('source', width=width, height=height,
                      intrinsic_matrix=np.array(((focal, 0, width/2), (0, focal, height/2), (0, 0, 1))),
                      horizontal_aperture=aperture, vertical_aperture=aperture*height/width,
                      focal_length=lens, clipping_range_m=(.05, 50.), pose_convention='opengl')

    def snapshot(fe, t):
        if isinstance(fe, HeadlessFrontend):
            return
        poses = physics.poses()
        vertices = physics.surface()[0]
        physics.sync_metrics()
        fe.update_mesh('human', vertices)
        # The surface and stage meshes contain world-space vertices; OVRTX
        # still requires explicit object transforms on the first frame.
        for name in ['human']+[item[0] for item in static]:
            fe.update_pose(name, np.zeros(3), np.array((0., 0., 0., 1.)))
        for name, _, _ in eyes:
            fe.update_pose(name, poses[15, :3], poses[15, 3:])
        fe.update_camera_pose('source', position, orientation)
        phase = ('stand', 'walk', 'turn', 'wave', 'stand_finished').index(behavior.phase(t))
        fe.update_scalar('human/phase', float(phase))
        fe.update_scalar('human/pelvis_height', float(poses[0, 2]))
        fe.update_scalar('human/root_tracking_error', physics.max_root_error)

    return DemoSetup(dt=dt, duration=duration, every=every,
                     step=lambda t, inputs: physics.step(t), register=register,
                     snapshot=snapshot, verify=physics.verify, runtime_backend=physics)
