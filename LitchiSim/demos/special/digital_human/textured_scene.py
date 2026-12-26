"""Textured, clothed human using external reference motions in Newton."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend.headless import HeadlessFrontend
from .physics import ArticulatedHuman
from .rigged import RiggedHuman, ClipBehavior


def build_textured(cfg, config_path=None):
    from .scene import camera_pose
    path = Path(cfg['assets']['character_pack']).expanduser()
    if not path.is_absolute():
        repository = Path(__file__).resolve().parents[3]
        candidates = [repository/path]
        if config_path is not None:
            candidates.insert(0, Path(config_path).resolve().parent/path)
        path = next((candidate for candidate in candidates if candidate.is_file()), repository/path)
    human = RiggedHuman(path)
    sim = cfg.get('sim', {})
    dt, duration = float(sim.get('dt', 1/60)), float(sim.get('duration', 11.))
    fps = float(cfg.get('render', {}).get('fps', 30.))
    if not all(np.isfinite(v) and v > 0 for v in (dt, duration, fps)):
        raise ValueError('dt, duration and FPS must be positive and finite')
    every = round(1/(dt*fps))
    if every < 1 or not np.isclose(every*dt*fps, 1.):
        raise ValueError('render.fps must divide simulation rate')
    behavior = ClipBehavior(human, cfg.get('task', {}).get('distance', 2.8))
    box_cfg = cfg.get('task', {}).get('box', {})
    physics = ArticulatedHuman(human, behavior, device=cfg.get('device', 'cuda:0'),
                               dt=dt, substeps=sim.get('substeps', 8),
                               assistance=float(cfg.get('control', {}).get('pelvis_assistance', 1.)),
                               execution=sim.get('execution', 'auto'),
                               solver_options=sim.get('solver'),
                               box=box_cfg if box_cfg.get('enabled', False) else None)
    floor = trimesh.creation.box(extents=(2000., 2000., .08))
    floor.apply_translation((0., 0., -.045))
    starts = np.r_[0, human.part_ends[:-1]]
    parts = [(str(name), slice(int(start), int(end))) for name, start, end in
             zip(human.part_names, starts, human.part_ends)]
    identity = np.array((0., 0., 0., 1.))
    box_meshes = []
    if physics.box_body is not None:
        box_meshes.append(('cardboard_box', trimesh.creation.box(extents=physics.box_size), (.48,.27,.12)))
        # Tape is visual geometry attached to the same simulated rigid pose.
        for axis, dimensions in enumerate(((.09,.554,.854),(.554,.09,.854))):
            box_meshes.append((f'packing_tape_{axis}', trimesh.creation.box(extents=dimensions), (.63,.49,.29)))

    def register(fe):
        if isinstance(fe, HeadlessFrontend):
            return
        vertices, normals = physics.surface()
        for part_index, (name, indices) in enumerate(parts):
            v = vertices[indices]
            fe.add_deformable_mesh(name, v, np.arange(len(v)).reshape(-1, 3),
                normals=normals[indices], texcoords=human.texcoords[indices],
                albedo_texture=human.part_texture(part_index), solid=True)
            fe.set_source_metadata(name, {'role':'human', 'dynamic':True,
                'model_type':human.model_type, 'model_sha256':human.sha256,
                'pbr':{'roughness':.68 if 'skin' in name else .85}})
        fe.add_mesh('studio_floor', np.asarray(floor.vertices, np.float32),
                    np.asarray(floor.faces, np.int32), color=(.035, .045, .06), solid=True)
        fe.set_source_metadata('studio_floor', {'pbr':{'roughness':.45}})
        for name, mesh, color in box_meshes:
            fe.add_mesh(name, np.asarray(mesh.vertices,np.float32), np.asarray(mesh.faces,np.int32), color=color, solid=True)
            fe.set_source_metadata(name, {'role':'object','dynamic':True,'pbr':{'roughness':.85}})
        fe.set_sequence_metadata({'pelvis_assistance':physics.assistance,
            'unassisted_balance':False, 'motion_source':'NVIDIA People reference clips'})
        fe.add_scalar('human/phase')
        fe.add_scalar('human/root_tracking_error')
        width, height, aperture, lens = 1280, 720, 36., 40.
        focal = lens*width/aperture
        fe.add_camera('source', width=width, height=height,
            intrinsic_matrix=np.array(((focal, 0, width/2), (0, focal, height/2), (0, 0, 1))),
            horizontal_aperture=aperture, vertical_aperture=aperture*height/width,
            focal_length=lens, clipping_range_m=(.05, 5000.), pose_convention='opengl')

    def snapshot(fe, t):
        if isinstance(fe, HeadlessFrontend):
            return
        poses = physics.poses()
        vertices, normals = physics.surface()
        physics.sync_metrics()
        for name, indices in parts:
            fe.update_mesh(name, vertices[indices], normals=normals[indices])
            fe.update_pose(name, np.zeros(3), identity)
        fe.update_pose('studio_floor', np.zeros(3), identity)
        if box_meshes:
            pose = physics.box_pose()
            for name, _, _ in box_meshes:
                fe.update_pose(name, pose[:3], pose[3:])
        target = np.array((0., poses[0, 1], .86))
        offset = np.array((2.5, -4.1, 1.15))
        if box_meshes:
            target[:2] = (target[:2]+physics.box_pose()[:2])*.5
            target[2] = .75
            offset = np.array((5.5, -3.5, 2.2))
        position, quat = camera_pose(target+offset, target)
        fe.update_camera_pose('source', position, quat)
        fe.update_scalar('human/phase', float(('stand','walk','turn','wave','stand_finished').index(behavior.phase(t))))
        fe.update_scalar('human/root_tracking_error', physics.max_root_error)

    return DemoSetup(dt=dt, duration=duration, every=every,
        step=lambda t, inputs:physics.step(t), register=register,
        snapshot=snapshot, verify=physics.verify, runtime_backend=physics)
