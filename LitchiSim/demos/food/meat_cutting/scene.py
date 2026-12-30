"""Board, knife and solved pork surfaces on the standard demo runner."""

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend import HeadlessFrontend

from .geometry import board_mesh, face_normals
from .materials import meat_atlas, meat_uv, wood_texture
from .physics import MeatWorld


IDENTITY = (0.0, 0.0, 0.0, 1.0)
MEAT_NAMES = ('pork', 'cut_faces')


def validate(cfg):
    sim, meat, knife = cfg['sim'], cfg['meat'], cfg['knife']
    if sim['dt'] <= 0 or sim['substeps'] < 2 or sim['substeps'] % 2 or sim['duration'] <= 0:
        raise ValueError('positive timing and an even substep count are required')
    if cfg['render']['every'] < 1 or sim['iterations'] < 1:
        raise ValueError('positive snapshot cadence and solver iterations are required')
    if not 0 < meat['poisson_ratio'] < .5 or min(meat['size_m']) <= 0 or min(meat['cells']) < 3:
        raise ValueError('invalid meat dimensions, resolution or Poisson ratio')
    if not 0 < meat['slice_thickness_m'] < meat['size_m'][0]/2 or min(
        meat[key] for key in ('density_kg_m3', 'young_pa', 'fat_young_pa', 'particle_radius_m',
                              'cohesion_pa_m', 'fracture_j_m2')) <= 0:
        raise ValueError('positive material parameters and a slice thinner than half the block are required')
    if not 0 < knife['approach_s'] < knife['draw_end_s'] < knife['nudge_end_s'] < knife['retract_end_s']:
        raise ValueError('knife phases must have strictly increasing end times')


def unit(normals):
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


class Scene:
    def __init__(self, world, camera, resolution):
        self.world, self.camera, self.resolution = world, camera, resolution
        cfg = world.cfg['board']
        self.board = board_mesh(cfg['size_m'], cfg['top_m'])
        self.counter = trimesh.creation.box(extents=(1.7, 1.7, .05))
        self.counter.apply_translation([0, 0, cfg['top_m']-.050])

    def surfaces(self):
        mesh = self.world.mesh
        q = self.world.state.particle_q[:len(mesh.points)].numpy()
        broken = self.world.cut_time[:len(mesh.pairs)].numpy() >= 0
        # Render a continuous skin across unbroken, compliant node pairs.
        # Only the capture copy is welded. Newton retains both masses.
        joined = mesh.pairs[~broken]
        q[joined] = q[joined].mean(axis=1)[:, None]
        exterior = q[mesh.exterior]
        normals = np.zeros_like(q)
        area_normals = face_normals(exterior)
        np.add.at(normals, mesh.exterior.ravel(), np.repeat(area_normals, 3, axis=0))
        normals[joined] = normals[joined].sum(axis=1)[:, None]
        interior = q[mesh.interface]
        n = unit(face_normals(interior))
        visible = broken[mesh.face_bonds].all(axis=1)
        interior[~visible] = interior[~visible, :1]
        return ((exterior.reshape(-1, 3), unit(normals)[mesh.exterior].reshape(-1, 3)),
                (interior.reshape(-1, 3), np.repeat(n, 3, axis=0)))

    def register(self, frontend):
        mesh = self.world.mesh
        self.world.arm.register(frontend)
        atlas = meat_atlas()
        dynamic = getattr(frontend, 'update_mesh', None) is not None
        add_soft = frontend.add_deformable_mesh if dynamic else frontend.add_mesh
        surfaces = self.surfaces()
        for name, faces, (points, normals) in zip(MEAT_NAMES, (mesh.exterior, mesh.interface), surfaces):
            add_soft(name, points, np.arange(points.shape[0], dtype=np.int32).reshape(-1, 3),
                solid=True, normals=normals, texcoords=meat_uv(mesh.points, faces), albedo_texture=atlas)

        vertices = np.asarray(self.board.vertices)
        uv = (vertices[:, :2]-vertices[:, :2].min(0)) / np.ptp(vertices[:, :2], axis=0)
        frontend.add_mesh('cutting_board', vertices, self.board.faces, solid=True, texcoords=uv,
                          albedo_texture=wood_texture())
        rigid = (('counter', self.counter, (.095, .118, .113)),
                 ('knife_blade', self.world.blade, (.55, .61, .65)),
                 ('knife_handle', self.world.handle, (.058, .041, .033)),
                 ('knife_rivets', self.world.rivets, (.50, .52, .54)))
        for name, obj, color in rigid:
            frontend.add_mesh(name, obj.vertices, obj.faces, color=color, solid=True)

        metadata = getattr(frontend, 'set_source_metadata', None)
        if metadata:
            for name, rough, metal in (('pork', .44, 0), ('cut_faces', .35, 0), ('cutting_board', .51, 0),
                    ('counter', .60, 0), ('knife_blade', .24, .78), ('knife_handle', .45, 0),
                    ('knife_rivets', .26, .72)):
                metadata(name, {'pbr': {'roughness': rough, 'metallic': metal}})

        if hasattr(frontend, 'add_camera'):
            width, height = self.resolution
            fy = .5*height / np.tan(np.deg2rad(self.camera['vertical_fov_deg'])/2)
            frontend.add_camera('source', width=width, height=height,
                intrinsic_matrix=np.array([[fy, 0, width/2], [0, fy, height/2], [0, 0, 1]]),
                horizontal_aperture=20.955, vertical_aperture=20.955*height/width,
                focal_length=fy*20.955/width, clipping_range_m=(.005, 10))

    def snapshot(self, frontend, time):
        if isinstance(frontend, HeadlessFrontend):
            return
        pose = self.world.state.body_q[:1].numpy()[0]
        self.world.arm.snapshot(frontend, pose[:3])
        for name in ('knife_blade', 'knife_handle', 'knife_rivets'):
            frontend.update_pose(name, pose[:3], pose[3:])
        for name in ('cutting_board', 'counter', *MEAT_NAMES):
            frontend.update_pose(name, (0, 0, 0), IDENTITY)
        update = getattr(frontend, 'update_mesh', None)
        if update:
            for name, (points, normals) in zip(MEAT_NAMES, self.surfaces()):
                update(name, points, normals=normals)
        if hasattr(frontend, 'update_camera_pose'):
            eye = np.asarray(self.camera['position'])
            forward = np.asarray(self.camera['look_target']) - eye
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            rotation = Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward)))
            frontend.update_camera_pose('source', eye, rotation.as_quat())


def build(cfg, *, resolution=(960, 720)):
    validate(cfg)
    world = MeatWorld(cfg)
    scene = Scene(world, cfg['render']['camera'], resolution)
    return DemoSetup(dt=world.dt, duration=cfg['sim']['duration'], every=cfg['render']['every'],
        register=scene.register, step=lambda time, inputs: world.step(), snapshot=scene.snapshot,
        verify=world.verify, runtime_backend=world)
