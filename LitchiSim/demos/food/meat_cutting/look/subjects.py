"""The recorded action: loin, board, knife and arm replayed at the solved positions, dressed in close-up finishes."""

from types import SimpleNamespace

import numpy as np
from pxr import UsdGeom
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.panda import EE_LINK
from litchisim.render.ovrtx.film import matrix, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased, lathe, rounded_box, unit

from ..geometry import (BLADE_BEVEL, HANDLE_CENTER, HANDLE_RADIUS, board_mesh, face_normals, knife_meshes, make_meat)
from ..robot import KnifeGrip
from . import textures
from .station import turn

CREASE = 50.        # the loin's cut ends stay crisp while its sides stay round


def smoothing(points, flat):
    """Matrix (corners, faces) that sums the faces around each corner which bend by less than ``CREASE``."""
    corner = np.arange(points.size)
    member = csr_matrix((np.ones(points.size), (corner, points.ravel())))
    pairs = (member @ member.T).tocoo()
    here, other = pairs.row, pairs.col//3
    near = (flat[here//3]*flat[other]).sum(1) > np.cos(np.radians(CREASE))
    return csr_matrix((np.ones(near.sum()), (here[near], other[near])), shape=(points.size, len(flat)))


class Loin:
    """Exterior and opened slicing faces as one closed surface on the recorded nodes."""

    def __init__(self, cfg, record):
        self.mesh = mesh = make_meat(cfg['meat'], cfg['board']['top_m'])
        if not (np.array_equal(mesh.points, record['rest_m']) and np.array_equal(mesh.pairs, record['seam_pairs'])):
            raise ValueError('the record does not belong to this configuration')
        self.record = record
        self.faces = np.concatenate([mesh.exterior, mesh.interface])
        self.bond = np.full(len(mesh.points), -1)
        self.bond[mesh.pairs] = np.arange(len(mesh.pairs))[:, None]
        flat = unit(face_normals(mesh.points[self.faces].astype(float)))
        self.apart = smoothing(self.faces, flat)
        merged = np.arange(len(mesh.points))
        merged[mesh.pairs[:, 1]] = mesh.pairs[:, 0]
        self.joined = smoothing(np.concatenate([merged[mesh.exterior], mesh.interface]), flat)

    def surface(self, frame):
        """Corner positions and normals (faces, 3, 3). Slicing faces stay collapsed until their bonds have failed."""
        cut = self.record['cut_time_s']
        failed = (cut >= 0) & (cut <= self.record['times_s'][frame]+1e-6)
        corners = self.record['points_m'][frame][self.faces].astype(float)
        area = face_normals(corners)
        opened = (self.bond[self.faces] >= 0) & failed[self.bond[self.faces]]
        normals = np.where(opened.reshape(-1, 1), self.apart @ area, self.joined @ area)
        inside = slice(len(self.mesh.exterior), None)
        closed = ~failed[self.mesh.face_bonds].all(axis=1)
        corners[inside][closed] = corners[inside][closed][:, :1]
        return corners, unit(normals).reshape(corners.shape)


def add_loin(scene, maps, cfg, record, order):
    loin = Loin(cfg, record)
    pictures, skin, cut = textures.pork_maps(maps, loin.mesh, cfg['meat']['cells'], cfg['meat']['size_m'][2])
    scene.look('pork', **pictures, specular=1., specular_reflection_ior=1.42, enable_diffuse_transmission=True,
               subsurface_weight=.32, subsurface_scale=.0035, subsurface_scattering_color=(.92, .62, .54),
               subsurface_transmission_color=(1., .62, .50))
    corners, normals = loin.surface(order[0])
    mesh = write_mesh(scene.stage, '/World/Loin', corners.reshape(-1, 3), np.arange(corners.size//3).reshape(-1, 3),
                      normals, np.concatenate([skin, cut]), scene.finishes['pork'][0])
    for time, frame in enumerate(order):
        corners, normals = loin.surface(frame)
        set_points(mesh, corners.reshape(-1, 3), normals, time)


def add_board(scene, maps, cfg):
    size, top = cfg['board']['size_m'], cfg['board']['top_m']
    pictures, atlas = textures.board_maps(maps, size, top)
    scene.look('board', **pictures, specular=.55)
    hull = board_mesh(size, top)
    part = creased(hull.vertices, hull.faces, 30.)
    corners = part.v[part.f]
    names = atlas.surface_of(face_normals(corners))
    write_mesh(scene.stage, '/World/Board', part.v, part.f, part.n, atlas.uv(corners, names), scene.finishes['board'][0])


def moving(scene, name, poses):
    """Define a frame that follows 4x4 ``poses``, one per stage frame, and return its path."""
    path = f'/World/Action/{name}'
    transform = UsdGeom.Xform.Define(scene.stage, path).AddTransformOp()
    for time, pose in enumerate(poses):
        transform.Set(matrix(pose), time)
    return path


def add_knife(scene, maps, record, order):
    blade, handle, rivets = knife_meshes()
    (_, back, _), (_, tip, spine) = blade.bounds
    scene.look('blade', **textures.blade_maps(maps, tip-back, spine, BLADE_BEVEL), specular=1., metalness=1.,
               specular_reflection_anisotropy=.6, specular_reflection_anisotropy_rotation=.25)      # rough across the grind
    scene.look('handle', **textures.handle_maps(maps), specular=.6)
    scene.look('rivet', (.62, .61, .59), .22, 1., metalness=1.)
    poses = np.tile(np.eye(4), (len(order), 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(record['knife_poses'][order, 3:]).as_matrix()
    poses[:, :3, 3] = record['knife_poses'][order, :3]
    path = moving(scene, 'knife', poses)

    part = creased(blade.vertices, blade.faces, 5.)
    scene.add('blade', part._replace(uv=(part.v[:, 1:]-(back, 0))/(tip-back, spine)), parent=path)
    # The same capsule as the simulated handle, turned so that the wood grain follows it.
    half, a = (np.ptp(handle.vertices[:, 1])-2*HANDLE_RADIUS)/2, np.linspace(0, np.pi/2, 12)
    end = np.c_[np.cos(a), np.sin(a)]*HANDLE_RADIUS
    part = lathe(np.r_[(end*(1, -1)-(0, half))[::-1], end+(0, half)], 64)
    part = part._replace(uv=part.uv/part.uv.max(0)).moved(HANDLE_CENTER, turn(x=90))
    scene.add('handle', part, parent=path)
    scene.add('rivet', creased(rivets.vertices, rivets.faces, 40.), parent=path)


def add_arm(scene, maps, cfg, record, order):
    """The Panda's own covers, split by the tone of its CAD colours, and the pads that hold the handle."""
    scene.look('shell', **textures.shell_maps(maps), specular=.6, tile=.3)
    scene.look('trim', (.23, .235, .24), .42)
    scene.look('joint', (.030, .031, .033), .40, .5)
    scene.look('pad', (.026, .027, .029), .58, .45)
    arm = KnifeGrip(cfg)
    arm.register(SimpleNamespace(add_mesh=lambda *args, **options: None))
    rows = [arm.urdf.fk(q, arm.opening, arm.base) for q in record['panda_q_rad'][order]]
    for _, link, v, f, colors in arm.meshes:
        path = moving(scene, link, [row[link] for row in rows])
        tone = np.asarray(colors)[f].mean((1, 2))
        for finish, pick in (('joint', tone < .3), ('trim', (tone >= .3) & (tone < .75)), ('shell', tone >= .75)):
            if pick.any():
                scene.add(finish, creased(v, f[pick], 38.), parent=path)
    path = moving(scene, 'grip', [row[EE_LINK] for row in rows])
    offset = HANDLE_RADIUS+arm.pad_thickness/2
    scene.add('pad', *(rounded_box((.064, arm.pad_thickness, .018), (0, s*offset, 0), .0012, 3) for s in (-1, 1)),
              parent=path)


def add(scene, maps, cfg, record, order):
    """Everything solved, replayed at the record frames ``order``."""
    add_board(scene, maps, cfg)
    add_loin(scene, maps, cfg, record, order)
    add_knife(scene, maps, record, order)
    add_arm(scene, maps, cfg, record, order)
