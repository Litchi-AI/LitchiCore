"""Table-mounted fixture carrying the balloon-end hose clamp."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


@dataclass
class StandPart:
    name: str
    mesh: trimesh.Trimesh
    position: np.ndarray
    quaternion: np.ndarray
    color: tuple
    collider: tuple | None = None


class HoseStand:
    """A rigid pedestal, post, crossbar and rubber-lined hose clamp.

    Newton attaches the solid fixture shapes to the same kinematic body that
    carries the hose's terminal fixed joint. The clamp ring is visual geometry;
    its grip is the existing fixed joint rather than frictional clamp contact.
    """

    def __init__(self, end, tangent, *, hose_radius, table_top):
        self.end = np.asarray(end, dtype=float)
        tangent = np.asarray(tangent, dtype=float)
        tangent /= np.linalg.norm(tangent)
        self.table_top = float(table_top)
        self.clamp_center = self.end - 0.0108 * tangent
        identity = np.array([0., 0., 0., 1.])
        clamp_quaternion = Rotation.from_matrix(
            trimesh.geometry.align_vectors([0, 0, 1], tangent)[:3, :3]).as_quat()
        self.parts = []

        def part(name, mesh, position, color, collider=None, quaternion=identity):
            self.parts.append(StandPart('hose_stand/' + name, mesh,
                                       np.asarray(position), quaternion.copy(), color, collider))

        post_xy = self.clamp_center[:2] + [0, 0.115]
        foot_size = np.array([0.110, 0.100, 0.012])
        self.foot_center = np.r_[post_xy, self.table_top + foot_size[2]/2]
        part('base', trimesh.creation.box(extents=foot_size), self.foot_center,
             (0.12, 0.14, 0.17), ('box', foot_size/2))
        foot_top = self.table_top + foot_size[2]
        post_height = float(self.clamp_center[2] - foot_top)
        if post_height <= 0:
            raise ValueError('hose stand clamp must be above its table-mounted base')
        part('post', trimesh.creation.cylinder(radius=0.006, height=post_height, sections=32),
             np.r_[post_xy, foot_top + post_height/2], (0.48, 0.51, 0.55),
             ('cylinder', 0.006, post_height/2))
        bar_size = np.array([0.010, 0.115 - 0.007, 0.010])
        part('crossbar', trimesh.creation.box(extents=bar_size),
             self.clamp_center + [0, 0.007 + bar_size[1]/2, 0],
             (0.48, 0.51, 0.55), ('box', bar_size/2))
        part('clamp', trimesh.creation.annulus(r_min=hose_radius + 0.0008,
                                              r_max=hose_radius + 0.003,
                                              height=0.0036, sections=40),
             self.clamp_center, (0.43, 0.46, 0.50), quaternion=clamp_quaternion)
        part('liner', trimesh.creation.annulus(r_min=hose_radius + 0.0001,
                                              r_max=hose_radius + 0.0008,
                                              height=0.0036, sections=40),
             self.clamp_center, (0.04, 0.04, 0.045), quaternion=clamp_quaternion)
        for i, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            part(f'bolt_{i}', trimesh.creation.cylinder(radius=0.0035, height=0.003, sections=6),
                 np.r_[post_xy + [x*0.042, y*0.035], foot_top + 0.0015],
                 (0.40, 0.42, 0.45))
        self.collision_shapes = []

    def add_colliders(self, builder, body, anchor_transform, config):
        import warp as wp

        inverse = wp.transform_inverse(anchor_transform)
        for part in self.parts:
            if part.collider is None:
                continue
            world = wp.transform(wp.vec3(*part.position), wp.quat(*part.quaternion))
            local = wp.transform_multiply(inverse, world)
            if part.collider[0] == 'box':
                hx, hy, hz = part.collider[1]
                shape = builder.add_shape_box(body=body, xform=local, hx=hx, hy=hy, hz=hz, cfg=config)
            else:
                shape = builder.add_shape_cylinder(body=body, xform=local,
                                                  radius=part.collider[1], half_height=part.collider[2], cfg=config)
            self.collision_shapes.append(shape)

    def register(self, frontend):
        for part in self.parts:
            frontend.add_mesh(part.name, np.asarray(part.mesh.vertices, dtype=np.float32),
                              np.asarray(part.mesh.faces, dtype=np.int32), color=part.color, solid=True)

    def snapshot(self, frontend):
        for part in self.parts:
            frontend.update_pose(part.name, part.position, part.quaternion)

    def verify(self, anchor_pose):
        error = float(np.linalg.norm(np.asarray(anchor_pose[:3]) - self.end))
        foot_bottom = float(self.foot_center[2] - 0.006)
        if error > 1e-6 or abs(foot_bottom - self.table_top) > 1e-8:
            raise AssertionError('hose stand lost its table mount or terminal anchor')
        if len(self.collision_shapes) != 3:
            raise AssertionError('hose stand collision shapes are missing')
        return dict(type='table_mounted_post_and_clamp', anchor_error_m=error,
                    table_top_m=self.table_top, base_bottom_m=foot_bottom,
                    clamp_center_m=self.clamp_center.tolist(),
                    collision_shapes=len(self.collision_shapes), grip='fixed_joint')
