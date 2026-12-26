"""Target-only, statically condensed elastic pedicel for the harvesting scene.

The low-frequency Euler--Bernoulli beam and the existing abscission junction
act in series at the red-fruit/green-calyx interface. The calyx belongs to the
beam tip. The beam contributes to the endpoint wrench, not just rendering.
Internal rod inertia, direct stem contact and post-release vibration are omitted.
The isolated VBD probe remains the dynamic material experiment.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import warp as wp
import yaml
from scipy.spatial.transform import Rotation

from .flexible_stem import StemMaterial


def beam_compliance(material: StemMaterial) -> np.ndarray:
    """Tip [translation, rotation] per tip [force, moment], beam along +Z."""
    m, c = material, np.zeros((6, 6))
    length, ei = m.length_m, m.ei
    gj = ei / (1 + m.poisson_ratio)
    c[np.diag_indices(6)] = (length**3 / (3 * ei), length**3 / (3 * ei),
                            length / m.ea, length / ei, length / ei, length / gj)
    c[0, 4] = c[4, 0] = length**2 / (2 * ei)
    c[1, 3] = c[3, 1] = -length**2 / (2 * ei)
    return c


def _axis_tensor(axis, transverse, axial):
    return transverse * np.eye(3) + (axial - transverse) * np.outer(axis, axis)


@wp.kernel
def _mesh_bounds(bounds: wp.array2d(dtype=wp.vec3), shape: int,
                 lower: wp.vec3, upper: wp.vec3):
    bounds[shape, 0] = lower
    bounds[shape, 1] = upper


class TargetPedicel:
    visual_name = 'flexible_target_stem'
    calyx_visual_name = 'target_pedicel'
    model_name = 'quasistatic_beam_with_abscission_junction'

    def __init__(self, material, tip_local, axis_local, break_axis_local, attachment):
        self.material = material
        self.tip_local = np.asarray(tip_local, dtype=float)
        axis = np.asarray(axis_local, dtype=float)
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError('target pedicel axis must be finite and nonzero')
        axis /= np.linalg.norm(axis)
        helper = np.eye(3)[np.argmin(np.abs(axis))]
        x = np.cross(helper, axis); x /= np.linalg.norm(x)
        self.frame = Rotation.from_matrix(np.column_stack((x, np.cross(axis, x), axis)))
        self.root_local = self.tip_local - axis * material.length_m
        self.compliance = beam_compliance(material)
        direction = self.frame.inv().apply(break_axis_local)
        direction /= np.linalg.norm(direction)
        cj, dj = np.zeros((6, 6)), np.zeros((6, 6))
        for start, transverse, axial, unit in ((0, 'lateral', 'axial', 'N_m'),
                                               (3, 'bending', 'torsional', 'Nm_rad')):
            kt, ka = (float(attachment[f'{key}_stiffness_{unit}']) for key in (transverse, axial))
            damping_unit = 'N_s_m' if start == 0 else 'Nm_s_rad'
            dt, da = (float(attachment[f'{key}_damping_{damping_unit}']) for key in (transverse, axial))
            if not np.isfinite([kt, ka, dt, da]).all() or min(kt, ka) <= 0 or min(dt, da) < 0:
                raise ValueError('pedicel junction stiffness must be positive and damping nonnegative')
            sl = slice(start, start + 3)
            cj[sl, sl] = _axis_tensor(direction, 1 / kt, 1 / ka)
            dj[sl, sl] = _axis_tensor(direction, dt, da)
        self.stiffness = np.linalg.inv(self.compliance + cj)
        # Low-frequency series combination of Kelvin--Voigt compliances.
        self.damping = self.stiffness @ (cj @ dj @ cj + material.bend_relaxation_s * self.compliance) @ self.stiffness
        self.tip_wrench = np.zeros(6)
        self.branch_position = np.zeros(3)
        self.branch_rotation = Rotation.identity()
        self.deformation = np.zeros(6)
        self.mesh_vertices = None
        self.calyx_start = None
        self.validity_ratio = 0.

    @classmethod
    def from_config(cls, cfg, repository_root):
        settings = cfg.get('flexible_pedicel', {})
        if not settings.get('enabled', False):
            return None
        if settings.get('model') != cls.model_name:
            raise ValueError(f'flexible_pedicel.model must be {cls.model_name}')
        path = Path(settings['material_config'])
        material = StemMaterial(**yaml.safe_load((repository_root / path).read_text()))
        scene, attachment = cfg['scene'], cfg['attachment']
        rotation = Rotation.from_quat(scene['cluster_quaternion_xyzw'])
        tip = rotation.inv().apply(np.asarray(scene['stem_anchor']) - scene['tomato_position'])
        trunk_axis = np.asarray(scene['branch_collision_axis'], dtype=float)
        trunk_axis /= np.linalg.norm(trunk_axis)
        center = np.asarray(scene['branch_collision_center_offset_m'])
        projected_root = center + trunk_axis * np.dot(tip - center, trunk_axis)
        span = tip - projected_root
        # Use the actual target-to-main-stem span, including retargeted assets.
        material = replace(material, length_m=float(np.linalg.norm(span)),
                           radius_m=float(settings.get("radius_m", material.radius_m)))
        result = cls(material, tip, span, rotation.inv().apply(attachment['break_direction_world']), attachment)
        result.rest_relative = rotation.inv() * Rotation.from_quat(attachment['rest_quaternion_xyzw'])
        return result

    def field(self, z, wrench=None):
        """Small-strain beam displacement and section rotation at arc coordinate z."""
        z = np.asarray(z, dtype=float)
        f = self.tip_wrench if wrench is None else np.asarray(wrench)
        length, ei = self.material.length_m, self.material.ei
        a, b = z**2 * (3 * length - z) / (6 * ei), z**2 / (2 * ei)
        c = z * (2 * length - z) / (2 * ei)
        u = np.stack((a * f[0] + b * f[4], a * f[1] - b * f[3], z * f[2] / self.material.ea), axis=-1)
        r = np.stack((-c * f[1] + z * f[3] / ei, c * f[0] + z * f[4] / ei,
                      z * f[5] * (1 + self.material.poisson_ratio) / ei), axis=-1)
        return u, r

    def evaluate(self, *, params, position, quaternion, linear, angular,
                 branch_position, branch_quaternion, parent_motion, detached=False):
        self.branch_position = np.asarray(branch_position)
        self.branch_rotation = Rotation.from_quat(branch_quaternion)
        world_frame = self.branch_rotation * self.frame
        offset = Rotation.from_quat(quaternion).apply(params.local_point)
        point = position + offset
        anchor = self.branch_position + self.branch_rotation.apply(self.tip_local)
        parent_omega = parent_motion.get('parent_angular_velocity', np.zeros(3))
        relative_velocity = (linear + np.cross(angular, offset)
                             - parent_motion.get('anchor_velocity', np.zeros(3))
                             - np.cross(parent_omega, point - anchor))
        rest_world = self.branch_rotation * self.rest_relative
        relative_angle = (Rotation.from_quat(quaternion) * rest_world.inv()).as_rotvec()
        delta = np.r_[world_frame.inv().apply(point - anchor), world_frame.inv().apply(relative_angle)]
        velocity = np.r_[world_frame.inv().apply(relative_velocity), world_frame.inv().apply(angular - parent_omega)]
        self.tip_wrench = np.zeros(6) if detached else self.stiffness @ delta
        wrench = np.zeros(6) if detached else self.tip_wrench + self.damping @ velocity
        self.deformation = self.compliance @ self.tip_wrench
        # Quantify where the small-strain approximation should be questioned.
        self.validity_ratio = max(np.linalg.norm(self.deformation[:2]) / self.material.length_m,
                                  np.linalg.norm(self.deformation[3:]))
        force = -world_frame.apply(wrench[:3])
        moment = -world_frame.apply(wrench[3:])
        torque = np.cross(offset, force) + moment
        axis = np.asarray(params.break_direction_world); axis = axis / np.linalg.norm(axis)
        load = max(0., -float(force @ axis)) / params.break_force_N
        return force.astype(np.float32), torque.astype(np.float32), load, 0.

    def centerline(self):
        z = np.linspace(0, self.material.length_m, self.material.segments + 1)
        u, _ = self.field(z)
        local = self.root_local + self.frame.apply(u + np.column_stack((z * 0, z * 0, z)))
        return self.branch_position + self.branch_rotation.apply(local)

    def vertex_weights(self, vertices):
        p = self.frame.inv().apply(np.asarray(vertices) - self.root_local)
        radial = np.linalg.norm(p[:, :2], axis=1)
        # Local support prevents another fruit's pedicel or the main stem moving.
        outer = .010
        radial_weight = np.clip((outer - radial) / .004, 0., 1.)
        radial_weight = radial_weight**2 * (3 - 2 * radial_weight)
        active = (p[:, 2] > 0) & (p[:, 2] < self.material.length_m + .003)
        return p, radial_weight * active

    def prepare_visual(self, visuals):
        from .backend import _visual_submesh
        if 'branch' not in visuals:
            raise ValueError('flexible pedicel requires the split branch visual asset')
        branch = visuals['branch']
        _, weights = self.vertex_weights(branch.vertices)
        selected = np.any(weights[branch.faces] > 0, axis=1)
        if not selected.any() or selected.all():
            raise ValueError('could not isolate the selected short pedicel visual')
        visuals['branch'] = _visual_submesh(branch, np.flatnonzero(~selected), body_name='branch')
        patch = _visual_submesh(branch, np.flatnonzero(selected), body_name='branch')
        calyx = visuals.pop(self.calyx_visual_name, None)
        if calyx is not None:
            if calyx.body_name != 'branch':
                raise ValueError('fruit calyx must belong to the stem side of the junction')
            self.calyx_start = len(patch.vertices)
            patch = replace(patch,
                vertices=np.concatenate((patch.vertices, calyx.vertices)),
                faces=np.concatenate((patch.faces, calyx.faces + self.calyx_start)),
                normals=np.concatenate((patch.normals, calyx.normals)),
                uvs=np.concatenate((patch.uvs, calyx.uvs)))
        visuals[self.visual_name] = patch
        self.rest_vertices = patch.vertices.copy()
        self.vertex_coordinates, self.weights = self.vertex_weights(self.rest_vertices)
        if self.calyx_start is not None:
            self.weights[self.calyx_start:] = 1.
        self.mesh_vertices = self.rest_vertices.copy()

    def update_visual(self, solver, *, update_native=True):
        z = np.clip(self.vertex_coordinates[:, 2], 0, self.material.length_m)
        if self.calyx_start is not None:
            z[self.calyx_start:] = self.material.length_m
        u, r = self.field(z)
        lateral = self.vertex_coordinates.copy(); lateral[:, 2] = 0
        displacement = u + np.cross(r, lateral)
        if self.calyx_start is not None:
            # The entire calyx rides rigidly on the beam tip. Leaf vertices
            # outside the beam's radial blend must not stay behind or tear.
            start = self.calyx_start
            offset = self.vertex_coordinates[start:] - [0., 0., self.material.length_m]
            displacement[start:] = u[start:] + Rotation.from_rotvec(r[start]).apply(offset) - offset
        self.mesh_vertices = (self.rest_vertices + self.frame.apply(displacement) * self.weights[:, None]).astype(np.float32)
        if not update_native:
            return
        slot = solver._visual_name_to_slot[f'{self.visual_name}_detailed_visual']
        shape = solver._visual_shape_indices[slot]
        source = solver.model.shape_source[shape]
        source.mesh.points.assign(self.mesh_vertices)
        source.mesh.refit()
        wp.launch(_mesh_bounds, dim=1, inputs=[solver.model.bvh_shape_bounds, shape,
                  wp.vec3(*self.mesh_vertices.min(0)), wp.vec3(*self.mesh_vertices.max(0))],
                  device=solver.model.device)

    def metadata(self):
        return {'model': self.model_name, 'material': asdict(self.material),
                'failure_interface': 'calyx_to_fruit', 'calyx_parent': 'stem_tip',
                'root_local_m': self.root_local.tolist(), 'tip_local_m': self.tip_local.tolist(),
                'centerline_frame': 'world', 'deformation_frame': 'beam_local',
                'internal_inertia': False, 'direct_stem_contact': False,
                'material_calibrated': False}

    def signals(self):
        return {'pedicel_centerline_m': self.centerline().astype(np.float32),
                'pedicel_tip_displacement_m': self.deformation[:3].astype(np.float32),
                'pedicel_tip_rotation_rad': self.deformation[3:].astype(np.float32),
                'pedicel_small_strain_ratio': np.asarray([self.validity_ratio], dtype=np.float32)}
