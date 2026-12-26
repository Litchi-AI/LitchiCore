"""Sequential harvesting in one persistent physics scene and recording.

The authored order starts at the left-arm (+Y) end of the nominal bunch.
All selected fruits have independent bodies from the start; switching targets
changes control/measurement references only, never body poses or velocities.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import json

import numpy as np
from scipy.spatial.transform import Rotation


def target_names(cfg):
    settings = cfg.get('harvest_sequence', {})
    if not settings.get('enabled', False):
        return (cfg['scene']['target_name'],)
    names = settings.get('targets')
    if (not isinstance(names, list) or len(names) < 2
            or any(not isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
            or names[0] != cfg['scene']['target_name']
            or cfg['scene']['support_name'] in names):
        raise ValueError('harvest_sequence.targets must be distinct fruit names, start with scene.target_name, and exclude support_name')
    if cfg['scene'].get('support_mode') != 'stem_and_fruit' or not cfg.get('deposit', {}).get('enabled'):
        raise ValueError('harvest_sequence requires stem_and_fruit support and deposit')
    duration = settings.get('return_s', 2.5)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('harvest_sequence.return_s must be finite and positive')
    retention_limit = float(settings.get('retention_maximum_closure', cfg['task']['support_maximum_closure']))
    if not np.isfinite(retention_limit) or not cfg['task']['support_maximum_closure'] <= retention_limit <= 1.5:
        raise ValueError('harvest_sequence.retention_maximum_closure must be between the initial closure limit and 1.5')
    return tuple(names)


def prepare_fruits(cfg, visuals, root):
    """Separate red fruit bodies, keeping each green calyx on its stem tip."""
    from .backend import _split_target_pedicel_visual
    from .target_pedicel import TargetPedicel

    names = target_names(cfg)
    if len(names) == 1:
        return {}
    if not visuals or 'branch' not in visuals:
        raise ValueError('harvest_sequence requires split fruit and stem visual assets')
    metadata = json.loads((root / cfg['assets']['visual_metadata']).read_text())
    if any(n not in metadata['fruit_names'] for n in names):
        raise ValueError('harvest_sequence contains an unknown fruit')
    extras = {}
    rotation = Rotation.from_quat(cfg['scene']['cluster_quaternion_xyzw'])
    for name in names[1:]:
        offset = np.asarray(metadata['part_centers_relative_to_target_m'][name])
        point = np.asarray(metadata['attachment_local_points_m'][name])
        visual = visuals[f'cluster_{name}']
        body = f'harvest_{name}'
        visuals[f'cluster_{name}'] = replace(visual, body_name=body, local_position=(0., 0., 0.))
        branch, calyx = _split_target_pedicel_visual(visuals['branch'], offset + point)
        visuals['branch'] = branch
        if calyx is not None:
            visuals[f'calyx_{name}'] = calyx
        local_cfg = deepcopy(cfg)
        local_cfg['attachment']['tomato_local_point'] = point.tolist()
        local_cfg['scene']['stem_anchor'] = (
            np.asarray(cfg['scene']['tomato_position']) + rotation.apply(offset + point)).tolist()
        beam = TargetPedicel.from_config(local_cfg, root)
        if beam is not None:
            beam.visual_name = f'flexible_stem_{name}'
            beam.calyx_visual_name = f'calyx_{name}'
            beam.prepare_visual(visuals)
        extras[name] = dict(body=body, offset=offset, point=point, beam=beam)
    return extras


@dataclass
class Fruit:
    name: str
    index: int
    params: object
    anchor_local: np.ndarray
    beam: object
    sensors: tuple
    detached: bool = False


class HarvestSequence:
    def __init__(self, scene, extras):
        self.scene = scene
        self.names = target_names(scene.cfg)
        self.active = 0
        self.placed = np.zeros(len(self.names), dtype=bool)
        self.placed_at = np.full(len(self.names), -1., dtype=float)
        self.fruits = [Fruit(self.names[0], scene.tomato_index, scene.params,
                             scene.anchor_local.copy(), scene.flexible_pedicel, scene.left_sensors)]
        for name, extra in extras.items():
            params = deepcopy(scene.params)
            params = replace(params, local_point=extra['point'].copy())
            anchor = extra['offset'] + extra['point']
            params.anchor[:] = scene.tomato_start + Rotation.from_quat(scene.cluster_quaternion_xyzw).apply(anchor)
            sensors = tuple(scene.solver.contact_sensors[f'{scene.robot.tactile_body_name("left", f)}_{name}_contact']
                            for f in scene.robot.tactile_fingers)
            self.fruits.append(Fruit(name, scene.indices[extra['body']], params, anchor, extra['beam'], sensors))

    @property
    def complete(self):
        return bool(self.placed.all())

    def mark_placed(self, time):
        if not self.scene.detached:
            raise RuntimeError('cannot place an attached fruit')
        self.placed[self.active] = True
        self.placed_at[self.active] = time

    def activate_next(self):
        from .backend import _AttachmentFailureState
        if not self.placed[self.active] or self.active + 1 >= len(self.fruits):
            raise RuntimeError('next harvest requires a placed fruit and a remaining target')
        scene = self.scene
        # After the first removal, give the force controller room to follow the
        # lighter bunch. Contact-force targets and support-loss gates are unchanged.
        scene.task_cfg['support_maximum_closure'] = float(scene.cfg['harvest_sequence'].get(
            'retention_maximum_closure', scene.task_cfg['support_maximum_closure']))
        self.fruits[self.active].detached = scene.detached
        self.active += 1
        fruit = self.fruits[self.active]
        scene.tomato_index, scene.params = fruit.index, fruit.params
        scene.anchor_local = fruit.anchor_local.copy()
        scene.flexible_pedicel, scene.left_sensors = fruit.beam, fruit.sensors
        scene.detached = scene.grasp_confirmed = scene.success_achieved = False
        scene.grasp_hold_steps = scene.retention_steps = 0
        scene.max_harvest_distance = scene.max_attachment_load = 0.
        scene.attachment_force_N = scene.attachment_torque_Nm = 0.
        scene.attachment_raw_load = scene.attachment_load = 0.
        scene.left_grasp_force_ema.fill(0.)
        scene.left_contact_force_N.fill(0.)
        scene.left_target_contact_force_N.fill(0.)
        scene.left_retention = 0.
        scene.robot.left_force_closure = np.zeros(3)
        a = scene.cfg['attachment']
        scene.attachment_failure = _AttachmentFailureState(scene.physics_dt,
            float(a['break_ema_time_constant_s']), float(a['minimum_break_overload_s']))
        scene._drive_cluster()
        scene.refresh()

    def apply_other_attachments(self):
        from .backend import attachment_wrench
        scene = self.scene
        branch, quat = scene.solver.body_pose(scene.branch_index)
        rotation = Rotation.from_quat(quat)
        for i, fruit in enumerate(self.fruits):
            if i == self.active:
                continue
            if fruit.detached:
                scene.solver.set_body_wrench(fruit.index, (0., 0., 0.), (0., 0., 0.))
                continue
            params = fruit.params
            params.anchor[:] = branch + rotation.apply(fruit.anchor_local)
            params.rest_quaternion_xyzw[:] = quat
            params.break_direction_world[:] = rotation.apply(scene.break_axis_local)
            position, quaternion = scene.solver.body_pose(fruit.index)
            linear, angular = scene.solver.body_velocities((fruit.index,))
            motion = scene._parent_motion(params.anchor)
            if fruit.beam is None:
                force, torque, _, _ = attachment_wrench(params, position=position,
                    quaternion_xyzw=quaternion, linear_velocity=linear[0], angular_velocity=angular[0],
                    torsion_enabled=False, **motion)
            else:
                force, torque, _, _ = fruit.beam.evaluate(params=params, position=position,
                    quaternion=quaternion, linear=linear[0], angular=angular[0],
                    branch_position=branch, branch_quaternion=quat, parent_motion=motion)
            scene._react_on_branch(position, force, torque)
            scene.solver.set_body_wrench(fruit.index, force, torque)

    def update_other_visuals(self):
        for i, fruit in enumerate(self.fruits):
            if i != self.active and fruit.beam is not None and fruit.beam.mesh_vertices is not None:
                if fruit.detached:
                    fruit.beam.tip_wrench.fill(0.)
                fruit.beam.update_visual(self.scene.solver, update_native=self.scene.update_newton_visuals)

    def check_placed(self, tableware, box, radius):
        """Previously deposited fruit must still be in the box at completion."""
        for i, fruit in enumerate(self.fruits):
            if self.placed[i]:
                position, _ = self.scene.solver.body_pose(fruit.index)
                velocity, _ = self.scene.solver.body_velocities((fruit.index,))
                if not tableware.inside(position, radius, box) or np.linalg.norm(velocity[0]) >= .08:
                    return False
        return True

    def evidence(self):
        detached = [self.scene.detached if i == self.active else f.detached for i, f in enumerate(self.fruits)]
        return {'harvest_target_index': np.array([self.active], dtype=np.int16),
                'harvest_placed': self.placed.copy(),
                'harvest_detached': np.asarray(detached, dtype=bool),
                'harvest_placed_at_s': self.placed_at.astype(np.float32),
                'harvest_fruit_poses': np.asarray([np.r_[*self.scene.solver.body_pose(f.index)]
                                                for f in self.fruits], dtype=np.float32)}


def deposit_config(cfg, index):
    result = dict(cfg['deposit'])
    settings = cfg.get('harvest_sequence', {})
    if settings.get('enabled', False):
        offsets = np.asarray(settings.get('drop_offsets_xy_m'), dtype=float)
        names = target_names(cfg)
        radius = float(cfg['scene']['tomato_radius_m'])
        available = float(cfg['tableware']['box_width_m']) / 2 - float(cfg['tableware']['wall_thickness_m']) - radius - .001
        if offsets.shape != (len(names), 2) or not np.isfinite(offsets).all() or np.any(np.abs(offsets) >= available):
            raise ValueError('harvest_sequence.drop_offsets_xy_m must give an in-box XY offset for each fruit')
        for i in range(len(names)):
            if any(np.linalg.norm(offsets[i] - offsets[j]) < 2 * radius for j in range(i)):
                raise ValueError('harvest_sequence drop positions must leave space between fruits')
        result['offset_xy_m'] = offsets[index].tolist()
    return result
