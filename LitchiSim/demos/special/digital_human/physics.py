"""Newton articulated body with explicit six-axis pelvis assistance.

Every coordinate is integrated by SolverMuJoCo. The pelvis actuators represent
an external support; this demo does not claim unassisted bipedal balance.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
import newton
import warp as wp

from .model import BODY_NAMES, SMPL_TO_WORLD


def _numbers(values):
    return ' '.join(f'{x:.9g}' for x in values)


def coordinate_order(builder):
    """Map canonical SMPL-order coordinates to importer tree-order storage."""
    labels = [label.rsplit('/', 1)[-1] for label in builder.body_label]
    indices = np.asarray([labels.index(name) for name in BODY_NAMES])
    starts = {child: start for child, start in zip(builder.joint_child, builder.joint_q_start)}
    order = list(range(starts[int(indices[0])], starts[int(indices[0])]+6))
    for index in indices[1:]:
        order.extend(range(starts[int(index)], starts[int(index)]+3))
    if sorted(order) != list(range(69)):
        raise RuntimeError('human joints do not cover the expected 69 coordinates')
    return indices, np.asarray(order)


def build_mjcf(human, root):
    xml = ET.Element('mujoco', model='smpl_assisted_human')
    ET.SubElement(xml, 'compiler', angle='radian', inertiafromgeom='true')
    ET.SubElement(xml, 'option', timestep='.002', gravity='0 0 -9.81')
    world = ET.SubElement(xml, 'worldbody')
    elements = []
    for i, name in enumerate(BODY_NAMES):
        p = int(human.parents[i])
        element = ET.SubElement(world if i == 0 else elements[p], 'body',
                                name=name, pos=_numbers(root if i == 0 else human.joints[i]-human.joints[p]))
        elements.append(element)
        if i == 0:
            for axis, vector in zip('xyz', np.eye(3)):
                ET.SubElement(element, 'joint', name=f'root_t{axis}', type='slide',
                              axis=_numbers(vector), limited='false', damping='0', armature='.1')
            for axis, vector in zip('xyz', np.eye(3)):
                ET.SubElement(element, 'joint', name=f'root_r{axis}', type='hinge',
                              axis=_numbers(vector), limited='false', damping='0', armature='.1')
        else:
            for axis, vector in zip('xyz', SMPL_TO_WORLD.T):
                lo, hi = (-2.8, 2.8)
                if i in (4, 5) and axis == 'x': lo, hi = (-.12, 2.7)
                ET.SubElement(element, 'joint', name=f'{name}_{axis}', type='hinge',
                              axis=_numbers(vector), range=_numbers((lo, hi)),
                              damping='.3', armature='.035')
        children = [j for j in range(i+1, 22) if human.parents[j] == i]
        radius = .045
        if i in (0, 3, 6, 9): radius = .10
        if i in (1, 2): radius = .065
        if i in (4, 5): radius = .048
        if i in (12, 13, 14): radius = .04
        mass = {0:9., 1:6., 2:6., 3:4., 4:3.5, 5:3.5, 6:4., 9:9., 15:4.5,
                16:2., 17:2., 18:1.4, 19:1.4, 20:.5, 21:.5}.get(i, .7)
        common = dict(name=name+'_collision', mass=str(mass), friction='.9 .01 .001',
                      contype='1', conaffinity='1', rgba='.5 .5 .5 1')
        if i == 15:
            ET.SubElement(element, 'geom', type='ellipsoid', pos='0 0 .075', size='.08 .09 .115', **common)
        elif i in (7, 8):
            ET.SubElement(element, 'geom', type='box', pos='0 -.045 -.035', size='.043 .105 .028', **common)
        elif children:
            # The longest child gives the body segment; branch collisions are
            # deliberately coarse and self collision is disabled for this demo.
            child = max(children, key=lambda j: np.linalg.norm(human.joints[j]-human.joints[i]))
            delta = human.joints[child]-human.joints[i]
            ET.SubElement(element, 'geom', type='capsule', fromto=_numbers(np.r_[delta*.14, delta*.86]),
                          size=str(radius), **common)
        else:
            ET.SubElement(element, 'geom', type='sphere', size=str(radius), **common)
    return ET.tostring(xml, encoding='unicode')


class ArticulatedHuman:
    def __init__(self, human, behavior, *, device='cuda:0', dt=1/60, substeps=8, assistance=1., box=None,
                 execution='auto', solver_options=None):
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.human = human
        self.behavior = behavior
        self.box_body = None
        self.box_size = np.asarray((.55, .55, .85), dtype=float)
        self.max_box_contacts = 0
        options = dict(solver_options or {})
        supported = {'solver', 'iterations', 'ls_iterations', 'njmax', 'nconmax',
                     'jacobian', 'tolerance', 'ls_tolerance'}
        if options.keys()-supported:
            raise ValueError(f'unknown sim.solver options: {sorted(options.keys()-supported)}')
        self.solver_options = dict(solver='newton', iterations=30, ls_iterations=10, njmax=256, nconmax=128)
        self.solver_options.update(options)
        if execution not in ('auto', 'gpu', 'reference'):
            raise ValueError('sim.execution must be auto, gpu or reference')
        cuda = wp.get_device(device).is_cuda
        if execution == 'gpu' and not cuda:
            raise ValueError('sim.execution=gpu requires a CUDA device')
        if (not np.isfinite(self.dt) or self.dt <= 0 or self.substeps < 1
                or not np.isfinite(assistance) or not 0 <= assistance <= 1):
            raise ValueError('invalid integration or assistance parameters')
        with wp.ScopedDevice(device):
            builder = newton.ModelBuilder()
            newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(build_mjcf(human, (0., behavior.start_y, behavior.height)),
                             enable_self_collisions=False, convert_3d_hinge_to_ball_joints=False)
            builder.add_ground_plane()
            if len(builder.joint_q) != 69 or builder.body_count != 22:
                raise RuntimeError('unexpected imported human articulation layout')
            # Root translations are relative to the MJCF pelvis rest transform.
            self.origin = np.array((0., behavior.start_y, behavior.height), dtype=np.float32)
            self.indices, self.coordinate_order = coordinate_order(builder)
            self.target = self.reference(0.)
            builder.joint_q[:] = self.target.tolist()
            for d in range(len(builder.joint_target_ke)):
                builder.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
                builder.joint_target_ke[d] = (30000.*assistance if d < 3 else
                                              3500.*assistance if d < 6 else 600.)
                builder.joint_target_kd[d] = (2500.*assistance if d < 3 else
                                              250.*assistance if d < 6 else 40.)
                builder.joint_effort_limit[d] = 10000. if d < 6 else 180.
            if box:
                center = np.asarray(box.get('center', (0., -.15, .435)), dtype=float)
                mass = float(box.get('mass', 2.))
                if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(mass) or mass <= 0:
                    raise ValueError('box center must be finite xyz and mass must be positive')
                inertia = mass/12.*np.array((self.box_size[1]**2+self.box_size[2]**2,
                                            self.box_size[0]**2+self.box_size[2]**2,
                                            self.box_size[0]**2+self.box_size[1]**2))
                self.box_body = builder.add_body(xform=wp.transform(center, wp.quat_identity()),
                    mass=mass, inertia=wp.mat33(np.diag(inertia)), lock_inertia=True, label='contact_box')
                builder.add_shape_box(self.box_body, hx=self.box_size[0]/2,
                    hy=self.box_size[1]/2, hz=self.box_size[2]/2,
                    cfg=builder.ShapeConfig(density=0., mu=.45), label='contact_box_shape')
            self.model = builder.finalize()
            self.state = self.model.state()
            self.next_state = self.model.state()
            self.control = self.model.control()
            self.control_buffer = self.control.joint_target_q.numpy()
            self._write_control()
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
            self.solver = newton.solvers.SolverMuJoCo(
                self.model, integrator='implicitfast', use_mujoco_contacts=True, **self.solver_options)
            self.contacts = newton.CollisionPipeline(
                self.model, rigid_contact_max=self.solver.get_max_contact_count()).contacts()
            self.observables = self.solver.observables(
                contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F})
        self.assistance = float(assistance)
        self.elapsed = 0.
        self.max_root_error = 0.
        self.max_joint_error = 0.
        self.min_pelvis_height = float('inf')
        self.start_position = self.poses()[0, :3].copy()
        self.box_start = self.box_pose()[:3].copy() if self.box_body is not None else None
        self.shape_bodies = self.model.shape_body.numpy()
        self.max_contact_count = 0
        self.graph = None
        self.device = device
        self.device_runtime = None
        if cuda and execution != 'reference':
            from .device import DeviceHuman
            self.device_runtime = DeviceHuman(self)
            self.device_runtime.prepare()

    def _write_control(self):
        self.control_buffer.fill(0.)
        self.control_buffer[:69] = self.target
        self.control.joint_target_q.assign(self.control_buffer)

    def box_pose(self):
        if self.box_body is None:
            raise ValueError('this episode has no contact box')
        return self.state.body_q.numpy()[self.box_body]

    def reference(self, t):
        canonical = self.behavior.sample(t)
        canonical[:3] -= self.origin
        native = np.empty_like(canonical)
        native[self.coordinate_order] = canonical
        return native

    def _integrate(self):
        for substep in range(self.substeps):
            self.state.clear_forces()
            self.solver.step(self.state, self.next_state, self.control, self.contacts, self.dt/self.substeps,
                             observables=self.observables if substep == self.substeps-1 else None)
            self.state, self.next_state = self.next_state, self.state

    def step(self, t):
        if self.device_runtime is not None:
            if not np.isclose(t, self.elapsed, rtol=0., atol=1e-7):
                raise ValueError('GPU human steps require contiguous simulation time')
            self.device_runtime.step()
            self.elapsed += self.dt
            return
        self.target = self.reference(t+self.dt)
        self._write_control()
        # Capture only integration; the policy writes persistent target buffers.
        with wp.ScopedDevice(self.device):
            if self.graph is None:
                self._integrate()
                if self.substeps % 2 == 0 and wp.get_device().is_cuda:
                    with wp.ScopedCapture() as capture:
                        self._integrate()
                    self.graph = capture.graph
            else:
                wp.capture_launch(self.graph)
        self.elapsed = t+self.dt
        q = self.state.joint_q.numpy()[:69]
        if not np.isfinite(q).all():
            raise RuntimeError('nonfinite human physics state')
        self.max_root_error = max(self.max_root_error, float(np.linalg.norm(q[:3]-self.target[:3])))
        self.max_joint_error = max(self.max_joint_error, float(np.abs(q[6:]-self.target[6:]).max()))
        self.min_pelvis_height = min(self.min_pelvis_height, float(self.poses()[0, 2]))
        count = int(np.asarray(self.contacts.rigid_contact_count.numpy()).reshape(-1)[0])
        self.max_contact_count = max(self.max_contact_count, count)
        if self.box_body is not None and count:
            shape0 = self.contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = self.contacts.rigid_contact_shape1.numpy()[:count]
            body0 = np.where(shape0 >= 0, self.shape_bodies[np.maximum(shape0, 0)], -1)
            body1 = np.where(shape1 >= 0, self.shape_bodies[np.maximum(shape1, 0)], -1)
            human_box = ((body0 == self.box_body) & np.isin(body1, self.indices)
                         | (body1 == self.box_body) & np.isin(body0, self.indices))
            self.max_box_contacts = max(self.max_box_contacts, int(human_box.sum()))

    def poses(self):
        return self.state.body_q.numpy()[self.indices]

    def surface(self):
        """NumPy snapshot adapter; skinning itself stays on the selected device."""
        if self.device_runtime is not None:
            points, normals = self.device_runtime.skin.update(self.state.body_q)
            return points.numpy(), None if normals is None else normals.numpy()
        if hasattr(self.human, 'surface'):
            return self.human.surface(self.poses())
        return self.human.vertices(self.poses()), None

    def sync_metrics(self):
        """Read only at presentation or final verification boundaries."""
        if self.device_runtime is not None and self.elapsed > 0:
            values, maxima = self.device_runtime.statistics()
            self.max_root_error, self.max_joint_error, self.min_pelvis_height = map(float, values)
            self.max_contact_count, self.max_box_contacts = map(int, maxima)

    def verify(self):
        self.sync_metrics()
        poses = self.poses()
        report = dict(
            physics='Newton 1.7 SolverMuJoCo', model_sha256=self.human.sha256,
            body_count=22, dof_count=69, pelvis_assistance=self.assistance,
            unassisted_balance=False, physical_fingers=False,
            elapsed_s=self.elapsed, phase=self.behavior.phase(self.elapsed),
            displacement_m=float(np.linalg.norm(poses[0, :2]-self.start_position[:2])),
            max_root_tracking_error_m=self.max_root_error,
            max_joint_tracking_error_rad=self.max_joint_error,
            minimum_pelvis_height_m=self.min_pelvis_height,
            max_contact_count=self.max_contact_count,
            execution='gpu' if self.device_runtime is not None else 'reference',
            solver_options=self.solver_options,
        )
        if self.box_body is not None:
            report['box_horizontal_displacement_m'] = float(np.linalg.norm(self.box_pose()[:2]-self.box_start[:2]))
            report['max_human_box_contacts'] = self.max_box_contacts
            report['box_controlled_by_actuators'] = False
        if not np.isfinite(poses).all() or self.min_pelvis_height < .5:
            raise AssertionError(f'human fell or produced invalid state: {report}')
        if self.assistance > .9 and self.max_root_error > .15:
            raise AssertionError(f'pelvis tracking failed: {report}')
        if self.behavior.phase(self.elapsed) == 'stand_finished' and abs(report['displacement_m']-self.behavior.distance) > .15:
            raise AssertionError(f'target was not reached: {report}')
        if (self.box_body is not None and self.behavior.phase(self.elapsed) == 'stand_finished'
                and (self.max_box_contacts == 0 or report['box_horizontal_displacement_m'] < .15)):
            raise AssertionError(f'human did not physically move the contact box: {report}')
        return report
