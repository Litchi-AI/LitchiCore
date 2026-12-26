"""Right FR3 feedback for the paper shot. Positions are metres, angles radians.

The post-slide plan is a chain of seven-joint solves seeded by the previous
frame. The arm is serial across time, independent across environments.
"""

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from demos.food.wax_apple_cut.dual_sharpa import _QZ_PI, _TCP_FROM_FLANGE
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.robot.workcell.fr3_device import Arm, D, Joints, arm_from_carrier, forward, joint_max, solve

wp.set_module_options({"enable_backward": False})


@wp.struct
class Plan:
    chain: Arm
    seed: Joints
    home: Joints
    nominal_edge: D
    targets: wp.array(dtype=wp.transformd)
    response: wp.array(dtype=D)
    restarts: wp.array2d(dtype=Joints)


@wp.kernel
def _plan(arm: Plan, look: wp.array(dtype=wp.vec2d), joints: wp.array2d(dtype=Joints),
          poses: wp.array2d(dtype=wp.transformd), failed: wp.array2d(dtype=int)):
    env = wp.tid()
    previous = arm.seed
    budget = int(4)
    offset = wp.vec3d(D(0.0), look[env][0] - arm.nominal_edge, look[env][1])
    for f in range(arm.targets.shape[0]):
        nominal = arm.targets[f]
        target = wp.transformd(wp.transform_get_translation(nominal) + arm.response[f] * offset,
                               wp.transform_get_rotation(nominal))
        q, reached = solve(arm.chain, target, previous, wp.where(budget > 0, 900, 50))
        if not reached and budget > 0:
            budget -= 1
            closest = D(1.e20)
            for j in range(arm.restarts.shape[1] + 1):
                seed = arm.home
                if j > 0:
                    seed = previous + arm.restarts[f, j - 1]
                choice, ok = solve(arm.chain, target, seed, 900)
                distance = joint_max(choice - previous)
                if ok and distance < closest:
                    closest = distance
                    reached = True
                    q = choice
        failed[env, f] = int(not reached)
        if reached:
            previous = q
        pose, _jac = forward(arm.chain, previous)
        joints[env, f] = previous
        poses[env, f] = pose


@wp.kernel
def _measure(q: wp.array(dtype=wp.vec3), edge: wp.array(dtype=int),
             x: D, inboard: D, half_width: D, look: wp.array(dtype=wp.vec2d)):
    # Use fixed reduction order. Only the two measured coordinates are rounded.
    env = wp.tid()
    start = env * edge.shape[0]
    y = D(0.0)
    count = int(0)
    for j in range(edge.shape[0]):
        p = q[start + j]
        if edge[j] != 0 and wp.abs(D(p[0]) - x) < D(0.03):
            count += 1
            y += D(p[1])
    y = y / D(count)
    height = D(0.0)
    near = int(0)
    for j in range(edge.shape[0]):
        p = q[start + j]
        if wp.abs(D(p[0]) - x) < D(0.03) and wp.abs(D(p[1]) - y - inboard) < half_width:
            near += 1
            height += D(p[2])
    z = height / D(near)
    look[env] = wp.vec2d(wp.round(y * D(1.e4)), wp.round(z * D(1.e4))) / D(1.e4)


@wp.kernel
def _compose(poses: wp.array2d(dtype=wp.transformd), local: wp.array2d(dtype=wp.transformd),
             first: int, solids: wp.array2d(dtype=wp.transform)):
    f, b = wp.tid()
    t = poses[b // local.shape[1], f] * local[f, b % local.shape[1]]
    r = wp.transform_get_rotation(t)
    previous = wp.transform_get_rotation(solids[first + f, b])
    if wp.dot(r, wp.quatd(previous)) < D(0.0):
        r = -r
    solids[first + f, b] = wp.transform(wp.vec3(wp.transform_get_translation(t)), wp.quat(r))

class PinchPlanner:
    """Build fixed joint axes and hand geometry once, then use the observed sheet."""

    def __init__(self, motion, first, device, worlds=1):
        self.device = cuda_device(device)
        self.first, self.worlds = first, worlds
        self.arm = arm = Plan()
        kin = motion.cell.kin
        reference = motion.joints[first - 1]
        kin.set_dual_arm_q(kin.default_left_q, reference)
        arm.chain = arm_from_carrier(kin, "right", self.device)
        arm.seed = Joints(*reference)
        arm.home = Joints(*kin.default_right_q)
        nominal = float(motion.shot["pinch"]["nominal_edge_y"])
        arm.nominal_edge = nominal
        times = motion.t[first:]
        # Only translation changes with the look. Sample the affine coefficient
        # with the choreography's existing minimum-jerk time interpolation.
        neutral = motion._tracks(dict(edge_y=nominal, z=0.0))["right"]
        shifted = motion._tracks(dict(edge_y=nominal, z=1.0))["right"]
        poses = np.array([neutral(t) for t in times])
        response = np.array([shifted(t)[2] for t in times]) - poses[:, 2]
        rot = Rotation.from_quat(poses[:, 3:])
        targets = np.column_stack((poses[:, :3] - rot.apply(_TCP_FROM_FLANGE), (rot * _QZ_PI).as_quat()))
        restarts = np.array([np.random.default_rng(abs(int(t * 1000))).uniform(-0.8, 0.8, (24, 7))
                             for t in times])
        with wp.ScopedDevice(self.device):
            arm.targets = wp.array(targets, dtype=wp.transformd)
            arm.response = wp.array(response, dtype=D)
            arm.restarts = wp.array(restarts, dtype=Joints)
            self.local = wp.array(motion.local_solids[first:], dtype=wp.transformd)
            self.look = wp.zeros(worlds, dtype=wp.vec2d)
            shape = (worlds, len(times))
            self.joints = wp.empty(shape, dtype=Joints)
            self.poses = wp.empty(shape, dtype=wp.transformd)
            self.failed = wp.empty(shape, dtype=int)

    def solve(self, solids):
        if solids.shape != (self.first + self.local.shape[0], self.worlds * self.local.shape[1]):
            raise ValueError("paper hand pose table does not match the planner")
        wp.launch(_plan, self.worlds, inputs=[self.arm, self.look, self.joints, self.poses, self.failed],
                  device=self.device)
        wp.launch(_compose, (self.local.shape[0], solids.shape[1]),
                  inputs=[self.poses, self.local, self.first, solids], device=self.device)

    def replan(self, sim, edge, pinch):
        wp.launch(_measure, self.worlds,
                  inputs=[sim.state[0].particle_q, edge, float(pinch["x"]), float(pinch["inboard_m"]),
                          0.75 * sim.spec.cell_m, self.look], device=self.device)
        self.solve(sim._poses)

    def observe(self, motion, solids):
        """Reconstruct only the display geometry from the solved joints."""
        looks = self.look.numpy()
        invalid = np.flatnonzero(~np.isfinite(looks).all(axis=1) | self.failed.numpy().any(axis=1))
        if len(invalid):
            raise RuntimeError(f"paper measurement or IK failed in worlds {invalid.tolist()}")
        y, z = looks[0]
        motion.look = dict(edge_y=float(y), z=float(z), frame=self.first)
        motion.tracks = motion._tracks(motion.look)
        motion.joints[self.first:] = self.joints[0].numpy()
        motion.solid_q[self.first:] = solids[self.first:, :len(motion.solids)].contiguous().numpy()
        for f in range(self.first, motion.n):
            motion.update_visual(f)
