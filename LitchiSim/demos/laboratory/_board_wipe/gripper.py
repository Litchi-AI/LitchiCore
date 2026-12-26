"""A gantry-mounted parallel gripper driven only by joint position servos: the eraser's physical hand.

One articulation from the fixed base: slides x, y, z, then hinges z, y, x through the palm origin (singular only at
pitch +-90 deg), then two finger slides. Every joint is a Newton POSITION_VELOCITY drive (MuJoCo actuators clipped
at its effort limit) with gravity compensation routed to the actuators; its gains come from the inertia it moves:
kp = m w^2, kd = 2 zeta m w at its bandwidth. ``joint_gains`` sets a joint's own bandwidth, effort limit and
velocity ``feedforward`` (0: none; the wipe's soft normal slide). Between actions the targets move on along the
feed-forward velocity, so a 48 Hz policy drives 240 Hz ticks smoothly. Action (14,): palm position (3), quaternion
xyzw (4), finger gap (1, inner pad to pad), palm linear (3) and angular (3) velocity in the world frame.
"""

import warnings

import numpy as np
from scipy.spatial.transform import Rotation as R

ARM = ("x", "y", "z")
WRIST = "zyx"
ACTION_SIZE = 14


class Gripper:
    """One PD-servoed gantry hand (see the module docstring); geometry and gains as the source demos' PD gripper."""

    palm_half = (0.035, 0.024, 0.012)
    finger_thickness, finger_width, pad_thickness = 0.008, 0.040, 0.004
    pad_half_yz, pad_y, max_width = (0.006, 0.005), (-0.013, 0.0, 0.013), 0.12
    stage_masses, wrist_masses, palm_mass, finger_mass = (0.9, 0.7, 0.5), (0.4, 0.3), 0.6, 0.1
    wrist_armature, finger_armature = 0.01, 0.9
    zeta, max_force, max_torque = 1.0, 100.0, 5.0  # damping ratio; the slides' (N) and hinges' (N m) effort limits
    finger_bandwidth_hz, finger_speed = 20.0, 0.1  # the fingers' target moves at most finger_speed m/s
    travel, contact_timeconst = 1.5, 0.004  # m each slide moves either way; s, the pads' contacts

    def __init__(self, start_position, start_quaternion, base_position, base_quaternion, start_width, finger_length,
                 pad_z, friction, grip_force, bandwidth_hz, joint_gains=None):
        self.start = np.r_[start_position, start_quaternion].astype(float)
        self.base_p = np.asarray(base_position, float)
        self.base_r = R.from_quat(base_quaternion)
        self.finger_length, self.pad_z = float(finger_length), tuple(float(z) for z in pad_z)
        self.friction, self.grip_force, self.bandwidth_hz = float(friction), float(grip_force), float(bandwidth_hz)
        self.start_width = float(np.clip(start_width, 0.0, self.max_width))
        self.joint_gains = {k: dict(v) for k, v in (joint_gains or {}).items()}
        self.feedforward = np.array([float(self.joint_gains.get(k, {}).get("feedforward", 1.0))
                                     for k in (*ARM, "r0", "r1", "r2")])
        self.gains = self._derive_gains()

    # ------------------------------------------------------------------ geometry
    def shapes(self):
        """(body, local position, half extents) of every box."""
        boxes = [("palm", (0.0, 0.0, 0.0), self.palm_half)]
        plate_z = -self.palm_half[2] - self.finger_length / 2
        for side, sign in (("finger_l", 1.0), ("finger_r", -1.0)):
            half = (self.finger_thickness / 2, self.finger_width / 2, self.finger_length / 2)
            boxes.append((side, (sign * (self.pad_thickness + self.finger_thickness / 2), 0.0, plate_z), half))
            pad = (self.pad_thickness / 2, *self.pad_half_yz)
            for y in self.pad_y:
                for z in self.pad_z:
                    boxes.append((side, (sign * self.pad_thickness / 2, y, z), pad))
        return boxes

    def _finger_com(self, sign):
        plate = self.finger_thickness * self.finger_width * self.finger_length
        pads = self.pad_thickness * 4 * self.pad_half_yz[0] * self.pad_half_yz[1] * len(self.pad_y) * len(self.pad_z)
        x = (plate * (self.pad_thickness + self.finger_thickness / 2) + pads * self.pad_thickness / 2) / (plate + pads)
        return np.array([sign * x, 0.0, -self.palm_half[2] - self.finger_length / 2])

    def _inertias(self):
        """Diagonal inertias (own COM) of the wrist links, palm and fingers."""
        a, b, c = (2 * h for h in self.palm_half)
        palm = self.palm_mass / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
        t, w, ln = self.finger_thickness + self.pad_thickness, self.finger_width, self.finger_length
        finger = self.finger_mass / 12 * np.array([w * w + ln * ln, t * t + ln * ln, t * t + w * w])
        links = [m * 0.03**2 / 2 * np.ones(3) for m in self.wrist_masses]  # ~6 cm cylinders
        return links, palm, finger

    def _derive_gains(self):
        """{joint: (moved inertia, kp, kd, effort limit)} at the nominal pose."""
        w, wf = 2 * np.pi * self.bandwidth_hz, 2 * np.pi * self.finger_bandwidth_hz
        links, palm, finger = self._inertias()
        half = self.start_width / 2
        moving = [(self.palm_mass, np.zeros(3), palm)]  # (mass, COM in the palm frame, diagonal inertia)
        for sign in (1.0, -1.0):
            moving.append((self.finger_mass, self._finger_com(sign) + [sign * half, 0, 0], finger))
        chain = [(m, np.zeros(3), inertia) for m, inertia in zip(self.wrist_masses, links, strict=True)]
        gains, down = {}, list(moving)
        for k in (2, 1, 0):  # hinge k moves its own link (the palm for k = 2) and everything after it
            if k < 2:
                down.append(chain[k])
            axis = np.eye(3)["xyz".index(WRIST[k])]
            inertia = sum(axis @ (i * axis) + m * np.sum(np.cross(axis, c) ** 2) for m, c, i in down) + self.wrist_armature
            gains[f"r{k}"] = (inertia, inertia * w * w, 2 * self.zeta * inertia * w, self.max_torque)
        mass = sum(m for m, _, _ in down)
        for k in (2, 1, 0):
            mass += self.stage_masses[k]
            gains[ARM[k]] = (mass, mass * w * w, 2 * self.zeta * mass * w, self.max_force)
        mf = self.finger_mass + self.finger_armature
        gains["finger"] = (mf, mf * wf * wf, 2 * self.zeta * mf * wf, self.grip_force)
        for key, value in self.joint_gains.items():  # a joint's own bandwidth and effort limit
            m, _, _, limit = gains[key]
            wk = 2 * np.pi * value.get("bandwidth_hz", self.bandwidth_hz)
            gains[key] = (m, m * wk * wk, 2 * self.zeta * m * wk, value.get("effort_limit", limit))
        return gains

    # ------------------------------------------------------------------ build
    def build(self, builder, attrs):
        """Add the hand to a Newton ModelBuilder; ``attrs``: physics.MUJOCO custom attribute names."""
        import newton
        import warp as wp

        gains = self.gains
        body_attrs, joint_attrs = {attrs["gravcomp"]: 1.0}, {attrs["actuator_gravcomp"]: True}
        # Pad contacts: MuJoCo solref (contact_timeconst, damping ratio 1) as Newton ke/kd.
        # Newton 1.9 ignores per-geom solmix; explicit pad contact pairs in physics.py preserve the 100:1 mix.
        kd = 2.0 / self.contact_timeconst
        cfg = builder.ShapeConfig(density=0, mu=self.friction, restitution=0.0, margin=0.0, gap=0.0,
                                  ke=kd * kd / 4, kd=kd, kf=1000.0, mu_torsional=0.005, mu_rolling=0.0001)
        q0 = self._joint_values(self.start[:3], self.start[3:], np.zeros(6))
        identity = wp.transform_identity()
        x0 = wp.transform(wp.vec3(*self.base_p), wp.quat(*self.base_r.as_quat()))
        palm_pose = wp.transform(wp.vec3(*self.start[:3]), wp.quat(*self.start[3:]))
        bodies, joints, parent = {}, [], -1

        def link(key, mass, inertia, xform, com=(0.0, 0.0, 0.0)):
            bodies[key] = builder.add_link(xform=xform, mass=mass, com=wp.vec3(*com),
                                           inertia=wp.mat33(np.diag(inertia)), lock_inertia=True,
                                           label=f"gripper/{key}", custom_attributes=body_attrs)
            return bodies[key]

        def drive(key):
            _, ke, kd_, limit = gains[key]
            return dict(target_ke=ke, target_kd=kd_, effort_limit=limit,
                        actuator_mode=newton.JointTargetMode.POSITION_VELOCITY, custom_attributes=joint_attrs)

        for k, axis in enumerate(ARM):
            m = self.stage_masses[k]
            child = link(f"stage_{axis}", m, m * 0.05**2 / 6 * np.ones(3), palm_pose)
            joints.append(builder.add_joint_prismatic(
                parent, child, parent_xform=x0 if parent < 0 else identity, child_xform=identity, axis=np.eye(3)[k],
                limit_lower=q0[k] - self.travel, limit_upper=q0[k] + self.travel, target_pos=q0[k],
                label=f"gripper/{axis}.slide", **drive(axis)))
            parent = child
        links, palm_inertia, finger_inertia = self._inertias()
        for k, axis in enumerate(WRIST):
            key = "palm" if k == 2 else f"wrist_{k}"
            child = link(key, self.palm_mass if k == 2 else self.wrist_masses[k],
                         palm_inertia if k == 2 else links[k], palm_pose)
            joints.append(builder.add_joint_revolute(
                parent, child, parent_xform=identity, child_xform=identity, axis=np.eye(3)["xyz".index(axis)],
                armature=self.wrist_armature, target_pos=q0[3 + k], label=f"gripper/{axis}{k}.hinge", **drive(f"r{k}")))
            parent = child
        palm = bodies["palm"]
        rotation = R.from_quat(self.start[3:])
        for side, sign in (("finger_l", 1.0), ("finger_r", -1.0)):
            fp = self.start[:3] + rotation.apply([sign * self.start_width / 2, 0, 0])
            child = link(side, self.finger_mass, finger_inertia, wp.transform(wp.vec3(*fp), wp.quat(*self.start[3:])),
                         com=self._finger_com(sign))
            joints.append(builder.add_joint_prismatic(
                palm, child, parent_xform=identity, child_xform=identity, axis=wp.vec3(sign, 0.0, 0.0),
                limit_lower=0.0, limit_upper=self.max_width / 2, armature=self.finger_armature,
                target_pos=self.start_width / 2, collision_filter_parent=True, label=f"gripper/{side}.slide",
                **drive("finger")))
        for j, value in zip(joints, [*q0, self.start_width / 2, self.start_width / 2], strict=True):
            builder.joint_q[builder.joint_q_start[j]] = value
        builder.add_articulation(joints, label="gripper")
        shape_ids = []
        for body, position, half in self.shapes():
            shape_ids.append(builder.add_shape_box(
                bodies[body], xform=wp.transform(wp.vec3(*position), wp.quat_identity()),
                hx=half[0], hy=half[1], hz=half[2], cfg=cfg,
                label=f"gripper/{body}.box{builder.shape_count}"))
        left = [i for i, b in enumerate(builder.shape_body) if b == bodies["finger_l"]]
        right = [i for i, b in enumerate(builder.shape_body) if b == bodies["finger_r"]]
        for a in left:
            for b in right:
                builder.add_shape_collision_filter_pair(a, b)
        self.bodies, self.joints, self.shape_ids = bodies, joints, shape_ids

    def bind(self, model):
        """The joints' slots in the model's target arrays (contiguous: one articulation). The hand is the
        model's first articulation, so its coordinate and DOF slots agree and either target layout works."""
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self.q_slot = int(q_start[self.joints[0]])
        self.qd_slot = int(qd_start[self.joints[0]])
        if self.q_slot != self.qd_slot:
            raise ValueError("the gripper must be the model's first articulation")
        self.reset()

    # ------------------------------------------------------------------ control
    def _joint_values(self, position, quaternion, previous):
        """Slide and hinge targets for a palm pose; the hinge branch nearest ``previous``."""
        p = self.base_r.inv().apply(np.asarray(position, float) - self.base_p)
        rotation = self.base_r.inv() * R.from_quat(np.asarray(quaternion, float) / np.linalg.norm(quaternion))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # gimbal lock: any split of the coupled angle is valid
            a, b, c = rotation.as_euler(WRIST.upper())
        best = None
        for angles in ((a, b, c), (a + np.pi, np.pi - b, c + np.pi)):
            ref = previous[3:]
            unwrapped = ref + (np.asarray(angles) - ref + np.pi) % (2 * np.pi) - np.pi
            if best is None or np.abs(unwrapped - ref).sum() < np.abs(best - ref).sum():
                best = unwrapped
        return np.r_[p, best]

    def _joint_rates(self, angles, linear, angular):
        v = self.base_r.inv().apply(linear)
        w = self.base_r.inv().apply(angular)
        axes = [np.eye(3)["xyz".index(a)] for a in WRIST]
        r1 = R.from_rotvec(axes[0] * angles[0])
        r2 = r1 * R.from_rotvec(axes[1] * angles[1])
        jac = np.stack([axes[0], r1.apply(axes[1]), r2.apply(axes[2])], axis=1)
        return np.r_[v, np.linalg.lstsq(jac, w, rcond=1e-3)[0]]

    def reset(self):
        self.q_cmd = self._joint_values(self.start[:3], self.start[3:], np.zeros(6))
        self.qd_cmd = np.zeros(6)
        self.finger_cmd = self.start_width / 2
        self._key = None

    def targets(self, action, dt):
        """Joint position and velocity targets (8 each) for one physics tick."""
        action = np.asarray(action, float)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError(f"gripper action must be {ACTION_SIZE} finite values")
        key = action.tobytes()
        if key == self._key:  # a control period of several ticks moves the targets on
            self.q_cmd = self.q_cmd + self.qd_cmd * dt
        else:
            if np.linalg.norm(action[3:7]) < 1e-9:
                raise ValueError("gripper target quaternion must be nonzero")
            self.q_cmd = self._joint_values(action[:3], action[3:7], self.q_cmd)
            self.qd_cmd = self._joint_rates(self.q_cmd[3:], action[8:11], action[11:14])
            self._key = key
        goal = float(np.clip(action[7], 0.0, self.max_width)) / 2
        step = float(np.clip(goal - self.finger_cmd, -self.finger_speed * dt, self.finger_speed * dt))
        self.finger_cmd += step
        rate = step / dt
        return np.r_[self.q_cmd, self.finger_cmd, self.finger_cmd], np.r_[self.qd_cmd * self.feedforward, rate, rate]

    def apply(self, control, action, dt):
        """Write one tick's targets in place (CUDA graph replay reads the same buffers)."""
        q, qd = self.targets(action, dt)
        control.joint_target_q[self.q_slot:self.q_slot + 8].assign(q.astype(np.float32))
        control.joint_target_qd[self.qd_slot:self.qd_slot + 8].assign(qd.astype(np.float32))
