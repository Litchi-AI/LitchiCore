"""A torque-controlled Panda arm carrying an articulated Wuji hand."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.core.demo_registry import repository_root

from .dexterous_hand import DexterousHand, _quat
from .panda_contact import assemble

PANDA = repository_root() / "data/runtime/robots/franka_panda/panda.urdf"
EFFORT = np.array([87.0] * 4 + [12.0] * 3)


class PandaHand(DexterousHand):
    """A fixed flange adapter replaces the manufacturer's parallel gripper."""

    def __init__(
        self,
        spec,
        side,
        point,
        *,
        base,
        yaw,
        adapter=0.0,
        track_velocity=False,
        **kwargs,
    ):
        self.track_velocity = track_velocity
        self.base = base
        self.yaw = yaw
        self.adapter = Rotation.from_euler(
            "ZX", [adapter, 180.0], degrees=True
        ).as_matrix()
        self.peak_torque = self.peak_error = 0.0
        super().__init__(spec, side, point, **kwargs)

    def _mount(self, spec):
        root = ET.fromstring(
            '<mujoco><compiler angle="radian"/><asset/><worldbody/></mujoco>'
        )
        visuals = assemble(
            root,
            {"assets": {"robot": PANDA}, "robot": {"base_position": self.base}},
            arm_only=True,
        )
        arm = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        for geom in arm.geoms:
            geom.rgba[3] = 0.0
            geom.contype, geom.conaffinity = 2, 1
        arm.body("panda_link0").quat = _quat(
            Rotation.from_euler("z", self.yaw, degrees=True).as_matrix()
        )
        for name, parent, vertices, faces, _ in visuals:
            arm.add_mesh(name=name, uservert=vertices.ravel(), userface=faces.ravel())
            dark = parent in {"panda_link0", "panda_link7"}
            color = (0.095, 0.117, 0.132, 1.0) if dark else (0.83, 0.86, 0.86, 1.0)
            arm.body(parent).add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                rgba=color,
                mass=0.0,
                contype=0,
                conaffinity=0,
            )
        self.drive_names = []
        for i, cap in enumerate(EFFORT, 1):
            name = f"panda_joint{i}"
            arm.add_actuator(
                name=name,
                target=name,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                forcelimited=True,
                forcerange=[-cap, cap],
            )
            self.drive_names.append(self.prefix + name)
        for key in (
            "integrator",
            "iterations",
            "tolerance",
            "jacobian",
            "timestep",
            "solver",
        ):
            setattr(arm.option, key, getattr(spec.option, key))
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix=self.prefix)
        flange = spec.body(self.prefix + "panda_link8")
        flange.add_geom(
            name=self.prefix + "coupler",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.034, 0.007, 0.0],
            pos=[0.0, 0.0, 0.007],
            mass=0.055,
            rgba=[0.17, 0.47, 0.60, 1.0],
            contype=0,
            conaffinity=0,
        )
        return flange.add_frame(quat=_quat(self.adapter), pos=[0.0, 0.0, 0.014])

    def bind(self, world, closure=0.0):
        super().bind(world, closure)
        m, d = world.model, world.data
        self.mount = m.body(self.prefix + "mount").id
        joints = [m.joint(n).id for n in self.drive_names]
        self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.jacobian = np.zeros((6, m.nv))
        bounds = m.jnt_range[joints].T
        initial = np.array([0.0, -0.35, 0.0, -2.25, 0.0, 1.90, 0.75])

        def residual(q):
            d.qpos[self.q] = q
            mujoco.mj_kinematics(m, d)
            pose = d.xmat[self.mount].reshape(3, 3)
            diff = Rotation.from_matrix(self.basis @ pose.T).as_rotvec()
            return np.r_[
                10 * (self.origin - d.xpos[self.mount]), diff, 0.001 * (q - initial)
            ]

        fit = least_squares(residual, initial, bounds=bounds, max_nfev=160)
        if np.linalg.norm(fit.fun[:6]) > 0.001:
            raise ValueError(f"Unreachable {self.side} arm start: {fit.fun}")
        self.rest = fit.x.copy()
        d.qpos[self.q] = self.rest
        mjcf.kinematics(m, d)

    def _drive_mount(self, wrist, turn):
        m, d = self.world.model, self.world.data
        mujoco.mj_jacBody(m, d, self.jacobian[:3], self.jacobian[3:], self.mount)
        jac = self.jacobian[:, self.v]
        pos = wrist - d.xpos[self.mount]
        actual = d.xmat[self.mount].reshape(3, 3)
        rot = Rotation.from_matrix(turn @ self.basis @ actual.T).as_rotvec()
        vel = d.qvel[self.v]
        speed = jac @ vel
        if self.track_velocity:
            # Follow the desired twist during coordinated tool turns. The linear
            # preview is attenuated to avoid amplifying grip feedback noise.
            dt = m.opt.timestep
            goal = turn @ self.basis
            linear = (wrist - getattr(self, "_last_wrist", wrist)) / dt
            angular = Rotation.from_matrix(goal @ getattr(self, "_last_goal", goal).T)
            speed[:3] -= 0.80 * linear
            speed[3:] -= angular.as_rotvec() / dt
            self._last_wrist, self._last_goal = wrist, goal
        wrench = np.r_[
            18000.0 * pos - 330.0 * speed[:3], 180.0 * rot - 10.0 * speed[3:]
        ]
        bias = d.qfrc_bias[self.v]
        posture = 8.0 * (self.rest - d.qpos[self.q]) - 3.0 * vel
        posture -= np.linalg.pinv(jac, rcond=0.0001) @ (jac @ posture)
        torque = np.clip(bias + jac.T @ wrench + posture, -EFFORT, EFFORT)
        d.ctrl[self.act] = torque
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(torque))))
        self.peak_error = max(self.peak_error, float(np.linalg.norm(pos)))

    def arm_metrics(self):
        return {
            self.side + "_peak_torque_Nm": self.peak_torque,
            self.side + "_peak_tracking_error_m": self.peak_error,
        }
