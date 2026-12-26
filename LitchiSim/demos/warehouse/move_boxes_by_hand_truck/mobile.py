"""Opposed rail-mounted seven-joint Panda arms carrying Wuji hands."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.dexterous_hand import DexterousHand
from litchisim.engine.robot.panda_hand import EFFORT, PandaHand


STEEL = (.41, .47, .49)
INK = (.065, .087, .12)
PAINT = (.93, .48, .085)
TRIM = (.76, .79, .78)


class MobileHand(PandaHand):
    """A force-driven floor carriage moves only the base of the arm."""

    def __init__(self, spec, side, point, **kwargs):
        sign = -1 if side == "right" else 1
        self.track = side[0] + "_track"
        self.start = point[0] - .19
        y = sign * .695
        base = spec.worldbody.add_body(name=self.track, pos=[self.start, y, 0.])
        base.add_joint(name=self.track, type=mujoco.mjtJoint.mjJNT_SLIDE,
                       axis=[1., 0., 0.], limited=True, range=[-1.15, 1.48])
        spec.add_actuator(name=self.track, target=self.track, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          forcelimited=True, forcerange=[-900., 900.])

        def part(body, tag, pos, size, color, mass=0., shape="box"):
            body.add_geom(name=self.track+"_"+tag, type=getattr(mujoco.mjtGeom, "mjGEOM_"+shape.upper()),
                          pos=pos, size=size, rgba=(*color, 1.), mass=mass,
                          contype=4 if mass else 0, conaffinity=1 if mass else 0)

        part(spec.worldbody, "bed", [-.19, y, .009], [1.60, .14, .009], INK)
        for i, offset in enumerate((-.105, .105)):
            part(spec.worldbody, f"rail{i}", [-.19, y+offset, .028], [1.60, .018, .01], STEEL)
            part(base, f"bearing{i}", [0., offset, .049], [.19, .030, .011], INK, 2.0)
            part(base, f"strip{i}", [0., np.sign(offset)*.158, .113], [.146, .003, .012], INK)
        part(base, "sled", [0., 0., .081], [.218, .158, .021], INK, 18.)
        part(base, "motor", [0., 0., .143], [.207, .155, .041], TRIM, 12.)
        part(base, "guard", [0., 0., .184], [.211, .157, .011], PAINT, 2.)
        part(base, "seat", [0., 0., .220], [.129, .025, 0.], INK, 4., "cylinder")
        arm = mujoco.MjSpec()
        for key in ("integrator", "iterations", "tolerance", "jacobian", "timestep", "solver"):
            setattr(arm.option, key, getattr(spec.option, key))
        super().__init__(arm, side, point, base=[0., 0., .245], yaw=sign*90., adapter=-sign*75., **kwargs)
        # Give the opposite arms distinct collision bits for mutual contact.
        for geom in arm.geoms:
            if "_panda_link" in geom.name and "_collision" in geom.name:
                geom.contype, geom.conaffinity = (2, 9) if sign < 0 else (8, 3)
        spec.attach(arm, frame=base.add_frame(), prefix="")

    def bind(self, world, closure=0.):
        DexterousHand.bind(self, world, closure)
        m, d = world.model, world.data
        self.mount = m.body(self.prefix + "mount").id
        joints = [m.joint(n).id for n in self.drive_names]
        self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.jacobian = np.zeros((6, m.nv))
        sign = -1 if self.side == "right" else 1
        seed = np.array([-.34*sign, -1.11, -2.15*sign, -2.19, -1.63*sign, 2.27, 1.52*sign])

        def error(q):
            d.qpos[self.q] = q
            mujoco.mj_kinematics(m, d)
            pose = d.xmat[self.mount].reshape(3, 3)
            rot = Rotation.from_matrix(self.basis @ pose.T).as_rotvec()
            return np.r_[10*(self.origin - d.xpos[self.mount]), rot, .001*(q-seed)]

        fit = least_squares(error, seed, bounds=m.jnt_range[joints].T)
        if np.linalg.norm(fit.fun[:6]) > .001:
            raise ValueError(f"Unreachable {self.side} arm start: {fit.fun}")
        self.rest = fit.x.copy()
        self.limits = m.jnt_range[joints].T
        d.qpos[self.q] = self.rest
        mjcf.kinematics(m, d)
        self.carriage = world.model.actuator(self.track).id
        self.guide = world.data.joint(self.track)

    def _drive_mount(self, wrist, turn):
        m, d = self.world.model, self.world.data
        goal = turn @ self.basis
        point = wrist + goal @ self.anchor
        # Move the shoulders forward to clear the handle as the cartons come off.
        offset = -.19 * np.clip((.80 - point[2]) / .30, 0., 1.)
        if self.world.stage >= 6:
            offset *= max(0.0, 1.0 - self.world.age) if self.world.stage == 6 else 0.
        error = point[0] + offset - self.start - self.guide.qpos[0]
        d.ctrl[self.carriage] = 28000. * error - 2000. * self.guide.qvel[0]

        mujoco.mj_jacBody(m, d, self.jacobian[:3], self.jacobian[3:], self.mount)
        jac = self.jacobian[:, self.v]
        pos = wrist - d.xpos[self.mount]
        actual = d.xmat[self.mount].reshape(3, 3)
        rot = Rotation.from_matrix(goal @ actual.T).as_rotvec()
        # The velocity of the base contributes to the wrist velocity.
        speed = self.jacobian @ d.qvel
        self.effort = np.clip(15000.*pos - 315.*speed[:3], -65., 65.)
        wrench = np.r_[self.effort, 310.*rot - 15.*speed[3:]]
        bias = d.qfrc_bias[self.v]
        # Use the redundant joint to stay clear of the URDF limits.
        posture = 8.*(self.rest - d.qpos[self.q]) - 3.*d.qvel[self.v]
        q = d.qpos[self.q]
        lo, hi = self.limits
        posture += 125. * (np.clip(q, lo + .24, hi - .24) - q)
        posture -= np.linalg.pinv(jac, rcond=.0001) @ (jac @ posture)
        torque = np.clip(bias + jac.T @ wrench + posture, -EFFORT, EFFORT)
        d.ctrl[self.act] = torque
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(torque))))
        self.peak_error = max(self.peak_error, float(np.linalg.norm(pos)))
