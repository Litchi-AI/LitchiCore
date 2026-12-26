"""Mount a finite-force arm endpoint and the unmodified-scale Wuji2 articulated hand."""
from copy import copy
from functools import lru_cache

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.core.demo_registry import repository_root


ASSETS = repository_root() / "data/runtime/robots/wuji_hand2_beta2_official/mjcf"
DIGITS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
# A grasp reference in the palm's own frame, in metres. Only the wrist and
# manufacturer-specified finger joints receive commands.
ANCHOR = np.array([.017, .0318, -.1436])
# In the official mount frame the opposed distal pads meet on a diagonal.
# Express task grasp widths across that line; the wrist remains above the work.
PAD_BASIS = Rotation.from_euler("x", -52., degrees=True).as_matrix()
NORMAL = PAD_BASIS[1]


def _quat(rotation):
    return Rotation.from_matrix(rotation).as_quat(scalar_first=True)


@lru_cache(maxsize=4)
def _model(side):
    path = ASSETS / f"{side}_with_mount.xml"
    if not path.is_file() or path.read_bytes()[:7] == b"version":
        raise FileNotFoundError(f"Fetch the Wuji2 beta2 robot asset for {side}: {path}")
    return mujoco.MjModel.from_xml_path(str(path))


@lru_cache(maxsize=64)
def _grasp(side, width, wrap):
    """Find a finger posture at the requested opposing skin surfaces, in metres."""
    model = _model(side)
    data = mujoco.MjData(model)
    sign = 1 if side == "right" else -1
    prefix = side[0] + "_"
    mirror = np.array([1., sign, 1.])
    anchor = ANCHOR * mirror
    normal = NORMAL * mirror
    # Nonparticipating fingers curl toward the palm for a precision pinch.
    q = np.tile([-.42, 0., 1.72, 1.05], 5)
    q[:8] = [1.24, .15, .14, .21, -.33, .61, 1.48, .93]
    lo, hi = model.jnt_range.T
    q = np.clip(q, lo + .001, hi - .001)
    for i, digit in enumerate(DIGITS if wrap else DIGITS[:2]):
        body = model.body(prefix + digit + "_tip_sensor_frame").id
        geom = int(np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == 2))[0])
        mesh = model.geom_dataid[geom]
        adr, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[adr:adr + count]
        target = anchor.copy()
        target[0] += (0., .019, -.004, -.024, -.043)[i] if wrap else 0.
        direction = 1. if i == 0 else -1.
        target += direction * width / 2 * normal
        sl = slice(4*i, 4*i + 4)
        rest = q[sl].copy()

        def error(joints):
            q[sl] = joints
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            points = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            # A soft minimum gives a smooth location on the actual loaded side
            # of the fingertip mesh, including when the distal joint rotates.
            dist = direction * (points @ normal)
            weights = np.exp(-(dist - dist.min()) / .0012)
            face = np.average(points, axis=0, weights=weights)
            return np.r_[face - target, .0018 * (joints - rest)]

        fit = least_squares(error, rest, bounds=(lo[sl], hi[sl]), max_nfev=65, ftol=1e-9)
        q[sl] = fit.x
    return q.copy()


def pointing_pose(side):
    pose = np.tile([.46, 0., 1.05, .54], 5)
    pose[:8] = [.28, -.08, .55, .34, .03, 0., .04, .05]
    return np.clip(pose, *_model(side).jnt_range.T)


class DexterousHand:
    """The wrist follows a pose under bounded drives. The task's payload stays passive."""

    slide_damping = (170., 170., 170.)

    def __init__(self, spec, side, point, *, basis=None, opening=.042, closing=-.004, wrap=False, pointing=False):
        self.side = side
        self.prefix = side[0] + "_"
        mirror = np.array([1., 1. if side == "right" else -1., 1.])
        cal = PAD_BASIS if side == "right" else PAD_BASIS.T
        if pointing:
            cal = np.eye(3)
        self.basis = cal if basis is None else np.asarray(basis, float) @ cal
        self.anchor = ANCHOR * mirror
        self.origin = np.asarray(point, float) - self.basis @ self.anchor
        self.open = _grasp(side, float(opening), wrap)
        self.closed = _grasp(side, float(closing), wrap)
        if pointing:
            # A straight index works below the rim while the other digits flex.
            self.open = pointing_pose(side)
            self.closed = self.open.copy()
        path = ASSETS / f"{side}_with_mount.xml"
        hand = mujoco.MjSpec.from_file(str(path))
        for mesh in hand.meshes:
            mesh.file = str((path.parent / hand.meshdir / mesh.file).resolve())
        hand.meshdir = ""
        # A stiffer position loop reduces droop when holding a tool. The
        # vendor's transmission, joint limits and actuator force caps stay active.
        for motor in hand.actuators:
            motor.set_to_position(kp=3.5*float(motor.gainprm[0]), kv=-1.9*float(motor.biasprm[2]))
        for geom in hand.geoms:
            visual = geom.group == 1
            geom.name = geom.parent.name + ("_skin" if visual else "_contact")
            if not visual:
                geom.rgba[3] = 0.
                geom.friction = [.9, .001, .00002]
        # The enclosing scene owns timestep, gravity and contact integration.
        for key in ("integrator", "iterations", "tolerance", "jacobian", "timestep", "solver"):
            setattr(hand.option, key, getattr(spec.option, key))
        spec.attach(hand, frame=self._mount(spec), prefix="")
        self.joint_names = [_model(side).joint(i).name for i in range(20)]
        self.finger_drives = [_model(side).actuator(i).name for i in range(20)]

    def _carriers(self, spec):
        endpoint = spec.worldbody.add_body(name=self.prefix + "arm_endpoint", pos=self.origin)
        return [endpoint] * 6

    def _mount(self, spec):
        name = self.prefix + "arm_"
        carriers = self._carriers(spec)
        self.drive_names = []
        for i, axis in enumerate(np.vstack((np.eye(3), np.eye(3)))):
            linear = i < 3
            joint = name + ("x", "y", "z", "roll", "pitch", "yaw")[i]
            kind = mujoco.mjtJoint.mjJNT_SLIDE if linear else mujoco.mjtJoint.mjJNT_HINGE
            carriers[i].add_joint(name=joint, type=kind, axis=axis,
                                  armature=.07 if linear else .004)
            cap = 100. if linear else 8.
            motor = spec.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                      forcelimited=True, forcerange=[-cap, cap])
            motor.set_to_position(kp=18000. if linear else 85., kv=self.slide_damping[i] if linear else 1.6)
            self.drive_names.append(joint)
        return carriers[-1].add_frame(quat=_quat(self.basis))

    def bind(self, world, closure=0.):
        self.world = world
        m, d = world.model, world.data
        self.act = [m.actuator(n).id for n in self.drive_names]
        self.fingers = [m.actuator(n).id for n in self.finger_drives]
        qidx = [int(m.jnt_qposadr[m.joint(n).id]) for n in self.joint_names]
        pose = self.open + closure * (self.closed - self.open)
        d.qpos[qidx] = pose
        d.ctrl[self.fingers] = pose
        mjcf.kinematics(m, d)

    def bind_grasp(self, world, parts, preload):
        """Place each digit at first skin contact before engaging its finite drive."""
        self.bind(world)
        model, data = world.model, world.data
        objects, flexes = set(), set()
        for name in parts:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id >= 0:
                objects.add(geom_id)
            else:
                flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
                if flex_id < 0:
                    raise ValueError(f"unknown grasp shape: {name}")
                flexes.add(flex_id)
        qpos=np.array([int(model.jnt_qposadr[model.joint(n).id]) for n in self.joint_names])
        for i,digit in enumerate(DIGITS):
            idx=slice(4*i,4*i+4)
            joints=qpos[idx]
            geoms={j for j in range(model.ngeom)
                   if model.geom(j).name.startswith(self.prefix+digit) and model.geom(j).name.endswith("_contact")}
            def depth(fraction):
                data.qpos[joints]=self.open[idx]+fraction*(self.closed[idx]-self.open[idx])
                mjcf.kinematics(model,data)
                return min((c.dist for c in data.contact
                            if ((c.geom1 in objects or c.flex[0] in flexes) and c.geom2 in geoms) or
                               ((c.geom2 in objects or c.flex[1] in flexes) and c.geom1 in geoms)),default=0.)
            low,high=0.,1.
            for _ in range(13):
                mid=(low+high)/2.
                if depth(mid)<-.00010:
                    high=mid
                else:
                    low=mid
            depth(low)
        data.ctrl[self.fingers]=self.open+preload*(self.closed-self.open)
        mjcf.kinematics(model,data)

    def surface_offset(self, direction, closure, digit=None, pose=None):
        """Locate the leading collision skin for a two-hand side grip."""
        model = copy(_model(self.side))
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.timestep = .001
        model.opt.gravity[:] = self.basis.T @ [0., 0., -9.81]
        model.actuator_gainprm[:, 0] *= 3.5
        model.actuator_biasprm[:, 1] *= 3.5
        model.actuator_biasprm[:, 2] *= 1.9
        data = mujoco.MjData(model)
        data.qpos[:] = self.open + closure * (self.closed - self.open) if pose is None else pose
        data.ctrl[:] = data.qpos
        # Other fingers can contact the palm before the ideal joint target.
        # Measure the settled skin, with the same bounded drives as the task.
        mjcf.advance(model, data, nstep=300)
        mujoco.mj_kinematics(model, data)
        vertices = []
        for geom in np.flatnonzero(model.geom_group == 2):
            if digit and digit not in model.body(model.geom_bodyid[geom]).name:
                continue
            mesh = model.geom_dataid[geom]
            first, size = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            skin = model.mesh_vert[first:first + size] @ data.geom_xmat[geom].reshape(3, 3).T
            vertices.append((skin + data.geom_xpos[geom] - self.anchor) @ self.basis.T)
        cloud = np.concatenate(vertices)
        depth = cloud @ np.asarray(direction, float)
        return cloud[depth > depth.max() - .0015].mean(axis=0)

    def reference(self):
        mount = self.world.data.body(self.prefix + "mount")
        return mount.xpos + mount.xmat.reshape(3, 3) @ self.anchor

    def _drive_mount(self, wrist, turn):
        angles = Rotation.from_matrix(turn).as_euler("XYZ")
        self.world.data.ctrl[self.act] = np.r_[wrist - self.origin, angles]

    def drive(self, point, closure, rotation=None, finger_pose=None):
        turn = np.eye(3) if rotation is None else np.asarray(rotation)
        wrist = np.asarray(point) - turn @ self.basis @ self.anchor
        self._drive_mount(wrist, turn)
        self.world.data.ctrl[self.fingers] = (self.open + np.clip(closure, 0., 1.) * (self.closed - self.open)
                                              if finger_pose is None else finger_pose)

    def touches(self, parts, digit=""):
        prefix = self.prefix + digit
        return any((a.startswith(prefix) and a.endswith("_contact") and b in parts)
                   or (b.startswith(prefix) and b.endswith("_contact") and a in parts)
                   for a, b in self.world.loads)

    def opposed(self, parts):
        return self.touches(parts, "thumb") and any(self.touches(parts, finger) for finger in DIGITS[1:])
