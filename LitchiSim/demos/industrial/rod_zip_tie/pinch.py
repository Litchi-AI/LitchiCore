"""Offline bounded IK and skin samples from the assembled Panda/Wuji2."""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.panda_hand import PandaHand

# In the official right-hand joint order. Fit the opposing extrema of the
# thumb and index sensor meshes to the two broad faces of a 1.05 mm tie.
# The last three digits remain curled clear of each other and the strap.
_OPEN = np.array(
    [
        0.83873507,
        -0.14157032,
        0.9801092,
        -0.38108187,
        -0.34141594,
        0.42441232,
        1.35387064,
        0.86067446,
    ]
)
_PINCH = np.array(
    [
        1.0817353,
        0.03982527,
        0.46803863,
        -0.03413559,
        -0.2413372,
        0.45551691,
        1.52761915,
        0.88461537,
    ]
)
_CURLED = np.array(
    [-0.35, 0.27, 1.57, 0.80, -0.38, 0.15, 1.55, 0.81, -0.40, 0.03, 1.51, 0.80]
)
PADS = ("r_thumb_tip_sensor_frame_skin", "r_index_finger_tip_sensor_frame_skin")


def _mesh(m, g):
    if g.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(g.size[0], 2 * g.size[1], sections=48)
    if g.type[0] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f"unexpected robot geometry: {g.name}")
    i = g.dataid[0]
    a, b = m.mesh_vertadr[i], m.mesh_faceadr[i]
    return trimesh.Trimesh(
        m.mesh_vert[a : a + m.mesh_vertnum[i]],
        m.mesh_face[b : b + m.mesh_facenum[i]],
        process=False,
    )


def _joint_path(m, hand, commands):
    """Track the mounted wrist. Retain the previous redundant joint posture."""
    lo, hi = m.jnt_range.T
    mount = m.body("r_mount").id
    d = mujoco.MjData(m)
    jac = np.zeros((6, m.nv))
    rest = np.array([0.0, -0.35, 0.0, -2.25, 0.0, 1.90, 0.75])
    result = []
    peak = 0.0
    for dy, dz, closure in commands:
        wrist = hand.origin + [0, dy, dz]
        d.qpos[7:] = np.r_[_OPEN + closure * (_PINCH - _OPEN), _CURLED]

        def error(q, target=wrist):
            d.qpos[:7] = q
            mujoco.mj_kinematics(m, d)
            R = hand.basis @ d.xmat[mount].reshape(3, 3).T
            return np.r_[target - d.xpos[mount], Rotation.from_matrix(R).as_rotvec()]

        if not result:
            d.qpos[:7] = least_squares(
                lambda q: np.r_[error(q), 0.0001 * (q - rest)],
                rest,
                bounds=(lo[:7], hi[:7]),
                max_nfev=180,
            ).x
        for _ in range(8):
            dx = error(d.qpos[:7])
            if np.linalg.norm(dx) < 1.0e-9:
                break
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacBody(m, d, jac[:3], jac[3:], mount)
            d.qpos[:7] += np.linalg.lstsq(jac[:, :7], dx, rcond=1.0e-7)[0]
        peak = max(peak, float(np.linalg.norm(error(d.qpos[:7]))))
        if peak > 1.0e-6 or np.any(d.qpos < lo) or np.any(d.qpos > hi):
            raise ValueError("Panda/Wuji2 target unreachable or outside joint limits")
        result.append(d.qpos.copy())
    return np.array(result), peak


class Pinch:
    """One immutable FK tape, shared by the CUDA contact and both renderers."""

    def __init__(self, p, start, dt, steps):
        keys = np.asarray(p["motion"], float)
        if (
            keys.ndim != 2
            or len(keys) < 2
            or keys.shape[1] != 4
            or not np.isfinite(keys).all()
            or np.any(np.diff(keys[:, 0]) <= 0)
            or keys[0, 0] != 0
            or np.any((keys[:, 3] < 0) | (keys[:, 3] > 1))
        ):
            raise ValueError("expected increasing time, Y, Z, closure in [0,1]")
        times = np.arange(steps + 1) * dt
        i = np.clip(np.searchsorted(keys[:, 0], times) - 1, 0, len(keys) - 2)
        a, b = keys[i], keys[i + 1]
        u = np.clip((times - a[:, 0]) / (b[:, 0] - a[:, 0]), 0.0, 1.0)
        w = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
        commands = a[:, 1:] + w[:, None] * (b[:, 1:] - a[:, 1:])
        spec = mujoco.MjSpec()
        hand = PandaHand(
            spec,
            "right",
            start,
            base=p["base"],
            yaw=25.0,
            adapter=-90.0,
            basis=Rotation.from_euler("x", 90.0, degrees=True).as_matrix(),
        )
        self.model = m = spec.compile()
        self.q, self.max_ik_error = _joint_path(m, hand, commands)
        self.parts = []
        for j in range(m.ngeom):
            g = m.geom(j)
            if g.rgba[3] < 0.5:
                continue
            color = g.rgba[:3] ** 2
            if "_tip_sensor_" in g.name:
                color = (0.085, 0.37, 0.46)
            self.parts.append((g.name, g.name, color, _mesh(m, g), 0.08))
        d = mujoco.MjData(m)
        self.poses = np.empty((len(self.q), m.ngeom, 7))
        self.pads = np.empty((len(self.q), 7))
        ids = [m.geom(name).id for name in PADS]
        vertices = [np.asarray(_mesh(m, m.geom(j)).vertices) for j in ids]
        self.max_self_depth = 0.0
        for k, q in enumerate(self.q):
            d.qpos[:] = q
            mjcf.kinematics(m, d)
            if d.ncon:
                self.max_self_depth = max(
                    self.max_self_depth, -min(c.dist for c in d.contact)
                )
            self.poses[k, :, :3] = d.geom_xpos
            rotations = d.geom_xmat.reshape(-1, 3, 3)
            self.poses[k, :, 3:] = Rotation.from_matrix(rotations).as_quat()
            motion = 0.0
            for n, (j, pts) in enumerate(zip(ids, vertices, strict=True)):
                # Measure support and tangential movement on the SAME local
                # vertex. Rolling onto a different vertex cannot pull the tie.
                v = pts[np.argmin((1 - 2 * n) * (pts @ rotations[j, 2]))]
                pos = d.geom_xpos[j] + rotations[j] @ v
                self.pads[k, 3 * n : 3 * n + 3] = pos
                if k:
                    old = self.poses[k - 1, j]
                    motion += 0.5 * (
                        old[1] + Rotation.from_quat(old[3:]).apply(v)[1] - pos[1]
                    )
            self.pads[k, 6] = motion
        if self.max_self_depth > 1.0e-5:
            raise ValueError(f"robot self-contact depth {self.max_self_depth:.5g} m")

    def transforms(self, k):
        result = {}
        for name, *_ in self.parts:
            pose = self.poses[k, self.model.geom(name).id]
            result[name] = (pose[:3], pose[3:])
        return result
