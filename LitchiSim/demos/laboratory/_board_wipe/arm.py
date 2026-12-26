"""The look arm: a Franka Panda holding the eraser where the physics' PD gripper has it (the physics stays the
gripper's). numpy and scipy only, in the render frame (layout.py): IK per recorded frame, FK for the links.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# Modified DH (Craig): (a_{i-1}, d_i, alpha_{i-1}) of joints 1..7, then the flange.
DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]
FLANGE_D, TCP_D, FINGER_Z = 0.107, 0.1034, 0.0584
Q_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q_REST = np.array([0.0, -0.35, 0.0, -2.1, 0.0, 1.9, 0.8])
Q_MARGIN = 0.08  # rad kept from every hard limit
Q_MID = (Q_LOW + Q_HIGH) / 2
LINKS = [f"panda_link{i}" for i in range(1, 8)] + ["flange", "panda_hand"]


def base(L):
    """(4x4 pose of link0, the elbow's attracting point)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", 90 - L.ARM["yaw"], degrees=True).as_matrix()  # x towards the board, then the yaw
    T[:3, 3] = L.ARM["position"]
    return T, np.asarray(L.ARM["elbow"], float)


def _dh(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def fk(q):
    """4x4 transforms (in the base frame) of link1..link7, the flange and panda_hand."""
    T = np.eye(4)
    out = []
    for (a, d, alpha), qi in zip(DH, q, strict=True):
        T = T @ _dh(a, d, alpha, qi)
        out.append(T)
    flange = T @ _dh(0.0, FLANGE_D, 0.0, 0.0)
    return out + [flange, flange @ _dh(0.0, 0.0, 0.0, -np.pi / 4)]


def link_poses(L, q, opening=0.0):
    """{link: 4x4 pose} of panda_link0..7, the flange, panda_hand and both fingers (each ``opening`` m off the
    hand's centre line) at joint angles q."""
    B = base(L)[0]
    poses = {"panda_link0": B, **{n: B @ M for n, M in zip(LINKS, fk(q), strict=True)}}
    hand = poses["panda_hand"]
    for name, sign in (("panda_leftfinger", 1.0), ("panda_rightfinger", -1.0)):
        T = np.eye(4)
        T[:3, 3] = (0.0, sign * opening, FINGER_Z)
        if sign < 0:  # the right finger is the left one turned half round the hand's z
            T[:2, :2] = -np.eye(2)
        poses[name] = hand @ T
    return poses


def _rotvec(R):
    """Rotation vector of a 3x3 rotation matrix (scipy's is ten times slower; this runs in the IK's loop)."""
    c = (R[0, 0] + R[1, 1] + R[2, 2] - 1) / 2
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if c < -0.99:  # near a half turn the antisymmetric part says little
        return Rotation.from_matrix(R).as_rotvec()
    angle = np.arccos(min(c, 1.0))
    return w * (0.5 if angle < 1e-6 else angle / (2 * np.sin(angle)))


def _err(T, target):
    return np.concatenate([target[:3, 3] - T[:3, 3], _rotvec(target[:3, :3] @ T[:3, :3].T)])


def jacobian(Ts, point, joints=7):
    """Geometric Jacobian (6 x 7, base frame) of a point moving with the chain; joints past ``joints`` do not
    move it."""
    J = np.zeros((6, 7))
    z = np.array([T[:3, 2] for T in Ts[:joints]])
    o = np.array([T[:3, 3] for T in Ts[:joints]])
    J[:3, :joints] = np.cross(z, point - o).T
    J[3:, :joints] = z.T
    return J


def ik(target_hand, q0, elbow=None, iters=100, damping=0.02, rest=None, rest_gain=0.0, elbow_gain=0.6, limit_gain=0.05,
       shaping=None, tol=(1e-5, 1e-4)):
    """Damped least squares to a panda_hand pose (4x4, base frame), from q0; for the first ``shaping``
    iterations the null space swings the elbow towards ``elbow``, pushes away from the limits and pulls to
    ``rest``, the rest track the hand only (clipping at a limit leaks the null-space terms into the hand).
    Returns (q, position error m, rotation error rad)."""
    rest = Q_REST if rest is None else rest
    lo, hi = Q_LOW + Q_MARGIN, Q_HIGH - Q_MARGIN
    half = (Q_HIGH - Q_LOW) / 2
    shaping = iters - max(10, iters // 3) if shaping is None else shaping
    q = np.clip(np.asarray(q0, float).copy(), lo, hi)
    eye6, eye7 = damping**2 * np.eye(6), np.eye(7)
    for it in range(iters):
        Ts = fk(q)
        T = Ts[-1]
        e = _err(T, target_hand)
        polish = it >= shaping
        if polish and np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
            break
        J = jacobian(Ts, T[:3, 3])
        step = J.T @ np.linalg.solve(J @ J.T + eye6, e)
        if not polish:
            sec = -limit_gain * ((q - Q_MID) / half) ** 3 / half + rest_gain * (rest - q)
            if elbow is not None:
                s, w, o4 = Ts[1][:3, 3], Ts[4][:3, 3], Ts[3][:3, 3]  # shoulder, wrist centre, elbow
                axis = (w - s) / np.linalg.norm(w - s)
                c = s + np.dot(o4 - s, axis) * axis
                d = (elbow - c) - np.dot(elbow - c, axis) * axis
                if np.linalg.norm(d) > 1e-6:
                    goal = c + np.linalg.norm(o4 - c) * d / np.linalg.norm(d)
                    sec = sec + elbow_gain * jacobian(Ts, o4, joints=3)[:3].T @ (goal - o4)
            step = step + (eye7 - np.linalg.pinv(J, rcond=1e-3) @ J) @ sec  # (a damped projector leaked into the hand)
        q = np.clip(q + step, lo, hi)
    e = _err(fk(q)[-1], target_hand)
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def hand_from_eraser(L, p, R):
    """panda_hand's 4x4 gripping the eraser's backing at ``look.eraser.grip_z`` over the felt face (the fingers
    close along its short side, the hand points at the board, its x along the long side), and each finger's
    opening (m, in the grip grooves)."""
    E = L.ERASER_LOOK
    Rh = R * Rotation.from_matrix(np.stack([[0, 1, 0], [1, 0, 0], [0, 0, -1]], 1))
    T = np.eye(4)
    T[:3, :3] = Rh.as_matrix()
    T[:3, 3] = p + R.apply([0, 0, E["grip_z"]]) - Rh.apply([0, 0, TCP_D])
    return T, L.ERASER["width"] / 2 - E["groove_d"]


def posture(L, hand, seeds=40, seed=0):
    """The working posture: IK of one hand pose (4x4) from random starts, the converged solution with its elbow
    nearest the elbow point and its joints furthest from their limits (up to ``look.arm.margin_cap`` of their
    range)."""
    B, elbow = base(L)
    inv = np.linalg.inv(B)
    e_base = (inv @ np.append(elbow, 1.0))[:3]
    rng = np.random.default_rng(seed)
    cap = float(L.ARM["margin_cap"])
    best = None
    for k in range(seeds):
        q0 = Q_REST if k == 0 else rng.uniform(Q_LOW + Q_MARGIN, Q_HIGH - Q_MARGIN)
        q, ep, er = ik(inv @ hand, q0, elbow=e_base, iters=300)
        if ep > 1e-4 or er > 1e-3:
            continue
        dist = float(np.linalg.norm(fk(q)[3][:3, 3] - e_base))
        margin = float(np.min(np.minimum(q - Q_LOW, Q_HIGH - q) / (Q_HIGH - Q_LOW)))
        score = dist - 0.5 * min(margin, cap)
        if best is None or score < best[0]:
            best = (score, q)
    return Q_REST if best is None else best[1]


class Arm:
    """The joints frame by frame: IK warm-started from the last frame's joints moved on by their last change and
    held near the working posture of ``eraser_mid``, so the arm keeps one configuration through the wipe; the
    null-space pulls get SHAPING iterations a frame (they follow the posture over frames), the hand the rest."""

    SHAPING, ITERS = 6, 40

    def __init__(self, L, eraser_mid):
        self.L = L
        B, elbow = base(L)
        self.inv = np.linalg.inv(B)
        self.elbow = (self.inv @ np.append(elbow, 1.0))[:3]
        self.rest = posture(L, hand_from_eraser(L, *eraser_mid)[0])
        self.q, self.dq, self.first = self.rest, np.zeros(7), True

    def solve(self, p, R):
        """Joint angles holding the eraser at render-frame pose (p, Rotation); a frame that has not converged
        gets 300 more iterations, hand only (the null-space pulls held it off by centimetres)."""
        target = self.inv @ hand_from_eraser(self.L, p, R)[0]
        if self.first:
            q, ep, er = ik(target, self.q, elbow=self.elbow, iters=300, rest=self.rest, rest_gain=0.3, elbow_gain=0.2)
        else:
            q, ep, er = ik(target, self.q + self.dq, elbow=self.elbow, iters=self.ITERS, rest=self.rest, rest_gain=0.3,
                           elbow_gain=0.2, shaping=self.SHAPING)
        if ep > 5e-5 or er > 5e-4:
            q, ep, er = ik(target, q, iters=300, limit_gain=0.0, shaping=0)
        self.dq = np.zeros(7) if self.first else q - self.q
        self.q, self.first = q, False
        return q
