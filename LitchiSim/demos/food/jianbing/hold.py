"""Correct the left wrist when the free ladle shifts within the fingers."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class Balance:
    def __init__(self, m):
        self.w = m.body("left_hand_C_MC").id
        self.jac = np.zeros((6, m.nv))
        self.prev = np.zeros(7)
        self.local = None

    def update(self, m, d, drive, i, step, lip, u):
        r = d.xmat[self.w].reshape(3, 3)
        origin = d.xpos[self.w]
        if self.local is None:
            self.local = r.T @ (lip - origin), r.T @ u
        error = origin + r @ self.local[0] - lip
        rot = Rotation.from_matrix(r @ self.local[1] @ u.T).as_rotvec()
        correction = np.zeros(7)
        if np.linalg.norm(error) < 0.024 and np.linalg.norm(rot) < 0.25:
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], lip, self.w)
            j = self.jac[:, :7]
            correction = j.T @ np.linalg.solve(
                j @ j.T + 0.00012 * np.eye(6), np.r_[error, rot]
            )
        prev = self.prev.copy()
        self.prev += 0.18 * (correction - self.prev)
        drive.pos[i : i + step, :7] += np.linspace(
            prev, self.prev, step, endpoint=False
        )
        return np.r_[error, rot]
