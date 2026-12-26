"""Official Wuji visual and colliding fingertip geometry in wrist coordinates."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


# The hand's -Z is distal. The G1 wrist's +X is distal.
MOUNT = np.column_stack(([0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]))
_PALM_UP = np.column_stack(([1., 0., 0.], [0., 0., 1.], [0., -1., 0.]))
WRIST_REST = Rotation.from_euler("zyx", [5., 18., 170.], degrees=True).as_matrix() @ _PALM_UP
_HAND_SEAL = np.array([.017, .03177, -.14358])
# Both calibrated fingertip pads oppose across the seal on the settled cradle.
GRASP_OFFSET = np.array([-.00726, .00158, -.00227])
CARTON_OFFSET = np.array([-.005743, -.020265, .002136])


_CLOSED = np.array([
    1.27614, .16905, .14547, .20409, -.33456, .62467, 1.47894, .93078,
    .71, .08, 1.25, .58,
    .74, 0., 1.15, .50, .78, 0., 1.10, .51,
])
_OPEN = np.array([
    .98614, -.03095, -.02453, .20409, -.53456, .62467, 1.52894, .93078,
    .71, .08, 1.25, .58, .74, 0., 1.15, .50, .78, 0., 1.10, .51,
])
_CARTON_CLOSED = np.r_[
    [1.120083, .011901, -.051703, .058846, -.521950, -.208080, 1.290073, .794756],
    _CLOSED[8:],
]
_CARTON_OPEN = np.r_[
    [1.130094, -.044152, -.076561, -.009763, -.641075, -.116030, 1.216613, .777297],
    _OPEN[8:],
]


def initial_mesh(model, geom):
    mesh = model.geom_dataid[geom]
    v, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    f, m = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    return model.mesh_vert[v:v + n].copy(), model.mesh_face[f:f + m].copy()


class WujiHand:
    def __init__(self, path, side):
        self.side = side
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        if self.model.nq != 20:
            raise ValueError("the official Wuji2 hand must expose twenty scalar joints")
        self.geoms = np.flatnonzero(self.model.geom_group == 1)
        self.parts = []
        for geom in self.geoms:
            points, faces = initial_mesh(self.model, geom)
            name = self.model.mesh(int(self.model.geom_dataid[geom])).name
            color = self.model.geom_rgba[geom, :3].copy()
            self.parts.append((f"wuji_{name}", int(geom), points, faces, color))
        limit_lo, limit_hi = self.model.jnt_range.T
        if side == "right":
            self.open = np.clip(_OPEN, limit_lo, limit_hi)
            self.closed = np.clip(_CLOSED, limit_lo, limit_hi)
            self.carton_open = np.clip(_CARTON_OPEN, limit_lo, limit_hi)
            self.carton_closed = np.clip(_CARTON_CLOSED, limit_lo, limit_hi)
        else:
            relaxed = np.array([.18, -.10, .12, .09, .20, 0., .26, .16, .24, 0., .29, .18,
                                .26, 0., .32, .20, .29, 0., .35, .22])
            self.open = np.clip(relaxed, limit_lo, limit_hi)
            self.closed = self.open.copy()
            self.carton_open = self.open
            self.carton_closed = self.closed

    def poses(self, pos, rotation, closing, carton_grip=0.):
        open_pose = self.open + carton_grip * (self.carton_open - self.open)
        closed_pose = self.closed + carton_grip * (self.carton_closed - self.closed)
        self.data.qpos[:] = open_pose + closing * (closed_pose - open_pose)
        mujoco.mj_kinematics(self.model, self.data)
        r = rotation @ MOUNT
        t = pos + rotation @ [.009, 0., 0.]
        matrices = r @ self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        points = self.data.geom_xpos[self.geoms] @ r.T + t
        return list(zip(points, Rotation.from_matrix(matrices).as_quat(), strict=True))


def seal_offset():
    return np.array([.009, 0., 0.]) + MOUNT @ _HAND_SEAL
