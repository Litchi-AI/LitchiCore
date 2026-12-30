"""Independent force and moment oracle for the same bore kernel used by both FR3 scenes."""

import numpy as np
from scipy.spatial.transform import Rotation
import mujoco as mj
import warp as wp

from demos.industrial.pull_nail.scene import BORE, M, NAIL, T, model
from litchisim.engine.backend.custom.nail_batch import Bore, apply_bore


def check_bore(device):
    m = model()
    d = mj.MjData(m)
    n = 9
    board, nail = (m.body(k).id for k in ("stock", "nail"))
    pos = np.zeros((n, m.nbody, 3), dtype=np.float32)
    mat = np.zeros((n, m.nbody, 3, 3), dtype=np.float32)
    centre = np.array([NAIL*M, 0., T*M*.5])
    depths = np.array([.015]*6 + [.015, -.002, .010])
    du = np.array([.001, -.001, .0001, -.0001, 0., 0., .001, .001, 0.])
    memory = np.column_stack([np.array([0.]*4 + [1.e-5]*5), depths-du])
    gradient = np.array([840., 840., 840., 840., 0., 840., 840., 840., 420.])
    expected = np.zeros((n, m.nv))
    expected_slip = np.zeros(n)
    for e in range(n):
        a = Rotation.from_euler("xyz", [.13*e, -.1, .3])
        b = Rotation.from_euler("xyz", [.12*e, -.103, -.2])
        d.qpos[58:61] = [.13, -.04, .15]
        d.qpos[61:65] = a.as_quat(scalar_first=True)
        radial = .003 if e == 6 else .0001
        d.qpos[65:68] = d.qpos[58:61] + a.apply(centre + [radial, 0., -depths[e]])
        d.qpos[68:72] = b.as_quat(scalar_first=True)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        pos[e] = d.xpos
        mat[e] = d.xmat.reshape((-1, 3, 3))
        if depths[e] <= 0 or radial >= BORE*M:
            continue
        lim = gradient[e]*depths[e]
        trial = memory[e, 0] + du[e]
        expected_slip[e] = np.clip(trial, -lim/30000., lim*1.65/30000.)
        load = np.clip(30000.*trial + 24000.*du[e], -lim, lim*1.65)
        direction = a.apply([0., 0., 1.])
        point = d.xpos[nail] + .5*depths[e]*direction
        for sign, body in [(1, nail), (-1, board)]:
            mj.mj_applyFT(m, d, sign*load*direction, np.zeros(3), point, body, expected[e])
    with wp.ScopedDevice(device):
        b = Bore()
        b.board, b.nail, b.q_board, b.q_nail = board, nail, 58, 64
        b.centre = wp.vec3(*centre)
        b.half_width, b.hz, b.compression = BORE*M, 4000., 1.65
        b.memory = wp.array(memory, dtype=wp.vec2)
        b.gradient = wp.array(gradient, dtype=float)
        b.local = wp.zeros(n, dtype=wp.vec3)
        b.reaction = wp.zeros(n, dtype=wp.vec2)
        out = wp.zeros((n, m.nv), dtype=float)
        wp.launch(apply_bore, n, inputs=[b, wp.array(pos, dtype=wp.vec3), wp.array(mat, dtype=wp.mat33), out])
        actual = out.numpy()
        np.testing.assert_allclose(actual, expected, atol=.001, rtol=.001)
        np.testing.assert_allclose(b.memory.numpy()[:, 0], expected_slip, atol=3.e-8)
        np.testing.assert_array_equal(actual[:, 58:61], -actual[:, 64:67])
        assert not actual[[4, 6, 7]].any()
        return float(np.max(np.abs(actual - expected)))
