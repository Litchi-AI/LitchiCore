"""Transfer native collider impulses to bending modes, then update the collider."""

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

from .tufts import modes, sockets


@wp.kernel(enable_backward=False)
def distribute(
    collider: int,
    mesh: wp.uint64,
    owner: wp.array(dtype=int),
    shape: wp.array(dtype=wp.vec3),
    body: int,
    pose: wp.array(dtype=wp.transform),
    impulses: wp.array(dtype=wp.vec3),
    points: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    loads: wp.array(dtype=wp.vec3),
):
    j = wp.tid()
    if ids[j] != collider:
        return
    inv = wp.transform_inverse(pose[body])
    x = wp.transform_point(inv, points[j])
    q = wp.mesh_query_point_no_sign(mesh, x, 0.006)
    if not q.result:
        return
    impulse = wp.transform_vector(inv, impulses[j])
    weights = wp.vec3(q.u, q.v, 1.0 - q.u - q.v)
    idx = wp.mesh_get(mesh).indices
    for a in range(3):
        v = idx[3 * q.face + a]
        wp.atomic_add(loads, owner[v], weights[a] * wp.cw_mul(impulse, shape[v]))


@wp.kernel(enable_backward=False)
def bend(
    tick: wp.array(dtype=int),
    dt: float,
    stiffness: wp.vec3,
    inertia: float,
    denom: wp.vec3,
    impulses: wp.array(dtype=wp.vec3),
    previous: wp.array(dtype=wp.vec3),
    travel: wp.array2d(dtype=wp.vec3),
    force: wp.array2d(dtype=wp.vec3),
):
    j = wp.tid()
    i = tick[0]
    x = travel[i - 1, j]
    # Implicit Euler for the damped clamped modes, once per MPM step.
    v = wp.cw_div(
        inertia * previous[j] + impulses[j] - dt * wp.cw_mul(stiffness, x), denom
    )
    travel[i, j] = x + v * dt
    previous[j] = v
    force[i, j] = impulses[j] / dt
    impulses[j] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def deform(
    tick: wp.array(dtype=int),
    owner: wp.array(dtype=int),
    shape: wp.array(dtype=wp.vec3),
    rest: wp.array(dtype=wp.vec3),
    travel: wp.array2d(dtype=wp.vec3),
    speed: wp.array(dtype=wp.vec3),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
):
    j = wp.tid()
    a = owner[j]
    x[j] = rest[j] + wp.cw_mul(shape[j], travel[tick[0], a])
    v[j] = wp.cw_mul(shape[j], speed[a])


class FlexibleTips:
    def __init__(self, tools, model, young):
        self.tools = tools
        self.index = int(
            np.flatnonzero(
                model.collider.collider_body_index.numpy() == tools.brush
            ).item()
        )
        self.mesh = model._collider_meshes[self.index]
        rest = self.mesh.points.numpy()
        xyz, _, ids, t = tools.surface
        diff, idx = cKDTree(xyz).query(rest)
        # Only vertices of the tip envelope participate. The moulded plastic
        # underneath it shares the brush frame and has zero modal weight.
        mode, k, m = modes(young)
        level = np.where(diff < 1e-7, t[idx], 0.0)
        lateral = np.interp(level, np.linspace(0, 1, len(mode)), mode)
        self.shape = wp.array(np.c_[lateral, lateral, level], dtype=wp.vec3)
        self.owner = wp.array(ids[idx], dtype=int)
        self.rest = wp.clone(self.mesh.points)
        count = len(sockets())
        if len(set(ids[idx[level == 1]])) != count:
            raise RuntimeError("Tuft mesh vertex mismatch")
        self.dt = 1 / tools.rate
        self.stiffness = wp.vec3(*k)
        self.mass = m
        c = 1.6 * np.sqrt(m * k) + 0.04
        self.denom = wp.vec3(*(m + self.dt * c + self.dt**2 * k))
        self.travel = wp.zeros((len(tools.poses), count), dtype=wp.vec3)
        self.force = wp.zeros_like(self.travel)
        self.velocity = wp.zeros(count, dtype=wp.vec3)
        self.loads = wp.zeros_like(self.velocity)
        self.young = young

    def step(self, pose, impulse, point, ids):
        a = self.tools
        m = self.mesh
        wp.launch(
            distribute,
            len(ids),
            inputs=[
                self.index,
                m.id,
                self.owner,
                self.shape,
                a.brush,
                pose,
                impulse,
                point,
                ids,
                self.loads,
            ],
        )
        wp.launch(
            bend,
            len(self.velocity),
            inputs=[
                a.tick,
                self.dt,
                self.stiffness,
                self.mass,
                self.denom,
                self.loads,
                self.velocity,
                self.travel,
                self.force,
            ],
        )
        wp.launch(
            deform,
            len(self.rest),
            inputs=[
                a.tick,
                self.owner,
                self.shape,
                self.rest,
                self.travel,
                self.velocity,
                m.points,
                m.velocities,
            ],
        )
        m.refit()

    def record(self):
        stride = self.tools.rate // 100
        force = self.force.numpy()
        motion = self.travel.numpy()
        if not (np.isfinite(force).all() and np.isfinite(motion).all()):
            raise ArithmeticError("Non-finite tuft response")
        return {
            "tufts": motion[::stride].copy(),
            "tuft_forces": force[1:].reshape(-1, stride, *force.shape[1:]).mean(axis=1),
            "tuft_peak": np.max(np.abs(motion), axis=(0, 1)),
            "young_pa": self.young,
        }
