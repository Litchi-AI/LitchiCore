"""A pair of moving Panda pads picks a crimped lead by contact alone."""

from __future__ import annotations

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

PLUG_HALF = (0.017, 0.010, 0.013)
LIP_HALF = (0.016, 0.015, 0.0028)
LIP_OFFSET = 0.0102
STOP_HALF = (0.0025, 0.015, 0.0074)
STOP_OFFSET = 0.01375
PAD_HALF = (0.008, 0.004, 0.0064)
PAD_INSET = 0.007
TRAY = (0.026, 0.000, 0.62, 0.46, 0.036)


def walls():
    yield (-0.058, -0.145, 0.00425), (0.042, 0.019, 0.00425)
    x, y, w, d, h = TRAY
    for s in (-1, 1):
        yield (x + s * w / 2, y, h / 2), (0.004, d / 2 + 0.004, h / 2)
        yield (x, y + s * d / 2, h / 2), (w / 2, 0.004, h / 2)


def harnesses(cfg):
    """Uniform samples on stored harness arcs, with a rigid first segment."""
    n = cfg["segments"]
    plug = np.array(cfg["plug_xyz"])
    for j, (start, heading, length, radius, angle) in enumerate(cfg["layout"]):
        p = np.asarray(start) if j else plug
        s = np.linspace(0.036, length, n)
        a = np.clip(s - 0.22, 0, angle * radius) / radius
        rest = np.maximum(s - 0.22 - angle * radius, 0.0)
        xy = np.stack(
            [
                np.minimum(s, 0.22) + radius * np.sin(a) + rest * np.cos(a),
                radius * (1 - np.cos(a)) + rest * np.sin(a),
            ],
            axis=1,
        )
        pts = np.tile(p, (n + 1, 1))
        pts[1:, :2] += xy @ np.array(
            [[np.cos(heading), np.sin(heading)], [-np.sin(heading), np.cos(heading)]]
        )
        yield pts


@wp.kernel
def _drive(
    path: wp.array2d(dtype=wp.transform),
    idx: wp.array(dtype=int),
    offset: int,
    dt: float,
    q: wp.array(dtype=wp.transform),
    qd: wp.array(dtype=wp.spatial_vector),
):
    j = wp.tid()
    i = idx[0]
    prev = path[i, j]
    cur = path[i + 1, j]
    q[j + offset] = cur
    v = (wp.transform_get_translation(cur) - wp.transform_get_translation(prev)) / dt
    qd[j + offset] = wp.spatial_vector(v, wp.vec3(0.0))


@wp.kernel
def _increment(idx: wp.array(dtype=int)):
    idx[0] += 1


class Pickup:
    def __init__(self, cfg, path):
        sim, params = cfg["sim"], cfg["cables"]
        self.dt = sim["dt"]
        self.nsub = sim["substeps"]
        self.device = wp.get_device(sim["device"])
        if not self.device.is_cuda or self.nsub % 2:
            raise ValueError("Contact pickup requires CUDA and even substeps")
        self.n_segments = params["segments"]
        self.radius = params["radius"]
        self.curves = np.stack(list(harnesses(params)))
        self.n_ropes = len(self.curves)
        b = newton.ModelBuilder()
        b.rigid_gap = 0.00045
        b.default_shape_cfg.mu = 0.84
        b.default_shape_cfg.ke = 1.0e6
        b.default_shape_cfg.kd = 0.1
        b.add_ground_plane()
        ident = wp.quat_identity()
        for p, h in walls():
            b.add_shape_box(
                -1, xform=wp.transform(wp.vec3(*p), ident), hx=h[0], hy=h[1], hz=h[2]
            )
        cable = b.ShapeConfig(density=params["density"], ke=1e6, kd=0.1, mu=0.50)
        self.bodies = []
        for i, pts in enumerate(self.curves):
            rod = newton.Rod([wp.vec3(*p) for p in pts], radius=self.radius)
            rod.compute_frames(twist_total=0.0)
            ids, _ = b.add_rod(
                rod=rod,
                cfg=cable,
                bend_stiffness=params["bend_stiffness"],
                bend_damping=params["bend_damping"],
                stretch_stiffness=params["stretch_stiffness"],
                stretch_damping=params["stretch_damping"],
                label=f"patch_{i}",
            )
            self.bodies.append(ids)
        self._seg_lengths = np.linalg.norm(np.diff(self.curves, axis=1), axis=-1)
        self.ends = []
        for ids, seg_lens in zip(self.bodies, self._seg_lengths):
            first, last = ids[0], ids[-1]
            targets = [(last, 0.5 * float(seg_lens[-1]) - 0.005)]
            if first != self.bodies[0][0]:
                targets.append((first, -0.5 * float(seg_lens[0]) + 0.005))
            for body, z in targets:
                b.add_shape_capsule(
                    body,
                    xform=wp.transform(wp.vec3(0.0, 0.0, z), ident),
                    half_height=0.003,
                    radius=0.0053,
                    cfg=cable,
                )
                self.ends.append((body, z))
        first = self.bodies[0][0]
        # Model the crimp shell, including the ledges engaged by each pad.
        # Newton 1.9 centers rod body frames at segment midpoints; shift shells
        # by -L/2 along local +Z so the plug stays anchored at segment 0's start.
        frame = np.asarray(b.body_q[first], float)
        plug_origin_local = np.array([0.0, 0.0, -0.5 * float(self._seg_lengths[0, 0])])
        self.plug_rotation = Rotation.from_quat(frame[3:]).inv()
        plug = b.ShapeConfig(density=420.0, ke=8e5, kd=0.05, mu=0.85)
        self.shells = []
        for z, h in [(0.0, PLUG_HALF), (LIP_OFFSET, LIP_HALF), (-LIP_OFFSET, LIP_HALF)]:
            local = plug_origin_local + self.plug_rotation.apply([0, 0, z])
            self.shells.append(
                b.add_shape_box(
                    first,
                    xform=wp.transform(
                        wp.vec3(*local), wp.quat(*self.plug_rotation.as_quat())
                    ),
                    hx=h[0],
                    hy=h[1],
                    hz=h[2],
                    cfg=plug,
                )
            )
        for x in (-STOP_OFFSET, STOP_OFFSET):
            local = plug_origin_local + self.plug_rotation.apply([x, 0, 0])
            self.shells.append(
                b.add_shape_box(
                    first,
                    xform=wp.transform(
                        wp.vec3(*local), wp.quat(*self.plug_rotation.as_quat())
                    ),
                    hx=STOP_HALF[0],
                    hy=STOP_HALF[1],
                    hz=STOP_HALF[2],
                    cfg=plug,
                )
            )
        self.pads = []
        for i in range(2):
            t = path[0, i]
            body = b.add_body(
                xform=wp.transform(wp.vec3(*t[:3]), wp.quat(*t[3:])),
                label=f"pad_{i}",
                is_kinematic=True,
            )
            if i == 0:
                self.offset = body
            self.pads.append(
                b.add_shape_box(body, hx=PAD_HALF[0], hy=PAD_HALF[1], hz=PAD_HALF[2])
            )
        b.color()
        self.model = b.finalize(device=self.device)
        self.pipe = newton.CollisionPipeline(
            self.model, contact_matching="sticky", deterministic=True
        )
        self.contacts = self.pipe.contacts()
        self.vbd = newton.solvers.SolverVBD(
            self.model,
            iterations=sim["iterations"],
            rigid_compliant_alm=True,
            rigid_body_contact_buffer_size=128,
            rigid_contact_history=True,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        self.q = self.model.state()
        self.next_q = self.model.state()
        self.control = self.model.control()
        # The bin is loaded before the pick starts. Evolve the wires with
        # the open gripper parked, retaining the settled state and velocities.
        settle = round(sim["settle_seconds"] / self.dt)
        if settle < 0:
            raise ValueError("settle_seconds must be nonnegative")
        parked = np.repeat(path[:1], settle * self.nsub, axis=0)
        path = np.concatenate((parked, path), axis=0)
        self.path = wp.array(path, dtype=wp.transform, device=self.device)
        self.index = wp.zeros(1, dtype=int, device=self.device)
        self.inner_dt = self.dt / self.nsub
        with wp.ScopedCapture(device=self.device) as cap:
            for _ in range(2):
                self.q.clear_forces()
                wp.launch(
                    _drive,
                    dim=2,
                    inputs=[
                        self.path,
                        self.index,
                        self.offset,
                        self.inner_dt,
                        self.q.body_q,
                        self.q.body_qd,
                    ],
                    device=self.device,
                )
                wp.launch(_increment, dim=1, inputs=[self.index], device=self.device)
                self.pipe.collide(self.q, self.contacts)
                self.vbd.step(
                    self.q, self.next_q, self.control, self.contacts, self.inner_dt
                )
                self.q, self.next_q = self.next_q, self.q
        self.graph = cap.graph
        for _ in range(settle):
            self.step()

    def step(self):
        for _ in range(self.nsub // 2):
            wp.capture_launch(self.graph)

    def read(self):
        poses = self.q.body_q.numpy()
        q = poses[self.bodies]
        axes = Rotation.from_quat(q.reshape(-1, 7)[:, 3:]).apply([0, 0, 1]).reshape(
            self.n_ropes, self.n_segments, 3
        )
        half = 0.5 * self._seg_lengths[:, :, None] * axes
        points = np.concatenate([q[:, :, :3] - half, q[:, -1:, :3] + half[:, -1:, :]], axis=1)
        plug = np.r_[
            q[0, 0, :3] - half[0, 0],
            (Rotation.from_quat(q[0, 0, 3:]) * self.plug_rotation).as_quat(),
        ]
        ends = poses[[i for i, _ in self.ends]].copy()
        ends[:, :3] += (
            Rotation.from_quat(ends[:, 3:]).apply([0, 0, 1])
            * np.array([z for _, z in self.ends])[:, None]
        )
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        if count >= self.contacts.rigid_contact_max:
            raise RuntimeError("overflow in cable contact buffer")
        a = self.contacts.rigid_contact_shape0.numpy()[:count]
        b = self.contacts.rigid_contact_shape1.numpy()[:count]
        shell = np.isin(a, self.shells) | np.isin(b, self.shells)
        pads = np.union1d(a[shell], b[shell])
        hits = sum(int(p in pads) for p in self.pads)
        return points, plug, poses[self.offset : self.offset + 2], ends, hits
