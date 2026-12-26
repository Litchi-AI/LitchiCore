"""Shared torque-driven right Panda/Wuji assembly for free tools.

The model builder runs once. Offline IK supplies references only. Contact
measurements use a caller-provided, symmetric geom-to-channel table.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData, reduction_levels
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from . import panda_grasp as hand
from .panda_contact import assemble, text
from .panda_pair import HOME
from .panda_pair import PANDA_URDF as URDF


def assemble_hand(root, base, orient):
    world = root.find("worldbody")
    models = assemble(
        root,
        {
            "assets": {"robot": URDF},
            "robot": {
                "base_position": [base[0], base[1], 0.01],
                "contact_friction": 0.9,
            },
        },
    )
    arm = world.find("body")
    wrist = arm.find(".//body[@name='panda_link8']")
    wrist.remove(wrist.find("body"))
    arm.set("quat", hand.quat(Rotation.from_euler("z", base[2]).as_matrix()))
    for node in arm.iter():
        if node.get("name"):
            node.set("name", "a0_" + node.get("name"))
        if node.tag == "geom":
            node.set("contype", "2")
            node.set("conaffinity", "0")
    limits = [
        j.find("limit")
        for j in ET.parse(URDF).findall("joint")
        if j.get("type") == "revolute"
    ]
    for k, lim in enumerate(limits):
        cap = float(lim.get("effort"))
        ET.SubElement(
            root.find("actuator"),
            "motor",
            joint=f"a0_panda_joint{k + 1}",
            ctrlrange=text([-cap, cap]),
        )
    art = {}
    palm = hand.attach(root, wrist, 1, orient, np.zeros(3), 0.0, art)
    for g in palm.findall("geom"):
        if not g.get("name").endswith(("link", "mount")):
            palm.remove(g)
    hand.part(
        palm,
        "palm_skin",
        "box",
        [0, 0.042, 0.036],
        [0.036, 0.035, 0.012],
        64,
        4,
        mass=".04",
    )

    return (models, art), np.array([float(l.get("velocity")) for l in limits])


def interpolate(t, keys):
    j = np.clip(np.searchsorted([k[0] for k in keys], t), 1, len(keys) - 1)
    a, b = keys[j - 1], keys[j]
    u = np.clip((t - a[0]) / (b[0] - a[0]), 0.0, 1.0)
    return a[1] + (b[1] - a[1]) * u * u * (3.0 - 2.0 * u)


def reference(m, keys, orient, offset, seconds, fps, dt):
    d = mj.MjData(m)
    d.qpos[:7] = HOME
    jac = np.zeros((6, m.nv))
    grid = []
    i = m.body("a0_panda_link8").id
    for t in np.arange(round(seconds * fps) + 1) / fps:
        goal = interpolate(t, keys) + offset
        for _ in range(90):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            r = d.xmat[i].reshape(3, 3)
            p = d.xpos[i] + r @ m.body("palm1").pos
            err = np.r_[goal - p, Rotation.from_matrix(orient @ r.T).as_rotvec()]
            if np.linalg.norm(err) < 1.0e-7:
                break
            mj.mj_jac(m, d, jac[:3], jac[3:], p, i)
            j = jac[:, :7]
            dq = j.T @ np.linalg.solve(j @ j.T + 1.0e-5 * np.eye(6), err)
            d.qpos[:7] += dq * min(1.0, 0.22 / (abs(dq).max() + 1.0e-9))
            d.qpos[:7] = np.clip(d.qpos[:7], *(m.jnt_range[:7] + [0.006, -0.006]).T)
        else:
            raise ValueError(
                f"IK failed at {t:.3f}, residual {np.linalg.norm(err):.5f}"
            )
        grid.append(d.qpos[:7].copy())
    f = CubicSpline(np.arange(len(grid)) / fps, grid)
    t = np.arange(round(seconds / dt)) * dt
    return np.column_stack((f(t), f(t, 1)))


@wp.kernel
def commands(
    dt: float,
    index: wp.array[int],
    ref: wp.array2d[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    speed: wp.array[float],
    limits: wp.array[wp.vec2],
    enabled: wp.array[int],
    user: wp.array2d[float],
    target: wp.array2d[float],
    grip: wp.array2d[float],
    peak: wp.array2d[float],
):
    e, j = wp.tid()
    i = index[0]
    if enabled[0] == 0:
        target[e, j] = ref[i, j]
        target[e, 14 + j] = ref[i, j + 7]
        if j == 0:
            grip[e, 0] = ref[i, 14]
    else:
        vel = speed[j] * wp.clamp(user[e, j], -1.0, 1.0)
        target[e, j] = wp.clamp(target[e, j] + dt * vel, limits[j][0], limits[j][1])
        target[e, 14 + j] = vel
        if j == 0:
            grip[e, 0] = wp.clamp(user[e, 7], 0.0, 1.0)
    wp.atomic_max(peak, e, 0, wp.abs(v[e, j]) / speed[j])
    wp.atomic_max(peak, e, 1, wp.max(q[e, j] - limits[j][1], limits[j][0] - q[e, j]))


@wp.kernel
def measure(
    n: wp.array[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    dist: wp.array[float],
    forces: wp.array[wp.spatial_vector],
    groups: wp.array2d[int],
    load: wp.array2d[float],
    peak: wp.array2d[float],
):
    i = wp.tid()
    if i >= n[0] or dist[i] >= 0.0:
        return
    e = world[i]
    k = groups[pair[i][0], pair[i][1]]
    if k >= 0:
        # Contact-frame normal force. The two ends of a relief can
        # each carry load, so sum all contacts on that feature.
        wp.atomic_add(load, e, k, wp.max(0.0, wp.spatial_top(forces[i])[0]))
    else:
        wp.atomic_max(peak, e, 2, -dist[i])
    wp.atomic_max(peak, e, 3, -dist[i])


class PrecisionDrive:
    def init_drive(
        self,
        n,
        ref,
        initial,
        open_pose,
        closed_pose,
        speeds,
        groups,
        channels,
        peaks,
        contacts=40,
        rows=150,
        offsets=None,
    ):
        m = self.m
        self.dt = m.opt.timestep
        self.n = n
        self.path = wp.array(ref, dtype=float)
        self.i = wp.zeros(1, dtype=int)
        d = ImplicitData(m)
        d.qpos[:7] = ref[0, :7]
        d.qpos[7:27] = initial
        mjcf.kinematics(m, d)
        self.arm = a = CudaMjStep(
            m, d, device=str(wp.get_device()), num_envs=n, contacts=contacts, rows=rows
        )
        a.model.body_tree = reduction_levels(m)
        if offsets is not None:
            q = np.repeat(d.qpos[None], n, axis=0)
            q[:, 27:29] += offsets
            wp.copy(a.initial_q, wp.array(q, dtype=float))
        self.speeds = wp.array(speeds, dtype=float)
        self.limits = wp.array(m.jnt_range[:7], dtype=wp.vec2)
        self.fingers = wp.array(m.jnt_range[7:27], dtype=wp.vec2)
        self.bounds = wp.array(m.actuator_ctrlrange, dtype=wp.vec2)
        self.press = wp.array(np.stack([open_pose, closed_pose]), dtype=float)
        self.target = wp.zeros((n, 21), dtype=float)
        self.start = wp.array(
            np.tile(np.r_[ref[0, :7], np.zeros(14)], (n, 1)), dtype=float
        )
        self.enabled = wp.zeros(1, dtype=int)
        self.user = wp.zeros((n, 8), dtype=float)
        self.grip = wp.zeros((n, 1), dtype=float)
        self.trim = wp.zeros((n, 20), dtype=float)
        self.peak = wp.zeros((n, peaks), dtype=float)
        self.load = wp.zeros((n, channels), dtype=float)
        self.ids = wp.array(np.arange(a.data.naconmax), dtype=int)
        self.forces = wp.zeros(a.data.naconmax, dtype=wp.spatial_vector)
        self.groups = wp.array(groups, dtype=int)

    def reset_drive(self):
        self.arm.reset()
        wp.copy(self.target, self.start)
        for field in (
            self.i,
            self.enabled,
            self.user,
            self.grip,
            self.trim,
            self.peak,
            self.load,
        ):
            field.zero_()

    def drive(self):
        a = self.arm
        d = a.data
        wp.launch(
            commands,
            (self.n, 7),
            [
                self.dt,
                self.i,
                self.path,
                d.qpos,
                d.qvel,
                self.speeds,
                self.limits,
                self.enabled,
                self.user,
                self.target,
                self.grip,
                self.peak,
            ],
        )
        wp.launch(
            hand.actuate,
            (self.n, 27),
            [
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                self.target,
                self.press,
                self.grip,
                self.bounds,
                self.trim,
                self.fingers,
                d.ctrl,
            ],
        )
        a.integrate()
        self.load.zero_()
        a.contact_forces(self.ids, False, self.forces)
        wp.launch(
            measure,
            d.naconmax,
            [
                d.nacon,
                d.contact.worldid,
                d.contact.geom,
                d.contact.dist,
                self.forces,
                self.groups,
                self.load,
                self.peak,
            ],
        )


class CudaAction:
    """One CUDA control interval with optional arm and finger actions."""

    @torch.no_grad()
    def step(self, action=None, *, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Episode ended, reset the batch")
        for src, dst in ((action, self.action_space), (fingers, self.trim)):
            if src is not None and (
                src.shape != dst.shape
                or src.dtype != dst.dtype
                or src.device != self.device
            ):
                raise ValueError(
                    f"Expected CUDA float32 {tuple(dst.shape)} on {self.device}"
                )
        if action is None:
            self.mode.zero_()
        else:
            self.action_space.copy_(action)
            self.mode.fill_(1)
        if fingers is None:
            self.trim.zero_()
        else:
            self.trim.copy_(fingers.clamp(-0.35, 0.35))
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame += 1
        score, ready, info = self.evaluate()
        reward = score - self.last
        self.last = score
        self.stable = torch.where(ready, self.stable + 1, 0)
        info["success"] = self.stable >= 5
        done = info["success"] | ~info["legal"]
        timeout = torch.full_like(done, self.frame == self.horizon) & ~done
        return self.observe(), reward, done, timeout, info
