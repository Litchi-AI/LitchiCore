"""CUDA observations, independent motor actions and geometric stage checks."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from litchisim.engine.robot.panda_grasp import trim_targets

from .drive import Station


@wp.kernel
def between(
    xyz: wp.array2d(dtype=wp.vec3),
    faces: wp.array2d(dtype=int),
    first: int,
    result: wp.array2d(dtype=int),
):
    """Cast opposite vertical rays at the measured point."""
    world, i = wp.tid()
    p = xyz[world, first + i]
    # Warp requires mutable accumulators in a dynamic loop.
    up, down = int(0), int(0)  # noqa: RUF046, UP018
    for j in range(faces.shape[0]):
        a = xyz[world, faces[j, 0]]
        b = xyz[world, faces[j, 1]]
        c = xyz[world, faces[j, 2]]
        if p[0] < wp.min(a[0], wp.min(b[0], c[0])) or p[0] > wp.max(
            a[0], wp.max(b[0], c[0])
        ):
            continue
        if p[1] < wp.min(a[1], wp.min(b[1], c[1])) or p[1] > wp.max(
            a[1], wp.max(b[1], c[1])
        ):
            continue
        u, v, r = b - a, c - a, p - a
        det = u[0] * v[1] - v[0] * u[1]
        if wp.abs(det) < 1.0e-12:
            continue
        s = (r[0] * v[1] - r[1] * v[0]) / det
        t = (u[0] * r[1] - u[1] * r[0]) / det
        if s >= 0.0 and t >= 0.0 and s + t <= 1.0:
            z = u[2] * s + v[2] * t - r[2]
            if z > 0.0:
                up += 1
            elif z < 0.0:
                down += 1
    result[world, i] = int(up > 0 and down > 0)


class Env:
    """One synchronous batch. Each call covers 40 ms of physical time."""

    def __init__(self, num_envs=1, device="cuda:0", *, fine=False, **params):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Choose an indexed CUDA device")
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.num_envs = num_envs
        cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
        dense = cfg.pop("fine")
        insert = cfg.pop("insert")
        self.insert = params.pop("insert", True)
        self.params = (
            cfg | (dense if fine else {}) | (insert if self.insert else {}) | params
        )
        self.params["insert"] = self.insert
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs=num_envs, **self.params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.ticks = round(1.0 / s.dt / 25)
        self.horizon = len(s.targets) // self.ticks
        self.frame = 0
        self.action_space = wp.to_torch(s.override)
        self.trim = wp.to_torch(s.hand.trim) if s.hand else None
        self.grip = wp.to_torch(s.hand.grip) if s.hand else None
        self.hand_load = wp.to_torch(s.hand.load) if s.hand else None
        self.collision = wp.to_torch(s.hand.bad) if s.hand else None
        self.mode = wp.to_torch(s.enabled)
        self.q = wp.to_torch(s.arm.data.qpos)
        self.v = wp.to_torch(s.arm.data.qvel)
        self.torque = wp.to_torch(s.arm.data.ctrl)
        self.command = wp.to_torch(s.action)
        self.positions = wp.to_torch(s.g.q).view(num_envs, -1, 3)
        self.velocities = wp.to_torch(s.g.qd).view(num_envs, -1, 3)
        self.engaged = wp.to_torch(s.engaged).view(num_envs, 2, -1)
        self.zone = wp.to_torch(s.zone)
        self.peak = wp.to_torch(s.peak)
        self.cloth_invalid = wp.to_torch(s.g.invalid)
        self.rigid_invalid = wp.to_torch(s.arm.invalid)
        self.offset = wp.to_torch(s.g.offsets).view(num_envs, 1, 3)
        self.tip = wp.to_torch(s.arm.data.site_xpos)
        self.wrench = wp.to_torch(s.arm.data.xfrc_applied)

        def idx(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.long)

        self.links = idx(s.ids)
        xy = s.g.uv
        self.sleeve = idx(np.flatnonzero(abs(xy[:, 1]) > 0.255))
        self.hem = idx(np.flatnonzero((xy[:, 0] < -0.24) & (abs(xy[:, 1]) < 0.135)))
        self.yoke = idx(np.flatnonzero((xy[:, 0] > 0.205) & (abs(xy[:, 1]) < 0.135)))
        if self.insert:
            g = s.g
            self.sheet_faces = wp.array(g.faces[g.panel < 3], dtype=int, device=device)
        self.passed = torch.zeros((num_envs, 3), device=device, dtype=torch.bool)
        self.stable = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.last = self.potential(self.observe())[0]

    def observe(self):
        return {
            "zone": self.zone,
            **(
                {
                    "hand_load": self.hand_load,
                    "grip": self.grip,
                    "collision": self.collision,
                }
                if self.grip is not None
                else {}
            ),
            "q": self.q,
            "v": self.v,
            "u": self.torque,
            "act": self.command,
            "p": self.tip,
            "w": self.wrench.index_select(1, self.links),
            "x": self.positions - self.offset,
            "xd": self.velocities,
            "e": (self.engaged == 1).sum(2),
        }

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.passed.zero_()
        self.stable.zero_()
        obs = self.observe()
        self.last = self.potential(obs)[0]
        return obs

    def coverage(self, xyz, faces, first, count):
        blocks = torch.empty(
            (self.num_envs, count), dtype=torch.int32, device=self.device
        )
        wp.launch(
            between,
            dim=tuple(blocks.shape),
            inputs=[
                wp.from_torch(xyz, dtype=wp.vec3),
                faces,
                first,
                wp.from_torch(blocks),
            ],
            stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)),
        )
        return blocks.float().mean(1)

    def potential(self, obs):
        x = obs["x"][:, : self.station.g.shirt]
        lo, hi = x.amin(1), x.amax(1)
        length, width, _ = (hi - lo).unbind(-1)
        sleeve = x.index_select(1, self.sleeve)[:, :, 1].abs().amax(1)
        hem = x.index_select(1, self.hem)[:, :, :2].mean(1)
        neck = x.index_select(1, self.yoke)[:, :, :2].mean(1)
        gap = (hem - neck).norm(dim=-1)
        lifted = lo[:, 2]
        released = (obs["e"].sum(1) == 0) & (obs["act"][:, 28:].amax(1) < 0.01)
        tucked = (sleeve < 0.16) & (width < 0.39)
        folded = tucked & (length < 0.30) & (gap < 0.055)
        landed = (
            (lo[:, 0] > -0.628)
            & (hi[:, 0] < -0.201)
            & (lo[:, 1] > -0.237)
            & (hi[:, 1] < 0.237)
        )
        settled = (
            (hi[:, 2] < 0.08)
            & (lo[:, 2] > -0.001)
            & (lo[:, 2] < 0.003)
            & (obs["xd"].norm(dim=-1).mean(1) < 0.05)
        )
        # Stage history is physical. No test reads time, controller waypoints or the demonstration.
        stage = torch.stack((tucked & released, folded & released, lifted > 0.035), 1)
        placed = landed & settled & released & tucked & (length < 0.30)
        strict = placed & (gap < 0.055)
        center = (x[:, :, 0].mean(1) + 0.414).abs()
        score = (
            torch.exp(-sleeve * 6.0)
            + torch.exp(-gap * 12.0)
            + torch.exp(-center * 6.0)
            + 0.25 * lifted.clamp(0.0, 0.06) / 0.06
        )
        extra = {}
        if self.insert:
            g = self.station.g
            xyz = obs["x"]
            wrap = self.coverage(xyz, self.sheet_faces, g.shirt, g.n - g.shirt)
            lifted_card = xyz[:, g.shirt :, 2].amin(1)
            wrapped = folded & (wrap >= 0.95)
            stage = torch.stack(
                (
                    tucked & released,
                    wrapped & released,
                    (lifted > 0.035) & (lifted_card > 0.035),
                ),
                1,
            )
            strict = placed & wrapped
            score = score + wrap
            extra = {"wrapped_fraction": wrap, "board_clearance": lifted_card}
        return (
            score,
            stage,
            strict,
            {
                "gap": gap,
                "width": width,
                "length": length,
                "sleeve": sleeve,
                "height": hi[:, 2],
                "clearance": lifted,
                "placed": placed,
                **extra,
            },
        )

    @torch.no_grad()
    def step(self, action=None, *, grip=None, fingers=None):
        """Use bounded normalized joint velocities and needle extensions, or the built-in controller."""
        if self.frame >= self.horizon:
            raise RuntimeError("Call reset() after the episode")
        trim_targets(self.trim, fingers)
        if grip is not None:
            if (
                self.grip is None
                or grip.shape != self.grip.shape
                or grip.device != self.device
                or grip.dtype != torch.float32
            ):
                raise ValueError(
                    "Use a CUDA float32 (worlds, 2) closure tensor with articulated hands"
                )
            self.grip.copy_(grip.clamp(0.0, 1.0))
        elif self.grip is not None:
            self.grip.fill_(1.0)
        if action is None:
            self.mode.zero_()
        else:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    f"Pass a {tuple(self.action_space.shape)} float32 tensor on the environment GPU"
                )
            self.action_space.copy_(action)
            self.mode.fill_(1)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame += 1
        obs = self.observe()
        score, stage, strict, info = self.potential(obs)
        self.passed[:, 0] |= stage[:, 0]
        for j in range(1, self.passed.shape[1]):
            self.passed[:, j] |= stage[:, j] & self.passed[:, j - 1]
        legal = (
            (self.peak[:, 0] <= 1.001)
            & (self.cloth_invalid == 0)
            & (self.rigid_invalid == 0)
            & (self.peak[:, 2] <= 0.0)
            & (self.peak[:, 4] < 1.0)
        )
        if self.grip is not None:
            legal &= self.collision == 0
            legal &= (self.hand_load[:, :2] > 1.0).all(1)
        strict &= legal & self.passed.all(1)
        self.stable = (self.stable + 1) * strict
        done = self.stable >= 10
        reward = score - self.last + (self.stable == 10).float()
        self.last = score
        timeout = torch.full_like(done, self.frame == self.horizon) & ~done
        info.update(stages=self.passed, success=done, legal=legal)
        return obs, reward, done, timeout, info
