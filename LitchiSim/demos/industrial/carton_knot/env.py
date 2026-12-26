"""Synchronous 25 Hz batched control with device-resident contact sensing."""

import torch
import warp as wp

from litchisim.engine.robot.panda_grasp import trim_targets

from .station import Station


@wp.func
def triangle(a: wp.vec3, b: wp.vec3, c: wp.vec3):
    return wp.atan2(
        wp.dot(wp.cross(a, b), c), 1.0 + wp.dot(a, b) + wp.dot(b, c) + wp.dot(c, a)
    )


@wp.kernel
def winding(p: wp.array2d[wp.vec3], result: wp.array[float]):
    # Gauss integral of two open arcs, expressed in turns. A diagnostic,
    # independent of the controller and never used by the contact solve.
    e, i = wp.tid()
    a = p[e, i]
    b = p[e, i + 1]
    x = wp.normalize(a - p[e, 86])
    y = wp.normalize(b - p[e, 86])
    total = wp.float32(0.0)
    for j in range(87, 128):
        u = wp.normalize(a - p[e, j])
        v = wp.normalize(b - p[e, j])
        total += triangle(x, y, v) + triangle(v, u, x)
        x = u
        y = v
    wp.atomic_add(result, e, total / (2.0 * wp.pi))


class Env:
    def __init__(self, num_envs=1, device="cuda:0", **params):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Specify an indexed CUDA device")
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.num_envs = num_envs
        self.ticks = 40
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs, **params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.horizon = s.length // self.ticks
        self.frame = 0
        self.trim = wp.to_torch(s.trim)
        self.mode = wp.to_torch(s.mode)
        self.action_space = wp.to_torch(s.user)
        self.views = {
            name: wp.to_torch(array)
            for name, array in {
                "q": s.d.qpos,
                "v": s.d.qvel,
                "u": s.d.ctrl,
                "reaction": s.d.qfrc_constraint,
                "rope": s.line,
                "rope_v": s.velocity,
                "box": s.cart,
                "sensors": s.log,
                "patches": s.patches,
                "material": s.material,
                "stop": s.stop,
                "peak": s.peak,
                "invalid": s.sim.invalid,
                "target": s.ref,
                "grip": s.grip,
            }.items()
        }
        self.stable = torch.zeros(num_envs, dtype=torch.int32, device=self.device)
        self.wind = wp.zeros(num_envs, dtype=float, device=str(self.device))
        self.views["turns"] = wp.to_torch(self.wind)
        self.dim = torch.tensor([0.226, 0.302, 0.059], device=self.device)
        self.measure()
        self.last = self.potential()[0]

    def observe(self):
        return dict(self.views)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.stable.zero_()
        self.measure()
        self.last = self.potential()[0]
        return self.observe()

    def measure(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.wind.zero_()
            wp.launch(winding, (self.num_envs, 41), [self.station.line, self.wind])
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)

    def potential(self):
        ob = self.views
        b = ob["box"]
        sensor = ob["sensors"]
        p = ob["peak"]
        clear = b[:, 2] - (b[:, 5:12:3].abs() * self.dim).sum(1) - 0.025
        legal = (
            (ob["invalid"] == 0)
            & (ob["stop"] == 0)
            & (sensor[:, 9] == 0)
            & (sensor[:, 10] < 0.001)
            & (sensor[:, 11] < 0.10)
            & (p[:, 2] <= 1.001)
            & (p[:, 3] < 1.0e-4)
            & (p[:, 4] < 1.001)
            & torch.isfinite(b).all(1)
        )
        turns = ob["turns"].abs()
        wrapped = (turns > 1.25) & (sensor[:, 8] > 0)
        # Downward reactions on the fingers measure the load carried by
        # each pinch. Closing both hands alone cannot satisfy the lift.
        threshold = 0.20 * ob["material"][:, 2] * 9.81
        bimanual = (
            (ob["grip"] > 0.5).all(1)
            & (sensor[:, 12:14] > 0.5).all(1)
            & (-sensor[:, 2] > threshold)
            & (-sensor[:, 5] > threshold)
        )
        up = (clear > 0.05) & (sensor[:, 6] < 0.01)
        ready = bimanual & up & wrapped & legal
        score = (
            turns.clamp(0.0, 2.0) * 0.35
            + wrapped.float() * 0.3
            + clear.clamp(0.0, 0.14) * wrapped * 5.0
            + 0.25 * ready
            - 0.7 * (~legal).float()
        )
        return (
            score,
            ready,
            {
                "legal": legal,
                "clearance": clear,
                "bimanual": bimanual,
                "wrapped": wrapped,
                "airborne": up,
            },
        )

    @torch.no_grad()
    def step(self, action=None, *, fingers=None):
        if self.frame >= self.horizon:
            raise RuntimeError("Reset before the next episode")
        trim_targets(self.trim, fingers)
        if action is None:
            self.mode.zero_()
        else:
            if (
                action.shape != self.action_space.shape
                or action.device != self.device
                or action.dtype != torch.float32
            ):
                raise ValueError(
                    f"Expected {tuple(self.action_space.shape)} float32 on {self.device}"
                )
            self.action_space.copy_(action)
            self.mode.fill_(1)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            for _ in range(self.ticks):
                self.station.step()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.measure()
        self.frame += 1
        score, ready, info = self.potential()
        self.stable = (self.stable + 1) * ready
        reward = score - self.last + (self.stable == 38).float()
        self.last = score
        info["success"] = self.stable >= 38
        done = info["success"] | ~info["legal"]
        return (
            self.observe(),
            reward,
            done,
            torch.full_like(done, self.frame == self.horizon) & ~done,
            info,
        )
