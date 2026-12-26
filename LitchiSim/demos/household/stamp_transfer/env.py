"""CUDA observations and actions for the right-handed printing bench."""

import math

import torch
import warp as wp

from litchisim.engine.robot.panda_precision import CudaAction

from .model import MOTIF, PAGE, REST
from .motion import FPS, SECONDS, N
from .station import Station


class Env(CudaAction):
    """One policy step integrates 20 torque-controlled steps. Reset the batch together."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        seconds=SECONDS,
        ink=1.0,
        spread=False,
        seed=179,
        skip=False,
        drop=False,
        depth=0.003,
        shift=0.0,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("An indexed CUDA device is required")
        if not (
            0.0 <= ink <= 1.0
            and -0.02 <= depth <= 0.006
            and abs(shift) <= 0.08
            and 0.0 < seconds <= SECONDS
            and math.isclose(round(seconds * FPS), seconds * FPS, abs_tol=1.0e-6)
        ):
            raise ValueError("Check duration, pad saturation, shift and depth")
        self.num_envs = num_envs
        self.horizon = round(seconds * FPS)
        self.ticks = N
        self.params = {
            "seconds": seconds,
            "ink": ink,
            "spread": spread,
            "seed": seed,
            "skip": skip,
            "drop": drop,
            "depth": depth,
            "shift": shift,
        }
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs, **self.params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.mode = wp.to_torch(s.enabled)
        self.action_space = wp.to_torch(s.user)
        self.trim = wp.to_torch(s.trim)
        self.rest = torch.tensor(REST, device=self.device, dtype=torch.float32)
        self.goal = torch.tensor(
            MOTIF + PAGE[:2], device=self.device, dtype=torch.float32
        )
        d = s.arm.data
        self.views = {
            k: wp.to_torch(v)
            for k, v in {
                "q": d.qpos,
                "v": d.qvel,
                "u": d.ctrl,
                "load": s.load,
                "ink": s.reservoir,
                "dose": s.dose,
                "acquired": s.acquired,
                "image": s.image,
                "center": s.center,
                "peak": s.peak,
                "impulse": s.impulse,
                "grip": s.grip,
                "invalid": s.arm.invalid,
            }.items()
        }
        self.stable = torch.zeros(num_envs, device=self.device, dtype=torch.int32)
        self.last = self.evaluate()[0]

    def observe(self):
        return dict(self.views)

    def reset(self):
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station.reset()
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.stable.zero_()
        self.last = self.evaluate()[0]
        return self.observe()

    def evaluate(self):
        o = self.views
        peak = o["peak"]
        xyz = o["q"][:, 27:30]
        pressure = o["load"][:, :3]
        pinched = (pressure[:, 0] > 0.15) & (pressure[:, 1:].sum(-1) > 0.15)
        distance = torch.linalg.vector_norm(xyz - self.rest, dim=-1)
        speeds = o["v"][:, 27:]
        speed = torch.linalg.vector_norm(speeds[:, :3], dim=-1)
        spin = torch.linalg.vector_norm(speeds[:, 3:], dim=-1)
        mark = torch.linalg.vector_norm(o["center"][:, :, :2] - self.goal, dim=-1)
        quality = o["dose"].clamp(max=1.0) * torch.exp(-mark.square() / 0.0002)
        stamped = (o["dose"] > 0.25).all(-1) & (mark < 0.009).all(-1)
        carried = peak[:, 4] > 0.065
        released = (pressure.sum(-1) < 0.05) & (o["grip"][:, 0] < 0.12)
        # Require a stable upright block with the relief bearing on the tray.
        returned = (
            (distance < 0.008)
            & released
            & (o["load"][:, 17] > 0.05)
            & (speed < 0.015)
            & (spin < 0.5)
        )
        legal = (
            (o["invalid"] == 0)
            & (peak[:, 0] <= 1.001)
            & (peak[:, 1] < 1.0e-5)
            & (peak[:, 2] < 0.0003)
            & (peak[:, 3] < 0.0035)
            & (peak[:, 5] < 0.07)
            & torch.isfinite(o["q"]).all(1)
        )
        ready = legal & carried & stamped & returned
        score = (
            0.15 * pinched.float()
            + 0.35 * carried.float()
            + 0.5 * o["acquired"].clamp(max=1.0).mean(1)
            + quality.mean(1)
            + 0.5 * (returned & stamped).float()
            - (~legal).float()
        )
        return (
            score,
            ready,
            {
                "legal": legal,
                "carried": carried,
                "stamped": stamped,
                "returned": returned,
                "placement": distance,
                "speed": speed,
                "spin": spin,
                "mark_error": mark.amax(-1),
                "minimum_dose": o["dose"].amin(-1),
                "pinched": pinched,
            },
        )
