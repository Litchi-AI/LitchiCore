"""CUDA observations and actions for the tabletop sand garden."""

import math

import torch
import warp as wp

from litchisim.engine.robot.panda_precision import CudaAction

from .model import FPS, SECONDS, TOP, N
from .station import Station


class Env(CudaAction):
    """Hold the rake between the thumb and fingertips through two distinct passes."""

    def __init__(
        self,
        num_envs=1,
        device="cuda:0",
        *,
        seconds=SECONDS,
        depth=0.003,
        shift=0.0,
        spread=False,
        seed=6,
        drop=False,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Use an indexed CUDA device")
        if not (
            -0.02 <= depth <= 0.006
            and abs(shift) <= 0.04
            and 0.0 < seconds <= SECONDS
            and math.isclose(round(seconds * FPS), seconds * FPS, abs_tol=1.0e-6)
        ):
            raise ValueError("Check duration, horizontal offset and tooth penetration")
        self.num_envs = num_envs
        self.horizon = round(seconds * FPS)
        self.ticks = N
        self.params = dict(
            seconds=seconds,
            depth=depth,
            shift=shift,
            spread=spread,
            seed=seed,
            drop=drop,
        )
        wp.init()
        self.cuda = torch.cuda.Stream(device=self.device)
        self.stream = wp.stream_from_torch(self.cuda)
        self.cuda.wait_stream(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(self.stream):
            self.station = s = Station(num_envs, **self.params)
        torch.cuda.current_stream(self.device).wait_stream(self.cuda)
        self.frame = 0
        self.mode = wp.to_torch(s.enabled)
        self.action_space = wp.to_torch(s.user)
        self.trim = wp.to_torch(s.trim)
        d = s.arm.data
        self.views = {
            k: wp.to_torch(v)
            for k, v in dict(
                q=d.qpos,
                v=d.qvel,
                u=d.ctrl,
                load=s.load,
                wrench=s.sand.wrench,
                height=s.sand.height,
                peak=s.peak,
                travel=s.travel,
                grip=s.grip,
                invalid=s.arm.invalid,
            ).items()
        }
        self.stable = torch.zeros(num_envs, device=self.device, dtype=torch.int32)
        self.baseline = wp.to_torch(s.sand.initial)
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
        track = o["travel"]
        load = o["load"]
        pinched = (load[:, 0] > 0.3) & (load[:, 1:].sum(-1) > 0.3)
        lifted = (track[:, 4] > TOP + 0.012) & (o["wrench"][:, 2] < 0.001)
        legal = (
            (o["invalid"] == 0)
            & (peak[:, 0] <= 1.001)
            & (peak[:, 1] < 1.0e-5)
            & (peak[:, 2] < 0.0003)
            & (peak[:, 3] < 0.0035)
            & (peak[:, 4] < 1.5)
            & (peak[:, 5] < 24.0)
            & torch.isfinite(o["q"]).all(1)
        )
        # Count excavated cells and raised banks independently of tool motion.
        delta = o["height"] - self.baseline
        cuts = (delta < -5000).sum((1, 2), dtype=torch.int32)
        banks = (delta > 5000).sum((1, 2), dtype=torch.int32)
        combed = (
            (track[:, 1] > 0.055)
            & (track[:, 2] > 0.039)
            & (track[:, 3] > 0.022)
            & (cuts >= 620)
            & (banks >= 620)
        )
        ready = legal & pinched & combed & lifted & (peak[:, 6] < 0.008)
        progress = (track[:, 1] / 0.065).clamp(max=1.0) + (track[:, 2] / 0.05).clamp(
            max=1.0
        )
        score = (
            0.4 * progress
            + 0.5 * torch.minimum(banks, cuts).float().clamp(max=1000.0) / 1000.0
            + 0.15 * pinched.float()
            + 0.3 * ready.float()
            - 2.0 * (~legal).float()
        )
        return (
            score,
            ready,
            dict(
                legal=legal,
                combed=combed,
                pinched=pinched,
                lifted=lifted,
                loaded_a=track[:, 1],
                loaded_b=track[:, 2],
                sand_impulse=track[:, 3],
                excavated=cuts,
                banks=banks,
            ),
        )
