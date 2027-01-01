"""Two views of the same contact trajectory, including the uncut wrist turn."""

import numpy as np

from demos.industrial.pull_nail.scene import M
from demos.industrial.pull_nail.simulate import FPS

from .motion import TURN


def camera(frames):
    t = frames / FPS

    def ease(a, b):
        x = np.clip((t - a) / (b - a), 0, 1)[:, None]
        return x * x * (3 - 2 * x)

    targets = np.full((len(t), 3), [42.0, 0, 132.0])
    offset = np.full_like(targets, [-272.0, -502.0, 178.0])
    push = ease(0, 1.64)
    offset += push * [49.0, 65.0, -6.0]
    # Hold the near side of the board in frame through all five later
    # impacts and the last rebound so the shrinking exposed length is visible.
    macro = (t >= 1.72) & (t < TURN - 0.16)
    targets[macro] = [-42.0, 0, 66.0]
    offset[macro] = [-59.0, -171.0, 41.0]
    # Use the same approach and release framing relative to the handoff.
    t = (frames - round(TURN * FPS)) / FPS
    # Maintain sight of the hand, solid head and nail together through the turn.
    change = (t >= -0.16) & (t < 2.56)
    arc = ease(0.04, 1.89)
    targets[change] = (
        [36.0, 0, 156.0]
        + arc * [-50.0, 0.0, 29.0]
        + (4 * arc * (1 - arc)) * [0.0, 0.0, 21.0]
    )[change]
    offset[change] = ([-236.0, -615.0, 175.0] + arc * [127.0, -23.0, 41.0])[change]
    fork = (t >= 2.56) & (t < 4.92)
    lift = ease(3.4, 5.0)
    targets[fork] = ([-35.0, 0, 47.0] + lift * [14.0, 0, 20.0])[fork]
    offset[fork] = ([-92.0, -166.0, 60.0] + lift * [42.0, -36.0, 0.0])[fork]
    carry = (t >= 4.92) & (t < 5.84)
    swing = ease(4.88, 5.92)
    targets[carry] = ([43.0, 0, 186.0] + swing * [10.0, 0, 22.0])[carry]
    offset[carry] = ([-226.0, -652.0, 212.0] + swing * [66.0, -55.0, 6.0])[carry]
    end = t >= 5.84
    fall = ease(5.98, 6.92)
    # Settle over the hole and the landing area with the claw still in frame.
    targets[end] = ([83.0, 0, 86.0] + fall * [-48.0, -4.0, -6.0])[end]
    offset[end] = ([-82.0, -248.0, 105.0] + fall * [-22.0, -4.0, 85.0])[end]
    stops = np.where(macro | fork | end, 1240.0, 820.0)
    return (targets + offset) * M, targets * M, stops
