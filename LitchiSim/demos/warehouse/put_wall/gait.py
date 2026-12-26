"""Foot-pinned lateral steps between the three stations."""

from dataclasses import dataclass
import math

import numpy as np


def smooth(u):
    return u**3 * (10. + u * (-15. + 6. * u))


@dataclass(frozen=True)
class Walk:
    start_y: float
    end_y: float
    steps: int
    swing_s: float = .37

    @classmethod
    def between(cls, start, end):
        return cls(start, end, max(1, math.ceil(abs(end - start) / .205)))

    @property
    def duration(self):
        return 2 * self.steps * self.swing_s

    def sample(self, elapsed):
        progress = np.clip(elapsed / self.duration, 0., 1.)
        step = min(int(2 * self.steps * progress), 2 * self.steps - 1)
        u = 2 * self.steps * progress - step
        stride = (self.end_y - self.start_y) / self.steps
        base = self.start_y + (step // 2) * stride
        fraction = smooth(u)
        lead = 0 if stride > 0 else 1
        feet = np.full(2, base)
        height = np.zeros(2)
        if step % 2 == 0:
            feet[lead] += stride * fraction
            height[lead] = .048 * math.sin(math.pi * u) ** 2
            pelvis = base + stride * .5 * fraction
        else:
            feet[lead] += stride
            feet[1 - lead] += stride * fraction
            height[1 - lead] = .048 * math.sin(math.pi * u) ** 2
            pelvis = base + stride * (.5 + .5 * fraction)
        bias = math.copysign(.023, stride) * math.sin(math.pi * u) ** 2
        pelvis += bias if step % 2 else -bias
        lowering = .042 * math.sin(math.pi * progress) ** .8
        return pelvis, -lowering, feet, height
