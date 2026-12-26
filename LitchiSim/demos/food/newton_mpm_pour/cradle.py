"""Fixed-axis glass cradle for the Newton MPM pouring scenes."""

from __future__ import annotations

from math import cos, isfinite, radians, sin


class CradleMotion:
    """Prescribed motor position. The MPM boundary tracks its full rigid pose."""

    def __init__(self, shaft_height, grip_height, strokes):
        if (
            not 0 < grip_height < 0.14
            or not isfinite(shaft_height)
            or shaft_height <= grip_height
        ):
            raise ValueError("invalid carrier dimensions")
        self.shaft_height = shaft_height
        self.grip_height = grip_height
        end = 0.0
        for start, advance, hold, reverse, degrees in strokes:
            if (
                not all(map(isfinite, (start, advance, hold, reverse, degrees)))
                or start < end
                or min(advance, reverse) <= 0
                or hold < 0
                or abs(degrees) > 110
            ):
                raise ValueError(
                    "strokes need finite sequential times and travel within 110 degrees"
                )
            end = start + advance + hold + reverse
        self.strokes = strokes

    def sample(self, t):
        angle = 0.0
        for start, advance, hold, reverse, degrees in self.strokes:
            u = max(
                0.0,
                min(
                    1.0,
                    (t - start) / advance,
                    (start + advance + hold + reverse - t) / reverse,
                ),
            )
            angle += radians(degrees) * u * u * (3.0 - 2.0 * u)
        # Legacy motion input is Y-up. Rotation about -Z becomes world +Y.
        return (
            [
                -self.grip_height * sin(angle),
                self.shaft_height - self.grip_height * cos(angle),
                0.0,
            ],
            [0.0, 0.0, -sin(angle / 2), cos(angle / 2)],
        )

    prescribed_sample = sample
