"""Passive, low-speed drag on a conductor crossing a finite uniform field."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class LinearEddyBrake:
    """One-axis effective brake with a rectangular field and conductor footprint.

    The coefficient is measured or chosen at full conductor coverage. The
    caller supplies conductor centre and velocity relative to the field.
    The result is a force on the conductor along the positive measurement axis.
    """

    field_min_m: float
    field_max_m: float
    conductor_length_m: float
    damping_Ns_m: float

    def __post_init__(self):
        values = (self.field_min_m, self.field_max_m, self.conductor_length_m, self.damping_Ns_m)
        if not all(isfinite(v) for v in values):
            raise ValueError("eddy brake parameters must be finite")
        if self.field_max_m <= self.field_min_m or self.conductor_length_m <= 0:
            raise ValueError("field and conductor intervals must have positive length")
        if self.damping_Ns_m < 0:
            raise ValueError("magnetic damping must be nonnegative")

    def force_N(self, center_m: float, velocity_m_s: float) -> float:
        if not (isfinite(center_m) and isfinite(velocity_m_s)):
            raise ValueError("conductor position and velocity must be finite")
        half = 0.5 * self.conductor_length_m
        left = max(self.field_min_m, center_m - half)
        right = min(self.field_max_m, center_m + half)
        coverage = max(0.0, right - left) / self.conductor_length_m
        return -self.damping_Ns_m * coverage * velocity_m_s

    def batch(self, num_envs, *, device, radius_m=0., offset_m=0.):
        """Apply this brake directly to independent CUDA hinge or slide states."""
        from .eddy_current_batch import EddyBrakeBatch

        return EddyBrakeBatch(self, num_envs, device=device, radius_m=radius_m, offset_m=offset_m)
