"""Analytic grip motion and seeded, continuous births; all values use SI units."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MotionSpec:
    fill_start_s: float = 1.
    fill_end_s: float = 5.
    lift_start_s: float = 6.
    lift_end_s: float = 7.
    shake_end_s: float = 11.
    end_s: float = 12.
    lift_m: float = .10
    shake_amplitude_m: float = .03
    shake_frequency_hz: float = 1.
    shake_ramp_s: float = .5
    emitter_lanes_per_outlet: int = 1
    emitter_lane_spacing_m: float = 0.
    emitter_z_m: float = .24
    emitter_half_width_m: float = .032
    emitter_row_spacing_m: float = .014
    downward_speed_m_s: float = .42
    lateral_speed_m_s: float = 0.
    seed: int = 20261008

    def validate(self):
        if (not np.isfinite(list(vars(self).values())).all()
                or not 0 < self.fill_start_s < self.fill_end_s < self.lift_start_s < self.lift_end_s < self.shake_end_s < self.end_s
                or min(self.lift_m,self.shake_amplitude_m,self.shake_frequency_hz,self.shake_ramp_s,
                    self.downward_speed_m_s,self.emitter_half_width_m,self.emitter_row_spacing_m) <= 0
                or type(self.emitter_lanes_per_outlet) is not int or self.emitter_lanes_per_outlet < 1
                or self.lateral_speed_m_s < 0
                or self.emitter_lane_spacing_m < 0
                or (self.emitter_lanes_per_outlet > 1 and self.emitter_lane_spacing_m <= 0)
                or 2*self.shake_ramp_s > self.shake_end_s-self.lift_end_s):
            raise ValueError('invalid phase boundaries or motion parameters')


def _smooth(t, start, duration):
    u = np.clip((t-start)/duration,0.,1.)
    return u**3*(10-15*u+6*u*u), 30*u*u*(1-u)**2/duration


def grip_offset(t_s: float, spec: MotionSpec) -> tuple[np.ndarray, np.ndarray]:
    lift, lift_v = _smooth(t_s,spec.lift_start_s,spec.lift_end_s-spec.lift_start_s)
    up, up_v = _smooth(t_s,spec.lift_end_s,spec.shake_ramp_s)
    down, down_v = _smooth(t_s,spec.shake_end_s-spec.shake_ramp_s,spec.shake_ramp_s)
    envelope, envelope_v = up*(1-down), up_v*(1-down)-up*down_v
    phase = 2*np.pi*spec.shake_frequency_hz*(t_s-spec.lift_end_s)
    x = spec.shake_amplitude_m*envelope*np.sin(phase)
    vx = spec.shake_amplitude_m*(envelope_v*np.sin(phase)+envelope*2*np.pi*spec.shake_frequency_hz*np.cos(phase))
    return np.array([x,0.,spec.lift_m*lift]), np.array([vx,0.,spec.lift_m*lift_v])


def emitter_columns(spec: MotionSpec) -> np.ndarray:
    """Two banks of three outlets clear the naturally folding central rim."""
    centers = np.array([(x,y,spec.emitter_z_m) for x in (-spec.emitter_half_width_m,spec.emitter_half_width_m)
        for y in (-spec.emitter_row_spacing_m,0.,spec.emitter_row_spacing_m)])
    offsets = (np.arange(spec.emitter_lanes_per_outlet) - (spec.emitter_lanes_per_outlet-1)/2)*spec.emitter_lane_spacing_m
    lanes = np.array([(x,y,0.) for x in offsets for y in offsets])
    return (centers[:,None]+lanes[None]).reshape(-1,3)


def emission_schedule(count: int, radius_m: float, spec: MotionSpec):
    """Separated outlet lanes with a validated, configurable birth rate."""
    spec.validate()
    if count < 0 or radius_m <= 0:
        raise ValueError('invalid grain count or radius')
    times = spec.fill_start_s+np.arange(count)*(spec.fill_end_s-spec.fill_start_s)/max(count,1)
    columns = emitter_columns(spec)
    separation = np.linalg.norm(columns[:,None,:2]-columns[None,:,:2], axis=-1)
    np.fill_diagonal(separation, np.inf)
    if separation.min() <= 2*radius_m+.001:
        raise ValueError('emitter columns overlap at the chosen grain radius and jitter')
    positions = columns[np.arange(count)%len(columns)].copy()
    positions[:,:2] += np.random.default_rng(spec.seed).uniform(-.0005,.0005,(count,2))
    if count > len(columns) and (times[len(columns)]-times[0])*spec.downward_speed_m_s <= 2*radius_m:
        raise ValueError('birth rate overlaps consecutive grains in an emitter column')
    velocities = np.zeros((count,3))
    velocities[:,2] = -spec.downward_speed_m_s
    if spec.lateral_speed_m_s:
        # A seeded, balanced inlet velocity spread acts only at birth.
        # It is not a post-step scattering force or position correction.
        rng = np.random.default_rng(spec.seed + 1)
        lateral = rng.uniform(-spec.lateral_speed_m_s, spec.lateral_speed_m_s, (count, 2))
        lateral -= lateral.mean(axis=0) if count else 0.
        velocities[:, :2] = lateral
    return times, positions, velocities
