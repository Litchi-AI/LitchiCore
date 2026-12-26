"""Simulation-only joint reset, jump rejection and physics-tick motion bounds.

No IK or learned-model dependencies. These limits are not hardware certification.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .joint_space import JOINT_DIM, JOINT_NAMES, canonical_joints

ARM = np.zeros(JOINT_DIM, dtype=bool)
ARM[:7] = ARM[27:34] = True
RESET_PROFILE = Path(__file__).resolve().parents[3] / 'configs/joint_reset_stem_up_173.json'


def load_reset_pose(episode=None):
    """Use the audited stem-up profile, or explicitly select an accepted HDF5."""
    if episode is None:
        data = json.loads(RESET_PROFILE.read_text())
        if data.get('schema') != 'tomato.joint_reset/v1' or data.get('units') != 'radians':
            raise ValueError('Invalid joint reset profile schema/units')
        q = canonical_joints(data['positions'], data['joint_names'])
        provenance = dict(profile=RESET_PROFILE.name, **data['provenance'])
    else:
        import h5py
        path = Path(episode).expanduser().resolve()
        with h5py.File(path, 'r') as archive:
            metadata = json.loads(archive['metadata'].attrs['extra'])
            if (archive.attrs.get('schema') != 'litchisim.cherry_tomato_pick.multirate/v1'
                    or not metadata.get('quality', {}).get('accepted')
                    or not metadata.get('terminated') or metadata.get('truncated')):
                raise ValueError('Joint reset requires a completed, quality-accepted demonstration')
            q = canonical_joints(archive['robot/joint_pos'][0], metadata.get('joint_names', ()))
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        provenance = dict(source_episode=str(path), source_episode_sha256=checksum)
    if q.shape != (JOINT_DIM,):
        raise ValueError('Joint reset must contain exactly 54 positions')
    provenance.update(units='radians', joint_names=list(JOINT_NAMES), positions=q.tolist())
    return q.astype(float), provenance


@dataclass(frozen=True)
class JointMotionLimits:
    arm_speed: float = 1.0  # rad/s
    hand_speed: float = 2.0
    arm_acceleration: float = 3.0  # rad/s^2
    hand_acceleration: float = 8.0
    arm_jump: float = .5  # rad, requested target minus current/previous target
    hand_jump: float = .8

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'joint {name} must be finite and positive')

    def vector(self, kind):
        return np.where(ARM, getattr(self, 'arm_' + kind), getattr(self, 'hand_' + kind))

    def check_jump(self, target, reference):
        target, reference = np.asarray(target, float), np.asarray(reference, float)
        if (target.shape != (JOINT_DIM,) or reference.shape != (JOINT_DIM,)
                or not np.isfinite(target).all() or not np.isfinite(reference).all()):
            raise ValueError('Joint command/reference must be finite 54-vectors')
        delta = np.abs(target - reference)
        thresholds = self.vector('jump')
        worst = int(np.argmax(delta / thresholds))
        if delta[worst] > thresholds[worst]:
            raise ValueError(f'joint_target_jump: {JOINT_NAMES[worst]}: '
                             f'{delta[worst]:.6f} rad exceeds {thresholds[worst]:.6f} rad; '
                             'target rejected before execution')


class JointMotionLimiter:
    """Persist velocity across 30 Hz targets; limit it at every physics tick.

    Semi-implicit integration with acceleration-reachable velocity intervals.
    Conservative stopping-distance bounds prevent crossing authored joint limits.
    An abrupt retarget may require braking past the new goal, never past a joint
    limit. Collision rollback/emergency stops deliberately override smoothness.
    """
    def __init__(self, initial, lower, upper, limits, *, jump_stop_enabled=True):
        self.limits = limits
        self.jump_stop_enabled = bool(jump_stop_enabled)
        self.q, self.lower, self.upper = (np.asarray(v, float).copy() for v in (initial, lower, upper))
        if (any(v.shape != (JOINT_DIM,) or not np.isfinite(v).all()
                for v in (self.q, self.lower, self.upper))
                or np.any(self.lower >= self.upper)
                or np.any(self.q < self.lower - 1e-6) or np.any(self.q > self.upper + 1e-6)):
            raise ValueError('Joint motion initial state/bounds are invalid')
        self.q = np.clip(self.q, self.lower, self.upper)
        self.velocity = np.zeros(JOINT_DIM)
        self.target = self.q.copy()
        self.nominal_speed = np.zeros(JOINT_DIM)
        self.peak_speed = np.zeros(JOINT_DIM)
        self.peak_acceleration = np.zeros(JOINT_DIM)
        self.limited_ticks = 0
        self.emergency_holds = 0

    def set_target(self, target, duration_s):
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError('Joint target duration must be finite and positive')
        target = np.asarray(target, float)
        # The simulation debug switch disables discontinuity rejection only;
        # malformed commands must never reach clipping or integration.
        if target.shape != (JOINT_DIM,) or not np.isfinite(target).all():
            raise ValueError('Joint command must be a finite 54-vector')
        if self.jump_stop_enabled:
            self.limits.check_jump(target, self.q)
        if np.any(target < self.lower - 1e-6) or np.any(target > self.upper + 1e-6):
            raise ValueError('Joint target exceeds authored limits')
        # Do not reset velocity at chunk or command boundaries.
        self.target = np.clip(target, self.lower, self.upper)
        self.nominal_speed = np.abs(self.target - self.q) / duration_s

    @staticmethod
    def _braking_speed(distance, acceleration, dt):
        # Stable root of v*dt + v^2/(2*a) <= distance.
        distance = np.maximum(distance, 0.)
        return 2. * acceleration * distance / (
            np.sqrt((acceleration * dt)**2 + 2. * acceleration * distance) + acceleration * dt)

    def advance(self, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Physics dt must be finite and positive')
        vmax, amax = self.limits.vector('speed'), self.limits.vector('acceleration')
        error = self.target - self.q
        desired = np.sign(error) * np.minimum(
            self.nominal_speed, self._braking_speed(np.abs(error), amax, dt))
        # Bounds are independent of the target, so a reversal near a joint
        # limit cannot request an infeasible instantaneous change of velocity.
        low = np.maximum(-vmax, self.velocity - amax * dt)
        high = np.minimum(vmax, self.velocity + amax * dt)
        low = np.maximum(low, -self._braking_speed(self.q - self.lower, amax, dt))
        high = np.minimum(high, self._braking_speed(self.upper - self.q, amax, dt))
        if np.any(low > high + 1e-10):
            raise RuntimeError('joint_motion_infeasible: cannot respect acceleration and position limits')
        velocity = np.clip(desired, low, high)
        self.limited_ticks += int(np.any(np.abs(velocity - error / dt) > 1e-8))
        acceleration = (velocity - self.velocity) / dt
        self.peak_speed = np.maximum(self.peak_speed, np.abs(velocity))
        self.peak_acceleration = np.maximum(self.peak_acceleration, np.abs(acceleration))
        self.q += velocity * dt
        self.velocity = velocity
        return self.q.copy()

    def emergency_hold(self, actual):
        self.q = np.asarray(actual, float).copy()
        self.target = self.q.copy()
        self.velocity.fill(0.)
        self.nominal_speed.fill(0.)
        self.emergency_holds += 1

    def summary(self):
        return dict(limits=asdict(self.limits), jump_stop_enabled=self.jump_stop_enabled,
                    limited_physics_ticks=self.limited_ticks,
                    emergency_holds=self.emergency_holds,
                    peak_commanded_speed_rad_s=self.peak_speed.tolist(),
                    peak_commanded_acceleration_rad_s2=self.peak_acceleration.tolist())
