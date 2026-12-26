"""Recorded joint-space consistency checks shared by quality and offline audit."""
import numpy as np

from .joint_control import ARM
from .joint_space import JOINT_NAMES


def analyze(q, timestamps, limits):
    q = np.asarray(q, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if (q.ndim != 2 or q.shape[1] != 54 or len(q) < 2
            or timestamps.shape != (len(q),) or not np.isfinite(q).all()
            or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)):
        raise ValueError('Joint trace requires finite (T,54) positions and strictly increasing timestamps')
    dt = np.diff(timestamps)
    delta = np.diff(q, axis=0)
    velocity = delta / dt[:, None]
    # Interval-average velocities live at interval midpoints. Do not divide
    # their difference by a nominal dt, or assume an unknown pre-record velocity.
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) * .5)[:, None]
    values = dict(jump=np.abs(delta), speed=np.abs(velocity), acceleration=np.abs(acceleration))
    metrics = {}
    for kind, array in values.items():
        tolerance = dict(jump=2e-6, speed=1e-4, acceleration=.02)[kind]
        exceeded = array > limits.vector(kind) + tolerance
        maximum = int(np.argmax(array)) if array.size else None
        frame, joint = np.unravel_index(maximum, array.shape) if maximum is not None else (None, None)
        metrics[kind] = dict(
            violating_intervals=int(np.any(exceeded, axis=1).sum()),
            violating_components=int(exceeded.sum()),
            arm_max=float(array[:, ARM].max()) if array.size else 0.,
            hand_max=float(array[:, ~ARM].max()) if array.size else 0.,
            worst=(dict(frame=int(frame), time_s=float(timestamps[frame]),
                        joint=JOINT_NAMES[joint], magnitude=float(array[frame, joint]),
                        limit=float(limits.vector(kind)[joint])) if maximum is not None else None))
    bad = np.any(values['jump'] > limits.vector('jump') + 2e-6, axis=1)
    examples = []
    for i in np.flatnonzero(bad)[:20]:
        joint = int(np.argmax(values['jump'][i] / limits.vector('jump')))
        examples.append(dict(frame=int(i), time_s=float(timestamps[i]), dt_s=float(dt[i]),
                             joint=JOINT_NAMES[joint], from_rad=float(q[i, joint]),
                             to_rad=float(q[i + 1, joint]), delta_rad=float(abs(delta[i, joint]))))
    return dict(compatible=not any(m['violating_intervals'] for m in metrics.values()),
                frames=len(q), transitions=len(q)-1, duration_s=float(timestamps[-1]-timestamps[0]),
                metrics=metrics, jump_examples=examples)
