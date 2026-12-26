"""Device-side eddy braking and work accounting for MuJoCo Warp joints."""

import math

import numpy as np
import warp as wp

from .device import cuda_device


@wp.func
def drag_force(
    center: wp.float64,
    speed: wp.float64,
    lo: wp.float64,
    hi: wp.float64,
    length: wp.float64,
    damping: wp.float64,
):
    half = length * wp.float64(0.5)
    overlap = wp.max(wp.float64(0.0), wp.min(hi, center + half) - wp.max(lo, center - half))
    return -damping * (overlap / length) * speed


@wp.kernel
def _apply(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    applied: wp.array2d(dtype=float),
    q_index: int,
    v_index: int,
    radius: wp.float64,
    offset: wp.float64,
    lo: wp.float64,
    hi: wp.float64,
    length: wp.float64,
    dt: wp.float64,
    damping: wp.array(dtype=wp.float64),
    work: wp.array(dtype=wp.float64),
    speeds: wp.array(dtype=wp.float64),
    peak: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    x = wp.float64(q[e, q_index])
    center = offset + x
    jac = wp.float64(1.0)
    if radius > wp.float64(0.0):
        center = offset - radius * wp.sin(x)
        jac = -radius * wp.cos(x)
    speed = jac * wp.float64(v[e, v_index])
    force = drag_force(center, speed, lo, hi, length, damping[e])
    applied[e, v_index] = wp.float32(jac * force)
    work[e] -= force * speed * dt
    speeds[e] = speed
    peak[e] = wp.max(peak[e], wp.abs(speed))


class EddyBrakeBatch:
    """One conductor per environment. Radius zero denotes a linear guide.

    For a hinge the plate centre is offset - radius * sin(q). Apply the
    velocity Jacobian to the force as well, preserving power. Own the chosen
    applied joint-force entry. Mechanical integration belongs to MuJoCo Warp.
    """

    def __init__(self, brake, num_envs, *, device, radius_m=0.0, offset_m=0.0):
        if not math.isfinite(radius_m) or radius_m < 0 or not math.isfinite(offset_m):
            raise ValueError("invalid conductor geometry")
        if isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer)) or num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.device = cuda_device(device)
        self.brake = brake
        self.radius = float(radius_m)
        self.offset = float(offset_m)
        self.damping = wp.full(num_envs, value=brake.damping_Ns_m, dtype=wp.float64, device=self.device)
        self.work = wp.zeros_like(self.damping)
        self.speed = wp.zeros_like(self.damping)
        self.peak = wp.zeros_like(self.damping)

    def apply(self, data, dt, q_index, v_index):
        b = self.brake
        if data.qpos.device != self.device or len(data.qpos) != len(self.work):
            raise ValueError("joint state and brake must have the same device and world count")
        if (
            not math.isfinite(dt)
            or dt <= 0
            or not 0 <= q_index < data.qpos.shape[1]
            or not 0 <= v_index < data.qvel.shape[1]
        ):
            raise ValueError("positive timestep and valid joint indices required")
        wp.launch(
            _apply,
            len(self.work),
            device=self.device,
            inputs=[
                data.qpos,
                data.qvel,
                data.qfrc_applied,
                int(q_index),
                int(v_index),
                self.radius,
                self.offset,
                b.field_min_m,
                b.field_max_m,
                b.conductor_length_m,
                dt,
                self.damping,
                self.work,
                self.speed,
                self.peak,
            ],
        )

    def reset(self):
        self.work.zero_()
        self.speed.zero_()
        self.peak.zero_()

    def validate(self):
        joules = self.work.numpy()
        if not np.isfinite(joules).all() or np.any(joules < 0):
            raise RuntimeError("invalid dissipated energy in eddy brake")
