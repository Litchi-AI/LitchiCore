"""Batched, fixed-topology Jacobi projection of tensile edge strain."""

import numpy as np
import warp as wp

from .device import cuda_device


@wp.kernel
def _load(q: wp.array(dtype=wp.vec3), result: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    result[i] = wp.vec3d(q[i])


@wp.kernel
def _jacobi(
    stride: int, offsets: wp.array(dtype=int), neighbors: wp.array(dtype=int),
    limits: wp.array(dtype=wp.float64), weights: wp.array(dtype=wp.float64),
    released: wp.array(dtype=int), q: wp.array(dtype=wp.vec3d), result: wp.array(dtype=wp.vec3d),
):
    k = wp.tid()
    i = k % stride
    free = released[k // stride] != 0
    p = q[k]
    correction = wp.vec3d()
    count = int(0)
    if free or weights[i] > wp.float64(0.0):
        for a in range(offsets[i], offsets[i+1]):
            j = neighbors[a]
            delta = q[k-i+j]-p
            length = wp.length(delta)
            if length > limits[a]:
                w = wp.where(free or weights[j] > wp.float64(0.0), wp.float64(.5), wp.float64(1.0))
                correction += w * (((length-limits[a])/length) * delta)
                count += 1
    result[k] = p + correction/wp.float64(wp.max(1, count))


@wp.kernel(enable_backward=False)
def _active_edges(stride: int, offsets: wp.array(dtype=int), neighbors: wp.array(dtype=int),
                  limits: wp.array(dtype=wp.float64), q: wp.array(dtype=wp.vec3d),
                  inverse: wp.array(dtype=float), degree: wp.array(dtype=int)):
    k = wp.tid()
    i = k % stride
    degree[k] = 0
    if inverse[k] > 0.0:
        n = int(0)
        for a in range(offsets[i], offsets[i+1]):
            if wp.length_sq(q[k-i+neighbors[a]]-q[k]) > limits[a] * limits[a]:
                n += 1
        degree[k] = n


@wp.kernel(enable_backward=False)
def _mass_projection(stride: int, offsets: wp.array(dtype=int), neighbors: wp.array(dtype=int),
                     limits: wp.array(dtype=wp.float64), q: wp.array(dtype=wp.vec3d),
                     inverse: wp.array(dtype=float), degree: wp.array(dtype=int),
                     result: wp.array(dtype=wp.vec3d)):
    k = wp.tid()
    i = k % stride
    p = q[k]
    correction = wp.vec3d()
    if degree[k] > 0:
        wi = wp.float64(inverse[k])
        for a in range(offsets[i], offsets[i+1]):
            j = k-i+neighbors[a]
            delta = q[j]-p
            length = wp.length(delta)
            if length > limits[a]:
                # A shared relaxation per edge gives equal and opposite
                # impulses even when the endpoint valences differ.
                denom = (wi + wp.float64(inverse[j])) * wp.float64(wp.max(degree[k], degree[j]))
                correction += delta * ((wi / denom) * ((length - limits[a]) / length))
    result[k] = p + correction


@wp.kernel
def _apply(
    q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
    projected: wp.array(dtype=wp.vec3d), dt: float,
):
    i = wp.tid()
    x = wp.vec3(projected[i])
    v[i] = v[i] + (x-q[i])/dt
    q[i] = x


class DeviceEdgeProjection:
    """Share rest data across worlds and allow independent release of the pin sets."""

    def __init__(self, limiter, num_envs, *, device, inverse_mass=None, released=None):
        if type(num_envs) is not int or num_envs <= 0:
            raise ValueError("positive integer world count required")
        self.device = cuda_device(device)
        self.stride = len(limiter.weights)
        self.count = num_envs * self.stride
        self.iterations = limiter.iterations
        # Match the source's two ordered add.at passes without scattering
        # floating-point atomics between two endpoints of the same edge.
        i, j = limiter.edges.T
        owners = np.r_[i, j]
        order = np.argsort(owners, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(owners, minlength=self.stride))]
        lengths = limiter.max_ratio * limiter.rest_lengths_m
        with wp.ScopedDevice(self.device):
            self.released = wp.zeros(num_envs, dtype=int) if released is None else released
            if self.released.shape != (num_envs,) or self.released.dtype != wp.int32 or self.released.device != self.device:
                raise ValueError("expected one CUDA release flag per world")
            self.inverse = inverse_mass
            if inverse_mass is not None:
                if inverse_mass.shape != (self.count,) or inverse_mass.device != self.device or inverse_mass.dtype != wp.float32:
                    raise ValueError("expected one CUDA inverse mass per node")
                self.degree = wp.empty(self.count, dtype=int)
            self.args = [self.stride, wp.array(offsets, dtype=int),
                         wp.array(np.r_[j, i][order], dtype=int),
                         wp.array(np.tile(lengths, 2)[order], dtype=wp.float64),
                         wp.array(limiter.weights, dtype=wp.float64), self.released]
            self.x = wp.empty(self.count, dtype=wp.vec3d)
            self.y = wp.empty_like(self.x)

    def project(self, q, v, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("positive timestep required")
        for buf in (q, v):
            if buf.shape != (self.count,) or buf.device != self.device or buf.dtype != wp.vec3:
                raise ValueError("expected flat CUDA vec3 array in per-world source order")
        x, y = self.x, self.y
        wp.launch(_load, self.count, inputs=[q, x], device=self.device)
        for _ in range(self.iterations):
            if self.inverse is None:
                wp.launch(_jacobi, self.count, inputs=[*self.args, x, y], device=self.device)
            else:
                args = [*self.args[:4], x, self.inverse, self.degree]
                wp.launch(_active_edges, self.count, inputs=args, device=self.device)
                wp.launch(_mass_projection, self.count, inputs=[*args, y], device=self.device)
            x, y = y, x
        wp.launch(_apply, self.count, inputs=[q, v, x, dt], device=self.device)
