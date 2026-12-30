"""Roll out live Newton films with one set of collision buffers per CUDA group."""

import math

import warp as wp

from . import shot
from .bag import BagSimulation, BagSpec
from .device_drawstring import Load
from .scene import load_inputs


@wp.kernel(enable_backward=False)
def _initialize(rest: wp.array(dtype=wp.vec3), initial: wp.array(dtype=Load),
                stride: int, q: wp.array(dtype=wp.vec3), loads: wp.array(dtype=Load)):
    i = wp.tid()
    q[i] = rest[i % stride]
    if i < loads.shape[0]:
        loads[i] = initial[0]


@wp.kernel(enable_backward=False)
def _check(q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), loads: wp.array(dtype=Load),
           stride: int, failed: wp.array(dtype=int)):
    i = wp.tid()
    e = i // stride
    if not wp.isfinite(q[i]) or not wp.isfinite(v[i]):
        wp.atomic_or(failed, e, 1)
    if i % stride == 0:
        s = loads[e]
        scalars = s.contents + s.velocity + s.rise + s.speed + s.pull_n + s.gather + s.pitch + s.sling_n + s.support_n
        if not (wp.isfinite(scalars) and wp.isfinite(s.lip) and wp.isfinite(s.left) and wp.isfinite(s.right)):
            wp.atomic_or(failed, e, 2)


class StreamingBags:
    """Keep current film, adaptive integrator and drawstring state on the GPU.

    The recorded demo retains all triangles for every frame for mesh scoring.
    Here a training loop reads the live fields and owns its own observations.
    Groups share an integration clock and read-only geometry. Each group
    rebuilds the BVH from its own current positions before the first substep.
    """

    def __init__(self, cfg, *, width=16):
        sim = cfg["sim"]
        n = sim.get("num_envs", 1)
        if any(type(x) is not int or x < 1 for x in (width, n)):
            raise ValueError("use positive integer world and group sizes")
        if cfg.get("robot", {}).get("dynamic"):
            raise ValueError("offline motor replay does not support live control")
        self.num_envs, self.width = n, min(width, n)
        if n % self.width:
            raise ValueError("world count must be a multiple of the CUDA group size")
        duration = float(sim.get("duration", shot.FRAMES / shot.FPS))
        if not math.isfinite(duration) or not 2 <= round(duration * shot.FPS) <= shot.FRAMES:
            raise ValueError(f"sim.duration must cover 2..{shot.FRAMES} shot frames")
        self.frames = round(duration * shot.FPS)
        geometry, plan = load_inputs(cfg)
        # Two slots satisfy the recorded builder without allocating a movie.
        # Live control uses the full FK plan and never calls _record.
        self.sim = b = BagSimulation(BagSpec.from_config(cfg), geometry, plan, frames=2,
                                     device=sim.get("device"), num_envs=self.width)
        self.device, self.stride, self.dt = b.device, b.stride, b.dt
        self.preroll_frames = b.spec.preroll_frames
        if b.drawstring is None:
            raise ValueError("streaming requires a force-driven drawstring")
        d = b.drawstring
        with wp.ScopedDevice(self.device):
            self.q = wp.empty(n * b.stride, dtype=wp.vec3)
            self.v = wp.empty_like(self.q)
            self.previous_v = wp.empty_like(self.q)
            self.poses = wp.empty(n, dtype=wp.transform)
            self.loads = wp.empty(n, dtype=Load)
            self.clock = wp.zeros_like(b.clock)
            self.mass = wp.full(n, b.spec.contents_mass_kg, dtype=float)
            self.friction = wp.full(n, b.spec.grip_friction, dtype=float)
            self.failed = wp.zeros(n, dtype=int)
            self.controls = wp.empty((n, *d.controls.shape[1:]), dtype=wp.vec4)
            for i in range(0, n, self.width):
                wp.copy(self.controls[i:i+self.width], d.controls)
        self.reset()

    def reset(self):
        """Reset all worlds. Keep device-side policy inputs and material parameters."""
        b = self.sim
        b.reset()
        wp.launch(_initialize, self.q.size, device=self.device,
                  inputs=[b.model.particle_q, b.drawstring.initial, b.stride, self.q, self.loads])
        for i in range(0, self.num_envs, self.width):
            wp.copy(self.poses[i:i+self.width], b.model.body_q)
        self.v.zero_()
        self.previous_v.zero_()
        self.clock.zero_()
        self.failed.zero_()
        self.frame = 1

    def step(self, *, preroll=False):
        """Enqueue one physical frame, freezing the hand clock only during settling."""
        if preroll and self.frame != 1:
            raise RuntimeError("settling must precede the first moving frame")
        if not preroll and self.frame >= self.frames:
            raise RuntimeError("end of recorded hand controls")
        b, w = self.sim, self.width
        d, s = b.drawstring, b.state[0]
        for i in range(0, self.num_envs, w):
            j = i + w
            lo, hi = i * self.stride, j * self.stride
            # Both rigid slots and both sets of pins are written by drive_solids.
            # Forces, normals, BVH and contact candidates are rebuilt in _advance.
            wp.copy(b.clock, self.clock)
            wp.copy(d.controls, self.controls[i:j])
            wp.copy(d.mass, self.mass[i:j])
            wp.copy(d.friction, self.friction[i:j])
            wp.copy(d.state, self.loads[i:j])
            wp.copy(s.particle_q, self.q[lo:hi])
            wp.copy(s.particle_qd, self.v[lo:hi])
            wp.copy(b.solver.particle_vel_prev, self.previous_v[lo:hi])
            b._advance()
            wp.copy(self.q[lo:hi], s.particle_q)
            wp.copy(self.v[lo:hi], s.particle_qd)
            wp.copy(self.previous_v[lo:hi], b.solver.particle_vel_prev)
            wp.copy(self.loads[i:j], d.state)
            wp.copy(self.poses[i:j], s.body_q)
        wp.launch(_check, self.q.size, device=self.device,
                  inputs=[self.q, self.v, self.loads, self.stride, self.failed])
        if not preroll:
            wp.copy(self.clock, b.clock)
            self.frame += 1

    def validate(self):
        """Check numerical state and peak collision use, separately from task success."""
        peaks = self.sim.contact_peaks()
        bad = self.failed.numpy().nonzero()[0]
        if len(bad):
            raise RuntimeError(f"nonfinite state in {len(bad)} worlds, first {bad[0]}")
        return peaks
