"""Replay a thermal policy against the coupled Panda, free glass and particle solver."""

import torch
import warp as wp

from .coupled_hand import RATE, _Grip
from .scene import build
from .thermal_policy import ThermalPolicy


@wp.kernel(enable_backward=False)
def _secure(stats: wp.array(dtype=_Grip), q: wp.array2d(dtype=float), origin: wp.vec2,
            rate: int, ok: wp.array(dtype=bool)):
    i = wp.tid()
    s = stats[i]
    # Same end-of-episode requirements as the coupled hand validator.
    upright = 1. - 2. * (q[i, 4] * q[i, 4] + q[i, 5] * q[i, 5])
    offset = wp.length(wp.vec2(q[i, 0], q[i, 1]) - origin)
    ok[i] = (float(s.opposed) > .95 * float(s.airborne) and s.collision < .01
             and s.late_contact < .01 and s.late_support > float(rate) * .25
             and wp.abs(q[i, 2]) < .002 and upright > .999 and offset < .025
             and s.peak_tilt > 1.134464 and s.airborne > 4 * rate)


class TrainingBatch(ThermalPolicy):
    use_warp_stream = True

    def __init__(self, num_envs, device, seed=0):
        del seed
        super().__init__(num_envs, device)
        self.setup = build(self.cfg)
        self.runtime = r = self.setup.runtime_backend
        self.now = 0
        self.hand = h = r.readout.hand_motion
        self.s0 = r.accounting.initial_source_mass
        self.d0 = r.accounting.initial_destination_mass
        self.u = wp.to_torch(h.residual)
        self.q = wp.to_torch(h.rigid.data.qpos)
        self.a = wp.to_torch(r.device_accounting.sums)
        self.ok = wp.zeros(num_envs, dtype=wp.bool, device=device)
        self._sense()

    def _sense(self):
        a = self.a
        self.src, self.dose, self.retained = a[:, 0], a[:, 1], a[:, 5]
        self.spill, self.flight = a[:, 2] + a[:, 6], a[:, 3] + a[:, 7]
        self.mean = self.target + a[:, 8] / (self.dose + self.retained).clamp_min(1.e-12)
        self.low, self.high = a[:, 10], a[:, 11]
        w, x, y, z = self.q[:, 3:7].unbind(1)
        self.tilt = torch.atan2(2. * (w*y + x*z), 1. - 2.*(x*x + y*y))
        self.tick = wp.to_torch(self.hand.tick) // round(RATE * self.dt)

    def reset(self, mask=None):
        # Newton builds its grid offsets during the first solve. No warm
        # start exists to clear in the freshly constructed initial state.
        if not self.now:
            return
        if mask is None:
            self.now = 0
            self.runtime.reset()
            self.held.zero_()
        else:
            self.runtime.reset(wp.from_torch(mask.contiguous(), dtype=wp.bool))
            self.held.masked_fill_(mask, 0)
        self._sense()

    def step(self, actions):
        old = self.progress()
        self.u.copy_(actions.clamp(-1., 1.))
        r, h = self.runtime, self.hand
        # Use the sensor clock for accounting only. Each hand and paddle
        # advances from its own tick, including after a partial reset.
        r.readout.step(self.now * self.dt, {})
        self.now += 1
        r.update_metrics(self.now * self.dt)
        self._sense()
        wp.launch(_secure, self.n, inputs=[h.stats, h.rigid.data.qpos, wp.vec2(*h.origin[:2]),
                                         int(RATE), self.ok], device=self.device)
        # Sparse grid and GIMP failures are batch-wide and sticky. Reject
        # every affected step and surface the cause at the export boundary.
        parallel = r.readout.parallel
        grid = wp.to_torch(parallel._sticky_status).view(torch.int32)
        gimp = wp.to_torch(parallel.native_solver.gimp_failure_status).view(torch.int32)
        bad = ((grid != 0) | (gimp != 0) | (wp.to_torch(h.rigid.invalid) != 0) | (wp.to_torch(r.device_accounting.errors) != 0)
               | (wp.to_torch(r.readout.thermal_sensor.errors) != 0))
        return self.outcome(old, bad, wp.to_torch(self.ok))

    def close(self):
        try:
            if self.now:
                self.runtime.readout.parallel.validate()
        finally:
            self.setup.close()
