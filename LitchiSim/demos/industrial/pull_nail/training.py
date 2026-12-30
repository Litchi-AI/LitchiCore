"""Residual arm control and constant-memory native-rate scoring of the claw tasks."""

import torch
import warp as wp

from .device import Recording
from .scene import HEIGHT
from .simulate import make_batch


@wp.kernel(enable_backward=False)
def _measure(x: Recording, ticks: wp.array(dtype=int), length: int, driving: int,
             h: wp.array2d(dtype=float)):
    # At 4 kHz the load peaks and the start of each impact can lie between policy steps.
    # h holds grip ticks, drift, speed, and task-specific counters. Trace has one row.
    e = wp.tid()
    i = ticks[e]
    a = x.trace
    grip = a[e, 0, 1] > .05 and a[e, 0, 2] > .05
    if i > 800 and grip:
        h[e, 0] += 1.
    h[e, 1] = wp.max(h[e, 1], a[e, 0, 23])
    h[e, 2] = wp.max(h[e, 2], a[e, 0, 29])
    if driving != 0:
        # Contact groups separated by >60 ms. Preserve the face height 2 ms ago.
        depth = a[e, 0, 14]
        if i == 0:
            h[e, 3] = depth
        if a[e, 0, 25] > 1.:
            if h[e, 4] == 0. or i - int(h[e, 5]) > 240:
                if h[e, 4] == 0. and wp.abs(depth - h[e, 3]) >= .10:
                    h[e, 6] = 1.
                h[e, 4] += 1.
                offset = wp.length(wp.vec2(a[e, 0, 26], a[e, 0, 27]))
                prior = h[e, 10+i%8] if i >= 8 else h[e, 10]
                speed = (prior - a[e, 0, 28]) * 4. / float(wp.max(1, wp.min(i, 8)))
                if not grip or offset >= 5. or speed <= .15:
                    h[e, 6] = 1.
                h[e, 7] = depth
                h[e, 8] = float(wp.min(i+80, length-1))
            h[e, 5] = float(i)
        if h[e, 4] > 0. and i == int(h[e, 8]):
            advance = depth - h[e, 7]
            h[e, 9] += advance
            if advance <= .35:
                h[e, 6] = 1.
        h[e, 10+i%8] = a[e, 0, 28]
    else:
        # Loaded pry ticks, first clearance, last claw, peak carried height,
        # last landing and any violation in the final 200 ms. +1 reserves zero.
        claw = a[e, 0, 4] + a[e, 0, 5] + a[e, 0, 6] > .004
        if a[e, 0, 3] > .5 and a[e, 0, 4] > .02 and a[e, 0, 5] > .02 and a[e, 0, 22] > 0.:
            h[e, 3] += 1.
        clear = a[e, 0, 21] > 0.
        if clear and h[e, 4] == 0.:
            h[e, 4] = float(i+1)
        if claw:
            h[e, 5] = float(i+1)
            h[e, 6] = wp.max(h[e, 6], a[e, 0, 21])
        landed = clear and a[e, 0, 8] > .01
        if landed:
            h[e, 7] = float(i+1)
        if i >= length-801 and (claw or not landed):
            h[e, 8] = 1.


class TrainingBatch:
    """Command seven bounded joint target offsets. The native solver supplies all loads."""

    action_dim = 7
    substeps = 160
    dt = .04
    driving = False
    make = staticmethod(make_batch)

    def __init__(self, num_envs, device, seed=0):
        del seed
        self.n = num_envs
        self.b = b = self.make(num_envs=num_envs, device=str(device), record=False)
        self.horizon, remainder = divmod(b.length, self.substeps)
        if remainder or b.hz != 4000 or b.capture.frame_stride != self.substeps:
            raise ValueError("native scoring requires 4 kHz physics and 25 Hz recording")
        self.history = wp.zeros((num_envs, 18), dtype=float, device=device)
        b.capture.poses = wp.zeros((num_envs, 6, b.m.nq), dtype=float, device=device)
        b.measure = self._measure
        self.h = wp.to_torch(self.history)
        self.frames = wp.to_torch(b.capture.poses)
        self.u = wp.to_torch(b.drive.residual)
        self.tick = wp.to_torch(b.drive.index)
        self.q = wp.to_torch(b.rigid.data.qpos)
        self.v = wp.to_torch(b.rigid.data.qvel)
        self.trace = wp.to_torch(b.capture.trace)[:, 0]
        self.obs_dim = self.q.size(1) + self.v.size(1) + self.trace.size(1) + 7 + 1

    def _measure(self, b):
        wp.launch(_measure, self.n, inputs=[b.capture, b.drive.index, b.length,
                                            int(self.driving), self.history], device=b.rigid.device)

    def reset(self, mask=None):
        self.b.reset(None if mask is None else wp.from_torch(mask.contiguous(), dtype=wp.bool))
        if mask is None:
            self.h.zero_()
            self.frames.zero_()
        else:
            self.h.masked_fill_(mask[:, None], 0.)
            self.frames.masked_fill_(mask[:, None, None], 0.)

    def nominal_actions(self):
        return torch.zeros_like(self.u)

    def observe(self):
        return torch.cat((self.q, self.v * .1, torch.asinh(self.trace * .05),
                          self.u / .018, self.tick[:, None].float()/self.b.length), dim=1)

    def _passed(self):
        a, h, x = self.trace, self.h, self.b.capture
        passed = ((h[:, 0] > .98 * (self.b.length - 801)) & (h[:, 1] < 2.)
                  & (wp.to_torch(x.overlap) < .65) & ~(wp.to_torch(x.unknown) != 0).any(1))
        if self.driving:
            advance = a[:, 14] - h[:, 3]
            return (passed & (h[:, 2] < 1.) & (h[:, 4] == self.blows) & (h[:, 6] == 0)
                    & (advance > 14.) & (a[:, 14] > 24.) & (a[:, 14] < 27.)
                    & (h[:, 9] > .85 * advance) & (a[:, 28] > 20.))
        # Both endpoints of the nail must rest for the last six pose samples.
        w, xq, y, z = torch.nn.functional.normalize(self.frames[:, :, 68:72], dim=2).unbind(2)
        axis = torch.stack((2*(xq*z+w*y), 2*(y*z-w*xq), 1.-2*(xq*xq+y*y)), dim=2)
        tip = self.frames[:, :, 65:68] * 1000.
        ends = torch.stack((tip, tip + HEIGHT * axis), dim=2)
        last = (self.horizon-1) % 6
        motion = torch.linalg.vector_norm(ends - ends[:, last:last+1], dim=3).amax((1, 2))
        return (passed & (h[:, 3] > 400.) & (h[:, 4] > 0.) & (h[:, 5] > h[:, 4])
                & (h[:, 6] > 25.) & (h[:, 7] > h[:, 5]) & (h[:, 8] == 0.)
                & (axis[:, :, 2].abs().amax(1) < .2) & (motion < .20))

    def _progress(self):
        if self.driving:
            return (self.trace[:, 14] - self.h[:, 3]) / 15.
        return (self.h[:, 3] * .00025).clamp_max(.3) + self.h[:, 6].clamp_max(40.) / 32.

    def step(self, actions):
        previous = self._progress()
        self.u.copy_(actions.clamp(-1., 1.) * .018)
        self.b.step(self.substeps)
        end = self.tick >= self.b.length
        invalid = wp.to_torch(self.b.rigid.invalid) != 0
        success = end & self._passed() & ~invalid
        failure = invalid | (end & ~success)
        r = self._progress() - previous - .002 * actions.square().mean(1)
        return r + 2. * success - failure.float(), success, failure

    def close(self):
        self.b.measure = None
