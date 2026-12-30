"""Residual wrist and finger control on the native two-dropper experiment."""

from pathlib import Path

import torch
import warp as wp
import yaml

from litchisim.engine.backend.custom.capillary_batch import CapillaryState
from .gpu import _Record
from .hand_dropper import Loop
from .scene import build


@wp.kernel(enable_backward=False)
def _read(
    which: int, state: wp.array(dtype=CapillaryState), history: wp.array(dtype=_Record),
    track: wp.array2d(dtype=Loop), sample: wp.array3d(dtype=float),
    asp: wp.float64, dose: wp.float64, drops: int, balance: wp.float64,
    obs: wp.array3d(dtype=float), ok: wp.array2d(dtype=bool), error: wp.array2d(dtype=bool),
):
    i = wp.tid()
    a = history[i]
    b = state[i]
    h = track[i, which]
    parking = wp.vec3(0.32 + 0.22 * float(which), 0.042, 0.063)
    tip = wp.vec3(sample[i, which, 0], sample[i, which, 1], sample[i, which, 2])
    stow = wp.length(tip - parking)
    clearance = wp.min(float(a.gap), h.gap)
    bad = a.invalid != 0 or a.worst > balance
    error[i, which] = bad
    ok[i, which] = (not bad and clearance >= 0.001 and h.held >= 8.0 and stow <= 0.006
                    and h.entered != 0 and b.peak >= asp and a.received >= dose
                    and a.emitted >= drops and a.spilled <= wp.float64(1.e-12))
    obs[i, which, 0] = float(b.pressure - wp.float64(101325.0)) * .0001
    obs[i, which, 1] = float(b.liquid) * 1.e6
    obs[i, which, 2] = float(b.peak) * 1.e6
    obs[i, which, 3] = float(a.received) * 1.e6
    obs[i, which, 4] = float(a.spilled) * 1.e6
    obs[i, which, 5] = float(a.emitted) / 36.0
    obs[i, which, 6] = h.held / 12.0
    obs[i, which, 7] = stow * 5.0
    obs[i, which, 8] = wp.clamp(clearance * 100.0, -1.0, 1.0)
    obs[i, which, 9] = float(h.entered)


class TrainingBatch:
    action_dim, dt, horizon = 7, 0.04, 720

    def __init__(self, num_envs, device, seed=0):
        del seed
        self.device, self.n = device, num_envs
        cfg = yaml.safe_load((Path(__file__).parents[3] / "configs/pipette_transfer_pair.yaml").read_text())
        cfg["sim"].update(device=str(device), num_envs=num_envs)
        self.setup = build(cfg)
        self.pair = self.setup.runtime_backend
        g = self.pair.hw.gpu
        self.tool = wp.zeros((num_envs, 2, 10), dtype=float, device=device)
        self.ok = wp.zeros((num_envs, 2), dtype=bool, device=device)
        self.error = wp.zeros_like(self.ok)
        self.features, self.status, self.invalid = map(wp.to_torch, (self.tool, self.ok, self.error))
        self.clock = wp.to_torch(g.stages.clock)
        self.residual = wp.to_torch(g.residual)
        self.sample = wp.to_torch(g.sample)
        self.loads = wp.to_torch(g.loads)
        self.q = wp.to_torch(g.rigid.data.qpos)
        self.v = wp.to_torch(g.rigid.data.qvel)
        self.obs_dim = 1 + 34 + self.loads.shape[1] + self.q.shape[1] + self.v.shape[1]
        self._sense()

    def _sense(self):
        pair = self.pair
        limits = pair.cfg["verification"]
        for j, flow in enumerate(pair.flows):
            wp.launch(_read, self.n, inputs=[
                j, flow.states, flow.records, pair.hw.gpu.track, pair.hw.gpu.sample,
                limits["minimum_aspirated_m3"], limits["minimum_received_m3"],
                limits["minimum_drops"], limits["maximum_mass_balance_error_m3"],
                self.tool, self.ok, self.error,
            ], device=self.device)

    def reset(self, mask=None):
        self.pair.reset(None if mask is None else wp.from_torch(mask.contiguous(), dtype=wp.bool))
        self._sense()

    def nominal_actions(self):
        return torch.zeros_like(self.residual)

    def observe(self):
        return torch.cat(((self.clock.float()/self.pair.duration)[:, None], self.q, self.v * .1,
                          self.sample.flatten(1), self.loads * .05, self.features.flatten(1)), dim=1)

    def _progress(self):
        # Changes in measured volume and the final return to the stand.
        f = self.features
        return (f[..., 2] + 4. * f[..., 3] - 5. * f[..., 4]
                + .15 * f[..., 6] + f[..., 3] * torch.exp(-12. * f[..., 7])).sum(1)

    def step(self, actions):
        start = self._progress()
        self.residual.copy_(actions.clamp(-1., 1.))
        for _ in range(10):
            self.pair.step()
        self._sense()
        error = self.invalid.any(1) | (wp.to_torch(self.pair.hw.gpu.rigid.invalid) != 0)
        end = self.clock >= self.pair.duration - .0005
        success = end & self.status.all(1) & ~error
        failure = error | (end & ~success)
        reward = self._progress() - start - .002 * actions.square().mean(1)
        reward += 3. * success - failure.float()
        return reward, success, failure

    def close(self):
        self.setup.close()
