"""CUDA regression for the bounded-cost shovel training discretization.

Run from the project root with python -m benchmarks.check_shovel_training.
The gallery's separate Newton scene still has its own timed verification.
"""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import torch
import warp as wp

from demos.household.shovel_snow.training import TrainingBatch


def _snapshot(batch):
    return [a.clone() for a in (batch.position, batch.velocity, batch.volume_ratio, batch.damage,
                                batch.indentation, batch.lifted, batch.observe(), batch.diagnostics)]


def _guard():
    # These Python guards complement a separate CUDA transfer trace.
    stack = ExitStack()
    for obj, name in ((wp.array, "numpy"), (torch.Tensor, "item"), (torch.Tensor, "cpu"),
                      (torch.Tensor, "numpy"), (torch.Tensor, "__bool__"), (torch.cuda, "synchronize")):
        stack.enter_context(patch.object(obj, name, side_effect=AssertionError(f"host call {name}")))
    return stack


def check(device):
    b = TrainingBatch(6, device)
    single = TrainingBatch(1, device)
    try:
        assert (b.obs_dim, b.action_dim, b.dt, b.horizon) == (24, 3, 0.05, 208)
        a = b.nominal_actions()
        a[1, 0] = -1.0        # Brake at the entrance.
        a[2, 1] = 1.0         # Lift before entering the snow.
        a[4, 2] = 1.0         # Lateral trim.
        a[5, 0] = 0.35        # Partial speed.
        mask = torch.tensor([False, True, False, True, False, True], device=b.device)
        initial = _snapshot(b)
        mass = b.mass.clone()
        gravity = torch.zeros_like(b.velocity[:, 0])
        gravity[:, 2] = -9.81 * b.dt * mass.sum()
        momentum = torch.zeros_like(gravity)
        rows, single_rows, errors, damage, volumes = [], [], [], [], []
        positions, velocities, labels = [], [], []
        with _guard():
            for k in range(b.horizon):
                if k == 102:
                    a[3, 0] = -1.0  # Hold the loaded blade.
                r, success, failure = b.step(a)
                single.step(single.nominal_actions())
                o = b.observe()
                assert o.shape == (6, 24) and o.dtype == torch.float32 and o.device == b.device
                assert r.dtype == torch.float32 and success.dtype == failure.dtype == torch.bool
                assert r.shape == success.shape == failure.shape == (6,)
                assert r.device == success.device == failure.device == b.device
                single_rows.append(single.observe()[0])
                rows.append(torch.cat((o, b.diagnostics, r[:, None], success[:, None], failure[:, None]), 1))
                positions.append(b.position[0].clone())
                velocities.append(b.velocity[0].clone())
                labels.append(b.lifted[0].clone())
                damage.append(b.damage.clone())
                volumes.append(b.volume_ratio.clone())
                current = (b.velocity * mass[None, :, None]).sum(1)
                blade, basal, floor = b.diagnostics[:, :9].chunk(3, dim=1)
                errors.append(current - momentum - gravity - floor + blade - basal)
                momentum = current
        history = torch.stack(rows)
        assert torch.isfinite(history).all() and torch.isfinite(b.position).all()
        torch.testing.assert_close(history[:, 0, :24], torch.stack(single_rows), rtol=0, atol=0)
        residual = torch.stack(errors).abs().max().item()
        assert residual < 1.0e-5, residual
        assert torch.equal(mass, b.mass)
        assert torch.all(torch.diff(torch.stack(damage), dim=0) >= 0)
        assert torch.all(torch.diff(torch.stack(volumes), dim=0) <= 0)
        assert b.damage[0].sum() > 0 and b.volume_ratio[0].min() < 1.0
        assert b.indentation[0].sum() > 0 and b.indentation[1:3].sum() == 0
        # Only the low blade expends work against the frozen layer.
        assert history[29, 0, 1] < history[29, 2, 1] - 0.1
        assert history[29, 0, 14] < -0.1 and history[29, 2, 14] == 0.0
        assert torch.equal(b.position[1], initial[0][1])
        assert history[:, 1, 0].max() == 0 and history[:, 1, 38].abs().max() == 0
        assert history[:, 2, 18].max() == 0 and history[:, 2, 40].any()
        assert history[90, 4, 6] > history[90, 0, 6] + 0.08
        assert history[-1, 5, 0] < history[-1, 0, 0]
        assert history[-1, 3, 1] == 0 and history[-1, 3, 19] > 0.8
        assert not history[:, [1, 2, 3], 39].any()
        assert history[:, 0, 39].any() and not history[:, 0, 40].any()
        assert history[-1, 0, 20] > 0.8 and history[-1, 0, 19] < 0.2 * history[-1, 0, 18]
        # At least part of the bite must fly freely. A complete 50 ms
        # interval should satisfy the semi-implicit gravity update in
        # position and velocity without blade or floor impulses.
        x, v = torch.stack(positions), torch.stack(velocities)
        g = torch.tensor([0.0, 0.0, -9.81], device=b.device)
        dv = v.diff(dim=0) - b.dt * g
        dx = x.diff(dim=0) - b.dt * v[:-1] - 0.5 * b.dt ** 2 * (1 + 1 / 12) * g
        free = (dv.norm(dim=-1) < 1.0e-4) & (dx.norm(dim=-1) < 1.0e-5)
        flight = free & (x[:-1, :, 2] > 0.06) & torch.stack(labels)[:-1].bool()
        assert (mass * flight.any(dim=0)).sum() > 0.2
        before = _snapshot(b)
        with _guard():
            b.reset(mask)
            single.reset(mask[1:2])
            after = _snapshot(b)
            restarted = b.step(b.nominal_actions())
            reference = single.step(single.nominal_actions())
        for orig, old, new in zip(initial, before, after, strict=True):
            assert torch.equal(orig[mask], new[mask]) and torch.equal(old[~mask], new[~mask])
        # Replaying from a masked reset must also restore hidden motor and score history.
        torch.testing.assert_close(b.observe()[mask], single.observe().expand(3, -1), rtol=0, atol=0)
        for new, expected in zip(restarted, reference, strict=True):
            assert torch.equal(new[mask], expected.expand(3))
        b.reset(None)
        for orig, new in zip(initial, _snapshot(b), strict=True):
            assert torch.equal(orig, new)
        print(f"PASS shovel training. Max momentum residual {residual:.3g} N s, "
              f"settled beyond target {history[-1, 0, 20].item():.3f} kg.")
    finally:
        b.close()
        single.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    check(parser.parse_args().device)
