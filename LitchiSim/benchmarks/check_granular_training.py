"""End-to-end CUDA checks for the opt-in granular bag training profile."""

import argparse
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from demos.laboratory.granular_bag import training_dynamics as dynamics
from demos.laboratory.granular_bag.training import TrainingBatch


def check_impulse(batch):
    # Use a real loaded state from the emitter, after the nominal episode.
    # Check one contact interval against the impulse of the whole fill.
    s, m = batch.state, batch.model
    v = wp.to_torch(s.v)[:m.n]
    before = v.clone()
    for kernel in (dynamics.pairs, dynamics.grains):
        wp.launch(kernel, dim=(batch.num_envs, m.n), inputs=[m, s],
                  device=batch.cuda, stream=wp.stream_from_torch(torch.cuda.current_stream(batch.device)))
    pair = wp.to_torch(s.pair)[:m.n].double()
    assert pair.norm(dim=1).max() > 0.02
    assert pair.sum(0).norm() < 2.e-5
    wall = wp.to_torch(s.reaction)[:m.n].double().sum(0)
    rate = ((v - before).double().sum(0) * (m.mass / m.dt))
    rate[2] += 9.81 * m.mass * m.n
    residual = rate + torch.stack([wall[0], wall[1], wall[2] + wall[3]])
    assert wall[2] + wall[3] < -7.5
    assert residual.norm() < 5.e-5, residual
    print(f"Pair resultant {pair.sum(0).norm().item():.3g} N, grain/wall residual {residual.norm().item():.3g} N")


def check(batch):
    b, s, m = batch, batch.state, batch.model
    assert (b.action_dim, b.obs_dim, b.horizon, b.dt) == (5, 28, 480, 1 / 30)
    assert abs(m.n * m.mass - 0.8064) < 1.e-6
    # Prepare matched inputs in advance. Worlds 0 and 10 stay identical.
    override = np.full((b.horizon, b.num_envs, b.action_dim), np.nan, dtype=np.float32)
    override[:, 1, 0] = -0.78  # weak left
    override[:, 2, 1] = -0.78  # weak right
    override[:, 3, 2] = -1.0   # closed hopper
    override[:, 4, 3] = 0.0    # stationary lift
    override[:, 5, 4] = 0.0    # stationary lateral carriage
    override[:, 6:9, 3:] = 0.0
    override[:6, 6:8, 3:] = [0.84, 0.267]    # rim across first outlet
    override[54:60, 7, 3:] = [-0.84, -0.267]  # move it away
    override[60:, 7, 2] = 1.0
    override[:6, 8, 4] = 0.70  # offset bag misses the stream
    override[195:, 9, :2] = -1.0  # drop the lifted bag
    override[:, 11, :2] = -0.4  # 12 N holds at rest, then slips during shaking
    override = torch.as_tensor(override, device=b.device)
    mask = torch.arange(b.num_envs, device=b.device) % 2 == 1
    history = []
    with patch.object(wp.array, "numpy", side_effect=AssertionError("simulation readback")):
        b.reset()
        initial = b.observe()
        for control in override.unbind():
            action = torch.where(control.isnan(), b.nominal_actions(), control)
            reward, success, failure = b.step(action)
            history.append((b.observe(), reward, success, failure))

    obs, reward, success, failure = (torch.stack(seq) for seq in zip(*history))
    assert obs.shape == (b.horizon, b.num_envs, b.obs_dim)
    assert reward.shape == success.shape == failure.shape == (b.horizon, b.num_envs)
    assert all(x.device == b.device for x in (obs, reward, success, failure))
    assert obs.dtype == reward.dtype == torch.float32 and success.dtype == failure.dtype == torch.bool
    assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
    assert torch.equal(obs[:, 0], obs[:, 10])
    assert not (success & failure).any()
    assert success[-1, 0] and not success[:, 1:10].any()
    assert not failure[:, 0].any() and not failure[:60, 1:3].any()
    assert failure[-1].tolist() == [False, True, True, False, False, False, False, False, True, True, False, True]
    assert not failure[:210, 11].any() and failure[210:330, 11].any()
    assert obs[-1, 1:3, 14:16].tolist() == [[0, 1], [1, 0]]
    assert obs[-1, 9, 14:16].sum() == 0 and wp.to_torch(s.bag)[9, 2:].max() < 0.002
    assert obs[:, 3, 16].max() == 0 and obs[:, 3, 19].max() == 0
    assert obs[:, 6, 16].max() == 0 and obs[:, 6, 19].sum() > 50
    assert obs[:, 7, 19].sum() > 5 and obs[-1, 7, 17] == 1
    assert obs[-1, 8, 18] > 0.9 and obs[-1, 8, 17] == 0
    assert obs[-1, 0, 17] == 1 and obs[-1, 0, 23] == 1 and obs[-1, 5, 23] < 0.05
    assert obs[-1, 4, 6:8].max() < 0.0 and obs[-1, 0, 6:8].min() > 0.75
    assert torch.all(obs[1:, :, 16] >= obs[:-1, :, 16])
    assert torch.all(obs[:, :, 17] + obs[:, :, 18] <= obs[:, :, 16] + 1.e-6)
    assert torch.equal(wp.to_torch(s.active).view(b.num_envs, m.n).sum(1), wp.to_torch(s.admitted))
    weight = (m.bag_mass + m.mass * m.n) * 9.81
    loads = wp.to_torch(s.demand).sum(1)
    assert (loads[:3] - weight).abs().max() < 0.02
    assert abs(loads[3] - 9.81 * m.bag_mass) < 0.02
    assert abs(obs[-1, 0, 22] * 10 - m.mass * m.n * 9.81) < 0.02
    returns = reward.sum(0)
    assert returns[0] > returns[5] > returns[4] > returns[3] > returns[1]
    print(f"Nominal return {returns[0].item():.3f}, static support {loads[0].item():.4f} N")

    # Reset all odd rows. Even rows keep their released grips, grains,
    # blocked flags, clocks and observations bit for bit.
    views = [wp.to_torch(x).reshape(b.num_envs, -1) for x in (
        s.q, s.v, s.active, s.pair, s.reaction, s.bag, s.speed, s.jaw, s.load, s.normal, s.demand,
        s.peak, s.lost, s.admitted, s.blocked, s.meter, s.travel, s.potential, s.tick)]
    previous = [x.clone() for x in views]
    with patch.object(wp.array, "numpy", side_effect=AssertionError("reset readback")):
        b.reset(mask)
        after = b.observe()
    assert torch.equal(after[mask], initial[mask])
    assert torch.equal(after[~mask], obs[-1, ~mask])
    for x, old in zip(views, previous):
        assert torch.equal(x[~mask], old[~mask])
    replay = []
    for _ in range(180):
        b.step(b.nominal_actions())
        replay.append(b.observe())
    replay = torch.stack(replay)
    assert torch.equal(replay[:, 1], obs[:180, 0])
    assert torch.equal(replay[:, 0], replay[:, 10])
    assert wp.to_torch(s.tick).tolist()[:2] == [660, 180]
    check_impulse(b)
    # A constant 0.5% lateral velocity bias would integrate to 7.5 mm
    # after two seconds. Compare feedback with a direct speed command.
    b.reset(None)
    for _ in range(60):
        action = b.nominal_actions()
        action[0, 4] += 0.005
        action[1, 4] = 0.005
        action[2, 4] -= 0.005
        b.step(action)
    x = wp.to_torch(s.jaw)[:, 0]
    assert 0.0 < x[0] < 0.001 and -0.001 < x[2] < 0.0
    assert 0.0074 < x[1] < 0.0076
    assert torch.equal(x[3:], torch.zeros_like(x[3:]))
    b.reset(None)
    assert torch.equal(b.observe(), initial)
    assert not wp.to_torch(s.active).any()
    print("PASS control, blockage, spill, slip, weight, conservation, isolation and reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    batch = TrainingBatch(12, args.device)
    try:
        check(batch)
    finally:
        batch.close()
