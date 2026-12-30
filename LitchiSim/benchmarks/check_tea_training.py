"""CUDA regression for the reduced tea strainer. Requires the native tea assets."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from demos.food.tea.training import TrainingBatch


@contextmanager
def _device_only():
    """Catch explicit Python host reads and CPU copies during control and reset."""
    copy = wp.copy

    def checked(dest, src, *args, **kwargs):
        if not dest.device.is_cuda or src.device != dest.device:
            raise AssertionError("nonlocal Warp transfer")
        return copy(dest, src, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(wp, "copy", checked))
        for obj, name in (
            (torch.Tensor, "cpu"), (torch.Tensor, "item"), (torch.Tensor, "numpy"),
            (wp.array, "numpy"), (wp, "synchronize_device"), (wp, "synchronize"),
        ):
            stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
        yield


def _retention(points):
    # Independent CPU evaluation using the source cavity profile, at the
    # declared verification boundary. Points are relative to the pot rim.
    path = Path(__file__).resolve().parents[1] / "data/runtime/tea/physics.npz"
    with np.load(path, allow_pickle=False) as pot:
        heights = 0.25 * pot["cavity_heights"]
        radii = 0.25 * pot["cavity_radii"]
        floor = 0.25 * (pot["floor_position"][2] + pot["floor_half_height"])
    radius = np.linalg.norm(points[..., :2], axis=-1)
    z = points[..., 2] + heights[-1]
    return ((z >= floor - 0.00015) & (z <= heights[-1] + 0.00015)
            & (radius <= np.interp(z, heights, radii) + 0.00015)).mean(axis=1)


def check(batch):
    initial = batch.observe()
    mask = torch.arange(8, device=batch.device) == 7
    weak = 2.0**-24
    first = None
    total = torch.zeros(8, device=batch.device)
    for k in range(batch.horizon):
        with _device_only():
            actions = batch.nominal_actions()
            actions[1:3, 0] = weak
            actions[2, 3] = -1.0
            actions[3, :2] = 1.0
            actions[4, :] = 0.0
            actions[5, 3] = 0.3
            actions[6, 4] = 0.3
            reward, success, failure = batch.step(actions)
            total += reward
            obs = batch.observe()
        assert reward.dtype == obs.dtype == torch.float32 and obs.shape == (8, 24)
        assert success.dtype == failure.dtype == torch.bool
        assert all(a.shape == (8,) and a.device == batch.device for a in (reward, success, failure))
        if k == 0:
            first = obs
            assert obs[0, 0] == 1 and obs[1, 0] == 0 and obs[3, 1] > obs[0, 1]
        if k == 86:
            assert 0 < batch.emitted[0] < 50 and batch.emitted[4] == 0
            assert obs[5, 16] > obs[0, 16] and obs[6, 17] > obs[0, 17]
            assert torch.equal(obs[0], obs[7]) and torch.equal(batch.leaves[0], batch.leaves[7])
            with _device_only():
                batch.reset(mask)
                after = batch.observe()
            assert torch.equal(after[:7], obs[:7]) and torch.equal(after[7], initial[7])
            assert batch.clock[7] == 0 and batch.clock[0] == 87
            assert batch.emitted[7] == 0 and torch.count_nonzero(batch.leaves[7]) == 0
        if k == 87:
            assert torch.equal(obs[7], first[7])
    assert torch.isfinite(obs).all() and torch.isfinite(total).all()
    assert success[:2].all() and failure[2] and not success[2:5].any()
    assert (batch.emitted[:4] == 50).all() and batch.emitted[4] == 0
    assert batch.clock[0] == batch.horizon and batch.clock[7] == batch.horizon - 87
    assert total[0] > total[4] > total[2]
    np.testing.assert_allclose(_retention(batch.leaves[:4].cpu().numpy()), obs[:4, 13].cpu(), atol=1.e-6)
    # A released, loaded liner sags further than the empty one. Its
    # time-local normal reaction balances the independently computed weight.
    assert obs[1, 4] < obs[4, 4] and obs[4, 7] == 0.0
    with np.load(Path(__file__).resolve().parents[1] / "data/runtime/tea/scene.npz") as scene:
        width, depth, _ = np.ptp(scene["tea_leaf_vertices"] * 0.25, axis=0)
    weight = 500 * width * depth * 0.02 * 9.81
    np.testing.assert_allclose(obs[1, 7].item(), weight, rtol=0.05)

    with _device_only():
        batch.reset(None)
        restored = batch.observe()
        # Open one outlet immediately and leave the other closed.
        actions = torch.zeros_like(actions)
        actions[0, 2] = 1.0
        actions[2, 2] = 1.0
        actions[2, 3] = -0.5
        for _ in range(3):
            batch.step(actions)
        pulse = batch.observe()
    assert torch.equal(restored, initial)
    assert pulse[0, 12] > 0 and pulse[1, 12] == 0
    assert not torch.equal(batch.cloth[0], batch.cloth[1])
    # A fast, off-center discharge builds a stack. Verify it settles in
    # velocity as well as position, including parcels resting on other ones.
    for _ in range(52):
        _, success, failure = batch.step(actions)
    stack = batch.leaves[2, :, 2]
    assert stack.max() - stack.min() > 0.015
    assert success[2] and not failure[2] and batch.observe()[2, 14] >= 0.9
    print("PASS tea grip, lift, release, supply, aim, spill, load, stack, cavity checks and asynchronous reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    sim = TrainingBatch(8, args.device)
    try:
        check(sim)
    finally:
        sim.close()
