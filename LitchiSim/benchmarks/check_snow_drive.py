"""Check mixed path commands, native MPM stepping, selective reset and bond history."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.household.shovel_snow.scene import build


def check(steps=6):
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/shovel_snow.yaml").read_text())
    cfg["sim"]["num_envs"] = 2
    setup = build(cfg)
    b = setup.runtime_backend
    device = b.drive.device
    stride = b.solver.n_particles // 2
    commands = wp.array([1., 0.], dtype=float, device=device)
    swap = wp.array([0., 1.], dtype=float, device=device)
    reset = wp.array([True, False], dtype=wp.bool, device=device)

    def snapshot():
        state = b.solver.state_0
        return [a.numpy().copy().reshape(2, -1) for a in (
            state.particle_q, state.particle_qd, state.mpm.particle_Jp, state.mpm.particle_elastic_strain,
            b.solver.model.mpm.yield_stress, b.damage.broken, state.body_q, b.drive.phase, b.drive.peak)]

    try:
        initial = snapshot()
        assert stride == initial[2].shape[1]
        # Restrict the assertion to Python-visible device-to-host reads.
        guard = "unexpected host array read"
        with patch.object(wp.array, "numpy", side_effect=AssertionError(guard)):
            for _ in range(steps):
                b.advance(commands)
        b.native.check_sparse_grid_rebuild_status()
        before = snapshot()
        assert all(np.isfinite(a).all() for a in before)
        assert before[-2][0, 0] > 0.0 and before[-2][1, 0] == 0.0
        assert np.any(before[0][1] != initial[0][1])
        with patch.object(wp.array, "numpy", side_effect=AssertionError(guard)):
            b.reset(reset)
        for a, old, new in zip(initial, before, snapshot(), strict=True):
            np.testing.assert_array_equal(a[0], new[0])
            np.testing.assert_array_equal(old[1], new[1])
        with patch.object(wp.array, "numpy", side_effect=AssertionError(guard)):
            b.advance(swap)
        b.native.check_sparse_grid_rebuild_status()
        phase = b.drive.phase.numpy()
        assert phase[0] == 0.0 and phase[1] > 0.0
        assert all(np.isfinite(a).all() for a in snapshot())
        b.reset()
        for a, new in zip(initial, snapshot(), strict=True):
            np.testing.assert_array_equal(a, new)
        print("PASS snow", stride, "particles/world", steps, "steps, masked reset, swapped drive and full reset")
    finally:
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=6)
    check(parser.parse_args().steps)
