"""Native negative controls for the CUDA cloth and carrier grips."""

from pathlib import Path
import argparse
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from litchisim.engine.backend.custom.device import cuda_device


def check(device, case, cache):
    if case == "tea":
        from demos.food.tea.scene import build
    else:
        from demos.household.plastic_bag.scene import build
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / f"{case}.yaml").read_text())
    cfg["sim"].update(device=str(device), num_envs=2)
    if case == "tea" and cache:
        cfg["collision"]["cache_dir"] = cache
    setup = build(cfg)
    backend = setup.runtime_backend
    grip = backend.grip
    try:
        if case == "tea":
            cmd = wp.array([40., 1.e-7], dtype=float, device=device)
            steps = backend.gpu.p.release + 2
            expected = [0, 1]
        else:
            for _ in range(backend.spec.preroll_frames):
                setup.warmup_step()
            cmd = wp.array([grip.default, grip.default, 0., grip.default], dtype=float, device=device)
            expected = [0, 0, 1, 0]
            steps = 8
        with patch.object(wp.array, "numpy", side_effect=AssertionError("unexpected CUDA read")):
            for k in range(steps):
                setup.step(k*setup.dt, {"grip_normal_n": cmd})
        print(case, "peak N", grip.peak.numpy(), "lost", grip.released.numpy())
        np.testing.assert_array_equal(grip.released.numpy(), expected)
        if case == "tea":
            mass = backend.model.particle_mass.numpy().reshape(2, -1)[:, backend.pin_ids]
            assert not mass[0].any() and (mass[1] > 0.).all()
            setup.step(steps * setup.dt, {})
            assert grip.released.numpy().all()
            backend.gpu.capacity(backend)
        else:
            q = backend.state[0].particle_q.numpy().reshape(2, -1, 3)[:, backend.grid["grips"]]
            gap = (q[0] - q[1]).mean(axis=1)
            assert gap[0, 2] > .01 and np.linalg.norm(gap[1]) < .001, gap
            backend.contact_peaks()
        with patch.object(wp.array, "numpy", side_effect=AssertionError("unexpected reset read")):
            backend.reset()
        assert not grip.released.numpy().any() and not grip.peak.numpy().any()
        setup.step(0., {})
        assert not grip.released.numpy().any()
        print("PASS", case, "mixed grip, real release and reset")
    finally:
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("tea", "plastic_bag"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", help="Optional writable Newton SDF cache for tea")
    args = parser.parse_args()
    check(cuda_device(args.device), args.case, args.cache)
