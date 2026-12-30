"""Exercise a real squeeze next to an unloaded hold, including the settling period."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import warp as wp
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.food.lychee.scene import build


def check(device, width):
    cfg = yaml.safe_load(Path("configs/lychee.yaml").read_text())
    cfg["device"] = device
    cfg["sim"].update(num_envs=2, worlds_per_batch=width, squeeze_scale=[1.0, 0.0])
    scene = build(cfg)
    task = scene.runtime_backend
    s = task.solver
    initial = s.q.numpy().copy()
    warmup = int(scene.warmup_seconds / scene.dt)
    steps = int(scene.duration / scene.dt)
    try:
        with device_only():
            for _ in range(warmup):
                scene.warmup_step()
        assert all(r["through_edges"] == 0 for r in task.reports())
        wp.synchronize_device(s.device)
        windows = []
        for group in np.array_split(np.arange(steps), 5):
            start = time.perf_counter()
            with device_only():
                for k in group:
                    scene.step(k * scene.dt, {})
            wp.synchronize_device(s.device)
            windows.append(time.perf_counter() - start)
        result = scene.verify()
        squeezed, hold = result["worlds"]
        assert squeezed["through_edges"] > 0 and hold["through_edges"] == 0, result
        # A single-world reset must not heal a neighbour's existing cracks.
        saved = [x.numpy()[0].copy() for x in (s.q, s.broke, s.damage, s.clock)]
        with device_only():
            task.reset(1)
        for value, ref in zip((s.q, s.broke, s.damage, s.clock), saved, strict=True):
            np.testing.assert_array_equal(value.numpy()[0], ref)
        np.testing.assert_array_equal(s.q.numpy()[1], initial[1])
        with device_only():
            task.reset()
        np.testing.assert_array_equal(s.q.numpy(), initial)
        assert not s.damage.numpy().any() and not s.frames.numpy().any()
        return dict(width=width, warmup=warmup, steps=steps, windows_s=windows, worlds=result["worlds"])
    finally:
        scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(1, 2), default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(check(args.device, args.width), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
