"""Check prescribed hand poses and the shot clock at preroll, reset and the final frame."""

import argparse

import numpy as np
import warp as wp

from demos.household.courier_bag.bag import drive_shot_bodies, tick_shot


def check(device):
    fps = 24.0
    step = wp.zeros(1, dtype=int, device=device)
    clock = wp.zeros(1, dtype=float, device=device)
    q = [wp.empty(1, dtype=wp.transform, device=device) for _ in range(2)]
    v = [wp.empty(1, dtype=wp.spatial_vector, device=device) for _ in range(2)]
    for preroll, frames, substeps in [(192, 264, 256), (0, 275, 100)]:
        poses = np.zeros((preroll + frames, 1, 7), dtype=np.float32)
        poses[:, 0, 0] = np.arange(len(poses)) / 1024.
        poses[:, 0, 6] = 1.
        target = wp.array(poses, dtype=wp.transform, device=device)
        dt = 1. / (fps * substeps)
        for origin in ([-preroll, 0] if preroll else [0]):
            start = origin * substeps
            first = preroll + origin
            last = -origin if origin else frames - 1
            # Sample both sides of frame boundaries, including the reset after preroll.
            for k in [0, substeps - 1, substeps, last * substeps - 1]:
                step.fill_(k)
                wp.launch(drive_shot_bodies, 1, inputs=[step, substeps, first, fps, target, *q, *v], device=device)
                wp.launch(tick_shot, 1, inputs=[clock, dt, step, start], device=device)
                actual = [a.numpy()[0, 0] for a in q]
                expected = [(first + i / substeps) / 1024. for i in (k, k + 1)]
                np.testing.assert_allclose(actual, expected, atol=5.e-8, rtol=0.)
                np.testing.assert_allclose(clock.numpy()[0], (start + k + 1) * dt, atol=1.e-6, rtol=0.)
                assert step.numpy()[0] == k + 1
    print("PASS paper and courier shot clocks across preroll and reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    check(parser.parse_args().device)
