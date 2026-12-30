"""Cross-check streaming nail grades against complete 4 kHz CPU readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from demos.industrial.drive_nail import simulate as impact
from demos.industrial.drive_nail.training import TrainingBatch as Drive
from demos.industrial.pull_nail import simulate as withdrawal
from demos.industrial.pull_nail.device import Recording
from demos.industrial.pull_nail.training import TrainingBatch as Pull


@wp.kernel(enable_backward=False)
def _copy(ticks: wp.array(dtype=int), x: Recording, trace: wp.array3d(dtype=float),
          poses: wp.array3d(dtype=float)):
    e, j = wp.tid()
    k = ticks[e]
    if j < trace.shape[2]:
        trace[e, k, j] = x.trace[e, 0, j]
    if k % x.frame_stride == 0:
        frame = k // x.frame_stride
        poses[e, frame, j] = x.poses[e, frame % x.poses.shape[1], j]


def check(task, device, output, nominal_only=False):
    wp.init()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        batch = (Drive if task == "drive" else Pull)(2, device)
        b = batch.b
        trace = wp.empty((2, b.length, 31), dtype=float, device=device)
        poses = wp.empty((2, batch.horizon, b.m.nq), dtype=float, device=device)

        def measure(bench):
            batch._measure(bench)
            wp.launch(_copy, (2, b.m.nq), inputs=[b.drive.index, b.capture, trace, poses], device=device)

        b.measure = measure
        actions = batch.nominal_actions()
        if not nominal_only:
            actions[1, -1] = -1.
        for _ in range(batch.horizon):
            _, success, failure = batch.step(actions)
        b.validate()
        tr = trace.numpy().astype(float)
        tr[:, :, 0] = np.arange(b.length, dtype=float) / b.hz
        samples = poses.numpy().astype(float)
        assert np.isfinite(tr).all() and np.isfinite(samples).all()
        grade = impact.evaluate if task == "drive" else withdrawal.evaluate
        reports = [grade(dict(trace=a, poses=q, hz=b.hz, unknown=u[u != 0]))
                   for a, q, u in zip(tr, samples, b.capture.unknown.numpy(), strict=True)]
        expected = [v["success"] for v in reports]
        assert expected[0] and success.tolist() == expected and (failure ^ success).all()
        if output is not None:
            np.savez_compressed(output, poses=samples[0], trace=tr[0],
                                alternate_poses=samples[1], alternate_trace=tr[1])
        print(json.dumps(reports, default=float))
        batch.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pull", "drive"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nominal-only", action="store_true", help="use the reference in both worlds")
    args = parser.parse_args()
    check(args.task, args.device, args.output, args.nominal_only)
