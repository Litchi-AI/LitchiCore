"""Verify live Newton state at every workspace swap or score a complete recorded episode."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.laboratory.trash_bag import scene
from demos.laboratory.trash_bag.streaming import StreamingBags


@wp.kernel(enable_backward=False)
def _compare(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), mismatch: wp.array(dtype=int)):
    i = wp.tid()
    if a[i][0] != b[i][0] or a[i][1] != b[i][1] or a[i][2] != b[i][2]:
        wp.atomic_add(mismatch, 0, 1)


def check_swap(batch):
    # Contact ordering in a fresh VBD solve can change the folds. Compare
    # the exact input and output of the same solve across each handoff.
    b = batch.sim
    x = b.state[0]
    active = (x.particle_q, x.particle_qd, b.solver.particle_vel_prev)
    persistent = (batch.q, batch.v, batch.previous_v)
    before = [wp.clone(a) for a in persistent]
    failed = wp.zeros(1, dtype=int, device=batch.device)
    n = b.model.particle_count
    offset = 0
    original = b._advance

    def audit():
        nonlocal offset
        end = offset + n
        for a, store in zip(active, before, strict=True):
            wp.launch(_compare, n, inputs=[a, store[offset:end], failed], device=b.device)
        original()
        for a, store in zip(active, before, strict=True):
            wp.copy(store[offset:end], a)
        offset = end

    with patch.object(b, "_advance", audit), device_only():
        batch.step()
    assert offset == batch.q.size
    for store, actual in zip(before, persistent, strict=True):
        wp.launch(_compare, offset, inputs=[store, actual, failed], device=b.device)
    assert failed.numpy()[0] == 0, "lost film positions, velocities or adaptive history"
    return batch.validate()


def episode(batch, cfg):
    # Reuse the demo's original verification, retaining a movie ONLY in
    # this small-batch regression. The live path stores no frame history.
    setup = scene.build(cfg)
    sink = setup.runtime_backend
    assert (sink.stride, sink.frames) == (batch.stride, batch.frames)
    try:
        with device_only():
            batch.reset()
            for _ in range(sink.spec.preroll_frames):
                batch.step(preroll=True)
            for k in range(batch.frames):
                if k:
                    batch.step()
                wp.copy(sink.history[k], batch.q)
                wp.copy(sink.load_history[k], batch.loads)
                # Read the actual collider transforms captured during the solve.
                wp.copy(sink.body_history[k], batch.poses)
                sink.recorded += 1
        batch.validate()
        result = setup.verify()
        assert len(sink.results) == batch.num_envs
        heights = [item["final"]["contents_dz_mm"] for item in sink.results]
        if batch.num_envs > 1:
            assert min(heights) > 0 and heights[0] > heights[-1]
        return dict(verified=len(sink.results), heights_mm=heights, first=result["final"])
    finally:
        setup.close()


def run(args):
    cfg = yaml.safe_load(Path("configs/trash_bag.yaml").read_text())
    n = args.num_envs
    cfg["sim"].update(num_envs=n, device=args.device)
    t0 = time.perf_counter()
    batch = StreamingBags(cfg, width=args.width)
    dev, b = batch.device, batch.sim
    ramp = np.linspace(0., .1, n, dtype=np.float32)
    batch.mass.assign((1 + ramp) * b.spec.contents_mass_kg)
    batch.friction.assign((1 - ramp) * b.spec.grip_friction)
    wp.synchronize_device(dev)
    setup = time.perf_counter() - t0
    print("setup", setup, batch.stride, flush=True)
    first = batch.q[:batch.stride].numpy().copy()
    # One normal frame then an audited second frame. The audit must
    # restore nonzero velocities, including the adaptive initial guess.
    start = time.perf_counter()
    with device_only():
        batch.step()
    wp.synchronize_device(dev)
    seconds = time.perf_counter() - start
    print("first live frame", seconds, flush=True)
    assert not np.array_equal(first, batch.q[:batch.stride].numpy())
    peaks = check_swap(batch)
    with device_only():
        batch.reset()
    np.testing.assert_array_equal(first, batch.q[batch.q.size-batch.stride:].numpy())
    assert not batch.failed.numpy().any() and not batch.loads.numpy()["rise"].any()
    result = dict(worlds=n, group_size=batch.width, setup_s=setup, first_frame_s=seconds,
                  live_frames_checked=2, contacts=peaks, audit_peak_bytes=int(wp.get_mempool_used_mem_high(dev)))
    if args.episode:
        result["episode"] = episode(batch, cfg)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--num-envs", type=int, default=4)
    cli.add_argument("--width", type=int, default=2)
    cli.add_argument("--episode", action="store_true", help="allocate full history for a small batch and score it")
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()
    text = json.dumps(run(a), indent=2)
    print(text)
    if a.output:
        a.output.write_text(text + "\n")
