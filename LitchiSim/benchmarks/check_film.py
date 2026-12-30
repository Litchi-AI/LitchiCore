"""Check the recorded VBD film contact limits, including captured substeps."""
import argparse

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.thin_film_vbd.driver import _contact_usage

from benchmarks.check_gpu_demos import build


def test_limits(dev):
    v = wp.zeros(2, dtype=int, device=dev)
    e = wp.zeros(3, dtype=int, device=dev)
    t = wp.zeros(1, dtype=int, device=dev)
    high = wp.zeros(3, dtype=int, device=dev)
    args = dict(inputs=[v, e, t, high], device=dev)
    wp.launch(_contact_usage, 3, **args)
    with wp.ScopedCapture(device=dev) as cap:
        wp.launch(_contact_usage, 3, **args)
    for a, b, c in ((1, 2, 3), (7, 0, 8), (2, 5, 4), (0, 0, 0)):
        t.fill_(a)
        v.assign(np.array([0, b], dtype=np.int32))
        e.assign(np.array([0, 0, c], dtype=np.int32))
        wp.capture_launch(cap.graph)
    np.testing.assert_array_equal(high.numpy(), [7, 5, 8])


def test_film(dev, scene):
    setup = build(scene, dev)
    try:
        w = setup.runtime_backend
        for _ in range(3):
            setup.warmup_step()
        assert w.frame == 1 and w.recorded == 0 and w.clock.numpy()[0] == 0.
        assert w._graph is not None
        original = w._graph
        setup.step(0., {})
        assert w._graph is original
        peaks = w.contact_peaks()
        assert 0 < peaks["soft_capacity"] <= 8192 * w.num_envs
        expected = (128, 192) if scene == "household.plastic_bag" else (64, 128)
        assert (peaks["vertex_slots"], peaks["edge_slots"]) == expected
        assert w.recorded == 2
        for i, key in enumerate(("soft_capacity", "vertex_slots", "edge_slots")):
            excess = np.zeros(3, dtype=np.int32)
            excess[i] = peaks[key] + 1
            w._usage.assign(excess)
            setup.step(w.dt * w.frame, {})
            try:
                setup.verify()
            except RuntimeError as exc:
                assert "buffers exhausted" in str(exc)
            else:
                raise AssertionError("contact truncation was not detected")
        w.reset()
        np.testing.assert_array_equal(w._usage.numpy(), 0)
        assert w.frame == 1 and w.recorded == 0
        print("PASS", scene, peaks)
    finally:
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = cuda_device(args.device)
    with wp.ScopedDevice(device):
        test_limits(device)
        for name in ("laboratory.trash_bag", "household.plastic_bag"):
            test_film(device, name)
