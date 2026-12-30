"""Check the two distinct reach failures and independent device reset in noodle pulling."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.food.noodle_pulling.gpu import DevicePulling


def check(device):
    cfg = yaml.safe_load(Path("configs/noodle_pulling.yaml").read_text())
    cfg["sim"].update(num_envs=4, device=device)
    w = DevicePulling(cfg)
    s, m = w.batch.s, w.m
    q0, pins = s.q.numpy().copy(), s.pin.numpy().copy()
    limits = m.reach.numpy().copy()
    limits[1, 0] = 0.010
    limits[2, 1] = 0.001
    m.reach.assign(limits)

    # End immediately after the second catch. Worlds 0 and 3 are controls.
    substeps = [k + 1 for k, (phase, _, _, change) in enumerate(w.plan)
                if change and phase in (3, 4)]
    stop = substeps[3]
    assert stop % w.substeps == 0
    with device_only():
        for _ in range(stop // w.substeps):
            w.step()
    np.testing.assert_array_equal(m.missed.numpy(), [0, substeps[0], stop, 0])
    np.testing.assert_array_equal(s.q.numpy()[0], s.q.numpy()[3])
    assert not s.error.numpy().any()
    n = w.strand.n
    expected = pins.copy()
    expected[[0, 3], ::n//4] = [1, 2, 1, 2, 1]
    expected[2, ::n//2] = 1
    np.testing.assert_array_equal(s.pin.numpy(), expected)
    try:
        w.verify()
    except RuntimeError as exc:
        assert "2/4 worlds missed a grasp" in str(exc) and "world 1, fold 1, handoff" in str(exc)
    else:
        raise AssertionError("accepted an unreachable grasp")

    with device_only():
        w.reset()
    np.testing.assert_array_equal(s.q.numpy(), q0)
    np.testing.assert_array_equal(s.pin.numpy(), pins)
    assert not any(v.numpy().any() for v in (m.missed, m.extent, s.error, s.grip_error, s.v))
    with device_only():
        w.step()
    assert not m.missed.numpy().any()
    print("PASS: missed handoff and catch retain old constraints, other worlds and reset unaffected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    check(parser.parse_args().device)
