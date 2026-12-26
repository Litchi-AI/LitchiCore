"""Exercise continuous terminal loading, balance and legacy recordings."""

import numpy as np

from demos.household.remote_battery.verify import _terminal_preload


def check():
    hz = 20000
    stride = hz // 100
    loads = np.zeros((40, 4, 8))
    loads[:, :2, 3] = loads[:, :2, 6] = 0.5
    raw = np.full((40 * stride, 2, 2), 0.5)
    record = {"terminal_loads": raw}

    def readings():
        return _terminal_preload(record, loads, hz)

    # A one-step dropout between video samples fails the instantaneous load check.
    raw[5, 0, 1] = 0.0
    poles, _ = readings()
    assert poles[:, 0].min() < 0.12

    # A short pulse is fully counted in the impulse over one sample period.
    raw[5, 0, 1] = 0.6
    _, error = readings()
    np.testing.assert_allclose(error, [0.1 / stride, 0.0])

    # Opposite imbalances on either side of a frame boundary must add.
    raw[:] = 0.5
    raw[105:200, 1, 0] += 0.08
    raw[201:296, 1, 1] += 0.08
    _, error = readings()
    np.testing.assert_allclose(error, [0.0, 0.076])
    assert error[1] > 0.06

    # Reject shortened, nonfinite and unsynchronized traces.
    for bad in (raw[:-1], raw * np.nan, raw + 1.0):
        with np.testing.assert_raises(ValueError):
            _terminal_preload({"terminal_loads": bad}, loads, hz)

    loads[0, 0, 3] += 0.07
    poles, error = _terminal_preload({}, loads, hz)
    assert len(poles) == 40 and error[0] > 0.06
    print("PASS terminal separation, sliding balance, timing and legacy records")


if __name__ == "__main__":
    check()
