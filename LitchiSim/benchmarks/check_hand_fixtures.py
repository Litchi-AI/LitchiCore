"""Check GPU-only stepping, feedback isolation, negative controls and graph reset."""

import argparse
import json
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mujoco
import numpy as np
import warp as wp

from benchmarks.hand_fixtures import CASES, build
from litchisim.engine.backend.custom.device import cuda_device


# Deliberately miss just one world's contact or suppress its pump / lever travel.
CONTROLS = {
    "press": ("stroke", 0.0),
    "plant": ("offset", 0.17),
    "soap": ("stroke", 0.0),
    "chime": ("clearance", 0.075),
    "punch": ("depth", 0.0),
    "lint": ("clearance", 0.075),
}


@contextmanager
def device_only():
    copy = wp.copy

    def device_copy(dest, src, *args, **kwargs):
        if not (src.device.is_cuda and dest.device == src.device):
            raise AssertionError(f"unexpected step copy from {src.device} to {dest.device}")
        return copy(dest, src, *args, **kwargs)

    with ExitStack() as ctx:
        # A first-step conditional evaluated outside capture reads its flag
        # into pinned host memory even when no array.numpy() is called.
        ctx.enter_context(patch.object(wp, "copy", device_copy))
        for obj, method in ((wp.array, "numpy"), (mujoco, "mj_step"), (mujoco, "mj_forward"),
                            (mujoco, "mj_geomDistance"), (mujoco, "mj_objectVelocity")):
            ctx.enter_context(patch.object(obj, method, side_effect=AssertionError(method)))
        yield


def advance(setup, start, stop):
    with device_only():
        for tick in range(start, stop):
            setup.step(tick * setup.dt, {})


def check(case, device):
    setup, g, _ = build(case, 4, device, nominal=True)
    try:
        name, value = CONTROLS[case]
        param = getattr(g, name)
        inputs = param.numpy().copy()
        inputs[2] = value
        param.assign(inputs)
        initial = g.rigid.data.qpos.numpy().copy()
        initial_velocity = g.rigid.data.qvel.numpy().copy()
        task = g.state.numpy().copy()
        advance(setup, 0, 12)
        sample = g.rigid.data.qpos.numpy().copy()
        sample_pos = g.rigid.data.xpos.numpy().copy()
        sample_rot = g.rigid.data.xmat.numpy().copy()
        graph = g.rigid.graph
        advance(setup, 12, int(setup.duration / setup.dt))
        setup.verify()
        if set(g.failures) != {2}:
            raise AssertionError(f"unexpected failed worlds {list(g.failures)}")
        if case == "soap" and max(r["balance_error_ml"] for r in g.results) > 1e-7:
            raise AssertionError("jet volume drift")
        if case == "punch" and g.results[2]["holes"]:
            raise AssertionError("shallow stroke released a chip")
        if case == "lint" and g.results[2]["picked"]:
            raise AssertionError("air stroke removed fibers")
        negative = g.failures[2]
        # The ordering of independent grain contacts can vary on replay.
        # Keep the original limits on every reset, including the first one.
        repeats = 25 if case == "plant" else 1
        max_error = max_drift = max_angle = 0.0
        for _ in range(repeats):
            with device_only():
                g.reset()
            if g.stages.clock.numpy().any() or g.stages.index.numpy().any() or g.results or g.failures:
                raise AssertionError("reset retained task state")
            np.testing.assert_array_equal(g.rigid.data.qpos.numpy(), initial)
            np.testing.assert_array_equal(g.rigid.data.qvel.numpy(), initial_velocity)
            np.testing.assert_array_equal(g.state.numpy(), task)
            if case == "plant" and (g.damage.numpy().any() or g.clods.numpy()["raked"].any()):
                raise AssertionError("reset retained soil history")
            advance(setup, 0, 12)
            g.rigid.validate()
            actual = g.rigid.data.qpos.numpy()
            error = float(np.max(np.abs(sample - actual)))
            if g.rigid.graph is not graph or graph is None:
                raise AssertionError("reset invalidated the captured step")
            # Free bodies store quaternion components alongside metres. Dense,
            # unordered grain contacts can diverge after an identical reset.
            # Test translations and rotation angles in their own units.
            drift = np.linalg.norm(g.rigid.data.xpos.numpy() - sample_pos, axis=-1)
            dot = (g.rigid.data.xmat.numpy() * sample_rot).sum(axis=(-1, -2))
            angle = np.degrees(np.arccos(np.clip((dot - 1.0) * 0.5, -1.0, 1.0)))
            if not np.isfinite(drift).all() or not np.isfinite(angle).all():
                raise AssertionError("nonfinite poses after reset")
            if case == "plant":
                if drift.max() > 1.0e-4 or angle.max() > 2.0:
                    raise AssertionError(f"soil replay drift {drift.max()} m, {angle.max()} degrees")
            else:
                np.testing.assert_allclose(actual, sample, rtol=0.0, atol=1e-4)
            max_error = max(max_error, error)
            max_drift = max(max_drift, float(drift.max()))
            max_angle = max(max_angle, float(angle.max()))
        print(json.dumps(dict(case=case, failed_as_expected=[2], negative=negative,
                              reset_repeats=repeats, reset_max_qpos_error=max_error,
                              max_body_drift_m=max_drift,
                              max_body_angle_deg=max_angle), default=float, allow_nan=False))
    finally:
        setup.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    check(args.case, cuda_device(args.device))
