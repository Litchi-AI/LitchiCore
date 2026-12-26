"""CUDA line-search controls and a short run of the real layered fruit scene."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.food.lychee.scene import build
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.layered_fem import _accept, _choose, _search_base, _search_begin, _trial


@wp.kernel
def _control(
    energy: wp.array[wp.float64], search: wp.array[wp.float64],
    limit: wp.float64, attempts: wp.array[int],
):
    if search[2] == wp.float64(0.):
        attempts[0] += 1
        energy[0] = search[0] - limit
        energy[1] = wp.float64(1.)


def check_search(device):
    with wp.ScopedDevice(device):
        q = wp.zeros(1, dtype=wp.vec3d)
        trial = wp.zeros_like(q)
        step = wp.array([[1., 0., 0.]], dtype=wp.vec3d)
        energy = wp.zeros(2, dtype=wp.float64)
        search = wp.zeros(4, dtype=wp.float64)
        remaining = wp.zeros(1, dtype=int)
        attempts = wp.zeros_like(remaining)
        failed = wp.zeros_like(remaining)

        def record(limit, budget):
            def evaluate():
                wp.launch(_trial, 1, inputs=[q, step, trial, search])
                wp.launch(_control, 1, inputs=[energy, search, limit, attempts])
                wp.launch(_choose, 1, inputs=[energy, search, remaining])

            with wp.ScopedCapture(device=device) as capture:
                energy.zero_()
                attempts.zero_()
                q.zero_()
                failed.zero_()
                wp.launch(_search_begin, 1, inputs=[search])
                wp.launch(_search_base, 1, inputs=[energy, search, remaining, budget])
                wp.capture_while(remaining, evaluate)
                wp.launch(_accept, 1, inputs=[q, trial, search, failed])
            return capture.graph

        for limit, budget, trials, expected in ((1., 12, 1, 1.), (.25, 12, 3, .25),
                                                 (.125, 4, 4, .125), (.125, 3, 3, 0.), (-1., 1, 1, 0.)):
            graph = record(limit, budget)
            for _ in range(2):
                wp.capture_launch(graph)
                assert attempts.numpy()[0] == trials
                assert remaining.numpy()[0] == 0
                assert failed.numpy()[0] == int(expected == 0.)
                assert q.numpy()[0, 0] == expected
        for budget, observed in ((12, .5), (4, .1), (2, .1)):
            search.assign(np.array([1., 0., 0., -1.], dtype=np.float64))
            energy.assign(np.array([10., 1.], dtype=np.float64))
            remaining.fill_(budget)
            wp.launch(_choose, 1, inputs=[energy, search, remaining])
            np.testing.assert_allclose(search.numpy(), [observed, 0., 0., -1.], atol=1.e-12)
            assert remaining.numpy()[0] == budget-1
    print("CUDA search passed first, backtracked, last, rejected and replay controls")


def check_scene(device, directory):
    cfg = yaml.safe_load(Path("demos/food/lychee/layered_scene.yaml").read_text())
    cfg["device"] = device.alias
    cfg["layered_scene"]["asset_dir"] = str(directory)
    cfg["sim"]["duration"] = cfg["sim"]["dt"] * 5
    cfg["sim"]["refined_start_s"] = cfg["sim"]["dt"] * 2
    setup = build(cfg)
    try:
        task = setup.runtime_backend.task
        with (patch.object(wp.array, "numpy", side_effect=AssertionError("step readback")),
              patch.object(wp.array, "assign", side_effect=AssertionError("step upload"))):
            for i in range(5):
                setup.step(i * setup.dt, {})
        result = setup.verify()
        assert result["finite"] and result["error_code"] == 0 and result["minimum_run_jacobian"] > 0.
        assert task.sample == result["internal_steps_completed"] == 14
        track, _ = task.motion
        np.testing.assert_array_equal(task.solver.pads.numpy(), track.pads.numpy()[-1])
        np.testing.assert_array_equal(task.solver.pad_rotation.numpy(), track.orientations.numpy()[-1])
        print("native CUDA scene passed two ordinary and twelve refined steps")
    finally:
        if setup.close:
            setup.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--asset-dir", type=Path, default=Path("data/runtime/local/lychee/food_lychee_01"))
    args = cli.parse_args()
    dev = cuda_device(args.device)
    with wp.ScopedDevice(dev):
        check_search(dev)
        check_scene(dev, args.asset_dir)
