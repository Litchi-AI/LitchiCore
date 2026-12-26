"""Compare the paper shot's CUDA planning to the original double precision IK."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.household.pick_up_a_sheet_of_paper.device_plan import PinchPlanner
from demos.household.pick_up_a_sheet_of_paper.motion import Motion
from litchisim.engine.backend.custom.device import cuda_device


def check(device):
    cfg = yaml.safe_load(Path("configs/pick_up_a_sheet_of_paper.yaml").read_text())
    motion = Motion(cfg)
    first = int(round(cfg["shot"]["timing"]["look"] * motion.fps)) + 1
    observed = np.array([[-.58, -.006], [-.59, -.015], [-.60, -.028]])
    planner = PinchPlanner(motion, first, device, len(observed))
    planner.look.assign(observed)
    solids = wp.array(np.tile(motion.solid_q, (1, len(observed), 1)), dtype=wp.transform, device=device)
    with patch.object(wp.array, "numpy", side_effect=AssertionError("host read in IK")):
        planner.solve(solids)
    actual = solids.numpy().reshape(motion.n, len(observed), -1, 7)
    joints = planner.joints.numpy().copy()
    assert not planner.failed.numpy().any()
    for i, (edge, height) in enumerate(observed):
        motion.replan(first, dict(edge_y=edge, z=height))
        assert not motion.unreached
        joint_error = np.max(np.abs(motion.joints[first:] - joints[i]))
        position = np.linalg.norm(motion.solid_q[:, :, :3] - actual[:, i, :, :3], axis=2)
        expected, result = motion.solid_q[:, :, 3:], actual[:, i, :, 3:]
        rotation = np.minimum(np.linalg.norm(expected - result, axis=2), np.linalg.norm(expected + result, axis=2))
        print(i, "joint error", joint_error, "position error", position.max(), "quaternion error", rotation.max())
        assert joint_error < 1.e-7 and position.max() < 2.e-7 and rotation.max() < 2.e-7
    planner.look.assign(observed[::-1].copy())
    planner.solve(solids)
    np.testing.assert_allclose(planner.joints.numpy(), joints[::-1], rtol=0., atol=1.e-10)
    assert not planner.failed.numpy().any()
    print("PASS independent paper feedback, hand poses and reversed inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    check(cuda_device(parser.parse_args().device))
