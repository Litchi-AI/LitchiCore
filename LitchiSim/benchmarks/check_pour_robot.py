"""Check the complete fixed-camera robot pour with locally prepared simulation assets."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from demos.food.newton_mpm_pour.scene import _yup_pose_to_zup
from demos.laboratory.thermal_partial_pour.scene import build
from litchisim.engine.backend.custom.device import cuda_device


def check(demo, cfg):
    runtime = demo.runtime_backend
    control = runtime.robot_motion
    dt = demo.dt
    count = round(cfg["sim"]["duration"] / dt)
    steps = cfg["sim"]["substeps"]
    h = dt / steps
    meshes = runtime.mesh_occlusion
    poses = runtime._occluder_script.numpy()
    assert runtime._occluder_script.device == runtime.readout.model.device
    assert poses.shape == (count + 1, len(meshes.names), 7)
    # Independent moving-robot FK verifies that recording only the left
    # flange didn't change the original interpolated motion at any substep.
    source = []
    for i in range(count + 1):
        if i:
            for j in range(steps):
                t = (i - 1) * dt + j * h
                expected = control.sample(t)
                actual = control.prescribed_sample(t)
                np.testing.assert_array_equal(np.concatenate(actual), np.concatenate(expected))
            source.append(np.concatenate(_yup_pose_to_zup(*expected)))
        control.set_time(max(0., (i - 1) * dt + dt - h))
        control.robot.snapshot(runtime.geometry)
        reference = np.array([runtime.geometry.meshes[k]["pose"] for k in meshes.names], dtype=np.float32)
        np.testing.assert_array_equal(poses[i], reference)
    control.set_time(0.)
    control.robot.snapshot(runtime.geometry)
    trace = wp.empty(count, dtype=wp.transform, device=runtime.readout.model.device)
    mesh_trace = wp.empty((count, len(meshes.names)), dtype=wp.transform, device=trace.device)
    observed = []
    project = meshes.apply

    def capture(*args, **kwargs):
        project(*args, **kwargs)
        wp.copy(mesh_trace[len(observed)], meshes.poses)
        observed.append(runtime._occluder_frame)

    assign = wp.array.assign

    def device_copy(dst, src, *args, **kwargs):
        if not isinstance(src, wp.array) or src.device != trace.device or dst.device != trace.device:
            raise AssertionError("host transfer in step")
        return assign(dst, src, *args, **kwargs)

    with patch.object(meshes, "apply", capture), \
            patch.object(control, "set_time", side_effect=AssertionError("host FK in step")), \
            patch.object(wp.array, "numpy", side_effect=AssertionError("array readback in step")), \
            patch.object(wp.array, "assign", device_copy):
        for i in range(count):
            demo.step(i * dt, {})
            assert runtime._occluder_frame == i + 1
            wp.copy(trace, runtime.readout.state().body_q, dest_offset=i,
                    src_offset=runtime.readout.source_cup_body, count=1)
    assert observed and observed == sorted(set(observed))
    np.testing.assert_array_equal(mesh_trace.numpy()[:len(observed)], poses[observed])
    np.testing.assert_allclose(trace.numpy(), source, rtol=0, atol=1.e-7)
    demo.verify()
    result = runtime.snapshot()
    return dict(frames=count + 1, substep_poses=count * steps, rigid_meshes=len(meshes.names),
                camera_sample_steps=observed, task_success=result["task_success"], checks=result["checks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/thermal_partial_pour_robot.yaml").read_text())
    if args.asset_root is not None:
        cfg["robot"]["asset_root"] = str(args.asset_root.resolve())
    wp.init()
    wp.set_device(cuda_device(args.device))
    demo = build(cfg)
    try:
        print(json.dumps(check(demo, cfg), indent=2))
    finally:
        demo.close()


if __name__ == "__main__":
    main()
