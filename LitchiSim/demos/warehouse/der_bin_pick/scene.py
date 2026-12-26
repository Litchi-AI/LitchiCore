"""Contact-driven harness pick from a tray of coiled leads."""

from types import SimpleNamespace

import numpy as np
from loguru import logger

from litchisim.engine.runner import DemoSetup

from . import bench
from .pickup import Pickup
from .robot import PickupRobot


def build(cfg):
    sim = cfg["sim"]
    duration, dt = sim["duration"], sim["dt"]
    robot = PickupRobot(cfg["robot"], cfg["cables"]["plug_xyz"], dt, duration)
    solver = Pickup(cfg, robot.pad_path(sim["substeps"]))
    lengths = np.linalg.norm(np.diff(solver.curves, axis=1), axis=2)
    stats = {
        "max_ik_error_m": robot.max_ik_error,
        "max_ik_rotation_error_rad": robot.max_ik_rotation_error,
        "max_segment_strain": 0.0,
        "max_floor_penetration_m": 0.0,
        "endpoint_lift_m": 0.0,
        "target_mean_height_m": 0.0,
        "other_mean_height_m": 0.0,
        "grasp_error_m": 0.0,
        "pad_contacts": 0,
        "dual_contact_before_lift": 0,
        "free_tip_height_m": 0.0,
    }
    colors = [
        (1.0, 0.166, 0.015),
        (0.018, 0.04, 0.067),
        (0.06, 0.25, 0.285),
        (0.041, 0.069, 0.09),
    ]
    elapsed = 0.0

    def register(fe):
        for i in range(solver.n_ropes):
            fe.add_lines(
                f"rope_{i:02d}",
                n_strips=1,
                points_per_strip=solver.n_segments + 1,
                color=colors[i % len(colors)],
                radius=solver.radius,
            )
        robot.register(fe)
        bench.workbench(fe, cfg)
        bench.terminals(fe, len(solver.ends))
        for key in stats:
            fe.add_scalar("task/" + key)

    def measure():
        points, plug, pads, ends, hits = solver.read()
        if not np.isfinite(points).all() or np.abs(points).max() > 3:
            raise RuntimeError("nonfinite or escaped cable state")
        target = points[0]
        strain = np.abs(np.linalg.norm(np.diff(points, axis=1), axis=2) / lengths - 1)
        penetration = solver.radius - float(points[:, :, 2].min())
        lift = float(target[0, 2] - solver.curves[0, 0, 2])
        stats.update(
            endpoint_lift_m=lift,
            target_mean_height_m=float(target[:, 2].mean()),
            other_mean_height_m=float(points[1:, :, 2].mean()),
            free_tip_height_m=float(target[-1, 2]),
            grasp_error_m=float(np.linalg.norm(plug[:3] - pads[:, :3].mean(0))),
            max_segment_strain=max(stats["max_segment_strain"], float(strain.max())),
            max_floor_penetration_m=max(stats["max_floor_penetration_m"], penetration),
            pad_contacts=hits,
            dual_contact_before_lift=int(
                stats["dual_contact_before_lift"] or (hits == 2 and lift < 0.001)
            ),
        )
        return points, plug, pads, ends

    def step(time_s, inputs):
        nonlocal elapsed
        solver.step()
        elapsed = time_s + dt

    def snapshot(fe, time_s):
        points, plug, pads, ends = measure()
        for i in range(solver.n_ropes):
            fe.update_lines(f"rope_{i:02d}", points[i : i + 1])
        robot.advance(elapsed)
        robot.snapshot(fe)
        for key in ("shell", "ferrule", "contact", "latch"):
            fe.update_pose("plug/" + key, plug[:3], plug[3:])
        for j, pad in enumerate(pads):
            fe.update_pose(f"pad_{j}", pad[:3], pad[3:])
        for i, pose in enumerate(ends):
            fe.update_pose(f"sleeve_{i}", pose[:3], pose[3:])
            fe.update_pose(f"ring_{i}", pose[:3], pose[3:])
        for key, value in stats.items():
            fe.update_scalar("task/" + key, value)

    def verify():
        measure()
        if elapsed < cfg["robot"]["motion"][-2][0]:
            logger.info("[verify] partial cable pick: {}", stats)
            return
        if (
            stats["grasp_error_m"] > 0.005
            or stats["endpoint_lift_m"] < 0.25
            or stats["target_mean_height_m"] < stats["other_mean_height_m"] + 0.05
            or stats["max_segment_strain"] > 0.10
            or stats["max_floor_penetration_m"] > 0.008
            or stats["free_tip_height_m"] < 0.01
            or not stats["dual_contact_before_lift"]
            or stats["pad_contacts"] != 2
        ):
            raise RuntimeError(f"cable pickup failed: {stats}")
        logger.info("[verify] cable pickup PASS: {}", stats)

    return DemoSetup(
        dt=dt,
        duration=duration,
        every=int(cfg["render"]["every"]),
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        runtime_backend=SimpleNamespace(solver=solver, robot=robot, metrics=stats),
    )
