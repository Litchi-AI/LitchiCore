"""Check the interpolated motion and authored collision meshes (requires python-fcl)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
from ..motion import ArmTrajectory, ShovelPlan, audit, compose, grips, plan_arms
from ..scene import grip_hand_q, shovel_from_tcp
from ..shovel import ShovelSpec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/shovel_snow.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    kin = DualWaveKinematics(cfg["robot"])
    qh = grip_hand_q(kin, cfg["grip"]["joints"])
    kin.set_dual_hand_q(qh, kin.mirror_q(qh))
    spec = ShovelSpec(**cfg["shovel"])
    plan = ShovelPlan(spec, cfg["motion"])
    grip = grips(spec, cfg["grip"])
    traj = plan_arms(kin, plan, grip, rate=cfg["motion"]["ik_rate"], max_iterations=400,
                     position_tolerance=2e-5, orientation_tolerance=2e-4)
    times = np.linspace(0, plan.duration, round(plan.duration * 120) + 1)
    qs = [traj.sample(t) for t in times]
    report = audit(kin, ArmTrajectory(times, np.array([q[0] for q in qs]), np.array([q[1] for q in qs])))
    solids = [s for s in kin.solids() if s.side in ("left", "right")]
    managers = {s: trimesh.collision.CollisionManager() for s in ("left", "right")}
    for i, s in enumerate(solids):
        managers[s.side].add_object(str(i), trimesh.Trimesh(s.vertices, s.faces, process=False))
    base = trimesh.collision.CollisionManager()
    h = float(cfg["robot"]["source_mounts"]["base_link"]["pos"][2])
    box = trimesh.creation.box(extents=(0.78, 0.62, h - 0.05))
    box.apply_translation((0, 0, 0.05 + .5 * (h - .05)))
    mount = cfg["robot"]["source_mounts"]["base_link"]
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(mount["quat_xyzw"]).as_matrix()
    transform[:2, 3] = mount["pos"][:2]
    box.apply_transform(transform)
    base.add_object("mobile_base", box)
    minimum = {"between_arms_m": 10., "ground_m": 10., "mobile_base_m": 10., "elbow_above_tcp_m": 10.}
    grip_error = 0.
    closest_pair = None
    for k, (t, (ql, qr)) in enumerate(zip(times, qs)):
        kin.set_dual_arm_q(ql, qr)
        kin.sync_hands_to_arms()
        p, R = shovel_from_tcp(kin.right_tcp_pose(), grip["right"])
        expected, _ = compose(p, R, grip["left"])
        grip_error = max(grip_error, float(np.linalg.norm(kin.left_tcp_pose()[:3] - expected)))
        # Mesh distances at 30 Hz, while limits, speeds and grip closure use 120 Hz.
        if k % 4:
            continue
        for i, s in enumerate(solids):
            rot, pos = kin.solid_pose(s)
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rot, pos
            managers[s.side].set_transform(str(i), transform)
            minimum["ground_m"] = min(minimum["ground_m"], float((s.vertices @ rot.T + pos)[:, 2].min()))
        distance, names = managers["left"].min_distance_other(managers["right"], return_names=True)
        if distance < minimum["between_arms_m"]:
            minimum["between_arms_m"] = distance
            closest_pair = dict(time_s=float(t), solids=[solids[int(n)].name for n in names])
        for side in ("left", "right"):
            minimum["mobile_base_m"] = min(minimum["mobile_base_m"], managers[side].min_distance_other(base))
            b = mujoco.mj_name2id(kin.carrier, mujoco.mjtObj.mjOBJ_BODY, f"{side}_fr3v2_link4")
            tcp = kin.left_tcp_pose() if side == "left" else kin.right_tcp_pose()
            minimum["elbow_above_tcp_m"] = min(minimum["elbow_above_tcp_m"], float(kin.carrier_data.xpos[b, 2] - tcp[2]))
    report.update(minimum)
    report["closest_arm_pair"] = closest_pair
    report["left_grip_position_error_m"] = grip_error
    report["passed"] = bool(all(report[s]["min_margin"] >= .15 and report[s]["max_speed_ratio"] <= 1 for s in ("left", "right"))
                            and all(minimum[key] >= .02 for key in ("between_arms_m", "ground_m", "mobile_base_m"))
                            and minimum["elbow_above_tcp_m"] > 0 and grip_error < .002)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
