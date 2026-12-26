"""Search the robot stand height, the shovel start pose and the hand rolls for natural arm shapes.

    python -m demos.household.shovel_snow.tools.design_motion [--config configs/shovel_snow.yaml]

For every candidate start (stand height, lip x/y, heading) and every hand roll it solves the arm
through the beat poses of ``motion.beats`` (multi-seed IK at the first beat, continuation after)
and reports the smallest joint-limit margin (fraction of the joint range) and the elbow height
over the hand. Candidates are spread over the CPU cores. Copy a start whose two arms both keep
margins above 0.15 into the config.
"""
from __future__ import annotations

import argparse
import copy
import itertools
from multiprocessing import Pool

import numpy as np
import yaml

from demos.household.shovel_snow.motion import ShovelPlan, best_ik, compose, grips, joint_margin, seed_set, tcp_pose
from demos.household.shovel_snow.shovel import ShovelSpec

IK = dict(max_iterations=250, position_tolerance=2e-4, orientation_tolerance=2e-3)
ROLLS = [(r, f) for r in range(0, 360, 45) for f in (False, True)]


def _elbow_rise(kin, side):
    import mujoco
    b = mujoco.mj_name2id(kin.carrier, mujoco.mjtObj.mjOBJ_BODY, f"{side}_fr3v2_link4")
    tcp = kin.left_tcp_pose() if side == "left" else kin.right_tcp_pose()
    return float(kin.carrier_data.xpos[b][2] - tcp[2])


def _arm(kin, plan, grip, side):
    seeds = seed_set(kin.default_left_q if side == "left" else kin.default_right_q)
    margins, rises, q = [], [], None
    for o in plan.beats.values:
        p, R = plan.pose_from_offsets(o)
        target = tcp_pose(*compose(p, R, grip[side]))
        try:
            q = best_ik(kin, side, target, seeds if q is None else [q], **IK)
        except RuntimeError:
            return None
        margins.append(float(joint_margin(kin, q, side).min()))
        if side == "left":
            kin.set_dual_arm_q(q, kin.default_right_q)
        else:
            kin.set_dual_arm_q(kin.default_left_q, q)
        rises.append(_elbow_rise(kin, side))
    return min(margins), min(rises), margins


def _candidate(job):
    from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
    cfg, (h, x0, y0, yaw) = job
    rc = copy.deepcopy(cfg["robot"])
    rc["source_mounts"]["base_link"]["pos"] = [0.0, 0.0, h]
    kin = DualWaveKinematics(rc)
    motion = copy.deepcopy(cfg["motion"])
    motion.update(lip_start=[x0, y0], yaw_deg=yaw)
    spec = ShovelSpec(**cfg["shovel"])
    plan = ShovelPlan(spec, motion)
    best = {}
    for side in ("right", "left"):
        for roll, flip in ROLLS:
            g = copy.deepcopy(cfg["grip"])
            g[side] = {"roll_deg": roll, "flip": flip}
            res = _arm(kin, plan, grips(spec, g), side)
            if res is None:
                continue
            score = min(res[0], 0.25) + 0.05 * (res[1] > 0.0)
            if side not in best or score > best[side][0]:
                best[side] = (score, roll, flip, res)
    return (h, x0, y0, yaw), best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shovel_snow.yaml")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--lip-x", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    ap.add_argument("--lip-y", type=float, nargs="+", default=[-0.6, -0.45, -0.3, -0.15])
    ap.add_argument("--yaw", type=float, nargs="+", default=[-50.0, -35.0, -20.0])
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: all CPU cores)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    jobs = [(cfg, c) for c in itertools.product(args.heights, args.lip_x, args.lip_y, args.yaw)]
    with Pool(args.workers) as pool:
        results = pool.map(_candidate, jobs)
    rows = []
    for c, best in results:
        if "right" in best and "left" in best:
            rows.append((min(best["right"][0], best["left"][0]), c, best))
    rows.sort(key=lambda r: -r[0])
    for score, (h, x0, y0, yaw), best in rows[:15]:
        line = f"score={score:.2f} H={h:+.2f} lip=({x0:.2f},{y0:+.2f}) yaw={yaw:+.0f}"
        for side in ("right", "left"):
            _, roll, flip, (m, e, per) = best[side]
            line += f" | {side} roll={roll}{'F' if flip else ''} m={m:.2f} e={e:+.2f} beats={np.round(per, 2).tolist()}"
        print(line)
    print(f"{len(rows)} of {len(results)} candidates reachable by both arms")


if __name__ == "__main__":
    main()
