"""Regenerate robot.left_hand.q and tcp_cup by staged first-contact closure.

    python -m demos.food.dispense_soft_serve.tools.design_grips

The cup's axis runs along the hand's index-to-pinky direction (TCP -y is cup up: the index finger near the rim). The
cup approaches the palm along TCP +x until the closest official collision solid is ``clearance`` away, then each
finger and the thumb close along their own curl paths to first contact with the cup's outer cone. The pinky tucks
under the cup without touching. Prints ``robot.left_hand.q`` and ``robot.left_hand.tcp_cup`` for the config.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics, _compiled_mesh


ROOT = Path(__file__).resolve().parents[4]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def cone_distance(p, cup):
    """Signed distance (m, negative inside) of cup-frame points to the cup's outer solid (cone frustum)."""
    rb, rt, h = cup['bottom_radius'], cup['top_radius'], cup['height']
    r, z = np.hypot(p[:, 0], p[:, 1]), p[:, 2]
    slope = (rt-rb)/h
    c = 1/np.sqrt(1+slope**2)
    side = (r-(rb+slope*np.clip(z, 0, h)))*c
    inside = (z > 0) & (z < h) & (side < 0)
    d = np.maximum.reduce([side, -z, z-h])
    out = np.where(inside, d, np.hypot(np.maximum(side, 0), np.maximum(np.maximum(-z, z-h), 0)))
    return out


class Hand:
    def __init__(self, kin):
        self.kin, h = kin, kin.hand
        self.geoms = []
        for g in range(h.ngeom):
            if int(h.geom_group[g]) < 3 or int(h.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            name = mujoco.mj_id2name(h, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            body = mujoco.mj_id2name(h, mujoco.mjtObj.mjOBJ_BODY, int(h.geom_bodyid[g])) or ''
            finger = next((f for f in FINGERS if f in name or f in body), 'palm')
            self.geoms.append((g, finger, _compiled_mesh(h, g)[0]))
        self.qadr = {h.joint(j).name: int(h.jnt_qposadr[j]) for j in range(h.njnt)}

    def points(self, q, T_tcp_cup, which=None):
        """Collision vertices of the selected fingers in the cup frame."""
        kin = self.kin
        kin.set_hand_q(q)
        tcp = kin.left_tcp_pose()
        R, p0 = Rotation.from_quat(tcp[3:]), tcp[:3]
        out = []
        for g, finger, v in self.geoms:
            if which is not None and finger not in which:
                continue
            pos, quat = kin.hand_geom_pose(g)
            world = Rotation.from_quat(quat).apply(v)+pos
            local = R.inv().apply(world-p0)                     # TCP frame
            out.append((local-T_tcp_cup[:3, 3]) @ T_tcp_cup[:3, :3])
        return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path, default=ROOT/'configs/dispense_soft_serve.yaml')
    cfg = yaml.safe_load(ap.parse_args().config.read_text())
    cup, design = cfg['cup'], cfg['grip_design']
    kin = DualWaveKinematics(cfg['robot'])
    kin.set_dual_arm_q(np.asarray(cfg['robot']['left_rest_q']), np.asarray(cfg['robot']['right_seed_q']))
    hand = Hand(kin)
    q_open = kin.profile_q('OPEN')

    # Cup frame in the TCP frame: cup +z (up) along TCP -y, cup x along TCP -x (towards the palm).
    R = np.c_[[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]]          # columns: cup x, y, z in TCP coordinates
    T = np.eye(4)
    T[:3, :3] = R
    base_y, z_c = design['cup_base_y'], design['cup_axis_z']
    clear = design['clearance']

    def place(x_c):
        T[:3, 3] = [x_c, base_y, z_c]
        return T

    # Approach along +x: the largest axis offset where every open-hand solid is still clear (bisection).
    lo, hi = 0.0, 0.2
    for _ in range(50):
        mid = (lo+hi)/2
        d = cone_distance(hand.points(q_open, place(mid), ('palm', 'index', 'middle', 'ring', 'pinky')), cup).min()
        if d < clear:
            lo = mid
        else:
            hi = mid
    x_c = hi+design['palm_gap']
    T = place(x_c)
    q = q_open.copy()
    curls = design['curls']
    report = {}
    # The thumb cannot oppose across a cup held in the palm (it would cross the cup or its mouth). It tucks along the
    # cup's side instead: the grid pose that keeps clear of the cup and rises least above the rim (cup +z), ties
    # broken by resting closest to the wall.
    grid = design['thumb_grid']
    best = None
    names = list(grid)
    for values in np.stack(np.meshgrid(*[grid[n] for n in names], indexing='ij'), -1).reshape(-1, len(names)):
        trial = q.copy()
        for n, v in zip(names, values):
            trial[hand.qadr[f'left_thumb_{n}']] = v
        p = hand.points(trial, T, ('thumb',))
        d = cone_distance(p, cup).min()
        if d < clear:
            continue
        score = (round(float(p[:, 2].max()-cup['height']), 3), float(d))
        if best is None or score < best[0]:
            best = (score, values)
    if best is None:
        raise RuntimeError('no thumb pose of the grid clears the cup')
    for n, v in zip(names, best[1]):
        q[hand.qadr[f'left_thumb_{n}']] = v
    report['thumb_tuck'] = dict(zip(names, np.round(best[1], 3).tolist()), rise_above_rim_mm=best[0][0]*1e3,
                                gap_mm=round(best[0][1]*1e3, 2))
    for finger in ('index', 'middle', 'ring', 'thumb'):
        # Staged closure, proximal joint first: each joint turns towards its target until the finger first touches.
        report[finger] = {}
        for j, v in curls[finger].items():
            a = hand.qadr[f'left_{finger}_{j}']
            start = q[a]
            lo, hi = 0., 1.
            trial = q.copy()
            for _ in range(40):
                mid = (lo+hi)/2
                trial[a] = start+mid*(v-start)
                d = cone_distance(hand.points(trial, T, (finger,)), cup).min()
                if d > clear:
                    lo = mid
                else:
                    hi = mid
            q[a] = start+lo*(v-start)
            report[finger][j] = round(float(q[a]), 3)
    for j, v in curls['pinky'].items():
        q[hand.qadr[f'left_pinky_{j}']] = v
    final = {f: float(cone_distance(hand.points(q, T, (f,)), cup).min()*1e3) for f in FINGERS+('palm',)}
    print('closure fraction', report)
    print('min distance mm', {k: round(v, 3) for k, v in final.items()}, 'hand above rim mm',
          round(float((hand.points(q, T)[:, 2].max()-cup['height'])*1e3), 1))
    print('q:', np.round(q, 6).tolist())
    print('tcp_cup:', np.round(T, 9).tolist())


if __name__ == '__main__':
    main()
