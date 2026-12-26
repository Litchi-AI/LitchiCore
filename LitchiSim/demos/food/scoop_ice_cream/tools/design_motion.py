"""Check the robot motion without physics: joint margins and speeds, spoon-path and grip errors, clearances to the
table, between the arms and to the cup; writes ``design.json`` and a projected preview still ``design.png``.

    python -m demos.food.scoop_ice_cream.tools.design_motion --out OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from demos.food.scoop_ice_cream.geometry import cup_mesh, spoon_bowl_mesh, spoon_handle_mesh
from demos.food.scoop_ice_cream.robot import ScoopRobot


def solids_world(robot, solids, stride=4):
    out = {}
    for s in solids:
        R, p = robot.kin.solid_pose(s)
        out[s.name] = (s, s.vertices[::stride] @ R.T+p)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path('configs/scoop_ice_cream.yaml'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    robot = ScoopRobot(cfg)
    report = robot.limits()
    report['tcp_spoon'] = np.round(robot.tcp_spoon, 4).tolist()
    report['left_q'] = np.round(robot.left_q, 3).tolist()
    solids = robot.kin.solids()
    cup = cfg['cup']
    c = np.asarray(cup['position'])
    from scipy.spatial import cKDTree
    table_min, arm_gap, cup_pen = (np.inf, ''), (np.inf, ''), 0.
    for t in np.arange(robot.times[0], robot.times[-1], .25):
        robot.set_time(t)
        w = solids_world(robot, solids, 8)
        for name, (s, v) in w.items():
            if s.kind in ('hand', 'arm') and v[:, 2].min() < table_min[0]:
                table_min = (float(v[:, 2].min()), f'{name} t={t:.2f}')
        left = [(n, v) for n, (s, v) in w.items() if s.side == 'left' and s.kind in ('hand', 'arm')]
        right = [(n, v) for n, (s, v) in w.items() if s.side == 'right' and s.kind in ('hand', 'arm')]
        tree = cKDTree(np.vstack([v for _, v in left]))
        owner = np.concatenate([[n]*len(v) for n, v in left])
        for n, v in right:
            d, i = tree.query(v)
            if d.min() < arm_gap[0]:
                arm_gap = (float(d.min()), f'{n} / {owner[i[np.argmin(d)]]} t={t:.2f}')
        hand = np.vstack([v for s, v in w.values() if s.side == 'left' and s.kind == 'hand'])
        q = hand-c
        r = np.hypot(q[:, 0], q[:, 1])
        R = cup['bottom_radius']+(cup['top_radius']-cup['bottom_radius'])*q[:, 2]/cup['height']
        inside = (q[:, 2] > 0) & (q[:, 2] < cup['height']) & (r < R)
        cup_pen = max(cup_pen, float((R-r)[inside].max()) if inside.any() else 0.)
    # the spoon (kinematic) must stay inside the cup's inner wall wherever it is below the rim
    spoon_v = np.vstack([spoon_bowl_mesh(cfg['spoon']).vertices, spoon_handle_mesh(cfg['spoon']).vertices])
    wall_gap, lip_gap = np.inf, np.inf
    for t in np.arange(robot.times[0], robot.times[-1], .05):
        T = robot.spoon_pose(t)
        q = spoon_v @ T[:3, :3].T+T[:3, 3]-c
        # The tapered wall ends at the rim; extending it upwards falsely reports collisions with the handle.
        below = (q[:, 2] < cup['height']) & (q[:, 2] > 0)
        if below.any():
            r = np.hypot(q[below, 0], q[below, 1])
            R = cup['bottom_radius']-cup['wall']+(cup['top_radius']-cup['bottom_radius'])*q[below, 2]/cup['height']
            wall_gap = min(wall_gap, float((R-r).min()))
        # Match the display cup's rolled lip (cup_visual); negative means a sampled vertex enters the lip.
        radial = np.hypot(q[:, 0], q[:, 1])
        lip_distance = np.hypot(radial-(cup['top_radius']-cup['wall']/2+.0004),
                                q[:, 2]-(cup['height']-.0004))-.0011
        lip_gap = min(lip_gap, float(lip_distance.min()))
    report['spoon_to_cup_wall_min_m'] = wall_gap
    report['spoon_to_cup_lip_min_m'] = lip_gap
    report.update(table_clearance_min_m=table_min, arm_to_arm_min_m=arm_gap,
                  left_hand_in_cup_wall_max_m=cup_pen)
    (args.out/'design.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    preview(args.out, cfg, robot, solids)


def preview(out, cfg, robot, solids):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    eye, target = np.array([0.95, -0.55, 0.35]), np.array([0.43, -0.03, 0.06])
    f = target-eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    def project(v):
        d = v-eye
        z = d @ f
        return np.stack([d @ r/z, d @ u/z], 1), z
    cupm = cup_mesh(cfg['cup'])
    cupv = cupm.vertices+np.asarray(cfg['cup']['position'])
    bowl, handle = spoon_bowl_mesh(cfg['spoon']), spoon_handle_mesh(cfg['spoon'])
    times = np.linspace(robot.times[0], robot.times[-1], 5)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
    for ax, t in zip(axes, times):
        robot.set_time(t)
        T = robot.spoon_pose(t)
        for name, (s, v) in solids_world(robot, solids, 2).items():
            if s.kind == 'base':
                continue
            p, _ = project(v)
            ax.scatter(p[:, 0], p[:, 1], s=.05, c='tab:blue' if s.side == 'left' else 'tab:orange')
        for m, col in ((bowl, 'k'), (handle, 'k')):
            p, _ = project(m.vertices @ T[:3, :3].T+T[:3, 3])
            ax.scatter(p[:, 0], p[:, 1], s=.1, c=col)
        p, _ = project(cupv)
        ax.scatter(p[:, 0], p[:, 1], s=.05, c='tab:gray')
        ax.set_xlim(-.45, .45); ax.set_ylim(-.3, .3); ax.set_aspect('equal'); ax.set_title(f't={t:.1f}')
    fig.tight_layout()
    fig.savefig(out/'design.png', dpi=60)


if __name__ == '__main__':
    main()
