"""Delivery checks on a recorded capture (native particles and recorded poses, no physics).

    python -m demos.food.dispense_soft_serve.tools.check RUN_DIR
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull
import yaml

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
from litchisim.engine.backend.custom.hydraulics import bingham_tube_flow, tube_resistance

from ..physics import particle_mass


def check_flow_law():
    """Check yield, the Newtonian limit and pressure reversal before auditing a capture."""
    assert bingham_tube_flow(7996., .01, .02, 2000., 280.) == 0.
    expected = 5000. / tube_resistance(2., .03, .004)
    assert math.isclose(bingham_tube_flow(5000., .004, .03, 0., 2.), expected, rel_tol=1e-12)
    q = bingham_tube_flow(4e4, .0125, .035, 2000., 280.)
    assert 0 < q < bingham_tube_flow(4e4, .0125, .035, 0., 280.)
    assert bingham_tube_flow(-4e4, .0125, .035, 2000., 280.) == -q
    for pressure, stress in [(math.nan, 1.), (1., -1.)]:
        try:
            bingham_tube_flow(pressure, .01, .02, stress, 1.)
        except ValueError:
            continue
        raise AssertionError('invalid Bingham input was accepted')


def main():
    check_flow_law()
    run = Path(sys.argv[1])
    cfg = yaml.safe_load((run/'config.yaml').read_text())
    P, rec = np.load(run/'particles.npy', mmap_mode='r'), np.load(run/'native_states.npz')
    capture = json.loads((run/'capture.json').read_text())
    rows = capture['rows']
    cup, ch, nozzle = cfg['cup'], cfg['choreography']['press'], np.asarray(cfg['machine']['nozzle'], float)
    fps, frames, mass = cfg['render']['fps'], len(rows), particle_mass(cfg)
    end_time = max(cfg['choreography']['cup_keys'][-1][0], ch['retreat_end'], ch['release'] + .2)
    if frames <= 2*fps or frames-1 < math.ceil(end_time*fps):
        raise SystemExit('Delivery audit needs a capture through lever release and the final hold.')
    kin = DualWaveKinematics(cfg['robot'])
    kin.set_dual_hand_q(rec['left_hand_q'], rec['right_hand_q'])
    solids = [(s, ConvexHull(s.vertices).equations, s.vertices.min(0), s.vertices.max(0)) for s in kin.solids()
              if s.kind == 'hand']
    hand, wall = {}, 0.
    for f in range(frames):
        p = np.asarray(P[f, :int(rec['emitted'][f])], float)
        if not len(p) or not np.isfinite(p).all():
            raise ValueError(f'invalid active particles in capture frame {f}')
        kin.set_dual_arm_q(rec['left_q'][f], rec['right_q'][f])
        for s, eq, lo, hi in solids:
            R, o = kin.solid_pose(s)
            # Cull in world coordinates before evaluating the convex planes.
            center = R @ ((lo+hi)/2) + o
            extent = np.abs(R) @ ((hi-lo)/2)
            near = ((p >= center-extent) & (p <= center+extent)).all(axis=1)
            local = (p[near]-o) @ R
            if len(local):
                depth = -float((local @ eq[:, :3].T+eq[:, 3]).max(1).min())*1e3
                if depth > hand.get(s.name, (0., 0.))[0]:
                    hand[s.name] = (depth, f/fps)
        T = rec['cup'][f]
        q = (p-T[:3, 3]) @ T[:3, :3]
        r, z = np.hypot(q[:, 0], q[:, 1]), q[:, 2]
        outer = cup['bottom_radius']+(cup['top_radius']-cup['bottom_radius'])*z/cup['height']
        depth = np.minimum.reduce([r-outer+cup['collider_wall'], outer-r, cup['height']-z, z])
        floor = np.where(r < outer, np.minimum(z, cup['collider_wall']-z), -1.)
        wall = max(wall, float(np.maximum(depth, floor).max())*1e3)
    t, angle, _, force, overlap = np.load(run/'lever.npy').T
    after = (t > ch['release']) & (np.degrees(angle) < .5)
    opening = np.array([r['opening_mm'] for r in rows])
    out = np.array([r['dispensed_kg'] for r in rows])*1e3
    inflow = np.array([r['inflow_kg'] for r in rows])*1e3
    closed = next((i for i in range(math.ceil(ch['release']*fps), frames)
                   if rows[i]['q_ml_s'] == 0.), None)
    settled = None if closed is None else closed + math.ceil(.2*fps)

    def coil(f):
        """Coil top above the rim (mm): mean of the 20 highest particles over the cup, without the strand that
        still hangs from the cap."""
        p = np.asarray(P[f, :int(rec['emitted'][f])], float)
        T = rec['cup'][f]
        q = (p-T[:3, 3]) @ T[:3, :3]
        hang = (np.hypot(*(p[:, :2]-nozzle[:2]).T) < .02) & (p[:, 2] > T[2, 3]+cup['height']+.01)
        over = (np.hypot(q[:, 0], q[:, 1]) < cup['top_radius']+.005) & (q[:, 2] > 0) & (p[:, 2] < nozzle[2]-.002)
        top = np.sort(q[over & ~hang, 2])[-20:]
        return float(top.mean()-cup['height'])*1e3 if top.size else None
    last = rows[-1]
    end = np.asarray(P[frames-1, :int(rec['emitted'][-1])], float)
    rim = rec['cup'][-1][2, 3]+cup['height']
    # Serve hanging from the cap: near its axis, above the cup's rim (not the coil, not crumbs on the tray).
    hanging = (np.hypot(*(end[:, :2]-nozzle[:2]).T) < .02) & (end[:, 2] > rim+.01) & (end[:, 2] < nozzle[2])
    # The stub is the part still connected to the cap: below the exit, down to the first gap of more than 2 mm.
    depth = np.sort(nozzle[2]-end[hanging, 2])*1e3
    attached = depth[:int(np.argmax(np.r_[np.diff(depth), np.inf] > 2.))+1] if len(depth) else depth
    hanging_g = float(len(attached)*mass*1e3)
    stub = float(attached.max()) if len(attached) else 0.
    flow_error = ((last['dispensed_kg']-last['valve_kg']) / last['valve_kg'] * 100
                  if last['valve_kg'] > 0 else None)
    return_time = float(t[after][0]-ch['release']) if after.any() else None
    late_inflow = float(inflow[-1]-inflow[settled]) if settled is not None and settled < frames else None
    height, before_hold = coil(frames-1), coil(frames-1-2*fps)
    sag = before_hold-height if before_hold is not None and height is not None else None
    peak_slip = float(np.max(np.abs([r['slip_mm'] for r in rows])))
    peak_load = float(np.max([r['grip_ratio'] for r in rows]))
    hand_depth = max((depth for depth, _ in hand.values()), default=0.)
    checks = {
        'dispensed mass within 2% of valve flow': flow_error is not None and abs(flow_error) <= 2. + 1e-12,
        'lever returns within 0.3 s': return_time is not None and return_time <= .3 + 1e-12,
        'no late inflow': late_inflow == 0.,
        'coil sag under 5 mm': sag is not None and sag < 5.,
        'cup slip under 2 mm': peak_slip < 2.,
        'grip load below friction cap': peak_load < 1.,
        'cup penetration under 1 mm': wall < 1.,
        'hand penetration under 1 mm': hand_depth < 1.,
        'gate closed at end': opening[-1] == 0.,
    }
    failures = [name for name, passed in checks.items() if not passed]
    report = {
        'dispensed vs valve flow % (<= 2)': flow_error,
        'lever back at rest after release s (<= 0.3)': return_time,
        'serve entering the domain later than 0.2 s after closing g (0)': late_inflow,
        'strand stretched out of the cap after closing g': float(out[-1]-out[closed]) if closed is not None else None,
        'coil top above rim at the end mm (40-60)': height,
        'sag of the coil top over the last 2 s mm (< 5)': sag,
        'cup slip mm (< 2)': peak_slip,
        'grip load / friction cap (< 1)': peak_load,
        'serve inside cup wall or floor mm (< 1)': wall,
        'serve inside hand solids mm, time s (< 1)': hand or 0,
        'failed_checks': failures,
        'stub hanging from the cap mm': round(stub, 1), 'stub mass g': round(hanging_g, 2),
        'dispensed g': round(float(out[-1]), 1), 'particle mass mg': round(mass*1e6, 3),
        'gate fully closed at the end': bool(opening[-1] == 0.)}
    for k, v in report.items():
        print(f'{k}: {v}')
    (run/'checks.json').write_text(json.dumps(report, indent=1))
    motion = dict(robot=capture['robot'],
                  peak_force_n=float(force.max()),
                  peak_force_time_s=float(t[force.argmax()]),
                  hold_force_n=float(np.median(force[(t > ch['down']+.2) & (t < ch['release'])])),
                  max_overlap_mm=float(overlap.max()*1e3),
                  min_angle_deg=float(np.rad2deg(angle.min())),
                  max_angle_deg=float(np.rad2deg(angle.max())))
    (run/'motion_checks.json').write_text(json.dumps(motion, indent=1))
    if failures:
        raise SystemExit('Delivery checks failed: ' + ', '.join(failures))


if __name__ == '__main__':
    main()
