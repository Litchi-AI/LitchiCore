"""Scoop ice cream: the right Sharpa hand scoops a soft-serve spiral from a fixed paper cup; the left hand rests aside.

Physics: one Newton implicit-MPM volume (physics.py) with the cup and the spoon as kinematic colliders; the spoon
follows the keyed path (choreography.py) through the arm IK of robot.py, which also poses the displayed arm and grip.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import cup_mesh, spoon_bowl_mesh, spoon_handle_mesh
from .physics import Audit, build_solver, scoop_measures
from .robot import ScoopRobot


def build(cfg):
    from litchisim.engine.runner import DemoSetup
    robot = ScoopRobot(cfg)
    warm = cfg['sim']['warmup_seconds']
    solver = build_solver(cfg, lambda t: robot.spoon_pose(t-warm), device=cfg.get('device', cfg['sim'].get('device', 'cuda:0')))
    audit = Audit(cfg, solver)
    rows = []
    every = round(1/(cfg['render']['fps']*solver.dt))
    steps = 0
    spoon_parts = [('spoon_bowl', spoon_bowl_mesh(cfg['spoon'])), ('spoon_handle', spoon_handle_mesh(cfg['spoon']))]
    cup = cup_mesh(cfg['cup'])
    kin = robot.kin

    def register(fe):
        import trimesh
        board = trimesh.creation.box(extents=cfg['board']['size'])
        fe.add_mesh('board', board.vertices+cfg['board']['center'], board.faces, color=(.68, .41, .20), solid=True)
        fe.add_mesh('cup', cup.vertices+np.asarray(cfg['cup']['position']), cup.faces, color=(.93, .9, .86), solid=True)
        for name, m in spoon_parts:
            fe.add_mesh(name, m.vertices, m.faces, color=(.8, .8, .82), solid=True)
        for part in kin.all_visual_parts:
            fe.add_mesh(part.name, part.vertices, part.faces, color=tuple(np.asarray(part.vertex_colors[0][:3], float)),
                        solid=True)
        fe.add_particles('ice_cream', solver.n_particles, solver.particle_radius(), color=(.95, .9, .78))

    def measure():
        time = solver.boundary.time
        row = audit.record(solver.state_0, time)
        row.update(scoop_measures(solver.particles_np(), cfg, solver.boundary.pose(time)))
        return row

    def step(t, inputs):
        nonlocal steps
        solver.step()
        steps += 1
        if steps % every == 0:
            rows.append(measure())

    def snapshot(fe, t):
        fe.update_particles('ice_cream', solver.particles_np())
        T = robot.spoon_pose(t)
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        for name, _ in spoon_parts:
            fe.update_pose(name, T[:3, 3], q)
        robot.set_time(t)
        for part in kin.all_visual_parts:
            p, quat = kin.visual_pose(part)
            fe.update_pose(part.name, p, quat)

    def warmup_step():
        solver.step()

    def verify():
        t = solver.boundary.time
        final = measure()
        rows.append(final)
        complete = solver.boundary.time >= warm+cfg['audit']['lift_check_s']-solver.dt/2
        checks = dict(finite=all(r['finite'] for r in rows),
                      no_spoon_penetration=max((r['spoon_penetrating'] for r in rows), default=0) == 0,
                      nothing_through_cup=max((r['cup_escaped'] for r in rows), default=0) == 0)
        if complete:
            checks['spoonful_lifted'] = final.get('held_mass_g', 0.) >= cfg['audit']['min_held_mass_g']
        if not all(checks.values()):
            raise RuntimeError(f'scoop checks failed: {checks} {final}')
        return dict(checks=checks, final=final, robot=robot.limits(), complete=complete)

    return DemoSetup(dt=solver.dt, duration=cfg['sim']['duration'], every=every,
                     step=step, register=register, snapshot=snapshot, verify=verify, warmup_seconds=warm,
                     warmup_step=warmup_step, runtime_backend=solver)
