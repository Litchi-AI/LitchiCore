"""Dispense soft serve: the right Sharpa hand presses a spring-return draw lever, the left hand catches the serve.

Physics: the lever is a MuJoCo hinge moved only by the right hand's collision solids (lever.py); its angle sets the
gate travel, the Bingham flow law sets the draw rate, and the serve enters one Newton implicit-MPM volume through the
star cap (physics.py). The cup follows the left hand through a capped stick-friction grip (robot.py, physics.py).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.runner import DemoSetup

from .appearance import lever_parts, machine_parts
from .lever import LeverSim, lever_frame, rack_radius
from .machine import FlowPath, cup_mesh
from .physics import FlowLaw, active_points, build_solver
from .render_ovrtx import Audit
from .robot import SoftServeRobot
from .online import LeverBatch


def build(cfg):
    robot = SoftServeRobot(cfg)
    warm = cfg['sim']['warmup_seconds']
    law = FlowLaw(cfg, FlowPath(cfg['machine']['flow']))
    device = cfg.get("device", "cuda:0")
    trace = LeverBatch(LeverSim(cfg, robot.kin, law.pressure), law, 0., cfg['sim']['duration'],
                       robot.set_time, device=device)
    solver = build_solver(cfg, trace, lambda t: robot.cup_pose(t-warm),
                          hand=(robot.left_hand_hulls(), lambda t: robot.left_hand_poses(t-warm)),
                          device=device, law=law)
    m = solver.machine
    audit = Audit(cfg, solver, lambda t: rack_radius(cfg)*max(0., trace.angle(t)))
    every = round(1/(cfg['render']['fps']*solver.dt))
    steps = 0
    kin = robot.kin
    cup = cup_mesh(cfg['cup'])
    R0, pivot = lever_frame(cfg), np.asarray(cfg['lever']['pivot'], float)

    def register(fe):
        for name, part, _ in machine_parts(cfg):
            fe.add_mesh(f'machine/{name}', part.v, part.f, color=(.7, .7, .72), solid=True)
        for name, part, _ in lever_parts(cfg['lever']):
            fe.add_mesh(f'lever/{name}', part.v, part.f, color=(.1, .1, .1), solid=True)
        fe.add_mesh('cup', np.asarray(cup.vertices), np.asarray(cup.faces), color=(.93, .9, .86), solid=True)
        for part in kin.all_visual_parts:
            fe.add_mesh(part.name, part.vertices, part.faces, color=tuple(np.asarray(part.vertex_colors[0][:3], float)),
                        solid=True)
        fe.add_particles('soft_serve', solver.n_particles, solver.particle_radius(), color=(.97, .94, .86))

    def step(t, inputs):
        nonlocal steps
        solver.step()
        steps += 1
        if steps % every == 0:
            m.inlet.audit(solver.state_0, wall=True)

    def snapshot(fe, t):
        m.observe()
        p = solver.particles_np().copy()
        p[m.emitted:] = np.asarray(cfg['machine']['nozzle'], float)+[0., 0., .02]   # waiting inside the machine
        fe.update_particles('soft_serve', p)
        T = m.cup_T(m.time)
        fe.update_pose('cup', T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())
        angle = trace.angle(t)
        q = Rotation.from_matrix(R0 @ Rotation.from_rotvec([0., angle, 0.]).as_matrix()).as_quat()
        for name, _, _ in lever_parts(cfg['lever']):
            fe.update_pose(f'lever/{name}', pivot, q)
        robot.set_time(t)
        for part in kin.all_visual_parts:
            p, quat = kin.visual_pose(part)
            fe.update_pose(part.name, p, quat)

    def warmup_step():
        solver.step()

    def verify():
        trace.validate()
        wall_clear = m.observe()
        final = audit.frame(active_points(solver), m.time-warm)
        checks = dict(finite=final['finite'], grip_held=abs(final['slip_mm']) < 2.,
                      no_cup_wall_penetration=bool(wall_clear and final['in_cup_wall'] == 0))
        if not all(checks.values()):
            raise RuntimeError(f'soft-serve checks failed: {checks} {final}')
        return dict(checks=checks, final=final, robot=robot.limits())

    return DemoSetup(dt=solver.dt, duration=cfg['sim']['duration'], every=every, step=step, register=register,
                     snapshot=snapshot, verify=verify, warmup_seconds=warm, warmup_step=warmup_step,
                     runtime_backend=solver)
