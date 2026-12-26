"""Frontends and native checks for the dual-arm tray demo."""

from loguru import logger
from scipy.spatial.transform import Rotation

from litchisim.engine.runner import DemoSetup

from .physics import TrayRollout
from .workcell import LOOKS, robot_finish, static_parts, tool_parts


def build(cfg):
    sim = TrayRollout(cfg, cfg.get("device", cfg["sim"].get("device", "cuda:0")))
    robot = sim.motion.robot
    tools = tool_parts(sim.cfg)
    sim.sample()

    def register(frontend):
        for name, geom, finish in static_parts(sim.cfg) + tools:
            frontend.add_mesh(name, geom.vertices, geom.faces, color=LOOKS[finish][0], solid=True)
        for name, v, f, color in robot.parts:
            frontend.add_mesh(name, v, f, color=LOOKS[robot_finish(name, color)][0], solid=True)
        frontend.add_particles(
            "material", len(sim.mass), sim.solver.particle_radius(), color=LOOKS["vanilla"][0]
        )

    def step(t, inputs):
        sim.advance()
        if sim.steps % sim.every == 0:
            sim.sample()

    def snapshot(frontend, t):
        frontend.update_particles("material", sim.solver.particles_np())
        tool = sim.motion.pose(sim.time)
        for name, _, _ in tools:
            frontend.update_pose(name, tool[:3, 3], Rotation.from_matrix(tool[:3, :3]).as_quat())
        for part, T in zip(robot.parts, robot.visual_poses(sim.time)):
            frontend.update_pose(part[0], T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())

    def verify():
        audit = sim.verify()
        logger.info("Tray scoop results {}", audit)
        if not audit["passed"]:
            raise RuntimeError(f"hardware-configured workcell failed native checks: {audit}")
        return audit

    return DemoSetup(
        dt=sim.dt,
        duration=cfg["sim"]["duration"],
        every=sim.every,
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        runtime_backend=sim.solver,
    )
