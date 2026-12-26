"""A torque-controlled Panda picks up a free hammer and seats a pre-started nail."""
from __future__ import annotations

from pathlib import Path

from loguru import logger
import mujoco
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.runner import DemoSetup

from .board import resistance
from .contact import ImpactMonitor
from .motion import StrokeController
from .rigid import assemble_world
from .visuals import Visuals, _resolve


class HammerTask:
    def __init__(self, cfg, config_path: Path | None = None):
        self.cfg = cfg
        self.task = cfg["task"]
        sim = cfg["sim"]
        self.dt = float(sim["dt"])
        self.duration = float(sim["duration"])
        self.steps = int(sim["substeps"])
        ratio = self.steps / (self.dt*sim["control_hz"])
        self.interval = round(ratio)
        if self.interval < 1 or not np.isclose(ratio, self.interval) or self.steps % self.interval:
            raise ValueError("control rate must divide native rate and evenly tile a runner step")
        assets = {key: str(_resolve(path, config_path)) for key, path in cfg["assets"].items()}
        self.m, meshes, cap_height = assemble_world(dict(cfg, assets=assets))
        self.d = mujoco.MjData(self.m)
        self.arm = StrokeController(cfg, self.m, self.d, cap_height)
        self.monitor = ImpactMonitor(self.m, self.d, self.arm)
        self.visuals = Visuals(self, assets, meshes)
        self.tick = 0

    def step(self, time_s, inputs):
        del time_s, inputs
        m, d, impact = self.m, self.d, self.monitor
        for index in range(self.steps):
            t = self.tick * m.opt.timestep
            prior = float(d.qpos[-1])
            if index % self.interval == 0:
                m.dof_frictionloss[-1] = resistance(self.cfg["board"], prior)
                self.arm.apply(t, impact.last_hit)
            mjcf.advance(m, d)
            impact.record(t, prior)
            self.tick += 1

    def register(self, frontend):
        self.visuals.register(frontend)
        for key in self.monitor.scalars():
            frontend.add_scalar("task/" + key, visible=key in ("nail_advance_m", "last_blow_peak_N"))

    def snapshot(self, frontend, time_s):
        del time_s
        self.visuals.snapshot(frontend)
        for key, value in self.monitor.scalars().items():
            frontend.update_scalar("task/" + key, value)

    def report(self):
        obs = self.monitor
        return dict(**obs.scalars(), events=obs.events,
                    peak_joint_speeds=obs.max_speed.tolist(), first_grip_s=obs.first_grip,
                    pickup_s=obs.lift_time, prestrike_advance_m=obs.prestrike_depth,
                    max_lift_m=obs.max_lift, native_dt_s=obs.dt,
                    bilateral_contact_s=obs.dt * obs.bilateral_steps)

    def verify(self):
        obs, task = self.monitor, self.task
        checks = {
            "finite": np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all(),
            "urdf_velocity": np.all(obs.max_speed <= [2.175]*4 + [2.61]*3 + [.2]*2),
            "grasp": obs.lift_time is not None and obs.first_grip is not None
                     and obs.first_grip < obs.lift_time and obs.max_lift > .09,
            "no_drift": abs(obs.prestrike_depth) < .00005,
            "blows": len(obs.events) == task["strokes"],
            "loaded": all(x["speed_m_s"] > .8 and x["offset_m"] < task["maximum_face_offset_m"]
                          and x["jaws"] == 2 for x in obs.events),
            "inserted": task["minimum_extra_depth_m"] < self.d.qpos[-1]
                        < task["nail_length_m"] - task["nail_start_m"],
            "impact_driven": sum(e["advance_20ms_m"] for e in obs.events) > .95*self.d.qpos[-1],
            "overlap": obs.max_overlap < .0004,
            "retained": obs.jaw_sides == 2 and obs.lift > .080,
        }
        failed = [key for key, passed in checks.items() if not passed]
        if failed:
            raise RuntimeError(f"hammer checks failed {failed} {self.report()}")
        logger.info("Hammer verification passed {}", self.report())

    def setup(self):
        return DemoSetup(dt=self.dt, duration=self.duration, every=self.cfg["render"]["every"],
                         register=self.register, step=self.step, snapshot=self.snapshot, verify=self.verify)


def build(cfg: dict, config_path: Path | None = None) -> DemoSetup:
    return HammerTask(cfg, config_path).setup()
