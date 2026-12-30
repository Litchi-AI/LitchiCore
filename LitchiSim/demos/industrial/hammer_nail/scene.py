"""A torque-controlled Panda picks up a free hammer and seats a pre-started nail."""
from __future__ import annotations

from pathlib import Path

from loguru import logger
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import ImplicitData
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .contact import ImpactMonitor
from .gpu import HammerBatch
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
        self.d = ImplicitData(self.m)
        self.arm = StrokeController(cfg, self.m, self.d, cap_height)
        self.monitor = ImpactMonitor(self.m, self.d, self.arm)
        self.visuals = Visuals(self, assets, meshes)
        self.batch = HammerBatch(self)

    def step(self, time_s, inputs):
        del time_s, inputs
        self.batch.step(self.steps)

    def register(self, frontend):
        self.visuals.register(frontend)
        for key in self.monitor.scalars():
            frontend.add_scalar("task/" + key, visible=key in ("nail_advance_m", "last_blow_peak_N"))

    def snapshot(self, frontend, time_s):
        del time_s
        if type(frontend) is HeadlessFrontend:
            return
        self.batch.read(self.monitor)
        mjcf.kinematics(self.m, self.d)
        self.visuals.snapshot(frontend)
        for key, value in self.monitor.scalars().items():
            frontend.update_scalar("task/" + key, value)

    def report(self):
        self.batch.read(self.monitor, pulses=True)
        obs = self.monitor
        return dict(**obs.scalars(), events=obs.events,
                    peak_joint_speeds=obs.max_speed.tolist(), first_grip_s=obs.first_grip,
                    pickup_s=obs.lift_time, prestrike_advance_m=obs.prestrike_depth,
                    max_lift_m=obs.max_lift, native_dt_s=obs.dt,
                    bilateral_contact_s=obs.dt * obs.bilateral_steps)

    def verify(self):
        batch = self.batch
        batch.validate()
        obs = batch.trace.obs.numpy()
        events = batch.trace.events.numpy()
        task = self.task
        q, v = batch.rigid.data.qpos.numpy(), batch.rigid.data.qvel.numpy()
        advance = q[:, -1]
        valid = np.arange(events.shape[1]) < obs["count"][:, None]
        loaded = ((events["speed_m_s"] > .8) & (events["offset_m"] < task["maximum_face_offset_m"])
                  & (events["jaws"] == 2))
        checks = {
            "finite": np.isfinite(q).all(axis=1) & np.isfinite(v).all(axis=1),
            "urdf_velocity": (batch.trace.speeds.numpy() <= [2.175]*4 + [2.61]*3 + [.2]*2).all(axis=1),
            "grasp": (obs["first_grip"] >= 0.) & (obs["first_grip"] < obs["lift_time"])
                     & (obs["max_lift"] > .09),
            "no_drift": np.abs(obs["prestrike_depth"]) < .00005,
            "blows": obs["count"] == task["strokes"],
            "loaded": np.all(~valid | loaded, axis=1),
            "inserted": (task["minimum_extra_depth_m"] < advance)
                        & (advance < task["nail_length_m"] - task["nail_start_m"]),
            "impact_driven": np.sum(events["advance_20ms_m"], axis=1, where=valid) > .95*advance,
            "overlap": obs["max_overlap"] < .0004,
            "retained": (obs["jaws"] == 2) & (obs["lift"] > .080),
        }
        failed = {key: np.flatnonzero(~ok).tolist() for key, ok in checks.items() if not ok.all()}
        if failed:
            raise RuntimeError(f"hammer checks failed by world {failed}, visible world {self.report()}")
        logger.info("Hammer verification passed in {} worlds, minimum advance {}, maximum overlap {}. {}",
                    len(q), advance.min(), obs["max_overlap"].max(), self.report())

    def setup(self):
        return DemoSetup(dt=self.dt, duration=self.duration, every=self.cfg["render"]["every"],
                         register=self.register, step=self.step, snapshot=self.snapshot, verify=self.verify,
                         runtime_backend=self.batch)


def build(cfg: dict, config_path: Path | None = None) -> DemoSetup:
    return HammerTask(cfg, config_path).setup()
