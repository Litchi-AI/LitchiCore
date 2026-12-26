"""Pick up a sheet of paper: the runner's ``build(cfg)``.

The right Sharpa Wave of the dual-FR3 workcell rakes one A4 sheet of 80 g/m2 copy paper to the desk's edge with its
index and middle fingertips (contact friction against the desk's), looks at where the sheet went, takes the overhang
between thumb (above) and index (below) and lifts it. The sheet is a Newton VBD shell (sheet.py); the robot is
prescribed (motion.py) and touches it only through its collision meshes.

    litchisim run pick-up-a-sheet-of-paper --headless          # writes sim.out/record.npz and simulation.json

The record holds the sheet per frame, the robot's visual poses, the contact loads per hand part and the stretch;
``render_ovrtx.py`` renders it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from loguru import logger
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.runner import DemoSetup

from .device_plan import PinchPlanner
from .motion import Motion
from .sheet import PaperSim, PaperSpec, Placement

ROOT = Path(__file__).resolve().parents[3]
GROUPS = ("desk", "thumb_pad", "index_pad", "middle_pad", "hand_other")
PAPER = (0.93, 0.93, 0.9)


class Shot:
    """The sheet's simulation driven by the planned robot, with the look after the slide and the record."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        sim_cfg = cfg.get("sim") or {}
        self.worlds = sim_cfg.get("num_envs", 1)
        if type(self.worlds) is not int or self.worlds <= 0:
            raise ValueError("paper requires a positive integer sim.num_envs")
        offsets = np.asarray(sim_cfg.get("sheet_offsets_m", np.zeros(self.worlds)), dtype=np.float32)
        if offsets.shape != (self.worlds,):
            raise ValueError("supply one initial paper y offset per world")
        device = cuda_device(sim_cfg.get("device") or cfg.get("device") or wp.get_device())
        self.spec = spec = PaperSpec.from_config(cfg)
        self.motion = motion = Motion(cfg)
        sh = cfg["shot"]
        placement = Placement(centre=tuple(sh["sheet"]["centre"]), yaw=np.radians(float(sh["sheet"]["yaw_deg"])))
        with wp.ScopedDevice(device):
            self.sim = PaperSim(spec, placement, dict(sh["desk"]), motion.solids, motion.solid_q,
                                groups=motion.groups, offsets=offsets)
        self.frames = motion.n
        self.look_frame = int(round(float(sh["timing"]["look"]) * spec.fps))
        self.frame = 0
        if not 0 <= self.look_frame < self.frames - 1:
            raise ValueError("the paper look must precede the last planned frame")
        self.planner = PinchPlanner(motion, self.look_frame + 1, device, self.worlds)
        edge = np.abs(self.sim.uv[:, 1] + 0.5 * spec.width_m) < 1.e-6
        self.edge = wp.array(edge.astype(np.int32), dtype=int, device=device)
        self.sheet = wp.empty((self.frames, self.sim.count), dtype=wp.vec3, device=device)
        shape = (self.frames, self.sim.groups)
        self.load = wp.empty(shape, dtype=float, device=device)
        self.touching = wp.empty(shape, dtype=int, device=device)
        self.deepest = wp.empty(shape, dtype=float, device=device)
        self._observed = None
        self._record()

    def _record(self):
        self.sim.measure_contacts()
        f = self.frame
        wp.copy(self.sheet[f], self.sim.state[0].particle_q, count=self.sim.count)
        wp.copy(self.load[f], self.sim._load)
        wp.copy(self.touching[f], self.sim._touching)
        wp.copy(self.deepest[f], self.sim._deepest)
        self._observed = None

    def observe_motion(self):
        if self.frame > self.look_frame and self.motion.look is None:
            self.planner.observe(self.motion, self.sim._poses)

    @property
    def rec(self):
        """Materialize the frame record only at the reporting boundary."""
        if self._observed is None:
            self.sim.validate_contacts()
            self.observe_motion()
            n = self.frame + 1
            sheet = self.sheet[:n].numpy()
            self._observed = dict(sheet=sheet, load=self.load[:n].numpy(), touching=self.touching[:n].numpy(),
                                  deepest=self.deepest[:n].numpy(), strain=np.array([self.sim.strain(q) for q in sheet]))
        return self._observed

    def advance(self):
        if self.frame >= self.frames - 1:
            raise RuntimeError("the paper shot is complete")
        with wp.ScopedDevice(self.sim.device):
            if self.frame == self.look_frame:
                self.planner.replan(self.sim, self.edge, self.cfg["shot"]["pinch"])
            self.sim.step()
            self.frame += 1
            self._record()

    def final_heights(self):
        """Apply the original millimetre rounding and lift criterion to every sheet."""
        self.sim.validate_contacts()
        q = self.sim.state[0].particle_q.numpy().reshape(self.worlds, self.sim.count, 3)
        if not np.isfinite(q).all():
            raise AssertionError("nonfinite paper positions")
        return np.array([round(float(z), 3) for z in q[:, :, 2].min(axis=1)])

    def save(self, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        m, n = self.motion, len(self.rec["sheet"])
        arr = {k: np.asarray(v) for k, v in self.rec.items()}
        np.savez_compressed(out / "record.npz", sheet=arr["sheet"], tris=self.sim.tris, uv=self.sim.uv,
                            load=arr["load"], touching=arr["touching"], deepest=arr["deepest"], strain=arr["strain"],
                            visual=m.visual[:n], solid_q=m.solid_q[:n], joints=m.joints[:n], hand=m.hand[:n],
                            fps=self.spec.fps, groups=np.array(GROUPS))
        report = self.report()
        if self.worlds > 1:
            report["lowest_per_world_m"] = self.final_heights().tolist()
            if self.frame > self.look_frame:
                report["look_per_world_yz_m"] = self.planner.look.numpy().tolist()
        (out / "simulation.json").write_text(json.dumps(report, indent=1) + "\n")
        return report

    def report(self) -> dict:
        """The run's checks: the robot plan, the contact forces (N) and reach into the sheet, the lift, the stretch."""
        sheet = np.asarray(self.rec["sheet"])
        load = np.asarray(self.rec["load"])
        deepest = np.asarray(self.rec["deepest"])
        strain = np.asarray(self.rec["strain"])
        T, fps = self.cfg["shot"]["timing"], self.spec.fps
        slide_end = int(T["slide"] * fps)
        f_slide = slice(int(T["press"] * fps), slide_end)
        f_hold = slice(int(T["lifted"] * fps), len(sheet))
        lifted = sheet[-1]
        return dict(
            model=self.sim.info, frames=len(sheet), look=self.motion.look, motion=self.motion.report(),
            clearance_mm=self.motion.clearance(),
            slide_press_n=dict(index=round(float(load[f_slide, 2].mean()), 2), middle=round(float(load[f_slide, 3].mean()), 2)) if load[f_slide].size else None,
            slid_m=round(float(sheet[slide_end, :, 1].mean() - sheet[0, :, 1].mean()), 4) if slide_end < len(sheet) else None,
            pinch_n=round(float(load[f_hold, 1:3].mean()), 2) if len(load[f_hold]) else None,
            lowest_end_m=round(float(lifted[:, 2].min()), 3), highest_end_m=round(float(lifted[:, 2].max()), 3),
            on_desk_end=int(self.rec["touching"][-1, 0]),
            reach_into_sheet_mm={g: round(1e3 * float(deepest[:, k].max()), 2) for k, g in enumerate(GROUPS)},
            stretch_max=round(float(strain[:, 0].max()), 5), compression_max=round(float(strain[:, 1].max()), 5))


def build(cfg: dict) -> DemoSetup:
    shot = Shot(cfg)
    spec = shot.spec
    sim_cfg = cfg.get("sim") or {}
    frames = shot.frames - 1
    if sim_cfg.get("duration") is not None:
        frames = min(frames, max(1, int(round(float(sim_cfg["duration"]) * spec.fps))))
    out = Path(sim_cfg.get("out", "outputs/pick_up_a_sheet_of_paper/latest"))
    out = out if out.is_absolute() else ROOT / out
    names = [part.name for part in shot.motion.parts]

    def register(frontend) -> None:
        frontend.add_deformable_mesh("paper/sheet", shot.sim.positions(), shot.sim.tris.astype(np.int32), color=PAPER,
                                     solid=True)
        for part in shot.motion.parts:
            color = tuple(float(c) for c in np.asarray(part.vertex_colors, float).mean(axis=0)[:3])
            frontend.add_mesh(part.name, np.asarray(part.vertices, np.float32), np.asarray(part.faces, np.int32),
                              color=color, solid=True)
        frontend.set_sequence_metadata({"task_name": "pick_up_a_sheet_of_paper",
                                        "task_sequence": "slide-to-edge-pinch-lift",
                                        "physics_backend": "Newton_VBD_orthotropic_shell",
                                        "robot": "dual_FR3_official_Sharpa_Wave_kinematic_colliders"})

    def step(time_s: float, inputs: dict[str, Any]) -> None:
        del time_s, inputs
        shot.advance()

    def snapshot(frontend, time_s: float) -> None:
        del time_s
        shot.observe_motion()
        frontend.update_mesh("paper/sheet", shot.sim.positions())
        f = min(shot.frame, shot.frames - 1)
        for name, T in zip(names, shot.motion.visual[f]):
            frontend.update_pose(name, T[:3, 3].astype(np.float32),
                                 Rotation.from_matrix(T[:3, :3]).as_quat().astype(np.float32))

    def verify() -> None:
        sheet = shot.rec["sheet"][-1]
        if not np.isfinite(sheet).all():
            raise AssertionError("the sheet has NaN positions")
        report = shot.save(out)
        logger.info("pick-up-a-sheet-of-paper: {}", json.dumps(report))
        if shot.frame >= shot.frames - 1:
            heights = np.asarray(report.get("lowest_per_world_m", [report["lowest_end_m"]]))
            failed = np.flatnonzero(heights < 0.02)
            if len(failed):
                raise AssertionError(f"paper lift failed in worlds {failed.tolist()}, minimum {heights.min()} m")

    # The runner floors duration / dt; the half step keeps every planned frame (and the full-shot lift check).
    return DemoSetup(dt=1.0 / spec.fps, duration=(frames + 0.5) / spec.fps, every=1, step=step, register=register,
                     snapshot=snapshot, verify=verify, runtime_backend=shot)


__all__ = ["Shot", "build"]
