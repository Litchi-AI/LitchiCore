"""Wrap and solder wire leads: ``build(cfg) -> DemoSetup`` for the shared runner.

Three hookup leads come out of a device's face plate. Shot 1 (wrap_run.WrapRun): per lead the left hand pinches the
jacket and the right hand's tweezers bend the stripped end round its turret post and crimp it. A camera cut changes
the tools. Shot 2 (solder_run.SolderRun): the right hand brings the iron to each hook, the left hand feeds solder
wire into the junction, the solder melts, wets the joint and freezes when the iron leaves.

* Newton (``cell.py``, ``dynamics.py``): the shared dual FR3 + Sharpa robot, the leads (elastoplastic capsule
  chains, ``wire.py``), the tweezers, the iron, the solder stick and the fixture as one Newton model, coupled through
  contact only and stepped by an implicit contact solver on Newton's kinematics and collision pipeline.
* Joint heat and molten solder (``solder.py``): an enthalpy model of the joint and the stick's end, and a phase
  field pool on a grid that wets the hook and freezes.

Each runner step is one video frame. ``close()`` writes ``record.npz`` (robot joints, lead centrelines, tool poses
and solder surfaces per frame), ``simulation.json`` (measurements) and ``config.yaml`` to ``output.dir``.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from loguru import logger

from litchisim.engine.runner import DemoSetup

from .solder_run import SolderRun, shot_duration
from .wrap_run import WrapRun

ROOT = Path(__file__).resolve().parents[3]


class Film:
    def __init__(self, cfg: dict, out: Path):
        self.cfg, self.out = cfg, out
        self.fps = float(cfg["render"]["fps"])
        self.n_leads = int(cfg["film"]["leads"])
        out.mkdir(parents=True, exist_ok=True)
        self.wrap = WrapRun(cfg, cfg["stage"]["order"][:self.n_leads], fps=self.fps, log=logger.info)
        self.solder = None
        self.frames = []
        self.wrap_report = None
        self.wrap_frames = int(np.ceil((self.wrap.k_end - self.wrap.k) / self.wrap.every))
        self.solder_frames = int(np.ceil(round(shot_duration(cfg, self.n_leads) / self.wrap.dt) / self.wrap.every))

    @property
    def n_frames(self) -> int:
        return self.wrap_frames + self.solder_frames

    def step_frame(self):
        if self.solder is None:
            self.wrap.step_frame()
            self.frames.append(self._wrap_snapshot())
            if self.wrap.done:
                self._cut()
        elif not self.solder.done:
            self.solder.step_frame()
            self.frames.append(self._solder_snapshot())

    def _cut(self):
        """Camera cut: the leads as the wrap left them go to the solder shot; the hands change tools."""
        self.wrap_report = self.wrap.report()
        logger.info("wrap shot: {}", json.dumps(self.wrap_report))
        state = self.out / "wrap_state.npz"
        self.wrap.cell.save_wire_state(state)
        cfg = dict(self.cfg)
        cfg["stage_solder"] = dict(cfg["stage_solder"], order=cfg["stage_solder"]["order"][:self.n_leads])
        self.solder = SolderRun(cfg, state, fps=self.fps, log=logger.info)

    def _wrap_snapshot(self) -> dict:
        run, cell = self.wrap, self.wrap.cell
        return dict(shot=0, t=run.t, q=cell.actuated_q().astype(np.float32),
                    wires=[w.centerline(cell.body_q).astype(np.float32) for w in cell.fixture.wires],
                    tweezers=np.stack([cell.body_pose(b) for b in ("tw", "tw_leg_a", "tw_leg_b")]).astype(np.float32))

    def _solder_snapshot(self) -> dict:
        run, cell = self.solder, self.solder.cell
        return dict(shot=1, t=run.t, q=cell.actuated_q().astype(np.float32),
                    wires=[w.centerline(cell.body_q).astype(np.float32) for w in cell.fixture.wires],
                    iron=cell.body_pose("iron").astype(np.float32), stick=cell.body_pose("sw").astype(np.float32),
                    free=run.joints.free, surfaces=dict(run.surfaces),
                    liquid={k: log[-1]["liquid"] for k, log in run.joints.log.items() if log})

    # ------------------------------------------------------------------ results
    def report(self) -> dict:
        r = {"wrap": self.wrap_report or self.wrap.report()}
        if self.solder is not None:
            r["solder"] = self.solder.report()
        return r

    def save(self):
        frames, out = self.frames, self.out
        cell = self.wrap.cell
        wires = cell.fixture.wires
        eye = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
        # solder surfaces: each distinct (vertices, faces) once, and per frame and joint an index into them (-1: none)
        unique, index = {}, np.full((len(frames), len(wires)), -1, np.int32)
        for f, fr in enumerate(frames):
            for k, s in fr.get("surfaces", {}).items():
                index[f, k] = unique.setdefault(id(s), (len(unique), s))[0]
        surfaces = [s for _, s in sorted(unique.values(), key=lambda v: v[0])]
        nv = np.array([len(v) for v, _ in surfaces], np.int64)
        nf = np.array([len(fc) for _, fc in surfaces], np.int64)
        np.savez_compressed(
            out / "record.npz", fps=self.fps, t=np.arange(len(frames)) / self.fps,
            shot=np.array([fr["shot"] for fr in frames], np.int8),
            sim_t=np.array([fr["t"] for fr in frames]),
            joint_names=np.array(cell.names), q=np.stack([fr["q"] for fr in frames]),
            wire_names=np.array([w.name for w in wires]),
            wire_counts=np.array([len(w.kinds) + 1 for w in wires]),
            wire_kinds=np.array([k for w in wires for k in w.kinds]),
            wires=np.stack([np.concatenate(fr["wires"]) for fr in frames]),
            tweezers=np.stack([fr.get("tweezers", eye) for fr in frames]),
            iron=np.stack([fr.get("iron", eye[0]) for fr in frames]),
            stick=np.stack([fr.get("stick", eye[0]) for fr in frames]),
            stick_free=np.array([fr.get("free", 0.0) for fr in frames], np.float32),
            joint_liquid=np.array([[fr.get("liquid", {}).get(k, 1.0) for k in range(len(wires))] for fr in frames],
                                  np.float32),
            surface_index=index, surface_vertex_counts=nv, surface_face_counts=nf,
            surface_vertices=np.concatenate([v for v, _ in surfaces]).astype(np.float32) if surfaces
            else np.zeros((0, 3), np.float32),
            surface_faces=np.concatenate([fc for _, fc in surfaces]).astype(np.int32) if surfaces
            else np.zeros((0, 3), np.int32))
        report = self.report()
        (out / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
        (out / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        logger.info("record: {} frames -> {}", len(frames), out)

    def verify(self):
        r, v = self.report(), self.cfg["verify"]
        problems = []
        for shot, s in r.items():
            if s["max_penetration_mm"] > v["max_penetration_mm"]:
                problems.append(f"{shot}: penetration {s['max_penetration_mm']:.2f} mm at {s['max_penetration_at']}")
            if s["peak_arm_speed_ratio"] > 1.0:
                problems.append(f"{shot}: arm speed ratio {s['peak_arm_speed_ratio']:.3f}")
            if s["min_joint_margin"] < v["min_joint_margin"]:
                problems.append(f"{shot}: joint margin {s['min_joint_margin']:.3f}")
        if self.solder is not None and self.solder.done:
            names = [self.wrap.cell.fixture.wires[k].name for k in self.wrap.order]
            for name in names:
                if abs(r["wrap"][name]["wrap_deg"]) < v["min_wrap_deg"]:   # signed by the winding sense
                    problems.append(f"{name}: wrapped {r['wrap'][name]['wrap_deg']:.0f} deg")
                j = r["solder"]["joints"].get(name)
                if j is None or not (j["frozen"] and j["melted_mm3"] > 0):
                    problems.append(f"{name}: joint not soldered ({j})")
                elif r["solder"]["peak_joint_C"][name] < v["min_joint_C"]:
                    problems.append(f"{name}: cold joint (peak {r['solder']['peak_joint_C'][name]:.0f} C)")
        if problems:
            raise RuntimeError("verify: " + "; ".join(problems))


def build(cfg: dict) -> DemoSetup:
    sim = cfg["sim"]
    if sim.get("offline_reference") is not True:
        raise ValueError(
            "Wrap and solder wire leads is an offline reference. "
            "Use --set sim.offline_reference=true to record it with CPU dynamics and a CUDA solder pool."
        )
    if sim["device"] != "cpu" or sim.get("num_envs", 1) != 1:
        raise ValueError("The offline reference requires sim.device=cpu and sim.num_envs=1.")
    if not torch.cuda.is_available():
        raise ValueError("The offline reference requires CUDA for the solder pool.")
    logger.info("Recording one offline reference with CPU dynamics and a CUDA solder pool")
    started = time.perf_counter()
    out = Path(cfg["output"]["dir"])
    if not out.is_absolute():
        out = ROOT / out
    film = Film(cfg, out)
    logger.info("built the wrap shot in {:.0f} s: {} + {} frames", time.perf_counter() - started,
                film.wrap_frames, film.solder_frames)

    def step(t, inputs):
        film.step_frame()

    # `--duration` (sim.duration) shortens the film. The runner floors duration/dt, so ask for half a frame more.
    frames = min(film.n_frames, round(float(cfg["sim"].get("duration", 1e9)) * film.fps))
    return DemoSetup(dt=1.0 / film.fps, duration=(frames + 0.5) / film.fps, every=1, step=step,
                     verify=film.verify, close=film.save, runtime_backend=film)
