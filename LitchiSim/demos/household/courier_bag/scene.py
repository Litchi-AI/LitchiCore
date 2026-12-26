"""The shared dual-arm workcell holds a grey/black co-ex PE courier bag, tears its top strip off along the perforation and
pulls the mouth open (Newton VBD film, cohesive perforation ties, a soft T-shirt inside, Sharpa Waves as colliders).

With a ``shot`` block in the config (the default) the runner plays the approved shot: the bag lies on a shoebox, the
left hand presses it, the right hand replays the smooth animation (``shot.anim``) and tears the strip off
(tools/physics_anim.make_shot); a full run writes ``record.npz`` and ``simulation.json`` to ``shot.out`` for
``litchisim demo render courier-bag --record``. Without it, the older P4 storyboard shot (the choreography)."""

from __future__ import annotations

import math
import time
from typing import Any

from loguru import logger
import numpy as np

from litchisim.engine.runner import DemoSetup

FILM = (0.56, 0.565, 0.57)
SHIRT = (0.55, 0.66, 0.78)


class CourierBag:
    """The shot: the choreography (P4's approved storyboard on the workcell) and the bag simulated on it."""

    def __init__(self, cfg: dict[str, Any], device=None):
        from .bag import BagSimulation, BagSpec
        from .choreography import Choreography

        started = time.perf_counter()
        self.spec = spec = BagSpec.from_config(cfg)
        self.chor = Choreography(cfg, spec)
        if self.chor.over_limit:  # the planned motion; re-plans on the film are checked again in verify
            raise ValueError(f"the arm motion exceeds the FR3 joint speed limits: {self.chor.over_limit}")
        self.sim = BagSimulation(spec, self.chor, device=device)
        self.frames = self.chor.n
        self.device = self.sim.device
        self.triangles = np.concatenate([self.sim.pattern["tris"][k] for k in ("Bb", "Fb", "Ft")]).astype(np.int32)
        self.shirt_triangles = self.sim.shirt_tris.astype(np.int32)
        self.build_s = time.perf_counter() - started

    def positions(self) -> np.ndarray:
        """The film's particles."""
        q = self.sim.film()
        if not np.isfinite(q).all():
            raise FloatingPointError(f"non-finite film positions at shot frame {self.sim.frame}")
        return q

    def shirt(self) -> np.ndarray:
        return self.sim.positions()[: self.sim.film0]

    def part_poses(self, frame: int) -> np.ndarray:
        """Visual robot parts' 4x4 poses at a shot frame."""
        return self.chor.visual[self.chor.preroll + int(np.clip(frame, 0, self.frames - 1))]


class AnimShot:
    """The approved shot (tools/physics_anim.make_shot) with CourierBag's interface for the runner."""

    def __init__(self, cfg: dict[str, Any], frames: int | None = None):
        from pathlib import Path

        from .tools.physics_anim import make_shot

        started = time.perf_counter()
        root = Path(__file__).resolve().parents[3]
        anim = Path(cfg["shot"]["anim"]).expanduser()
        self.shot = make_shot(anim if anim.is_absolute() else root / anim, cfg, frames)
        out = Path(cfg["shot"].get("out") or "outputs/courier_bag/latest").expanduser()
        self.out = out if out.is_absolute() else root / out
        self.sim, self.chor, self.spec = self.shot.sim, self.shot.chor, self.shot.spec
        self.frames = self.shot.n
        self.device = self.sim.device
        self.triangles = np.concatenate([self.sim.pattern["tris"][k] for k in ("Bb", "Fb", "Ft")]).astype(np.int32)
        self.shirt_triangles = self.sim.shirt_tris.astype(np.int32)
        self.build_s = time.perf_counter() - started
        self.shot_frame = 0

    def positions(self) -> np.ndarray:
        q = self.sim.film()
        if not np.isfinite(q).all():
            raise FloatingPointError(f"non-finite film positions at shot frame {self.sim.frame}")
        return q

    def shirt(self) -> np.ndarray:
        return self.sim.positions()[: self.sim.film0]

    def part_poses(self, frame: int) -> np.ndarray:
        return self.shot.controller.display(int(np.clip(frame, 0, self.frames - 1)))

    def advance(self) -> None:
        if not self.shot.advance(self.shot_frame):
            raise FloatingPointError(f"non-finite film at shot frame {self.shot_frame}")
        self.shot_frame += 1

    def save(self) -> None:
        import json

        while self.shot_frame < self.frames:  # the runner steps one frame fewer than it records
            self.advance()
        rec, summary = self.shot.record()
        self.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out / "record.npz", **rec)
        (self.out / "simulation.json").write_text(json.dumps(summary, indent=1) + "\n")
        logger.info("courier bag record: {} ({}/{} ties broken, {} out of order)", self.out / "record.npz",
                    summary["broken"], summary["ties"], summary["out_of_order"])


def _pose7(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation

    return T[:3, 3].astype(np.float32), Rotation.from_matrix(T[:3, :3]).as_quat().astype(np.float32)  # xyzw


def build(cfg: dict[str, Any]) -> DemoSetup:
    from .bag import BagSpec

    sim_cfg = dict(cfg.get("sim", {}) or {})
    spec = BagSpec.from_config(cfg)  # rejects bad settings before the heavy build
    shot_s = float(cfg["timing"]["duration"])
    duration = float(sim_cfg.get("duration", shot_s))
    if not math.isfinite(duration) or not 1.0 / spec.fps <= duration <= shot_s + 1e-9:
        raise ValueError(f"sim.duration must lie in [1/fps, {shot_s}] s")
    anim = bool(cfg.get("shot"))
    shot = AnimShot(cfg, round(duration * spec.fps) + 1) if anim else CourierBag(cfg, device=sim_cfg.get("device"))
    frames = min(shot.frames, max(1, round(duration * spec.fps)))
    state: dict[str, Any] = dict(points=shot.positions(), shirt=shot.shirt(), frame=shot.sim.frame)
    names = [part.name for part in shot.chor.parts]

    def register(frontend) -> None:
        frontend.add_deformable_mesh("courier_bag/film", state["points"].astype(np.float32), shot.triangles,
                                     color=FILM, solid=True)
        frontend.add_deformable_mesh("courier_bag/shirt", state["shirt"].astype(np.float32), shot.shirt_triangles,
                                     color=SHIRT, solid=True)
        for part in shot.chor.parts:
            color = tuple(float(c) for c in np.asarray(part.vertex_colors, float).mean(axis=0)[:3])
            frontend.add_mesh(part.name, np.asarray(part.vertices, np.float32), np.asarray(part.faces, np.int32),
                              color=color, solid=True)
        frontend.set_sequence_metadata({
            "task_name": "courier_bag",
            "task_sequence": "hold-tear-perforation-open-mouth",
            "physics_backend": "Newton_VBD_film_cohesive_perforation_ties_tet_shirt",
            "robot": "dual_FR3_official_Sharpa_Wave_kinematic_colliders",
        })

    def step(time_s: float, inputs: dict[str, Any]) -> None:
        del time_s, inputs
        if anim:
            shot.advance()  # records the frame, looks, holds, then steps
        else:
            shot.sim.step()
        state["frame"] = shot.sim.frame

    def snapshot(frontend, time_s: float) -> None:
        del time_s
        state["points"] = shot.positions()
        state["shirt"] = shot.shirt()
        frontend.update_mesh("courier_bag/film", state["points"].astype(np.float32))
        frontend.update_mesh("courier_bag/shirt", state["shirt"].astype(np.float32))
        for name, T in zip(names, shot.part_poses(state["frame"])):
            frontend.update_pose(name, *_pose7(T))

    def warmup_step() -> None:
        """One preroll frame: the bag settles in the closed hands before the shot."""
        shot.sim.preroll_step()
        state["frame"] = shot.sim.frame

    def verify() -> None:
        if state["frame"] <= 0:
            raise AssertionError("the courier bag did not advance")
        broke = shot.sim.broke_step.numpy()
        done = broke >= 0
        order = shot.sim.tie_order()
        if state["frame"] >= shot.frames - int(anim) and not done.all():
            raise AssertionError(f"the tear stopped: {int(done.sum())}/{len(broke)} ties broken")
        steady = np.asarray(shot.sim.timings())
        if anim:
            shot.shot.controller.validate()
        if anim and state["frame"] >= shot.frames - 1:
            shot.save()
        if shot.chor.over_limit:
            logger.warning("the re-planned arm motion exceeds the FR3 joint speed limits: {}", shot.chor.over_limit)
        logger.info("courier bag verified to shot frame {}: {}/{} ties broken, {} out of order, no NaN, "
                    "build {:.0f} s, {:.0f} ms/frame", state["frame"], int(done.sum()), len(broke), order,
                    shot.build_s, float(steady.mean()) if len(steady) else float("nan"))

    dt = 1.0 / spec.fps
    return DemoSetup(
        dt=dt,
        duration=(frames - 0.5) * dt,
        every=int((cfg.get("render", {}) or {}).get("every", 1)),
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        warmup_seconds=(spec.preroll_frames + 0.5) * dt,
        warmup_step=warmup_step,
        runtime_backend=shot,
    )


__all__ = ["CourierBag", "build"]
