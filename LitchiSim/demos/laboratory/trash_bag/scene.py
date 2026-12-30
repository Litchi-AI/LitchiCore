"""Two Panda arms with Sharpa hands draw a trash bag's drawstring from both sides and cinch it in a bin."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend import HeadlessFrontend

from . import shot
from .bag import BagSimulation, BagSpec
from .hem import RouteB
from .metrics import Solids, failures, stretch_p99
from .native_geometry import build_geometry

ROOT = Path(__file__).resolve().parents[3]
_IDENTITY = np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
_COLORS = {"film": shot.FILM, "TB_bin": (0.05, 0.056, 0.063), "TB_contents_carton": (0.55, 0.42, 0.30)}


def input_path(cfg: dict[str, Any], key: str) -> Path:
    """An input of the config's ``inputs`` section (repository-relative unless absolute)."""
    path = Path(str(cfg["inputs"][key])).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_inputs(cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the repository plan and generate the default scene geometry."""
    from .dual_arm import retarget

    dynamic = cfg.get("robot", {}).get("dynamic", False)
    if dynamic and cfg["sim"].get("num_envs", 1) != 1:
        raise ValueError("robot.dynamic is an offline, single-workcell mode")
    plan = retarget(input_path(cfg, "plan").read_text(encoding="utf-8"), cfg["hem"]["grab_frame"], dynamic)
    if not cfg["inputs"].get("geometry"):
        return build_geometry(), plan

    geometry_path = input_path(cfg, "geometry")
    with np.load(geometry_path) as data:
        geometry = {key: data[key] for key in data.files}
    if "bag:start" not in geometry:
        raise ValueError(f"{geometry_path} has no initial film positions (bag:start)")
    return geometry, plan


def build(cfg: dict[str, Any]) -> DemoSetup:
    sim = dict(cfg.get("sim", {}) or {})
    duration = float(sim.get("duration", shot.FRAMES / shot.FPS))
    frames = round(duration * shot.FPS)
    if not math.isfinite(duration) or not 2 <= frames <= shot.FRAMES:
        raise ValueError(f"sim.duration must cover 2..{shot.FRAMES} shot frames")
    geometry, plan = load_inputs(cfg)
    bag = BagSimulation(BagSpec.from_config(cfg), geometry, plan, frames=frames, device=sim.get("device"),
                        num_envs=sim.get("num_envs", 1))
    render_cfg = dict(cfg.get("render", {}) or {})
    verify_cfg = cfg["verification"]
    solids = Solids(geometry, bag.device)
    grid = bag.grid
    mouth = np.flatnonzero(grid["h"] >= shot.BAG_H - 1e-6)  # the film's top row
    triangles = grid["tris"].astype(np.int32)

    def measure(world):
        rows = bag._rows if world == 0 else []
        if len(rows) == bag.recorded:
            return rows
        trace = bag.trace(world)
        if not all(np.isfinite(values).all() for values in trace.values()):
            raise FloatingPointError(f"nonfinite drawstring or contents in world {world}")
        for frame, q in enumerate(bag.samples(world, len(rows)), start=len(rows)+1):
            x = q[bag.start:bag.start+bag.count].astype(np.float64)+bag.origin
            if not np.isfinite(x).all():
                raise FloatingPointError(f"nonfinite film in world {world}, frame {frame}")
            dz = float(trace["contents_dz"][frame - 1])
            inside, deepest, _ = solids.inside(x, dz)
            rows.append(dict(frame=frame, inside=inside, deepest_mm=1000.0*deepest, contents_dz_mm=1000.0*dz,
                             mouth_x_mm=1000.0*float(np.ptp(x[mouth, 0])),
                             mouth_y_mm=1000.0*float(np.ptp(x[mouth, 1])),
                             bottom_mm=1000.0*float(x[:, 2].min()-shot.FLOOR),
                             stretch_p99=stretch_p99(x, bag.rest_pairs, bag.rest_lengths)))
            if bag.drawstring is not None:
                rows[-1].update(hem_lift_mm=1000.0*float(trace["loop_lift_m"][frame - 1]),
                                grip_mask=int(trace["grip_mask"][frame - 1]),
                                cord_pull_n=float(trace["cord_pull_n"][frame - 1]),
                                support_n=float(trace["support_n"][frame - 1]))
        return rows

    route = RouteB(plan)

    def strings(frame, load):
        for side, sign in zip("LR", (-1, 1), strict=True):
            if load is None:
                legs = route.legs(side, frame, bag.spec.grab_frame, bag.states[frame])
            else:
                x, y, z, _ = load["lip"]
                knot = load["left" if side == "L" else "right"] + bag.origin
                legs = [(bag.origin + [sign*x, dy, z], knot) for dy in (-y, y)]
            for i, (lip, pinch) in enumerate(legs):
                cord = trimesh.creation.cylinder(radius=shot.CORD_RADIUS, segment=[lip, pinch], sections=16,
                                                 process=False)
                yield f"trash_bag/cord_{side}_{i}", cord

    def current_load():
        return None if bag.drawstring is None else bag.drawstring.state[:1].numpy()[0]

    def register(frontend) -> None:
        frontend.add_deformable_mesh("trash_bag/film", bag.film_world().astype(np.float32), triangles,
                                     color=_COLORS["film"], solid=True)
        for name in shot.SOLIDS:
            if name == "TB_contents":  # the hidden proxy the Blender cloth collided with
                continue
            frontend.add_mesh(f"trash_bag/{name}", np.asarray(geometry[f"{name}@1:v"], np.float32),
                              np.asarray(geometry[f"{name}@1:t"], np.int32),
                              color=_COLORS.get(name, (0.86, 0.85, 0.80)), solid=True)
        worktop = trimesh.creation.box(extents=(1.65, 1.05, .055))
        worktop.apply_translation([0., -.04, shot.BIN_C[2] - .0275])
        frontend.add_mesh("trash_bag/counter", worktop.vertices, worktop.faces,
                          color=(.35, .39, .38), solid=True)
        for name, cord in strings(1, current_load()):
            frontend.add_deformable_mesh(name, cord.vertices, cord.faces, color=shot.CORD_COLOR, solid=True)
        for i, part in enumerate(plan["arms"]["parts"]):
            frontend.add_mesh(f"trash_bag/robot_{i}", part.vertices, part.faces,
                              color=shot.FINISH[part.finish], solid=True)
        for name in ("bag/mouth_x_mm", "bag/mouth_y_mm", "bag/hem_lambda", "bag/contents_rise_mm"):
            frontend.add_scalar(name, visible=True)
        frontend.set_sequence_metadata({
            "task_name": "trash_bag",
            "task_sequence": "draw-drawstring-cinch",
            "physics_backend": "Newton_VBD_film_soft_compression_springs",
            "hem_driver": "offline_motor_knots" if bag.drawstring is None else "CUDA_drawstring_load",
            "arms": plan["arms"]["report"]["model"],
        })

    def step(time_s: float, inputs: dict[str, Any]) -> None:
        del time_s, inputs
        bag.step()

    def snapshot(frontend, time_s: float) -> None:
        if isinstance(frontend, HeadlessFrontend):
            return
        frontend.update_mesh("trash_bag/film", bag.film_world().astype(np.float32))
        rise = np.asarray((0.0, 0.0, bag.contents_rise()), dtype=np.float32)
        for name in shot.CONTENTS[1:]:
            frontend.update_pose(f"trash_bag/{name}", rise, _IDENTITY)
        frontend.update_pose("trash_bag/TB_bin", np.zeros(3, dtype=np.float32), _IDENTITY)
        frame = min(bag.frame, bag.frames)
        frontend.update_pose("trash_bag/counter", np.zeros(3), _IDENTITY)
        load = current_load()
        for name, cord in strings(frame, load):
            frontend.update_mesh(name, cord.vertices)
            frontend.update_pose(name, np.zeros(3), _IDENTITY)
        poses = plan["arms"]["transforms"][frame - 1]
        for i, part in enumerate(plan["arms"]["parts"]):
            transform = poses[part.body]
            frontend.update_pose(f"trash_bag/robot_{i}", transform[:3, 3],
                                 Rotation.from_matrix(transform[:3, :3]).as_quat())
        row = measure(0)[-1] if bag.recorded else None
        if row is not None:
            frontend.update_scalar("bag/mouth_x_mm", row["mouth_x_mm"])
            frontend.update_scalar("bag/mouth_y_mm", row["mouth_y_mm"])
        frontend.update_scalar("bag/hem_lambda", float(bag.states[frame]["lam"] if load is None else load["gather"]))
        frontend.update_scalar("bag/contents_rise_mm", 1000.0 * bag.contents_rise())

    def verify():
        if not bag.recorded:
            raise AssertionError("the trash bag did not advance")
        bag.results, bag.failures = [], {}
        usage = bag.contact_peaks()
        for world in range(bag.num_envs):
            try:
                rows = measure(world)
            except FloatingPointError as exc:
                bag.failures[world] = str(exc)
                continue
            failed = failures(rows, verify_cfg, "max_inside_particles")
            if len(rows) == shot.FRAMES and bag.drawstring is not None:
                if any(row["grip_mask"] != 3 for row in rows[bag.spec.grab_frame - 1:]):
                    failed.append("missed or lost a loop")
                if rows[-1]["contents_dz_mm"] <= 0.0:
                    failed.append("contents remain supported by the bin")
            if failed:
                bag.failures[world] = failed
            bag.results.append(dict(
                frames=len(rows), final=rows[-1], maximum_inside=max(r["inside"] for r in rows),
                min_bottom_mm=min(r["bottom_mm"] for r in rows),
                max_stretch_p99=max(r["stretch_p99"] for r in rows)))
        if bag.failures:
            raise AssertionError(f"failed {len(bag.failures)} bags, first failure {next(iter(bag.failures.items()))}")
        logger.info("verified {} bins, first {}", bag.num_envs, bag.results[0])
        return {**bag.results[0], "contact_storage": usage, "arms": plan["arms"]["report"]}

    dt = 1.0 / shot.FPS
    preroll = bag.spec.preroll_frames
    return DemoSetup(
        dt=dt,
        duration=(bag.frames - 0.5) * dt,  # frames - 1 steps after shot frame 1
        every=int(render_cfg.get("every", 1)),
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        warmup_seconds=(preroll + 0.5) * dt if preroll else 0.0,
        warmup_step=bag.preroll_frame,
        runtime_backend=bag,
    )


__all__ = ["build", "input_path", "load_inputs"]
