"""Lift a loaded plastic shopping bag, move it across the counter and set it down."""

import math
from pathlib import Path

import numpy as np
from loguru import logger
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .finish import carrier_print, film_uv
from .hardware import COLORS, ORANGES, counter, jaw
from .pattern import DURATION, FPS
from .physics import ShoppingBag

ROOT = Path(__file__).resolve().parents[3]
IDENTITY = np.array([0, 0, 0, 1], np.float32)


def summary(bag, world=0):
    rows = bag.observe(world)
    if not rows:
        raise AssertionError("bag was never advanced")
    return dict(
        frames=len(rows),
        film_nodes=bag.count,
        film_triangles=len(bag.grid["tris"]),
        film_mass_g=1000 * bag.film_mass,
        load_mass_g=1000 * bag.load_mass,
        min_film_z_m=min(r["bottom_m"] for r in rows),
        min_load_z_m=min(r["fruit_bottom_m"] for r in rows),
        peak_load_clearance_m=max(r["fruit_bottom_m"] for r in rows),
        transfer_m=rows[-1]["fruit_x_m"] - rows[0]["fruit_x_m"],
        final_bottom_m=rows[-1]["fruit_bottom_m"],
        final_highest_center_m=rows[-1]["highest_center_m"],
        max_strain_p99=max(r["strain_p99"] for r in rows),
        max_pin_error_m=max(r["grip_error_m"] for r in rows),
        intersecting_frames=sum(r["crossings"] > 0 for r in rows),
    )


def build(cfg):
    duration = cfg["sim"]["duration"]
    if not math.isfinite(duration) or not 2 / FPS <= duration <= DURATION:
        raise ValueError(f"duration must cover 2..{int(FPS * DURATION)} frames")
    frames = round(duration * FPS)
    bag = ShoppingBag(cfg, frames)
    pieces = jaw()

    def step(time_s, inputs):
        if "grip_normal_n" in inputs:
            bag.grip.set_force(inputs["grip_normal_n"])
        bag.step()

    def register(frontend):
        film, fruit = bag.points()
        frontend.add_deformable_mesh(
            "carrier/film",
            film,
            bag.grid["tris"],
            color=(0.68, 0.85, 0.83),
            texcoords=film_uv(bag.grid["chart"]).astype(np.float32),
            albedo_texture=carrier_print()[::4, ::4].copy(),
        )
        for i, item in enumerate(fruit):
            frontend.add_deformable_mesh(f"carrier/fruit_{i}", item[:-1], bag.fruit_faces, color=ORANGES[i])
        for i in range(2):
            for part, obj in pieces.items():
                frontend.add_mesh(
                    f"jaw_{i}/{part}",
                    np.asarray(obj.vertices, np.float32),
                    np.asarray(obj.faces, np.int32),
                    color=COLORS[part],
                    solid=True,
                )
        table = counter()
        frontend.add_mesh(
            "counter",
            np.asarray(table.vertices, np.float32),
            np.asarray(table.faces, np.int32),
            color=COLORS["Counter"],
            solid=True,
        )
        for name in ("fruit_bottom_m", "strain_p99", "grip_error_m"):
            frontend.add_scalar(f"carrier/{name}", visible=True)
        frontend.set_sequence_metadata(
            {
                "task_name": "plastic_bag",
                "task_sequence": "gather-lift-carry-set_down",
                "physics_backend": "Newton_VBD_film_and_soft_tetrahedra",
            }
        )

    def snapshot(frontend, time_s):
        if isinstance(frontend, HeadlessFrontend):
            return
        film, fruit = bag.points()
        frontend.update_mesh("carrier/film", film)
        for i, item in enumerate(fruit):
            frontend.update_mesh(f"carrier/fruit_{i}", item[:-1])
        # The jaws keep following their own motion after a dropped handle.
        for i, center in enumerate(bag.targets[bag.frame - 1].mean(axis=1)):
            for part in pieces:
                frontend.update_pose(f"jaw_{i}/{part}", center, IDENTITY)
        frontend.update_pose("counter", np.zeros(3, np.float32), IDENTITY)
        if bag.rows:
            for k in ("fruit_bottom_m", "strain_p99", "grip_error_m"):
                frontend.update_scalar(f"carrier/{k}", bag.rows[-1][k])

    def verify_world(world):
        result = summary(bag, world)
        limits = cfg["verification"]
        for key in ("max_strain_p99", "max_pin_error_m"):
            if result[key] > limits[key]:
                raise AssertionError(f"{key} = {result[key]:.6g} exceeds {limits[key]}")
        if min(result["min_film_z_m"], result["min_load_z_m"]) < -limits["max_table_penetration_m"]:
            raise AssertionError("counter penetration")
        if result["intersecting_frames"]:
            raise AssertionError(f"film cut through fruit on {result['intersecting_frames']} frames")
        if result["frames"] >= 2.1 * FPS and result["peak_load_clearance_m"] < limits["min_lift_m"]:
            raise AssertionError("load did not clear the counter")
        if result["frames"] >= DURATION * FPS:
            if result["transfer_m"] < cfg["motion"]["travel_m"] * 0.75:
                raise AssertionError(f"load fell behind, transfer {result['transfer_m']:.8f} m")
            if result["final_bottom_m"] > 0.012 or result["final_highest_center_m"] > 0.10:
                raise AssertionError("load did not settle onto the counter")
        return result

    def verify():
        bag.results = []
        bag.failures = {}
        usage = bag.contact_peaks()
        lost = bag.grip.released.numpy().reshape(-1, 2)
        for i in range(bag.num_envs):
            try:
                if lost[i].any():
                    raise AssertionError("lost a handle")
                bag.results.append(verify_world(i))
            except (AssertionError, FloatingPointError) as exc:
                bag.failures[i] = str(exc)
        if bag.failures:
            raise AssertionError(f"failed {len(bag.failures)} bags, first failure {next(iter(bag.failures.items()))}")
        logger.info("plastic bag verified across {} worlds: {}", bag.num_envs, bag.results[0])
        return {**bag.results[0], "contact_storage": usage}

    return DemoSetup(
        dt=1 / FPS,
        duration=(frames - 0.5) / FPS,
        every=cfg["render"]["every"],
        step=step,
        register=register,
        snapshot=snapshot,
        verify=verify,
        warmup_seconds=(bag.spec.preroll_frames + 0.5) / FPS,
        warmup_step=bag.preroll_frame,
        runtime_backend=bag,
    )
