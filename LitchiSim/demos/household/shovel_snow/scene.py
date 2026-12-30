"""Shovel snow: the dual FR3 + Sharpa Wave robot takes one bite of hard snow and flings it aside.

* Snow: Newton implicit MPM through the shared ``NewtonMPMSolver`` (``physics.SnowPatchSolver``), with
  Newton's snow rheology, irreversible bond damage (``physics.SinterBondDamage``) and literature
  parameters (configs/shovel_snow.yaml). The paving is the solver's ground plane.
* Shovel: a rigid kinematic MPM boundary (``physics.ShovelBoundary``) placed from the right hand's
  forward kinematics along a load-sensitive path, the tool convention of scissors_cutting. The left
  hand holds the D-grip through its own IK solution on the same planned shovel pose.
* Robot: the dual-FR3 carrier with the official left Wave on the left wrist and the official right
  Wave on the right (courier_bag's ``DualWaveKinematics``); kinematics only, no robot dynamics.
"""
from __future__ import annotations

import numpy as np
import warp as wp
from loguru import logger
from scipy.spatial.transform import Rotation

from demos.household.courier_bag.tools.previz_robot import DualWaveKinematics
from .drive import blade_mask

from .motion import ArmTrajectory, ShovelPlan, audit, grips, plan_arms
from .physics import ShovelBoundary, SinterBondDamage, SnowPatchSolver
from .shovel import ShovelSpec, visual_parts

FINGERS = ("index", "middle", "ring", "pinky")


def grip_hand_q(kin, joints: dict) -> np.ndarray:
    """Left-hand qpos of the calibrated power grasp (``grip.joints``) on top of OPEN."""
    q = kin.profile_q("OPEN")
    names = {}
    for f in FINGERS:
        for k in ("MCP_FE", "PIP", "DIP"):
            names[f"left_{f}_{k}"] = joints[k]
    for k, v in joints.items():
        if k.startswith("thumb_"):
            names[f"left_{k}"] = v
    for name, value in names.items():
        q[kin._hand_qadr[name]] = float(value)
    return q


def shovel_from_tcp(tcp: np.ndarray, grip) -> tuple[np.ndarray, np.ndarray]:
    gp, gR = grip
    R = Rotation.from_quat(tcp[3:]).as_matrix() @ gR.T
    return tcp[:3] - R @ gp, R


def build(cfg: dict, *, observers=(), require_success: bool = True):
    """``observers`` read substeps for recording.

    Set ``require_success=False`` to export the verification report even on a missed throw.
    """
    from litchisim.engine.runner import DemoSetup

    sim, solver_cfg, motion_cfg = cfg["sim"], cfg["solver"], cfg["motion"]
    n = sim.get("num_envs", 1)
    if type(n) is not int or n < 1:
        raise ValueError("shovel_snow needs a positive integer sim.num_envs")
    spec = ShovelSpec(**cfg["shovel"])
    plan = ShovelPlan(spec, motion_cfg)
    grip = grips(spec, cfg["grip"])

    kin = DualWaveKinematics(dict(cfg["robot"]))
    hand_q = grip_hand_q(kin, cfg["grip"]["joints"])
    kin.set_dual_hand_q(hand_q, kin.mirror_q(hand_q))
    ik = dict(max_iterations=400, position_tolerance=2e-5, orientation_tolerance=2e-4)
    traj: ArmTrajectory = plan_arms(kin, plan, grip, rate=float(motion_cfg["ik_rate"]), **ik)
    report = audit(kin, traj)
    logger.info("shovel_snow: arm trajectory {} samples, audit {}", len(traj.times), report)
    if any(report[side]["min_margin"] < 0.15 or report[side]["max_speed_ratio"] > 1.0
           for side in ("left", "right")):
        raise ValueError("shovel_snow: planned arms violate joint margin or speed limits")

    def shovel_pose(t: float):
        left, right = traj.sample(min(t, plan.duration))
        kin.set_dual_arm_q(left, right)
        kin.sync_hands_to_arms()
        return shovel_from_tcp(kin.right_tcp_pose(), grip["right"])

    dt, substeps = float(sim["dt"]), int(sim["substeps"])
    boundary = ShovelBoundary(spec, shovel_pose, friction=float(solver_cfg["shovel_friction"]), sub_dt=dt / substeps,
                              duration=plan.duration, params=cfg["drive"])
    snow_cfg = cfg["snow"]
    damage = SinterBondDamage(float(snow_cfg["fracture_strain"]), float(snow_cfg["initial_jp"]),
                              float(snow_cfg["hardening"]))
    solver = SnowPatchSolver(
        snow_cfg, plan.lip0[:2], plan.yaw0, dt=dt, substeps=substeps,
        voxel_size=float(solver_cfg["voxel_size"]), particles_per_cell=float(solver_cfg["particles_per_cell"]),
        max_iterations=int(solver_cfg["max_iterations"]), tolerance=float(solver_cfg["tolerance"]),
        gravity=tuple(solver_cfg["gravity"]), ground_friction=float(solver_cfg["ground_friction"]),
        extensions=(*observers, boundary, damage), use_capture=False, num_envs=n,
        projection_iterations=int(solver_cfg["projection_iterations"]),
        max_active_cell_count=n * int(solver_cfg["max_active_cell_count" if n == 1 else "batch_cells_per_world"]))
    logger.info("shovel_snow: {} snow particles, radius {:.4f} m, mass {:.2f} kg", solver.n_particles,
                solver.particle_radius(), float(solver.model.particle_mass.numpy().sum()))
    damage.break_where(solver.particles_np()[:, 2] < float(snow_cfg["basal_layer"]))
    initial_mass = solver.model.particle_mass.numpy().copy()
    boundary.connect(solver, damage)
    stride = solver.n_particles // n
    drive = boundary.drive
    loads = wp.zeros((int(np.ceil(sim["duration"] / dt)) + 1, n), dtype=wp.vec3, device=drive.device)
    steps = 0
    parts = visual_parts(spec)
    robot_parts = tuple(kin.all_visual_parts)

    def integrate(frozen):
        boundary.frozen = frozen
        solver.step()

    def warmup_step():
        integrate(True)

    checks = cfg["verify"]
    blade_masks = {}
    bounds = wp.vec3(spec.blade_length, spec.blade_width, spec.back_height)

    def step(t, inputs):
        nonlocal steps
        if steps >= len(loads):
            raise RuntimeError("shovel_snow motion exhausted")
        if "drive" in inputs:
            drive.set_command(inputs["drive"])
        integrate(False)
        boundary.measure(solver.state_0)
        wp.copy(loads[steps], boundary.load.linear, count=n)
        steps += 1
        for key in ("carry_t", "after_t"):
            if key not in blade_masks and t + dt >= float(checks[key]):
                mask = wp.empty(solver.n_particles, dtype=int, device=drive.device)
                wp.launch(blade_mask, len(mask), device=drive.device, inputs=[
                    drive.track, drive.scale, drive.phase, solver.state_0.particle_q, bounds, mask])
                blade_masks[key] = mask

    def register(fe):
        fe.add_particles("snow", count=stride, radius=solver.particle_radius(), color=(0.95, 0.96, 0.98))
        for name, mesh in parts.items():
            fe.add_mesh(f"shovel_{name}", np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32),
                        color=(0.8, 0.2, 0.1), solid=True)
        for part in robot_parts:
            fe.add_mesh(part.name, part.vertices, part.faces, color=(1.0, 1.0, 1.0), solid=True,
                        vertex_colors=part.vertex_colors)

    def snapshot(fe, t):
        fe.update_particles("snow", solver.state_0.particle_q[:stride].numpy())
        p, R = shovel_pose(float(drive.phase.numpy()[0]))
        q = Rotation.from_matrix(R).as_quat().astype(np.float32)
        for name in parts:
            fe.update_pose(f"shovel_{name}", p.astype(np.float32), q)
        for part in robot_parts:
            fe.update_pose(part.name, *kin.visual_pose(part))

    def score(e, x, mass, force, masks, fraction, time_s, peak):
        carried = masks.get("carry_t", np.zeros(len(x), bool))
        thrown = carried & ~masks.get("after_t", np.ones(len(x), bool))
        to_local = Rotation.from_euler("z", plan.yaw0, degrees=True).as_matrix()
        y_end = ((x - plan.lip0 * (1.0, 1.0, 0.0)) @ to_local)[:, 1]  # push frame: y to the left
        outside = -float(checks["band_half_width"]) - y_end[thrown]   # distance beyond the lane's right edge
        result = {
            "carried_kg": float(mass[carried].sum()),
            "thrown_fraction": float(mass[thrown].sum() / max(1e-9, mass[carried].sum())),
            "landing_outside_band_m_median": float(np.median(outside)) if thrown.any() else 0.0,
            "landing_beyond_30cm_fraction": float((outside >= 0.30).mean()) if thrown.any() else 0.0,
            "peak_shovel_force_N": float(force.max()),
            "p95_shovel_force_N": float(np.percentile(force, 95)),
            "broken_fraction": float(fraction),
            "particles": stride,
            "out_of_grid_particles": solver.out_of_grid_count(x),
            "snow_kg": float(mass.sum()),
            "finite": bool(np.isfinite(x).all() and np.isfinite(force).all()
                           and np.isfinite([time_s, peak, fraction]).all()),
            "mass_unchanged": bool(np.array_equal(initial_mass[e*stride:(e+1)*stride], mass)),
            "min_particle_z": float(x[:, 2].min()),
            "arm_audit": report,
            "path_time_s": float(time_s),
            "peak_drive_load_N": float(peak),
        }
        result["passed"] = bool(result["finite"] and result["mass_unchanged"]
                                and result["out_of_grid_particles"] == 0 and result["min_particle_z"] > -0.005
                                and result["thrown_fraction"] >= 0.8
                                and result["landing_outside_band_m_median"] >= 0.30)
        return result

    def verify():
        x = solver.particles_np().reshape(n, stride, 3)
        mass = solver.model.particle_mass.numpy().reshape(n, stride).astype(np.float64)
        force = np.linalg.norm(loads[:steps].numpy().astype(np.float64), axis=2) / boundary.sub_dt if steps else np.zeros((1, n))
        masks = {key: a.numpy().reshape(n, stride).astype(bool) for key, a in blade_masks.items()}
        fraction = damage.broken.numpy().reshape(n, stride).mean(axis=1)
        phase, peak = drive.phase.numpy(), drive.peak.numpy()
        boundary.results = [score(e, x[e], mass[e], force[:, e], {k: v[e] for k, v in masks.items()},
                                  fraction[e], phase[e], peak[e]) for e in range(n)]
        failed = [e for e, r in enumerate(boundary.results) if not r["passed"]]
        result = dict(boundary.results[0], worlds=n, failed_worlds=failed, passed=not failed)
        logger.info("[verify] {}", result)
        if require_success and steps >= int(plan.duration / dt) and failed:
            raise RuntimeError(f"shovel_snow failed in {len(failed)} worlds including {failed[:8]}")
        return result

    return DemoSetup(dt=dt, duration=float(sim["duration"]), every=int(cfg["render"]["every"]),
                     step=step, register=register, snapshot=snapshot, verify=verify,
                     warmup_seconds=float(sim["warmup_seconds"]), warmup_step=warmup_step,
                     runtime_backend=boundary)


__all__ = ["build", "grip_hand_q", "shovel_from_tcp"]
