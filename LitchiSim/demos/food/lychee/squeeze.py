"""Squeeze a lychee between two robot hands and pull the rind apart.

The hands (``hands.py``) follow a planned motion. The fruit (``rupture_mesh.py``, ``rupture.py``) is solved: the rind,
the tear, the flesh and the fingers' contact and friction on them.
"""
from __future__ import annotations

import json

from loguru import logger
import numpy as np

from demos.industrial.wrap_and_solder_wire_leads.visual_robot import RobotVisuals
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .hands import Grips, Motion, Robot, pose_vectors
from .rupture import Parameters, Rupture
from .rupture_mesh import fruit_mesh, fruit_radius


class Squeeze:
    def __init__(self, cfg: dict):
        fruit, self.parameters = cfg["fruit"], Parameters.of(cfg.get("rupture") or {})
        sim = cfg["sim"]
        self.num_envs = n = sim.get("num_envs", 1)
        if type(n) is not int or n < 1:
            raise ValueError("sim.num_envs must be a positive integer")
        scale = np.asarray(sim.get("squeeze_scale", 1.0), dtype=float)
        if scale.ndim == 0:
            scale = np.full(n, float(scale))
        if scale.shape != (n,) or not np.isfinite(scale).all() or np.any((scale < 0.0) | (scale > 1.0)):
            raise ValueError("sim.squeeze_scale needs one fraction in [0, 1] or one per world")
        self.scale = scale
        self.dt = 1.0 / self.parameters.fps
        radius = fruit_radius(fruit["width_m"])
        self.robot = Robot(cfg["robot"]["source_mounts"])
        self.grips = Grips(self.robot, radius, cfg)
        nominal = Motion(self.grips, float(sim["duration"]), self.parameters.fps)
        # Only distinct grip plans need FK and storage. Render world zero.
        unique, plan = np.unique(scale, return_inverse=True)
        paths, self.tracking = [], []
        for i, value in enumerate(unique):
            motion = nominal.with_squeeze(value)
            if i == plan[0]:
                self.motion = motion
            solids, poses = motion.solids()
            paths.append(poses.astype(np.float32))
            self.tracking.append((min(motion.margin.values()), motion.error))
        self.plan = plan
        self.mesh = fruit_mesh(radius, **fruit["mesh"])
        self.solver = Rupture(self.mesh, solids, paths, self.parameters, cfg["device"], plan=plan,
                              worlds_per_batch=sim.get("worlds_per_batch", 16))
        self.skin_count = int(self.mesh.flesh_faces.max()) + 1
        self._cfg, self._visuals = cfg, None
        self.results, self.failures = [], {}
        logger.info("lychee: {}", self.solver.info)

    @property
    def visuals(self):
        if self._visuals is None:
            self._visuals = RobotVisuals(self._cfg)
        return self._visuals

    @property
    def joints(self):
        return self.motion.q[min(self.solver.frame, len(self.motion.q) - 1)]

    def step(self, t=None, inputs=None):
        self.solver.step()

    def reset(self, world=None):
        """Return to the start of pre-roll, ready for the runner's warmup steps."""
        self.solver.reset(world)
        self.results, self.failures = [], {}

    @property
    def peak_force(self):
        return float(self.solver.peak[:1].numpy()[0, 0])

    @property
    def peak_overlap(self):
        return float(self.solver.peak[:1].numpy()[0, 1])

    def surfaces(self):
        """World positions of the rind's outer and inner nodes and of the flesh's surface."""
        x = self.grips.to_world(self.solver.positions()).astype(np.float32)
        P = len(self.mesh.parent)
        return x[:P], x[P:2 * P], x[2 * P:2 * P + self.skin_count]

    def hand_contacts(self):
        """The hands' contacts now (``Rupture.hand_contacts``) in the world: collision mesh, point and force on the
        fruit."""
        body, point, force = self.solver.hand_contacts()
        return body.astype(np.int16), self.grips.to_world(point).astype(np.float32), self.grips.R.apply(force).astype(np.float32)

    def hand_poses(self):
        """World poses (xyz, xyzw) of the hands' collision meshes now, in ``Robot.solids`` order."""
        bodies = self.motion.bodies[min(self.solver.frame, len(self.motion.bodies) - 1)]
        return pose_vectors(bodies[[body for _, _, body, _, _ in self.robot.solids]]).astype(np.float32)

    # ------------------------------------------------------------------ viewers
    def register(self, frontend):
        if isinstance(frontend, HeadlessFrontend):
            return
        outer, inner, flesh = self.surfaces()
        faces = self.mesh.rind_faces
        frontend.add_deformable_mesh("rind_outer", outer, faces, color=(0.72, 0.16, 0.17))
        frontend.add_deformable_mesh("rind_inner", inner, faces[:, ::-1], color=(0.93, 0.89, 0.66))
        frontend.add_deformable_mesh("flesh", flesh, self.mesh.flesh_faces, color=(0.92, 0.93, 0.90))
        for part in self.visuals.parts:
            frontend.add_mesh(part.name, part.vertices, part.faces, color=tuple(part.vertex_colors.mean(axis=0)), solid=True)

    def snapshot(self, frontend, t):
        if isinstance(frontend, HeadlessFrontend):
            return
        for name, x in zip(("rind_outer", "rind_inner", "flesh"), self.surfaces()):
            frontend.update_mesh(name, x)
        poses = self.visuals.poses(dict(joint_names=self.robot.names, q=self.joints[None]), [0])[0]
        for part, pose in zip(self.visuals.parts, pose_vectors(poses)):
            frontend.update_pose(part.name, pose[:3], pose[3:])

    # ------------------------------------------------------------------ results
    def fracture_record(self, world=0):
        """Rind ties in recorded seconds. Unbroken ties have time +inf, pre-roll times are negative."""
        if self.mesh.suture_angle is not None:
            return {}
        return self._record(self.solver.broke[world, :self.solver.rind_ties].numpy())

    def _record(self, failed):
        times = failed.reshape(2, -1, 2).transpose(1, 0, 2)
        times = np.where(times < 0, np.inf, times - self.motion.preroll * self.dt)
        return dict(rind_interface_nodes=self.mesh.joins.reshape(-1, 2, 2), rind_break_s=times)

    def _fracture_report(self, failed):
        if self.mesh.suture_angle is not None:
            failed = failed.reshape(2, -1)
            when = failed[failed >= 0]
            return dict(suture_torn=float((failed >= 0).all(axis=0).mean()),
                        first_tear_s=float(when.min() - self.motion.preroll * self.dt) if len(when) else None)

        data = self._record(failed)
        # All four sites of a prism wall share one damage law. Count each wall only once.
        times, nodes = data["rind_break_s"], data["rind_interface_nodes"]
        first, last = times.min((1, 2)), times.max((1, 2))
        through = np.isfinite(last)
        location = None
        if np.isfinite(first).any():
            location = self.mesh.rind[nodes[first.argmin(), :, 0]].mean(axis=0).tolist()
        return dict(rind_interfaces=len(nodes), cracked_edges=int(np.isfinite(first).sum()),
                    first_tear_s=float(first.min()) if location is not None else None,
                    first_tear_rest_m=location, through_edges=int(through.sum()),
                    first_through_s=float(last.min()) if through.any() else None,
                    through_length_m=float(self.mesh.join_width.reshape(-1, 2)[through].sum()))

    def _report(self, world, x, failed, peak, overflow):
        margin, error = self.tracking[self.plan[world]]
        mesh = self.mesh
        P = len(mesh.parent)
        flesh = x[2 * P:].mean(axis=0)
        away = {side: float(np.linalg.norm(x[:P][mesh.rind_side == sign].mean(axis=0) - flesh))
                for side, sign in (("left", -1.0), ("right", 1.0))}
        distances = "flesh_to_half_m" if mesh.suture_angle is not None else "flesh_to_initial_sides_m"
        return dict(finite=bool(np.isfinite(x).all()), **self._fracture_report(failed), **{distances: away},
                    peak_finger_force_n=float(peak[0]), peak_contact_overlap_m=float(peak[1]),
                    contact_overflow=bool(overflow), arm_joint_margin_rad=margin, arm_tracking_error_m=error)

    def report(self, world=0):
        """Explicit observation of one world, preserving the original single-fruit report."""
        s = self.solver
        return self._report(world, s.positions(world), s.broke[world, :s.rind_ties].numpy(),
                            s.peak[world:world + 1].numpy()[0], s.overflow[world:world + 1].numpy()[0])

    def reports(self):
        """Observe the entire batch once at verification, including the warmup history."""
        s = self.solver
        q, broke, peak, overflow = s.q.numpy(), s.broke.numpy(), s.peak.numpy(), s.overflow.numpy()
        return [self._report(i, q[i], broke[i, :s.rind_ties], peak[i], overflow[i]) for i in range(self.num_envs)]

    def verify(self):
        self.results = self.reports()
        limit = self.parameters.contact_radius_m + self.parameters.finger_skin_m
        self.failures = {}
        for i, result in enumerate(self.results):
            if result["contact_overflow"]:
                self.failures[i] = "contact buffer overflow"
            elif not result["finite"]:
                self.failures[i] = "the lychee solve diverged"
            elif result["peak_contact_overlap_m"] > limit:
                self.failures[i] = f"a finger sank {result['peak_contact_overlap_m'] * 1e3:.2f} mm into the fruit"
        report = self.results[0]
        if self.num_envs > 1:
            report = dict(report, num_envs=self.num_envs, worlds=self.results, failed_worlds=list(self.failures))
        logger.info("lychee: {}", json.dumps(report if self.num_envs <= 4 else {
            "num_envs": self.num_envs, "failed_worlds": list(self.failures),
            "max_overlap_m": max(r["peak_contact_overlap_m"] for r in self.results)}))
        if self.failures:
            raise RuntimeError(f"{len(self.failures)} lychee worlds failed, first {next(iter(self.failures.items()))}")
        return report


def build(cfg: dict) -> DemoSetup:
    task = Squeeze(cfg)
    half = 0.5 * task.dt            # the runner floors durations to whole steps
    return DemoSetup(dt=task.dt, duration=float(cfg["sim"]["duration"]) + half, every=int(cfg["render"]["every"]),
                     step=task.step, register=task.register, snapshot=task.snapshot, verify=task.verify,
                     warmup_seconds=task.motion.preroll * task.dt + half, warmup_step=task.step, runtime_backend=task)
