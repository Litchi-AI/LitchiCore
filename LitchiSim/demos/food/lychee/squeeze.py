"""Squeeze a lychee between two robot hands and pull the rind apart.

The hands (``hands.py``) follow a planned motion. The fruit (``rupture_mesh.py``, ``rupture.py``) is solved: the rind,
the tear, the flesh and the fingers' contact and friction on them.
"""
from __future__ import annotations

import json

from loguru import logger
import numpy as np

from demos.industrial.wrap_and_solder_wire_leads.visual_robot import RobotVisuals
from litchisim.engine.runner import DemoSetup

from .hands import Grips, Motion, Robot, pose_vectors
from .rupture import Parameters, Rupture
from .rupture_mesh import fruit_mesh, fruit_radius

CHECK_EVERY = 12        # recorded frames between readings of the contact forces


class Squeeze:
    def __init__(self, cfg: dict):
        fruit, self.parameters = cfg["fruit"], Parameters.of(cfg.get("rupture") or {})
        self.dt = 1.0 / self.parameters.fps
        radius = fruit_radius(fruit["width_m"])
        self.robot = Robot(cfg["robot"]["source_mounts"])
        self.grips = Grips(self.robot, radius, cfg)
        self.motion = Motion(self.grips, float(cfg["sim"]["duration"]), self.parameters.fps)
        self.mesh = fruit_mesh(radius, **fruit["mesh"])
        self.solver = Rupture(self.mesh, *self.motion.solids(), self.parameters, cfg["device"])
        self.skin_count = int(self.mesh.flesh_faces.max()) + 1
        self.visuals = RobotVisuals(cfg)
        self.peak_force = self.peak_overlap = 0.0
        logger.info("lychee: {}", self.solver.info)

    @property
    def joints(self):
        return self.motion.q[self.solver.frame]

    def step(self, t=None, inputs=None):
        self.solver.step()
        if self.solver.frame % CHECK_EVERY == 0:
            force, overlap = self.solver.loads()
            self.peak_force = max(self.peak_force, float(force.max()))
            self.peak_overlap = max(self.peak_overlap, float(overlap.max()))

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
        bodies = self.motion.bodies[self.solver.frame]
        return pose_vectors(bodies[[body for _, _, body, _, _ in self.robot.solids]]).astype(np.float32)

    # ------------------------------------------------------------------ viewers
    def register(self, frontend):
        outer, inner, flesh = self.surfaces()
        faces = self.mesh.rind_faces
        frontend.add_deformable_mesh("rind_outer", outer, faces, color=(0.72, 0.16, 0.17))
        frontend.add_deformable_mesh("rind_inner", inner, faces[:, ::-1], color=(0.93, 0.89, 0.66))
        frontend.add_deformable_mesh("flesh", flesh, self.mesh.flesh_faces, color=(0.92, 0.93, 0.90))
        for part in self.visuals.parts:
            frontend.add_mesh(part.name, part.vertices, part.faces, color=tuple(part.vertex_colors.mean(axis=0)), solid=True)

    def snapshot(self, frontend, t):
        for name, x in zip(("rind_outer", "rind_inner", "flesh"), self.surfaces()):
            frontend.update_mesh(name, x)
        poses = self.visuals.poses(dict(joint_names=self.robot.names, q=self.joints[None]), [0])[0]
        for part, pose in zip(self.visuals.parts, pose_vectors(poses)):
            frontend.update_pose(part.name, pose[:3], pose[3:])

    # ------------------------------------------------------------------ results
    def fracture_record(self):
        """Rind ties in recorded seconds. Unbroken ties have time +inf, pre-roll times are negative."""
        if self.mesh.suture_angle is not None:
            return {}
        times = self.solver.broke.numpy()[:self.solver.rind_ties].reshape(2, -1, 2).transpose(1, 0, 2)
        times = np.where(times < 0, np.inf, times - self.motion.preroll * self.dt)
        return dict(rind_interface_nodes=self.mesh.joins.reshape(-1, 2, 2), rind_break_s=times)

    def _fracture_report(self):
        data = self.fracture_record()
        if not data:
            s = self.solver.rind_ties
            failed = self.solver.broke.numpy()[:s].reshape(2, -1)
            when = failed[failed >= 0]
            return dict(suture_torn=float((failed >= 0).all(axis=0).mean()),
                        first_tear_s=float(when.min() - self.motion.preroll * self.dt) if len(when) else None)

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

    def report(self):
        x, mesh = self.solver.positions(), self.mesh
        P = len(mesh.parent)
        flesh = x[2 * P:].mean(axis=0)
        away = {side: float(np.linalg.norm(x[:P][mesh.rind_side == sign].mean(axis=0) - flesh))
                for side, sign in (("left", -1.0), ("right", 1.0))}
        distances = "flesh_to_half_m" if mesh.suture_angle is not None else "flesh_to_initial_sides_m"
        return dict(finite=bool(np.isfinite(x).all()), **self._fracture_report(), **{distances: away},
                    peak_finger_force_n=self.peak_force, peak_contact_overlap_m=self.peak_overlap,
                    arm_joint_margin_rad=min(self.motion.margin.values()), arm_tracking_error_m=self.motion.error)

    def verify(self):
        report = self.report()
        logger.info("lychee: {}", json.dumps(report))
        if not report["finite"]:
            raise RuntimeError("the lychee solve diverged")
        if report["peak_contact_overlap_m"] > self.parameters.contact_radius_m + self.parameters.finger_skin_m:
            raise RuntimeError(f"a finger sank {report['peak_contact_overlap_m'] * 1e3:.2f} mm into the fruit")
        return report


def build(cfg: dict) -> DemoSetup:
    task = Squeeze(cfg)
    half = 0.5 * task.dt            # the runner floors durations to whole steps
    return DemoSetup(dt=task.dt, duration=float(cfg["sim"]["duration"]) + half, every=int(cfg["render"]["every"]),
                     step=task.step, register=task.register, snapshot=task.snapshot, verify=task.verify,
                     warmup_seconds=task.motion.preroll * task.dt + half, warmup_step=task.step, runtime_backend=task)
