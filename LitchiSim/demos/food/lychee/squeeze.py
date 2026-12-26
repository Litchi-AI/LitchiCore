"""Squeeze a lychee between two robot hands until the rind tears along its suture, and turn the right half away.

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
        return x[:P], x[P:2 * P], x[2 * P:2 * P + len(self.mesh.bonds)]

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
    def report(self):
        x, mesh, damage = self.solver.positions(), self.mesh, self.solver.damage.numpy()
        P, S = len(mesh.parent), self.solver.sutures // 2
        torn = (damage[:S] >= 1.0) & (damage[S:2 * S] >= 1.0)
        flesh = x[2 * P:].mean(axis=0)
        away = {side: float(np.linalg.norm(x[:P][mesh.rind_side == sign].mean(axis=0) - flesh))
                for side, sign in (("left", -1.0), ("right", 1.0))}
        return dict(finite=bool(np.isfinite(x).all()), suture_torn=float(torn.mean()),
                    first_tear_s=self._first_tear(), flesh_to_half_m=away,
                    peak_finger_force_n=self.peak_force, peak_contact_overlap_m=self.peak_overlap,
                    arm_joint_margin_rad=min(self.motion.margin.values()), arm_tracking_error_m=self.motion.error)

    def _first_tear(self):
        broke = self.solver.broke.numpy()[:self.solver.sutures]
        return float(broke[broke >= 0.0].min() - self.motion.preroll * self.dt) if (broke >= 0.0).any() else None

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
