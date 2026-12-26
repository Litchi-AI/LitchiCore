"""Genesis viewer frontend: display our Newton/Warp physics inside a Genesis Scene.

The pattern is co-simulation, not physics replacement:

    Genesis owns:  the scene graph, the viewer, the robot articulation/IK,
                   the user interaction (teleop UI).
    We own:        the Warp/Newton solvers for fluids, deformables, ropes,
                   and any rigid bodies driven by our physics.

Per frame, Newton/Warp solves → we push pos/quat into Genesis kinematic
entities (visualization-only, no physics) → Genesis renders. The reverse
channel (`read_inputs`) returns the user's robot joint targets so a trajectory
source or demo-local controller can feed them into kinematic boundaries.

────────────────────────────────────────────────────────────────────────────
   ENVIRONMENT NOTE (WSL2):
   Genesis's GPU runtime (quadrants/Taichi) does its own dlopen of
   libcuda.so. On WSL2 it lives at /usr/lib/wsl/lib/ which is NOT on the
   default loader path. The unified ``litchisim run`` command detects an
   explicitly selected Genesis frontend and re-executes itself with that loader
   path before importing Genesis.

   The torch +cu130 wheel requires Windows driver ≥580 (CUDA 13.0). On
   driver 571.x torch falls back to CPU and Genesis with it; pyproject
   pins torch to the +cu128 build line for compatibility.

   STATUS:
   Rigid mesh display path is implemented and validated against
   Genesis 0.4.6 (`screw_nut` smoke). Particle and line paths are
   stubbed — they will raise on add_particles / add_lines until the
   matching Genesis APIs are wired up.
────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np
import trimesh
from loguru import logger

from .base import Frontend


class GenesisFrontend(Frontend):
    """Co-simulation sink: display Newton/Warp state inside a Genesis Scene.

    Parameters
    ----------
    show_viewer : bool
        Spawn the Genesis viewer window. Set False for headless capture runs
        that go through Genesis's own camera/recorder.
    robot_mjcf : str | None
        Path to a robot MJCF/URDF Genesis should load and own. If set, the
        frontend exposes that robot's joint state via `read_inputs` so a
        `TeleopSource` or demo-local controller can read teleop commands.
    robot_ee_link : str | None
        End-effector link name for FK lookup; required when `robot_mjcf` is set.
    view_up : "y" | "z"
        Our backends declare their up-axis per demo. Genesis is Z-up. We apply
        a one-shot Y↔Z swap on registration when `view_up == "y"`.
    """

    def __init__(self, show_viewer: bool = True,
                 robot_mjcf: str | None = None,
                 robot_ee_link: str | None = None,
                 view_up: str = "y",
                 dt: float = 1.0 / 60.0) -> None:
        if view_up not in {"y", "z"}:
            raise ValueError(f"view_up must be 'y' or 'z', got {view_up!r}")
        if robot_mjcf is not None and robot_ee_link is None:
            raise ValueError("robot_ee_link is required when robot_mjcf is set")

        import genesis as gs           # lazy: keep optional at install time
        import torch                   # lazy: torch is used only for pose tensors

        self._gs = gs
        self._torch = torch
        self.view_up = view_up
        self._needs_yz_swap = (view_up == "y")

        gs.init(backend=gs.gpu)
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=dt),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, -2.0, 1.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=35,
            ),
            show_viewer=show_viewer,
        )

        # Multi-robot table. Legacy single-robot init (`robot_mjcf` kwarg)
        # registers under id "__default__" so existing demos that read
        # `robot_ee_pos` / `robot_joint_targets` from inputs keep working.
        self._robots: dict[str, dict[str, Any]] = {}
        if robot_mjcf is not None:
            self.add_robot(
                "__default__",
                mjcf=robot_mjcf,
                ee_link=robot_ee_link,
                base_pose=(0.0, 0.0, 0.0),
            )

        self._mesh_entities: dict[str, Any] = {}
        self._particle_entities: dict[str, Any] = {}
        self._line_entities: dict[str, Any] = {}
        self._built = False

        # Scratch dir for trimesh→.obj exports. Genesis's mesh morph wants a
        # file path; we create a single temp dir per frontend instance and
        # write one .obj per registered mesh.
        self._tmp_dir = tempfile.mkdtemp(prefix="litchisim_genesis_")
        logger.debug("genesis: temp obj dir = {}", self._tmp_dir)

    # ─── snapshot ingestion ────────────────────────────────────────────────

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), solid=False,
                 normals=None, vertex_colors=None, texcoords=None,
                 albedo_texture=None):
        """Register a kinematic display mesh.

        We export the rest geometry to a temp .obj and load it as a
        `gs.materials.Kinematic` entity — Genesis renders it but skips
        physics, so each frame we can overwrite its pose with whatever
        Newton/Warp computed.
        """
        gs = self._gs
        verts = self._maybe_swap(np.asarray(vertices, dtype=np.float32))
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)

        obj_path = os.path.join(self._tmp_dir, f"{name}.obj")
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(obj_path)

        ent = self.scene.add_entity(
            morph=gs.morphs.Mesh(file=obj_path,
                                 fixed=False,
                                 file_meshes_are_zup=False),
            material=gs.materials.Kinematic(),
            surface=gs.surfaces.Default(color=tuple(color)),
        )
        self._mesh_entities[name] = ent

    def add_particles(self, name, count, radius, color=(0.2, 0.5, 1.0)):
        """Register a particle cloud as a Genesis PBD free-particle entity.

        Genesis 0.4.6 has no "kinematic particle" material; the closest
        approximation is PBD's free particles (no inter-particle constraints).
        We size the buffer with `Nowhere(n_particles=count)`, then write
        positions every frame via `set_particles_pos`. Calling
        `set_particles_active(False)` after build keeps Genesis's PBD solver
        from advancing them — they end up purely display.

        `radius` is recorded for our own bookkeeping; Genesis uses its own
        solver-level `particle_size` for the rendered ball size.
        """
        gs = self._gs
        ent = self.scene.add_entity(
            morph=gs.morphs.Nowhere(n_particles=int(count)),
            material=gs.materials.PBD.Particle(),
            surface=gs.surfaces.Default(color=tuple(color)),
        )
        self._particle_entities[name] = {
            "entity": ent,
            "count": int(count),
            "radius": float(radius),
            "deactivated": False,
        }

    def add_lines(self, name, n_strips, points_per_strip, color=(0.85, 0.55, 0.20),
                  radius=0.0008):
        """Register a polyline group as a Genesis particle entity.

        Genesis 0.4.6 has no first-class polyline primitive, but rendering
        each strip's points as PBD free particles produces a string-of-beads
        approximation that's good enough for DER cable display. Each
        `add_lines` call gets its own entity (so per-rope colors work).
        """
        gs = self._gs
        total = int(n_strips) * int(points_per_strip)
        ent = self.scene.add_entity(
            morph=gs.morphs.Nowhere(n_particles=total),
            material=gs.materials.PBD.Particle(),
            surface=gs.surfaces.Default(color=tuple(color)),
        )
        self._line_entities[name] = {
            "entity": ent,
            "count": total,
            "n_strips": int(n_strips),
            "points_per_strip": int(points_per_strip),
            "radius": float(radius),
            "deactivated": False,
        }

    def add_robot(self, name, mjcf, ee_link=None, base_pose=(0.0, 0.0, 0.0)):
        """Register an articulated robot loaded from MJCF/URDF.

        Genesis owns the articulation; a `RobotAgent` drives joint targets via
        `update_joint_q`.
        Must be called before the first `frame()` (which triggers
        `scene.build()`); calling after build is unsupported by Genesis.
        """
        if name in self._robots:
            raise ValueError(f"genesis: robot {name!r} already registered")
        if self._built:
            raise RuntimeError(
                f"genesis: cannot add_robot({name!r}) after scene.build() "
                "(call before the first update_*/frame)")
        gs = self._gs
        # base_pose is in our backend's frame; Genesis is Z-up. Apply the
        # same Y↔Z swap we use for kinematic display meshes.
        bp = self._maybe_swap_vec(np.asarray(base_pose, dtype=np.float32))
        ent = self.scene.add_entity(
            gs.morphs.MJCF(file=mjcf, pos=tuple(float(x) for x in bp)))
        self._robots[name] = {
            "entity": ent,
            "ee_link": ee_link,
            "base_pose": tuple(float(x) for x in base_pose),
        }
        logger.info("genesis: registered robot {!r} (mjcf={}, ee_link={})",
                    name, mjcf, ee_link)

    def update_joint_q(self, name, q):
        """Overwrite the robot's joint positions for this frame.

        Kinematic-only: bypasses Genesis's solver step for the articulation.
        """
        rec = self._robots.get(name)
        if rec is None:
            return
        self._ensure_built()
        torch = self._torch
        q_arr = np.asarray(q, dtype=np.float32).reshape(-1)
        rec["entity"].set_dofs_position(torch.from_numpy(q_arr))

    def update_pose(self, name, pos, quat):
        ent = self._mesh_entities.get(name)
        if ent is None:
            return
        self._ensure_built()
        torch = self._torch
        p = self._maybe_swap_vec(np.asarray(pos, dtype=np.float32))
        # Genesis is an external wxyz boundary; LitchiSim runtime poses are xyzw.
        q_xyzw = np.asarray(quat, dtype=np.float32)
        q = q_xyzw[[3, 0, 1, 2]]
        ent.set_pos(torch.from_numpy(p))
        ent.set_quat(torch.from_numpy(q))

    def update_mesh(self, name, vertices, normals=None):
        # Kinematic mesh entities have static topology; per-vertex deform is
        # not supported via this path. Demos that care about deforming meshes
        # (e.g. an SPH cup whose vertices change because the agent rotates)
        # already drive set_pos/set_quat, which is enough for rigid display.
        # Silently no-op so the runner can call this uniformly.
        return

    def update_particles(self, name, positions, colors=None):
        # ``colors`` is accepted for API parity with other frontends but the
        # Genesis particle entity color is configured at build time; ignore here.
        del colors
        rec = self._particle_entities.get(name)
        if rec is None:
            return
        self._ensure_built()
        torch = self._torch
        ent = rec["entity"]
        # Disable physics on first call after build so subsequent steps don't
        # nudge our positions. Has to be after scene.build() — that's why
        # this is lazy rather than eagerly done in add_particles.
        if not rec["deactivated"]:
            ent.set_particles_active(torch.zeros(rec["count"], dtype=torch.bool))
            rec["deactivated"] = True

        pos = self._maybe_swap(np.asarray(positions, dtype=np.float32))
        # Genesis allocates a fixed buffer (n_particles=count). If our backend
        # produces fewer particles in this frame (e.g. SPH culls some) we pad
        # the tail to the registered count by repeating the last point so the
        # entity buffer is fully written without a shape mismatch.
        if pos.shape[0] < rec["count"]:
            pad = np.tile(pos[-1:], (rec["count"] - pos.shape[0], 1))
            pos = np.concatenate([pos, pad], axis=0)
        elif pos.shape[0] > rec["count"]:
            pos = pos[:rec["count"]]
        ent.set_particles_pos(torch.from_numpy(pos))

    def update_lines(self, name, positions):
        rec = self._line_entities.get(name)
        if rec is None:
            return
        self._ensure_built()
        torch = self._torch
        ent = rec["entity"]
        if not rec["deactivated"]:
            ent.set_particles_active(torch.zeros(rec["count"], dtype=torch.bool))
            rec["deactivated"] = True

        flat = self._maybe_swap(np.asarray(positions, dtype=np.float32).reshape(-1, 3))
        if flat.shape[0] < rec["count"]:
            pad = np.tile(flat[-1:], (rec["count"] - flat.shape[0], 1))
            flat = np.concatenate([flat, pad], axis=0)
        elif flat.shape[0] > rec["count"]:
            flat = flat[:rec["count"]]
        ent.set_particles_pos(torch.from_numpy(flat))

    def frame(self, t):
        self._ensure_built()
        # Genesis still steps the simulator so the viewer animates and so
        # any Genesis-owned entity (the robot) advances. Our kinematic
        # entities are visualization-only and ignore physics.
        self.scene.step()

    def _ensure_built(self) -> None:
        """scene.build() the first time we need to read/write entity state.

        Genesis disallows `set_pos` / `set_quat` on an unbuilt entity. The
        runner's per-frame order is `snapshot()` (which calls update_*) →
        `frame()` (which would naturally be the place to build), so we
        defer the build to whichever fires first. `register()` (which
        only calls add_*) always finishes before either, so all entities
        are present at build time.
        """
        if not self._built:
            self.scene.build()
            self._built = True

    # ─── reverse channel: robot teleop → trajectory source ─────────────────

    def read_inputs(self, t):
        """Publish robot state for RobotAgents / TeleopSources to consume.

        Per-robot prefixed keys (multi-robot path)::

            "<id>/joint_q"        current joint q (n_dof,)
            "<id>/ee_pos"         end-effector world pos (3,)        if ee_link set
            "<id>/ee_quat"        end-effector world quat xyzw (4,)  if ee_link set

        Legacy unprefixed keys are emitted only for the single robot registered
        as ``"__default__"``::

            "robot_joint_targets" / "robot_ee_pos" / "robot_ee_quat"
        """
        if not self._robots:
            return {}
        out: dict[str, Any] = {}
        for rid, rec in self._robots.items():
            ent = rec["entity"]
            ee_link = rec.get("ee_link")
            try:
                q = self._tensor_to_np(ent.get_dofs_position())
                out[f"{rid}/joint_q"] = q
                if rid == "__default__":
                    out["robot_joint_targets"] = q
                if ee_link:
                    link = ent.get_link(ee_link)
                    ee_pos = self._tensor_to_np(link.get_pos())
                    ee_quat_wxyz = self._tensor_to_np(link.get_quat())
                    ee_quat = ee_quat_wxyz[[1, 2, 3, 0]]
                    out[f"{rid}/ee_pos"] = ee_pos
                    out[f"{rid}/ee_quat"] = ee_quat
                    if rid == "__default__":
                        out["robot_ee_pos"] = ee_pos
                        out["robot_ee_quat"] = ee_quat
            except Exception as exc:  # pragma: no cover — Genesis API surface
                logger.debug("genesis read_inputs[{}]: {}", rid, exc)
        return out

    def close(self):
        # Genesis closes its viewer when the scene goes out of scope.
        # Best-effort cleanup of the scratch obj dir.
        try:
            import shutil
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        except Exception:
            pass

    # ─── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _tensor_to_np(arr) -> np.ndarray:
        """torch CUDA tensor / numpy / list → numpy float32."""
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        return np.asarray(arr, dtype=np.float32)

    def _maybe_swap(self, arr: np.ndarray) -> np.ndarray:
        """If our backend is Y-up and Genesis is Z-up, swap axes once."""
        if not self._needs_yz_swap:
            return arr
        out = arr.copy()
        out[..., 1], out[..., 2] = arr[..., 2], arr[..., 1].copy()
        return out

    def _maybe_swap_vec(self, v: np.ndarray) -> np.ndarray:
        if not self._needs_yz_swap:
            return v
        return np.array([v[0], v[2], v[1]], dtype=v.dtype)
