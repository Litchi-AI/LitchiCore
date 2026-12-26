"""Inverse kinematics for one robot: thin wrapper over `newton.ik`.

Targets are world-space poses in **Newton's Z-up frame**. Y-up demos must
swap their effector pose before publishing to the runner's inputs dict
(see ``engine.frontend.newton.NewtonFrontend._maybe_swap`` for the same
convention).

The solver maintains a persistent warm-start joint_q so the same
``NewtonIKSolver`` instance stays close to its last solution between
frames — important for smooth tracking and for converging fast.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from loguru import logger


class NewtonIKSolver:
    """Single-EE Levenberg-Marquardt IK with position + (optional) rotation.

    Each call to :meth:`solve` runs ``n_iters`` iterations with the previous
    solution as warm-start. The internal `newton.Model` is also exposed so
    the Newton frontend can do its own FK + state logging without loading
    the MJCF twice.
    """

    def __init__(
        self,
        mjcf_path: str | Path,
        ee_link: str,
        *,
        base_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        world_from_model: np.ndarray | None = None,
        view_up: str = "z",
        n_iters: int = 80,
        n_seeds: int = 8,
        position_weight: float = 1.0,
        rotation_weight: float = 0.3,
        joint_limit_weight: float = 0.1,
        backend: str = "lm",
        history_len: int = 10,
        h0_scale: float = 1.0,
    ) -> None:
        if view_up not in {"y", "z"}:
            raise ValueError(f"view_up must be 'y' or 'z', got {view_up!r}")
        self.view_up = view_up
        import newton
        import newton.ik as nik
        import warp as wp

        self._wp = wp
        self._newton = newton
        self._nik = nik

        from .base import resolve_mjcf_path
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        path = resolve_mjcf_path(str(mjcf_path))
        kwargs = {"floating": False}
        # Newton is Z-up. If the demo backend is Y-up, swap base_pose so
        # the arm sits in the right place internally.
        bp = (base_pose[0], base_pose[2], base_pose[1]) if view_up == "y" else base_pose
        if world_from_model is None:
            root_xform = wp.transform(tuple(bp), wp.quat_identity())
            override_root_xform = True
        else:
            from scipy.spatial.transform import Rotation

            transform = np.asarray(world_from_model, dtype=np.float64)
            if transform.shape != (4, 4):
                raise ValueError("world_from_model must have shape (4, 4)")
            if not np.isfinite(transform).all():
                raise ValueError("world_from_model must contain finite values")
            rotation = transform[:3, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-5):
                raise ValueError("world_from_model rotation must be orthonormal")
            quaternion_xyzw = Rotation.from_matrix(rotation).as_quat()
            root_xform = wp.transform(
                tuple(float(value) for value in transform[:3, 3]),
                tuple(float(value) for value in quaternion_xyzw),
            )
            # The registered scene transform wraps the MJCF's own root poses;
            # replacing them produces a different robot than the simulator.
            override_root_xform = False

        if path.lower().endswith(".urdf"):
            if world_from_model is not None or any(abs(c) > 1e-9 for c in bp):
                kwargs["xform"] = root_xform
            builder.add_urdf(path, joint_damping_mode="drive", **kwargs)
        else:
            builder.add_mjcf(
                path,
                **kwargs,
                xform=root_xform,
                override_root_xform=override_root_xform,
                parse_visuals=False,
                parse_meshes=False,
                parse_sites=False,
                enable_self_collisions=False,
                collapse_fixed_joints=False,
                verbose=False,
            )

        self.model = builder.finalize()
        self.ee_index = self._find_link_index(ee_link)
        self.n_coords = int(self.model.joint_coord_count)

        # Initial joint_q from MJCF defaults; warm-start lives here from now on.
        self._joint_q = wp.array(
            self.model.joint_q.numpy().reshape(1, self.n_coords).astype(np.float32),
            dtype=wp.float32,
        )

        # Initial body poses → seed objectives at the home pose.
        state = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
        body_q0 = state.body_q.numpy()[self.ee_index]
        ee_pos0 = wp.vec3(float(body_q0[0]), float(body_q0[1]), float(body_q0[2]))
        ee_quat0 = wp.vec4(float(body_q0[3]), float(body_q0[4]), float(body_q0[5]), float(body_q0[6]))

        self._pos_obj = nik.IKObjectivePosition(
            link_index=self.ee_index,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([ee_pos0], dtype=wp.vec3),
            weight=position_weight,
        )
        self._rot_obj = nik.IKObjectiveRotation(
            link_index=self.ee_index,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([ee_quat0], dtype=wp.vec4),
            weight=rotation_weight,
        )
        self._lim_obj = nik.IKObjectiveJointLimit(
            joint_limit_lower=self.model.joint_limit_lower,
            joint_limit_upper=self.model.joint_limit_upper,
            weight=joint_limit_weight,
        )

        # Build the underlying IK solver.  Two backends are supported:
        #
        #  "lm"    — Levenberg-Marquardt with multi-seed Roberts sampling.
        #             Good default: fast per-iteration, robust on cold starts.
        #  "lbfgs" — L-BFGS with Wolfe line search.  Better convergence per
        #             iteration once warm-started; preferred for real-time
        #             tracking where the target moves smoothly between frames.
        if backend not in ("lm", "lbfgs"):
            raise ValueError(f"backend must be 'lm' or 'lbfgs', got {backend!r}")
        self.backend = backend
        _common = dict(
            model=self.model,
            n_problems=1,
            objectives=[self._pos_obj, self._rot_obj, self._lim_obj],
            jacobian_mode=nik.IKJacobianType.ANALYTIC,
        )
        if backend == "lbfgs":
            self.solver = nik.IKSolver(
                **_common,
                optimizer=nik.IKOptimizer.LBFGS,
                history_len=int(history_len),
                h0_scale=float(h0_scale),
                n_seeds=1,   # LBFGS relies on warm-start, not multi-seed
            )
        else:
            # Multi-seed Roberts sampling avoids local-minimum traps when the
            # target jumps far from the current pose (first frame / teleports).
            # The first seed is always the warm-started previous solution.
            self.solver = nik.IKSolver(
                **_common,
                sampler=nik.IKSampler.ROBERTS,
                n_seeds=int(n_seeds),
            )
        self.n_iters = int(n_iters)
        logger.info(
            "NewtonIK[{}]: ee_link={}@{} n_coords={} backend={}",
            Path(mjcf_path).name, ee_link, self.ee_index, self.n_coords, backend,
        )

    # ─── public API ──────────────────────────────────────────────────────────

    def solve(self, target_pos: np.ndarray,
              target_quat: np.ndarray | None = None) -> np.ndarray:
        """Update objectives and step the solver. Returns warm-started joint_q."""
        wp = self._wp
        p = np.asarray(target_pos, dtype=np.float32).reshape(3)
        self._pos_obj.set_target_position(0, wp.vec3(float(p[0]), float(p[1]), float(p[2])))
        if target_quat is not None:
            q = np.asarray(target_quat, dtype=np.float32).reshape(4)
            # The rotation objective and LitchiSim both use xyzw.
            self._rot_obj.set_target_rotation(
                0, wp.vec4(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        self.solver.step(self._joint_q, self._joint_q, iterations=self.n_iters)
        return self._joint_q.numpy()[0].astype(np.float32).copy()

    @property
    def joint_q(self) -> np.ndarray:
        return self._joint_q.numpy()[0].astype(np.float32).copy()

    def set_joint_q(self, q: np.ndarray) -> None:
        arr = np.asarray(q, dtype=np.float32).reshape(1, self.n_coords)
        self._joint_q = self._wp.array(arr, dtype=self._wp.float32)

    # ─── helpers ─────────────────────────────────────────────────────────────

    def _find_link_index(self, name: str) -> int:
        # Newton's MJCF importer stores `panda/worldbody/link0/.../hand`-style
        # paths in `body_label`. We try exact match, then last-segment match,
        # then endswith — so users can write either "hand" or
        # "panda/worldbody/.../hand".
        labels = list(getattr(self.model, "body_label", []) or [])
        if not labels:
            raise RuntimeError("Newton model has no body_label — can't resolve link names")
        if name in labels:
            return labels.index(name)
        leaves = [lbl.rsplit("/", 1)[-1] for lbl in labels]
        if name in leaves:
            return leaves.index(name)
        for i, lbl in enumerate(labels):
            if lbl.endswith(f"/{name}") or lbl.endswith(name):
                return i
        raise ValueError(
            f"link {name!r} not found in articulation; available leaves: {leaves}")
