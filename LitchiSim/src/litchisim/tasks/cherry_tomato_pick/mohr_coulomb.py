"""Offline MuJoCo reference for continuous tension and peel failure.

Evaluate once per physics step after refreshing kinematics. The caller owns stepping,
contact measurements and application of the returned world-frame wrench.
The Newton cluster uses the same load relation on CUDA with individual pinch gates.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from litchisim.engine.backend.custom.tomato_attachment_failure import tension_peel_load

from .pedicel import AttachmentParams, _AttachmentFailureState, spring_response


def attachment_wrench(
    params: AttachmentParams,
    *,
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
    linear_velocity: np.ndarray,
    angular_velocity: np.ndarray,
    torsion_enabled: bool = True,
    anchor_velocity: np.ndarray | None = None,
    parent_angular_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute a float64 spring wrench. Disable rotation for a point-only joint."""
    force, moment, angular_torque, tensile_load = spring_response(
        params,
        position=position,
        quaternion_xyzw=quaternion_xyzw,
        linear_velocity=linear_velocity,
        angular_velocity=angular_velocity,
        anchor_velocity=anchor_velocity,
        parent_angular_velocity=parent_angular_velocity,
    )
    if not torsion_enabled:
        return force, moment, tensile_load, 0.0
    if not params.break_torque_Nm > 0:
        raise ValueError("break_torque_Nm must be positive when torsion is enabled")
    torque_load = float(np.linalg.norm(angular_torque) / params.break_torque_Nm)
    return force, moment + angular_torque, tensile_load, torque_load


def _body_velocity(m: mj.MjModel, d: mj.MjData, b: int) -> np.ndarray:
    """Return world-frame angular and linear velocity at the body origin."""
    v = np.zeros(6)
    mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, b, v, 0)
    return v


class _SingleFruitLaw:
    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        parent_id: int,
        name: str,
        cfg: dict,
        local_point,
        pull_axis_stem_local=None,
        use_support_params: bool = False,
        use_ball_matched_params: bool = False,
    ):
        self.name = name
        self.parent = parent_id
        self.body_id = model.body(name).id
        self.cfg = cfg
        self.dt = float(model.opt.timestep)
        self.detached = False
        self.detach_time: float | None = None
        self.hold = 0.0
        self.reference = None
        self.torsion_enabled = bool(use_ball_matched_params)

        ac = cfg["attachment"]
        sc = cfg["support_attachment"]
        pp = cfg["scene"].get("passive_pedicels", {})
        rot0 = R.from_quat(np.roll(data.xquat[self.parent], -1))
        fruit_rot0 = R.from_quat(np.roll(data.xquat[self.body_id], -1))
        self.rest_rel_rot = rot0.inv() * fruit_rot0

        lp = np.asarray(local_point, dtype=np.float64)
        point_world0 = data.xpos[self.body_id] + fruit_rot0.apply(lp)
        self.anchor_local = rot0.inv().apply(point_world0 - data.xpos[self.parent])

        if pull_axis_stem_local is not None:
            ax = np.asarray(pull_axis_stem_local, dtype=np.float64)
        else:
            fruit_local0 = rot0.inv().apply(
                data.xpos[self.body_id] - data.xpos[self.parent]
            )
            ax = fruit_local0 - self.anchor_local
            if np.linalg.norm(ax) <= 1e-6:
                ax = rot0.inv().apply(ac["break_direction_world"])
        norm = float(np.linalg.norm(ax))
        if ax.shape != (3,) or not np.isfinite(norm) or norm <= 0:
            raise ValueError(f"Invalid stem-local pull axis for {name}")
        self.axis = ax / norm

        self.failure = _AttachmentFailureState(
            self.dt,
            float(ac["break_ema_time_constant_s"]),
            float(ac["minimum_break_overload_s"]),
        )

        if use_ball_matched_params:
            k_lin = float(sc["linear_stiffness_N_m"])
            k_rot = float(pp.get("angular_stiffness_Nm_rad", 0.025))
            self.params = AttachmentParams(
                anchor=np.zeros(3),
                local_point=lp,
                break_direction_world=np.array([0.0, 0.0, 1.0]),
                axial_stiffness=k_lin,
                lateral_stiffness=k_lin,
                axial_damping=1.0,
                lateral_damping=1.0,
                bending_stiffness=k_rot,
                torsional_stiffness=k_rot,
                bending_damping=0.0004,
                torsional_damping=0.0004,
                break_force_N=float(ac["break_force_N"]),
                break_torque_Nm=float("inf"),
                rest_quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            )
        else:

            def _sel(k_ac, k_sc):
                return float(sc[k_sc] if use_support_params else ac[k_ac])

            self.params = AttachmentParams(
                anchor=np.zeros(3),
                local_point=lp,
                break_direction_world=np.array([0.0, 0.0, 1.0]),
                axial_stiffness=_sel("axial_stiffness_N_m", "linear_stiffness_N_m"),
                lateral_stiffness=_sel("lateral_stiffness_N_m", "linear_stiffness_N_m"),
                axial_damping=_sel("axial_damping_N_s_m", "linear_damping_N_s_m"),
                lateral_damping=_sel("lateral_damping_N_s_m", "linear_damping_N_s_m"),
                bending_stiffness=_sel(
                    "bending_stiffness_Nm_rad", "torsional_stiffness_Nm_rad"
                ),
                torsional_stiffness=_sel(
                    "torsional_stiffness_Nm_rad", "torsional_stiffness_Nm_rad"
                ),
                bending_damping=_sel(
                    "bending_damping_Nm_s_rad", "torsional_damping_Nm_s_rad"
                ),
                torsional_damping=_sel(
                    "torsional_damping_Nm_s_rad", "torsional_damping_Nm_s_rad"
                ),
                break_force_N=float(ac["break_force_N"]),
                break_torque_Nm=float("inf"),
                rest_quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            )

        self.max_thumb_N = 0.0
        self.max_other_N = 0.0
        self.max_bilat_N = 0.0
        self.max_hold_s = 0.0
        self.max_armed_s = 0.0
        self.armed_s = 0.0
        self.max_pull_N = 0.0
        self.max_tensile_N = 0.0
        self.max_filtered_load = 0.0

    def evaluate(
        self, m, d, fingers, t, rot, pv, wrench, thumb_id, cluster_bilat_N: float = 0.0
    ):
        if self.detached:
            return
        task = self.cfg["task"]
        b = self.body_id
        thumb_f = float(fingers[0])
        other_f = float(fingers[1:].max())
        direct_bilat = min(thumb_f, other_f)
        direct_left = max(thumb_f, other_f)
        bilat = max(direct_bilat, min(direct_left, float(cluster_bilat_N)))

        self.max_thumb_N = max(self.max_thumb_N, thumb_f)
        self.max_other_N = max(self.max_other_N, other_f)
        self.max_bilat_N = max(self.max_bilat_N, bilat)

        min_bilat = float(task["minimum_bilateral_contact_N"])
        pinch = bilat >= min_bilat
        self.hold = self.hold + self.dt if pinch else 0.0
        self.max_hold_s = max(self.max_hold_s, self.hold)

        thumb_g = d.geom(thumb_id)
        pos = thumb_g.xpos.copy()
        ori = R.from_matrix(thumb_g.xmat.reshape(3, 3))
        pos_stem = rot.inv().apply(pos - d.xpos[self.parent])
        ori_stem = rot.inv() * ori
        if not pinch or self.reference is None:
            self.reference = (pos.copy(), ori, pos_stem.copy(), ori_stem)

        fruit_rot = R.from_quat(np.roll(d.xquat[b], -1))
        pedicel_rot_err = (fruit_rot * (rot * self.rest_rel_rot).inv()).magnitude()
        min_m = float(task["minimum_harvest_command_motion_m"])
        min_r = float(task["minimum_harvest_command_rotation_rad"])
        deliberate = (
            np.linalg.norm(pos - self.reference[0]) >= min_m
            or (ori * self.reference[1].inv()).magnitude() >= min_r
            or np.linalg.norm(pos_stem - self.reference[2]) >= min_m
            or (ori_stem * self.reference[3].inv()).magnitude() >= min_r
            or pedicel_rot_err >= min_r
        )
        armed = (
            pinch
            and self.hold >= float(task["minimum_grasp_hold_s"])
            and bool(deliberate)
        )
        if armed:
            self.armed_s += self.dt
            self.max_armed_s = max(self.max_armed_s, self.armed_s)
        else:
            self.armed_s = 0.0

        p = self.params
        p.anchor[:] = d.xpos[self.parent] + rot.apply(self.anchor_local)
        u_w = rot.apply(self.axis)
        p.break_direction_world[:] = u_w
        p.rest_quaternion_xyzw[:] = (rot * self.rest_rel_rot).as_quat()
        v = _body_velocity(m, d, b)
        f, tau, _, _ = attachment_wrench(
            p,
            position=d.xpos[b],
            quaternion_xyzw=np.roll(d.xquat[b], -1),
            linear_velocity=v[3:],
            angular_velocity=v[:3],
            anchor_velocity=pv[3:] + np.cross(pv[:3], p.anchor - d.xpos[self.parent]),
            parent_angular_velocity=pv[:3],
            torsion_enabled=self.torsion_enabled,
        )
        f_ax = -float(np.dot(f, u_w))
        pull_N = float(np.linalg.norm(f))
        tensile_N = max(0.0, f_ax)
        eff_load = tension_peel_load(
            f, u_w, p.break_force_N, self.cfg["attachment"].get("compression_friction", 0.30)
        )

        self.max_pull_N = max(self.max_pull_N, pull_N)
        self.max_tensile_N = max(self.max_tensile_N, tensile_N)
        failed = self.failure.update(eff_load, armed=armed)
        self.max_filtered_load = max(
            self.max_filtered_load, float(self.failure.filtered_load)
        )
        if failed:
            self.detached = True
            self.detach_time = float(t)
            return

        torque = tau + np.cross(d.xpos[b] - d.xipos[b], f)
        wrench[b, :3] += f
        wrench[b, 3:] += torque
        wrench[self.parent, :3] -= f
        wrench[self.parent, 3:] -= torque + np.cross(
            d.xipos[b] - d.xipos[self.parent], f
        )


class DetachablePedicels:
    """Continuous Mohr-Coulomb tension-peel fracture across all breakable cluster fruits."""

    def __init__(self, model: mj.MjModel, data: mj.MjData, config: dict):
        self.cfg = config
        setup = config["scene"]
        self.parent = model.body("stem").id
        self.target = setup["target_name"]
        self.support = setup["support_name"]
        self.breakable = list(setup.get("breakable_fruit_names", [self.target]))
        ball_matched = set(setup.get("ball_matched_breakable_fruits", []))
        if self.target not in self.breakable or len(set(self.breakable)) != len(
            self.breakable
        ):
            raise ValueError(
                "breakable_fruit_names must include the target and contain no duplicates"
            )
        att_map = setup.get("fruit_attachment_local_m", {})
        axis_map = setup.get("fruit_pull_axis_stem_local", {})

        self.break_laws: dict[str, _SingleFruitLaw] = {}
        for name in self.breakable:
            if name != self.target and name not in att_map:
                raise ValueError(f"Missing fruit_attachment_local_m for {name}")
            lp = (
                att_map[name]
                if name in att_map
                else config["attachment"]["tomato_local_point"]
            )
            use_sup = name == self.support
            self.break_laws[name] = _SingleFruitLaw(
                model,
                data,
                self.parent,
                name,
                config,
                lp,
                pull_axis_stem_local=axis_map.get(name),
                use_support_params=use_sup,
                use_ball_matched_params=(name in ball_matched and not use_sup),
            )
        self.failure = self.break_laws[self.target].failure
        self.thumb_id = model.geom(setup.get("thumb_geom", "left_thumb_elastomer")).id
        self.dynamic_names = list(setup.get("flexible_cluster_fruit_names", []))
        self.affected = list(
            dict.fromkeys(
                [
                    self.parent,
                    *[law.body_id for law in self.break_laws.values()],
                    *[model.body(n).id for n in self.dynamic_names],
                ]
            )
        )

    velocity = staticmethod(_body_velocity)

    @property
    def detached_names(self) -> list[str]:
        return [n for n, law in self.break_laws.items() if law.detached]

    @property
    def detached(self) -> bool:
        return bool(self.detached_names)

    def evaluate(
        self, model: mj.MjModel, data: mj.MjData, fingers_by_fruit: dict, time_s: float
    ) -> np.ndarray:
        """Read thumb-first contact forces in N and return additive xfrc_applied rows."""
        wrench = np.zeros((model.nbody, 6), dtype=np.float64)
        rot = R.from_quat(np.roll(data.xquat[self.parent], -1))
        pv = self.velocity(model, data, self.parent)
        active = {n: law for n, law in self.break_laws.items() if not law.detached}
        contacts = {}
        for name in active:
            forces = np.asarray(fingers_by_fruit[name], dtype=float)
            if (
                forces.ndim != 1
                or len(forces) < 2
                or not np.all(np.isfinite(forces))
                or (forces < 0).any()
            ):
                raise ValueError(
                    f"Expected nonnegative thumb and opposing finger loads for {name}"
                )
            contacts[name] = forces
        cluster_bilat = min(
            sum(float(f[0]) for f in contacts.values()),
            sum(float(f[1:].max()) for f in contacts.values()),
        )
        for name, law in active.items():
            law.evaluate(
                model,
                data,
                contacts[name],
                time_s,
                rot,
                pv,
                wrench,
                self.thumb_id,
                cluster_bilat,
            )
        return wrench

    def diagnostics(self) -> dict:
        return {
            name: {
                "detached": law.detached,
                "detach_time": law.detach_time,
                "max_thumb_N": round(law.max_thumb_N, 3),
                "max_other_N": round(law.max_other_N, 3),
                "max_bilat_N": round(law.max_bilat_N, 3),
                "max_hold_s": round(law.max_hold_s, 3),
                "max_armed_s": round(law.max_armed_s, 3),
                "max_pull_N": round(law.max_pull_N, 3),
                "max_tensile_N": round(law.max_tensile_N, 3),
                "max_filtered_load": round(law.max_filtered_load, 3),
            }
            for name, law in self.break_laws.items()
        }
