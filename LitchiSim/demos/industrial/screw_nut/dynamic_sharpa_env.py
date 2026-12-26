"""Contact-driven M20 threading on the dual FR3/Sharpa workcell (Newton CUDA)."""

from dataclasses import dataclass
from math import remainder
from numbers import Integral
from pathlib import Path
from typing import Any
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.newton_mjcf import read_state, sync_parameters
from litchisim.engine.robot.dynamic_dual_sharpa import (
    Action,
    Adapter,
    DT,
    FINGERS,
    Obs,
    PINCH_OPEN,
    SIDES,
    Verdict,
    build_robot,
    is_hard_safety_event,
    vec,
)

DEMOS = Path(__file__).resolve().parents[2]
SUBSTEPS = 20
CONFIG = DEMOS.parent / "configs/screw_nut.yaml"
CENTER = np.array([0.80, 0.07, 1.27])
RIGHT_HOME = [-0.78812, -0.99130, -1.72470, -2.04539, -1.52139, 1.87889, 1.57985]


@dataclass(frozen=True)
class ScrewNutObs(Obs):
    rgbd_estimate: dict[str, Any] | None = None


def scene(cfg, center, yaw, drag, grip, assets, lead_in_mode=False):
    def add(root):
        world = root.find("worldbody")
        ET.SubElement(
            world,
            "geom",
            name="floor",
            type="plane",
            size="2 2 .02",
            rgba=".16 .18 .20 1",
            contype="0",
            conaffinity="0",
        )
        for key in ("nut", "bolt"):
            file = Path(cfg["assets"][key])
            path = DEMOS.parent / file if assets is None else Path(assets) / file.name
            with path.open("rb") as stream:
                if stream.readline().startswith(b"version https://git-lfs"):
                    raise ValueError(f"Hydrate the Factory M20 asset or pass asset_dir: {path}")
            ET.SubElement(root.find("asset"), "mesh", name=key, file=str(path.resolve()), inertia="convex")

        # Keep static fixtures on a fixed body so Newton can represent their
        # parent exclusions as body pairs and retain the authored MJCF masks.
        station = ET.SubElement(world, "body", name="station")

        def box(name, xyz, half, color):
            ET.SubElement(station, "geom", name=name, type="box", pos=vec(xyz), size=vec(half), rgba=color)

        top = CENTER[2] - 0.10
        box("bench", [0.80, 0, top - 0.02], [0.27, 0.41, 0.02], ".22 .29 .33 1")
        for i, x in enumerate([0.57, 1.03]):
            for j, y in enumerate([-0.36, 0.36]):
                box(f"leg{i}{j}", [x, y, (top - 0.04) / 2], [0.023, 0.023, (top - 0.04) / 2], ".34 .37 .4 1")
        axis = center.copy()
        axis[2] -= 0.060  # Start with the top of the shaft inside the nut bore.
        box("fixture", [*axis[:2], (top + axis[2]) / 2], [0.045, 0.045, (axis[2] - top) / 2], ".38 .40 .42 1")
        ET.SubElement(
            station,
            "geom",
            name="bolt",
            type="mesh",
            mesh="bolt",
            pos=vec(axis),
            contype="0",
            conaffinity="0",
            rgba=".32 .37 .4 1",
        )
        ET.SubElement(
            station,
            "geom",
            name="bolt_shank",
            type="cylinder",
            size=".010 .0325",
            pos=vec(axis + [0, 0, 0.0325]),
            contype="4",
            conaffinity="1",
            group="4",
        )
        ET.SubElement(
            station,
            "geom",
            name="bolt_head",
            type="cylinder",
            size=".015 .010",
            pos=vec(axis + [0, 0, 0.010]),
            contype="4",
            conaffinity="1",
            group="4",
        )
        cap = axis + [0, 0, 0.0651]
        # The Factory bore starts 8 mm below the nut frame. Use serial
        # one-axis carriers to preserve MJCF joint order through Newton import.
        slide = ET.SubElement(
            world, "body", name="slide", pos=vec(cap + [0, 0, 0.008] if lead_in_mode else center)
        )
        inertia = dict(mass=".00001", pos="0 0 0", diaginertia="1e-8 1e-8 1e-8")
        ET.SubElement(slide, "inertial", **inertia)
        if lead_in_mode:
            for kind, joint_type, limit, stiffness, damping in (
                ("radial", "slide", ".003", "120", ".8"),
                ("tilt", "hinge", ".22", ".35", ".02"),
            ):
                for suffix, direction in (("x", "1 0 0"), ("y", "0 1 0")):
                    name = f"{kind}_{suffix}"
                    ET.SubElement(
                        slide,
                        "joint",
                        name=name,
                        type=joint_type,
                        axis=direction,
                        limited="true",
                        range=f"-{limit} {limit}",
                        stiffness=stiffness,
                        damping=damping,
                    )
                    slide = ET.SubElement(slide, "body", name=name + "_carrier")
                    ET.SubElement(slide, "inertial", **inertia)
        feed_limits = dict(limited="true", range="0 .008") if lead_in_mode else {}
        ET.SubElement(slide, "joint", name="feed", type="slide", axis="0 0 1", damping=".1", **feed_limits)
        nut = ET.SubElement(slide, "body", name="nut", quat=vec([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        ET.SubElement(
            nut,
            "joint",
            name="spin",
            axis="0 0 1",
            damping=".0005",
            frictionloss=str(0.003 if lead_in_mode else drag),
            solreffriction=".002 1",
            solimpfriction=".999 .9999 .0001",
        )
        ET.SubElement(nut, "inertial", mass=".06357", pos="0 0 0", diaginertia=".000008 .000008 .000012")
        ET.SubElement(
            nut,
            "geom",
            name="nut",
            type="mesh",
            mesh="nut",
            pos="0 0 -.028",
            contype="2",
            conaffinity="1",
            priority="1",
            friction=vec([grip, 0.001, 0.0001]),
            solref=".008 1",
            solimp=".97 .999 .0005",
            rgba=".83 .38 .045 1",
        )
        ET.SubElement(
            world,
            "site",
            name="bolt_cap",
            type="cylinder",
            pos=vec(cap),
            size=".006 .0001",
            rgba=".02 .95 .04 1",
        )
        ET.SubElement(nut, "site", name="index_mark", pos=".0125 0 .0081", size=".002", rgba=".03 .25 1 1")
        back = np.array([0.19, -0.17, 0.41])
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        ET.SubElement(
            world,
            "camera",
            name="survey",
            pos=".99 -.10 1.68",
            xyaxes=vec(np.r_[right, np.cross(back, right)]),
            fovy="20",
        )
        back = np.array([0.13, 0.24, 0.22])
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1], back)
        right /= np.linalg.norm(right)
        ET.SubElement(
            world,
            "camera",
            name="side",
            pos=".93 .31 1.49",
            xyaxes=vec(np.r_[right, np.cross(back, right)]),
            fovy="21",
        )
        ET.SubElement(
            world, "light", pos="1.1 -.6 2.4", dir="-.2 .4 -1", ambient=".35 .35 .35", diffuse=".7 .7 .7"
        )
        pitch = cfg["task"]["thread_pitch_m"]
        ET.SubElement(
            ET.SubElement(root, "equality"),
            "joint",
            name="thread",
            active="false" if lead_in_mode else "true",
            joint1="spin",
            joint2="feed",
            polycoef=vec([0, 2 * np.pi / pitch, 0, 0, 0]),
            solref=".004 1",
            solimp=".9999 .9999 .0001",
        )

    return build_robot(DEMOS, add)


class ScrewNutEnv:
    def __init__(
        self,
        asset_dir=None,
        *,
        lead_in_mode: bool = False,
        vision_stride: int = 3,
        depth_noise_sigma_m: float = 0.0,
    ):
        if isinstance(vision_stride, bool) or not isinstance(vision_stride, Integral) or vision_stride < 1:
            raise ValueError("vision_stride must be a positive integer")
        self.depth_noise_sigma_m = float(depth_noise_sigma_m)
        if not np.isfinite(self.depth_noise_sigma_m) or self.depth_noise_sigma_m < 0:
            raise ValueError("depth_noise_sigma_m must be finite and nonnegative")
        self.lead_in_mode = lead_in_mode
        self.vision_stride = vision_stride
        self.assets = asset_dir
        self.renderer = None

    def reset(self, seed=0, tier="T0", oracle=True) -> Obs:
        import newton as nt

        if tier not in ("T0", "T1", "T3"):
            raise ValueError("Unknown perturbation tier")
        cfg = yaml.safe_load(CONFIG.read_text())
        self.pitch = cfg["task"]["thread_pitch_m"]
        self.drag = cfg["task"]["thread_friction_Nm"]
        self.center = CENTER.copy()
        yaw, self.mu = 0.0, 1.05
        rng = np.random.default_rng(seed)
        if tier != "T0":
            self.center[:2] += rng.uniform(-0.02, 0.02, 2)
            yaw = rng.uniform(-np.pi / 6, np.pi / 6)
            self.drag *= rng.uniform(0.75, 1.25)
            self.mu *= rng.uniform(0.8, 1.2)
        self.tier, self.oracle = tier, oracle
        self._vision_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self._estimate = None
        self._cached_bolt_cap = None
        self.spin_at_engage = self.spin_eq_c0 = self.peak_jam_torque = 0.0
        self.thread_state = "unengaged" if self.lead_in_mode else "engaged"
        self.ever_cross_threaded = self.cross_thread_recovered = False
        root = scene(cfg, self.center, yaw, self.drag, self.mu, self.assets, self.lead_in_mode)
        with TemporaryDirectory() as tmp:
            xml = Path(tmp) / "scene.xml"
            ET.ElementTree(root).write(xml)
            b = nt.ModelBuilder()
            nt.solvers.SolverMuJoCo.register_custom_attributes(b)
            b.add_mjcf(str(xml), ctrl_direct=True, collapse_fixed_joints=False)
            b.approximate_meshes("convex_hull", raise_on_failure=True)
            model = b.finalize(device="cuda:0")
            # MuJoCo's OBJ reader retains only one object of each multi-object
            # Factory export. Merge the source triangles for the RGB-D model.
            import trimesh

            for key in ("nut", "bolt"):
                mesh = root.find(f"asset/mesh[@name='{key}']")
                merged = Path(tmp) / (key + ".stl")
                trimesh.load(mesh.get("file"), force="mesh", process=False).export(merged)
                mesh.set("file", str(merged))
            self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        # MJWarp 4.1 only rebuilds constraint islands when sleeping is enabled.
        # Without sleeping, exporting the initial pose's islands after contacts
        # change can index stale constraint rows during controller feedback.
        model.mujoco.flag_island.fill_(0)
        self.solver = nt.solvers.SolverMuJoCo(
            model, use_mujoco_cpu=False, use_mujoco_contacts=True, enable_multiccd=True,
            kinematic_switchable_roots=False,  # Keep only the authored thread equality.
        )
        self.sim, self.data = self.solver.mj_model, self.solver.mj_data
        self.model = model
        self.control = model.control()
        self.states = [model.state(), model.state()]
        joints = [
            name.split("/")[-1]
            for name, kind in zip(model.joint_label, model.joint_type.numpy(), strict=True)
            if kind != nt.JointType.FIXED
        ]
        expected = [self.m.joint(i).name for i in self.m.actuator_trnid[:, 0]]
        compliance = ["radial_x", "radial_y", "tilt_x", "tilt_y"] if self.lead_in_mode else []
        if joints != expected + compliance + ["feed", "spin"] or not np.array_equal(
            self.solver.mjc_actuator_to_newton_idx.numpy().ravel(), np.arange(58)
        ):
            raise ValueError("Unexpected Newton joint or actuator order")
        if not (
            self.sim.neq == 1
            and np.isclose(self.sim.eq_data[0, 1], 2 * np.pi / self.pitch)
            and np.isclose(self.sim.dof_frictionloss[-1], 0.003 if self.lead_in_mode else self.drag)
        ):
            raise ValueError("Passive M20 thread failed to compile")
        self.substep = 0
        q = model.joint_q.numpy()
        if self.lead_in_mode:
            self.sim.eq_active0[0] = self.data.eq_active[0] = 0
            self.psi_0 = 0.35 if tier == "T0" else rng.uniform(0, 2 * np.pi)
            if tier != "T0":
                q[-4:-2] = rng.uniform(-0.08, 0.08, 2)
        q[:7] = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
        q[7:29] = np.clip(PINCH_OPEN, *self.m.actuator_ctrlrange[7:29].T)
        q[29:36] = RIGHT_HOME
        q[36:58] = PINCH_OPEN
        self.states[0].joint_q.assign(q)
        nt.eval_fk(model, self.states[0].joint_q, self.states[0].joint_qd, self.states[0])
        self.adapter = Adapter(self.m, q[:58])
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q[:58]).astype("f"))
        self.tick, self.history = 0, []
        self.force = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        labels = [label.split("/")[-1] for label in model.shape_label]
        self.labels = [labels[i] for i in self.solver.mjc_geom_to_newton_shape.numpy().ravel()]
        self.nut = self.labels.index("nut")
        # The equality models thread engagement. The convex nut has no bore.
        for name in ("bolt_shank", "bolt_head"):
            bolt = self.labels.index(name)
            if (self.sim.geom_contype[bolt] & self.sim.geom_conaffinity[self.nut]) or (
                self.sim.geom_contype[self.nut] & self.sim.geom_conaffinity[bolt]
            ):
                raise ValueError(f"Compiled collision masks allow nut contact with {name}")
        self.drop_tick = None
        self.close()
        self._advance()
        return self.observe(())

    def _advance(self):
        i = self.substep % 2
        sync_parameters(self.solver, "geom_friction", "eq_data", "jnt_range",
                        "jnt_stiffness", "dof_damping", "dof_frictionloss")
        self.solver.step(self.states[i], self.states[1 - i], self.control, None, DT / SUBSTEPS)
        read_state(self.solver, self.data)
        self.substep += 1
        self.d.qpos[:] = self.states[1 - i].joint_q.numpy()
        mjcf.kinematics(self.m, self.d)

    def pads(self):
        return np.array([self.d.geom("right_" + f + "_elastomer").xpos.copy() for f in ("thumb", "index")])

    def contacts(self):
        forces = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        labels = {s: dict.fromkeys(FINGERS, "none") for s in SIDES}
        vectors = {}
        penetration = max((max(0.0, -c.dist) for c in self.data.contact), default=0.0)
        torque = self.seating_force = 0.0
        for i, c in enumerate(self.data.contact):
            wrench = np.zeros(6)
            mjcf.contact_force(self.sim, self.data, i, wrench)
            if wrench[0] <= 0.001:
                continue
            for other, partner in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                name = self.labels[other].split("_")
                if len(name) < 2 or name[0] not in SIDES or name[1] not in FINGERS:
                    continue
                side, f = name[:2]
                forces[side][f] += wrench[0]
                if partner == self.nut:
                    labels[side][f] = "object"
                    penetration = max(penetration, -c.dist)
                    signed = 1 if partner == c.geom2 else -1
                    world = c.frame.reshape(3, 3).T @ wrench[:3]
                    self.seating_force -= signed * world[2]
                    if side == "right":
                        vectors[f] = c.pos[:2] - self.center[:2]
                        torque += signed * (
                            vectors[f][0] * world[1]
                            - vectors[f][1] * world[0]
                            + c.frame.reshape(3, 3)[:, 2] @ wrench[3:]
                        )
                elif labels[side][f] != "object":
                    labels[side][f] = "other"
        opposed = "thumb" in vectors and any(
            vectors["thumb"] @ v < 0 for f, v in vectors.items() if f != "thumb"
        )
        return forces, labels, opposed, penetration, torque

    def _update_thread(self, torque, d_spin, hard):
        rx, ry, tx, ty, feed, spin = self.d.qpos[-6:]
        aligned = np.hypot(rx, ry) <= 0.0006 and np.hypot(tx, ty) <= 0.061
        phase_error = abs(remainder(spin - self.psi_0, 2 * np.pi))
        if self.thread_state == "engaged":
            if feed <= -self.pitch:
                self.sim.jnt_stiffness[-6:-2] = [480, 480, 1.4, 1.4]
                self.sim.dof_damping[-6:-2] = [1.6, 1.6, 0.04, 0.04]
        elif self.thread_state == "cross_threaded":
            self.peak_jam_torque = max(self.peak_jam_torque, abs(torque))
            if (torque > 0.10 or d_spin > 0.08) and not hard and self.seating_force < 1.5:
                self.thread_state = "unengaged"
                self.cross_thread_recovered = True
                self.sim.jnt_range[-4:-2] = [-0.22, 0.22]
                self.sim.dof_frictionloss[-1] = 0.003
        elif abs(feed) <= 0.001 and aligned and 0.3 <= self.seating_force <= 10 and phase_error <= 0.35:
            self.thread_state = "engaged"
            self.spin_at_engage = float(spin)
            self.spin_eq_c0 = float(spin - (2 * np.pi / self.pitch) * feed)
            self.sim.eq_data[0, 0] = self.spin_eq_c0
            self.sim.eq_active0[0] = self.data.eq_active[0] = 1
            self.sim.dof_frictionloss[-1] = self.drag
            self.sim.jnt_range[-2] = [-0.050, 0.008]
        elif abs(feed) <= 0.0012 and not aligned and torque < -0.08 and d_spin < 0:
            self.thread_state = "cross_threaded"
            self.ever_cross_threaded = True
            self.peak_jam_torque = max(self.peak_jam_torque, abs(torque))
            self.sim.dof_frictionloss[-1] = 0.45
            self.sim.jnt_range[-4:-2] = np.array([[tx], [ty]]) + [-0.0001, 0.0001]

    def _thread_error(self):
        if self.thread_state != "engaged":
            return 0.0
        feed, spin = self.d.qpos[-2:]
        return abs(feed - self.pitch * (spin - self.spin_eq_c0) / (2 * np.pi))

    def _fiducial(self):
        if self.oracle:
            return None
        if self.tick % self.vision_stride == 0 and (
            self._estimate is None or self._estimate["captured_tick"] != self.tick
        ):
            sight = self.localize(self._cached_bolt_cap)
            estimate = dict(valid=False, captured_tick=self.tick)
            if sight is not None:
                center = sight["center"].copy()
                if self.depth_noise_sigma_m:
                    center += self._vision_rng.normal(0, self.depth_noise_sigma_m, 3)
                if np.isfinite(center).all() and np.isfinite(sight["angle"]):
                    self._cached_bolt_cap = sight["bolt"].copy()
                    estimate.update(valid=True, center=center, angle=float(sight["angle"]))
            if self._cached_bolt_cap is not None:
                estimate["bolt"] = self._cached_bolt_cap
            self._estimate = estimate
        if self._estimate is None:
            return None
        return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self._estimate.items()}

    def observe(self, events):
        self.force, contact, opposed, pen, torque = self.contacts()
        q = self.d.qpos[:58].copy()
        pose = self.adapter.poses(q)
        err = {
            s: np.r_[
                self.adapter.goals[s][:3] - p[:3],
                (Rotation.from_quat(self.adapter.goals[s][3:]) * Rotation.from_quat(p[3:]).inv()).as_rotvec(),
            ]
            for s, p in pose.items()
        }
        feed, spin = self.d.qpos[-2:]
        if self.history:
            prev = self.history[-1]
            delta = Rotation.from_quat(pose["right"][3:]) * Rotation.from_quat(prev["quat"]).inv()
            twist = prev["twist"] + delta.as_rotvec()[2]
            slip = twist - prev["twist"] - (spin - prev["spin"])
        else:
            twist = slip = 0.0
        distance = np.linalg.norm(self.pads().mean(0) - self.d.body("nut").xpos)
        self.history.append(
            dict(
                tick=self.tick,
                spin=spin,
                feed=feed,
                twist=twist,
                slip=slip,
                quat=pose["right"][3:],
                opposed=opposed,
                touch="object" in contact["right"].values(),
                distance=distance,
                pen=pen,
                torque=torque,
                peak_opposed_torque=abs(torque) if opposed else 0.0,
                error=self._thread_error(),
                hard=any(map(is_hard_safety_event, events)),
                force=sum(self.force["right"].values()),
            )
        )
        if self.lead_in_mode:
            self.history[-1].update(
                thread_state=self.thread_state,
                ever_cross_threaded=self.ever_cross_threaded,
                cross_thread_recovered=self.cross_thread_recovered,
                peak_jam_torque=self.peak_jam_torque,
                engaged_advance=max(0.0, self.spin_at_engage - spin)
                if self.thread_state == "engaged"
                else 0.0,
            )
        return ScrewNutObs(
            self.tick * DT,
            self.tick,
            q,
            self.data.qvel[:58].copy(),
            self.adapter.applied_ctrl.copy(),
            pose,
            err,
            self.force,
            contact,
            events,
            dict(center=self.d.body("nut").xpos.copy(), angle=float(spin)) if self.oracle else None,
            self._fiducial(),
        )

    def step(self, action: Action) -> Obs:
        q = self.d.qpos[:58]
        _, events = self.adapter.command(action, q, self.force)
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q).astype("f"))
        if self.tier == "T3" and self.drop_tick is None and len(self.history) >= 7:
            window = self.history[-7:]
            if (
                all(r["opposed"] for r in window)
                and window[0]["twist"] - window[-1]["twist"] > 0.09
                and window[0]["spin"] - window[-1]["spin"] > 0.07
            ):
                self.drop_tick = self.tick
        drop = self.drop_tick is not None and self.tick - self.drop_tick < 28
        self.sim.geom_friction[self.nut, 0] = 0.002 if drop else self.mu
        max_pen = max_err = max_torque = 0.0
        hard = any(map(is_hard_safety_event, events + self.adapter.bias_events))
        for _ in range(SUBSTEPS):
            previous_spin = self.d.qpos[-1]
            self._advance()
            _, _, opposed, penetration, torque = self.contacts()
            if self.lead_in_mode:
                self._update_thread(torque, self.d.qpos[-1] - previous_spin, hard)
            max_pen = max(max_pen, penetration)
            if opposed:
                max_torque = max(max_torque, abs(torque))
            max_err = max(max_err, self._thread_error())
        self.tick += 1
        obs = self.observe(events + self.adapter.bias_events)
        self.history[-1].update(pen=max_pen, error=max_err, peak_opposed_torque=max_torque)
        return obs

    def trace(self) -> dict[str, np.ndarray]:
        return {k: np.asarray([r[k] for r in self.history]) for k in self.history[0]}

    def judge(self) -> Verdict:
        t = self.trace()
        verdict = evaluate(t)
        if self.tier == "T3":
            recovered = False
            first = self.drop_tick
            if first is not None:
                for i in range(first + 5, min(len(t["spin"]), first + 29)):
                    if abs(sum(t["slip"][i - 4 : i + 1])) > 0.06 and all(t["touch"][i - 4 : i + 1]):
                        clear = np.flatnonzero(~t["touch"][i:] & (t["distance"][i:] > 0.020))
                        if len(clear) and t["opposed"][i + clear[0] :].any():
                            recovered = True
                            break
            verdict.metrics["stages"]["slip_recovery"] = recovered
            if not recovered and verdict.passed:
                return Verdict(False, self.tick, "slip_recovery", verdict.metrics)
        return verdict

    def render(self, camera="survey", depth=False):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m, 360, 480)
        opt = mj.MjvOption()
        opt.geomgroup[3] = 1
        self.renderer.update_scene(self.d, camera=camera, scene_option=opt)
        if depth:
            self.renderer.enable_depth_rendering()
        try:
            return self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()

    def localize(self, bolt=None):
        """Backproject paired paint marks with their known separation in metres."""
        from scipy.ndimage import label, find_objects

        for camera in ("survey", "side"):
            rgb = self.render(camera).astype(float)
            depth = self.render(camera, depth=True)
            cam = self.d.camera(camera)
            focal = len(rgb) / 2 / np.tan(np.deg2rad(self.m.camera(camera).fovy[0]) / 2)

            def points(mask):
                labels, _ = label(mask)
                for ident, patch in enumerate(find_objects(labels), 1):
                    y, x = np.where(labels[patch] == ident)
                    if not 5 <= len(x) <= 2000:
                        continue
                    y += patch[0].start
                    x += patch[1].start
                    z = depth[y, x]
                    local = np.c_[
                        (x + 0.5 - rgb.shape[1] / 2) * z / focal, (len(rgb) / 2 - y - 0.5) * z / focal, -z
                    ]
                    yield np.median(local @ cam.xmat.reshape(3, 3).T + cam.xpos, axis=0)

            r, g, b = rgb.transpose(2, 0, 1)
            caps = list(points((g > 2 * r) & (g > 2 * b) & (g > 60))) if bolt is None else [bolt]
            marks = list(points((b > 2.5 * r) & (b > 1.8 * g) & (b > 60)))
            for cap in caps:
                for mark in marks:
                    delta = mark - cap
                    if 0.010 < np.linalg.norm(delta[:2]) < 0.015 and (
                        (-0.043 < delta[2] < 0.027) if self.lead_in_mode else (-0.003 < delta[2] < 0.006)
                    ):
                        return dict(
                            center=np.r_[cap[:2], mark[2] - 0.009],
                            bolt=cap,
                            angle=np.arctan2(delta[1], delta[0]),
                        )
        return None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def evaluate(t):
    """Count ordered, distinct contact strokes and a final released hold."""
    names = (
        "approach_nut",
        "grasp_contact",
        "turn_stroke",
        "release_clear",
        "rewrist_regrasp",
        "total_advance",
    )
    stages = dict.fromkeys(names, False)
    stroke_events = []
    strokes = 0
    phase = "approach"
    for i, angle in enumerate(t["spin"]):
        if phase == "approach" and t["distance"][i] < 0.015:
            stages["approach_nut"] = True
            phase = "grasp"
        if phase == "grasp" and t["opposed"][i]:
            stages["grasp_contact"] = True
            grasp_tick = i
            start = angle
            phase = "turn"
        elif phase == "turn":
            if not t["opposed"][i]:
                phase = "grasp"
            elif start - angle >= np.deg2rad(25):
                stages["turn_stroke"] = True
                stroke_events.append(dict(grasp_tick=grasp_tick, turn_tick=i))
                strokes += 1
                phase = "release"
        elif phase == "release" and not t["touch"][i] and t["distance"][i] > 0.020:
            stages["release_clear"] = True
            stroke_events[-1]["release_tick"] = i
            lift_angle, wrist = angle, t["twist"][i]
            phase = "return"
        elif (
            phase == "return"
            and t["opposed"][i]
            and t["twist"][i] - wrist > 0.30
            and abs(angle - lift_angle) < 0.10
        ):
            stroke_events[-1]["regrasp_tick"] = i
            stages["rewrist_regrasp"] = True
            grasp_tick = i
            start = angle
            phase = "turn"
    stable = len(t["spin"]) >= 12 and not any(t["touch"][-12:]) and np.ptp(t["spin"][-12:]) < 0.01
    advance = t["engaged_advance"][-1] if "engaged_advance" in t else t["spin"][0] - t["spin"][-1]
    stages["total_advance"] = bool(
        strokes >= 2
        and advance >= np.pi
        and stable
        and t["distance"][-1] > 0.020
        and stages["rewrist_regrasp"]
    )
    bad = (
        t["hard"]
        | (t["pen"] > 0.003)
        | (t["error"] >= 0.00005)
        | ~np.isfinite(t["spin"] + t["error"] + t["pen"] + t["twist"])
    )
    failure = "physics_or_safety" if bad.any() else next((s for s in names if not stages[s]), None)
    first_failure = int(np.flatnonzero(bad)[0]) if bad.any() else (len(bad) - 1 if failure else None)
    metrics = {}
    if "thread_state" in t:
        metrics.update(
            thread_state=str(t["thread_state"][-1]),
            ever_cross_threaded=bool(t["ever_cross_threaded"][-1]),
            cross_thread_recovered=bool(t["cross_thread_recovered"][-1]),
            engaged_advance=float(advance),
        )
        if t["peak_jam_torque"][-1] > 0.80:
            damage_tick = int(np.flatnonzero(t["peak_jam_torque"] > 0.80)[0])
            if first_failure is None or damage_tick <= first_failure:
                failure, first_failure = "thread_strip_damage", damage_tick
        elif t["thread_state"][-1] == "cross_threaded" and not bad.any():
            failure = "cross_threaded_jam"
            first_failure = len(bad) - 1
    return Verdict(
        failure is None,
        first_failure,
        failure,
        dict(
            **metrics,
            stages=stages,
            strokes=strokes,
            stroke_events=stroke_events,
            advance_deg=float(np.rad2deg(advance)),
            max_thread_error_mm=float(max(t["error"]) * 1000),
        ),
    )
