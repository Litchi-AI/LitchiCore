"""Glue two boards: ``build(cfg) -> DemoSetup`` for the shared runner.

Board A stands edge-up in a Moxon vise. The right hand runs a PVA bead from a held bottle along its top edge. The
left thumb and index finger pinch board B by its upper edge, carry it above the bead, lower it onto the joint
and press lightly. After the vise opens, the same grasp lifts both boards through the wet joint.

* MuJoCo (``cell.py``): the shared dual FR3 + Sharpa robot, the boards, the bottle and their contacts.
* Newton implicit MPM (``glue.py``): the free glue. Board B is a dynamic collider; the glue's impulses go back to it
  as an applied wrench every MPM step.
* Reynolds squeeze film (``film.py``): the wet joint exchanges volume with MPM. The released two-body
  lift and dry control use the same upper-edge grasp (``lift.py``).

Each runner step is one video frame. ``close()`` writes ``record.npz`` (robot joints, object poses, glue particles
and film volumes per frame), ``simulation.json`` (checks and joint metrics) and ``config.yaml`` to ``output.dir``.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import yaml
from loguru import logger
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.runner import DemoSetup

from .cell import Cell, FR3_SPEED, TCP_OFFSET, Track, ease
from .diagnostics import joint_volume_metrics
from .film import Film
from .glue import Glue, GlueSpec, glue_boundaries
from .motion import PinchMotion

ROOT = Path(__file__).resolve().parents[3]


class Shot:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cell = cell = Cell(cfg)
        self.fps = float(cfg["render"]["fps"])
        self.mpm_every = int(cfg["sim"]["mpm_every"])
        self.substeps = int(round(1.0 / (self.fps * cell.dt)))
        if self.substeps % self.mpm_every:
            raise ValueError("frame substeps must be a multiple of sim.mpm_every")
        self.t = 0.0
        self.motion = PinchMotion(cfg)
        bo = cfg["scene"]["bottle"]
        self.tip_in_tcp = np.asarray(bo["palm_position"], float) + [0, bo["tip_z"], -TCP_OFFSET]
        self._preroll()
        self._plan()
        from .device_motion import Controller
        self.controller = Controller(self)
        self._glue()
        self.frames = []
        self.lift = None
        if "lift" in cfg:
            from .lift import Lift
            self.wet_lift = Lift(self.cell, self.film)
            self.dry_lift = Lift(self.cell, Film(cfg["scene"], self.spec.viscosity, self.spec.spacing))
            self.wet_lift.bind_glue(self.glue)
        self.metrics = dict(min_joint_margin=1.0, max_glue_force_N=0.0, max_penetration_mm=0.0,
                            max_nozzle_error_mm=0.0, max_finger_normal_N=0.0)

    # ------------------------------------------------------------------ held tool and start pose
    def _right_tcp(self, tip):
        """Right TCP pose that puts the nozzle tip at ``tip`` with the configured bottle tilt and roll."""
        sh = self.cfg["shot"]
        base = Rotation.from_matrix(np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))
        r = Rotation.from_euler("x", sh["tilt_deg"], degrees=True) * base
        r = r * Rotation.from_euler("y", sh["tool_roll_deg"], degrees=True)
        return np.asarray(tip) - r.apply(self.tip_in_tcp), r

    def _preroll(self):
        """Pose both arms, close the left pinch on board B and let the scene settle (grasp.preroll_s)."""
        cell, cfg = self.cell, self.cfg
        sc, sh, g = cfg["scene"], cfg["shot"], cfg["grasp"]
        q = np.zeros(cell.robot_nu)
        for side in ("left", "right"):
            q[cell.arm[side]] = cfg["robot"][side + "_arm_q"]
        q[cell.hand["right"]] = cell.hand_q("right", g["right_preset"], g["right_closure"])
        q[cell.hand["left"]] = self.motion.nominal
        a = sc["board_a"]
        top = a["center"][2] + a["size"][2] / 2
        self.start_tip = np.array([a["center"][0], sh["bead_y"][0], top + sh["nozzle_height"]])
        right = self._right_tcp(self.start_tip + [0, 0, sh["approach_height"]])
        for side, p, r in (("left", self.motion.start, self.motion.rotation), ("right", *right)):
            q[cell.arm[side]], err = cell.solve(side, p, r, q)
            if err > 0.001:
                raise ValueError(f"{side} initial IK error {err * 1000:.2f} mm")
        cell.set_q(q)
        mjcf.kinematics(cell.model, cell.data)
        cell.bind()
        nominal, closed = self.motion.nominal, self.motion.closed
        for k in range(round(g["preroll_s"] / cell.dt)):
            cell.target[cell.hand["left"]] = nominal + ease(k * cell.dt / .6) * (closed - nominal)
            cell.step()
        cell.gpu.observe(frame=True)
        self.q0 = cell.actuated_q()
        self.right_start = cell.tcp("right")
        logger.info("settled board {}, joint margin {:.3f}", cell.body_pose(cell.board)[0],
                    cell.joint_margin().min())

    # ------------------------------------------------------------------ right-arm path
    def _plan(self):
        """Approach, run the bead at constant speed, lift off and park the bottle; IK sampled at sim.ik_rate."""
        cell, sh = self.cell, self.cfg["shot"]
        T = sh["t"]
        right = Track(*self.right_start)
        right.to(T["at_start"], *self._right_tcp(self.start_tip))
        end_tip = self.start_tip.copy()
        end_tip[1] = sh["bead_y"][1]
        right.to(T["bead_end"], *self._right_tcp(end_tip), profile="cruise", ramp=sh["bead_ramp"])
        right.to(T["bead_lift"], *self._right_tcp(end_tip + [0, -0.04, 0.01]))
        right.to(T["bottle_park"], *self._right_tcp(sh["park_tip"]))
        right.to(sh["duration"])
        self.right_track = right
        ts = np.arange(0, sh["duration"] + 1e-9, 1 / float(self.cfg["sim"]["ik_rate"]))
        q = self.q0.copy()
        trajectory, errors = [], []
        for t in ts:
            if t > T["bottle_park"]:   # parked: hold
                trajectory.append(trajectory[-1].copy())
                errors.append(0.0)
                continue
            p, r = right(t)
            q[cell.arm["right"]], error = cell.solve("right", p, r, q, iters=300)
            if error > .001:
                raise ValueError(f"right tool path unreachable at {t:.3f}s")
            trajectory.append(q[cell.arm["right"]].copy())
            errors.append(error)
        self.ik_t, self.ik_q = ts, np.array(trajectory)
        self.ik_v = np.gradient(self.ik_q, ts, axis=0)
        speed = np.max(np.abs(self.ik_v) / FR3_SPEED)
        self.plan_report = dict(ik_error_mm=max(errors) * 1000, speed_ratio=float(speed))
        if speed > 1:
            k, j = np.unravel_index(np.argmax(np.abs(self.ik_v) / FR3_SPEED), self.ik_v.shape)
            raise ValueError(f"right tool path speed {speed:.3f} at {ts[k]:.3f}s joint {j + 1}")

    # ------------------------------------------------------------------ glue
    def _glue(self):
        cell, sc = self.cell, self.cfg["scene"]
        self.spec = GlueSpec(**self.cfg["glue"])
        # Keep the same MPM grid, material flags and particle history.
        # A zero inverse mass fixes the lower workpiece until release.
        lifting = "lift" in self.cfg
        statics, bodies = glue_boundaries(sc, released=lifting)
        self.board_mass = float(cell.model.body_mass[cell.board])
        self.board_inertia = np.diag(cell.model.body_inertia[cell.board])
        masses = [self.board_mass]
        inertias = [self.board_inertia]
        if lifting:
            masses = [0., self.board_mass, 0.]
            inertias = [np.zeros((3, 3)), self.board_inertia, np.zeros((3, 3))]
        self.glue = Glue(self.spec, dt=cell.dt * self.mpm_every, park=np.array([0.0, 0.0, -0.5]),
                         static_meshes=statics, body_meshes=bodies,
                         body_mass=np.array(masses), body_inertia=inertias,
                         body_com=np.zeros((len(bodies), 3)))
        # Match the original cumulative rigid-step clock exactly. Only
        # pressure is prescribed. Board and nozzle poses remain measured.
        t, kpa = zip(*self.cfg["shot"]["squeeze_kpa"], strict=True)
        limit = max(self.cfg["shot"]["duration"], self.cfg["sim"].get("duration", 0.))
        count = (int(np.ceil(limit*self.fps)) + 1) * self.substeps
        clock = np.empty(count, dtype=np.float64)
        clock[0] = 0.
        clock[1:] = np.cumsum(np.full(count - 1, cell.dt))
        self.glue.program_pressure(1.e3 * np.interp(clock[::self.mpm_every], t, kpa))
        self.last_wrench = np.zeros(6)
        self.film = Film(sc, self.spec.viscosity, self.spec.spacing, density=self.spec.density,
                         yield_stress=self.spec.yield_stress, adhesion=self.spec.wood_adhesion,
                         **self.cfg.get("wetting", {}))
        self.film_wrench = np.zeros(6)
        self.film.bind(self.glue.model.device)
        cell.film = self.film
        cell.gpu.film = self.film
        from .device_coupling import Coupling
        self.coupling = Coupling(self.cell, self.glue, self.film)

    def _couple(self):
        self.coupling.step(self.t)

    # ------------------------------------------------------------------ frames
    def step_frame(self):
        if "lift" in self.cfg and self.t >= self.cfg["shot"]["duration"]-1e-7:
            if self.lift is None:
                self.press_report = self.report()
                self.lift = self.wet_lift
                self.lift.activate(self.cell, self.coupling.data.ledger)
                self.dry_lift.activate(self.cell, self.coupling.data.ledger)
            self.lift.step_frame(1/self.fps)
            self.film.observe()
            self.dry_lift.step_frame(1/self.fps)
            self.t += 1/self.fps
            cell = self.lift.cell
            def pose(body):
                p, r = cell.body_pose(body)
                return np.r_[p, r.as_quat()]
            self.frames.append(dict(t=self.t, q=cell.actuated_q(), board=pose(cell.board),
                                    lower_board=pose(self.lift.lower), bottle=pose(cell.bottle),
                                    jaw_open=cell.data.mocap_pos[self.lift.jaw, 0],
                                    film=self.film.volume.copy(), wet_edge=self.film.edge.copy(),
                                    glue=self.glue.positions(), bridge_force_N=self.film.bridge_wrench[2]))
            return
        cell = self.cell
        self.controller.begin(self.t)
        for _ in range(self.substeps // self.mpm_every):
            self._couple()
            cell.gpu.advance_block()
            for _ in range(self.mpm_every):
                self.t += cell.dt
        readings = cell.gpu.observe(frame=True)
        self.penetration = readings[10]
        self.last_wrench = self.coupling.observe()
        self.film_wrench = cell.film_wrench.copy()
        self._observe(readings)

    def _observe(self, readings):
        self.film.observe()
        cell, m = self.cell, self.metrics
        q = cell.actuated_q()
        m["min_joint_margin"] = min(m["min_joint_margin"], float(cell.joint_margin(q).min()))
        m["max_glue_force_N"] = max(m["max_glue_force_N"], float(np.linalg.norm(self.last_wrench[:3])))
        m["max_penetration_mm"] = max(m["max_penetration_mm"], float(self.penetration) * 1.e3)
        # the contact force integrated by the rigid step, not a fresh solve after the fluid velocity correction
        finger_normal = cell.integrated_finger_normal_N
        m["max_finger_normal_N"] = max(m["max_finger_normal_N"], finger_normal)
        T = self.cfg["shot"]["t"]
        if T["at_start"] + 0.15 < self.t < T["bead_end"] - 0.15:
            pt, rt = self.right_track(self.t)
            error = float(np.linalg.norm(cell.tip()[0] - (pt + rt.apply(self.tip_in_tcp))) * 1000)
            m["max_nozzle_error_mm"] = max(m["max_nozzle_error_mm"], error)
        pb, rb = cell.body_pose(cell.board)
        po, ro = cell.body_pose(cell.bottle)
        self.frames.append(dict(t=self.t, q=q.astype(np.float32), board=np.r_[pb, rb.as_quat()].astype(np.float32),
                                bottle=np.r_[po, ro.as_quat()].astype(np.float32),
                                glue=self.glue.positions().astype(np.float32), film=self.film.volume.copy(),
                                wet_edge=self.film.edge.copy(), bridge_force_N=self.film.bridge_wrench[2],
                                finger_normal_N=finger_normal, hand_force=cell.integrated_hand_force.copy(),
                                upper_grip_normal_N=cell.integrated_upper_grip_normal_N,
                                film_force=self.film_wrench.copy(),
                                pinch_mean_N=float(readings[11]) / self.substeps,
                                hand_z_mean_N=float(readings[12]) / self.substeps,
                                film_z_mean_N=float(readings[13]) / self.substeps,
                                downward_steps=int(readings[14])))

    # ------------------------------------------------------------------ checks and output
    def complete(self) -> bool:
        return self.t >= self.cfg["shot"]["duration"] - 1e-7

    def report(self) -> dict:
        error = float(self.controller.state.numpy()[0]["peak_error"])
        self.plan_report["ik_error_mm"] = max(self.plan_report["ik_error_mm"], error * 1000.)
        if self.lift is not None:
            free = len(self.frames[-1]["glue"])*self.spec.spacing**3
            retained = self.film.volume.sum()+self.film.edge.sum()+self.film.pending.sum()
            return dict(self.press_report, lift=self.lift.report(), dry_lift=self.dry_lift.report(),
                        lift_volume_error_ml=abs(free+retained-self.glue.emitted_volume)*1e6)
        sc, T = self.cfg["scene"], self.cfg["shot"]["t"]
        a = sc["board_a"]
        top_a = a["center"][2] + a["size"][2] / 2
        x0, x1 = a["center"][0] - a["size"][0] / 2, a["center"][0] + a["size"][0] / 2
        P = self.frames[-1]["glue"]
        if not np.isfinite(P).all():
            raise RuntimeError("native MPM contains nonfinite active particle positions")
        pb = self.frames[-1]["board"]
        near = np.abs(P[:, 2] - top_a) < 0.006
        inside_a = ((P[:, 0] > x0 + 0.001) & (P[:, 0] < x1 - 0.001)
                    & (np.abs(P[:, 1] - a["center"][1]) < a["size"][1] / 2 - 0.001)
                    & (P[:, 2] < top_a - 0.001) & (P[:, 2] > a["center"][2] - a["size"][2] / 2 + 0.001))
        local_b = Rotation.from_quat(pb[3:]).inv().apply(P - pb[:3])
        inside_b = np.all(np.abs(local_b) < np.asarray(sc["board_b"]["size"]) / 2 - 0.001, axis=1)
        actual_q = np.array([f["q"] for f in self.frames])
        arm_ids = np.r_[self.cell.arm["left"], self.cell.arm["right"]]
        actual_speed = (np.abs(np.diff(actual_q[:, arm_ids], axis=0)).max(axis=0) * self.fps
                        if len(actual_q) > 1 else np.zeros(14))
        last = self.frames[-round(self.fps):]  # the final second, excluding the preceding frame
        # wet-joint geometry needs board B seated (upright) on board A: evaluate it on the final frame only
        joint = (joint_volume_metrics(P, pb, sc, self.cfg["glue"]["spacing"], film_volume=self.film.volume.sum(),
                                      source_volume=self.glue.emitted_volume, edge_volume=self.film.edge)
                 if self.complete() else {})
        r = dict(**self.plan_report, **self.metrics, **self.film.report(), **joint,
                 global_volume_error_ml=float(abs(len(P) * self.spec.spacing ** 3 + self.film.volume.sum()
                                                  + self.film.edge.sum() + self.film.pending.sum()
                                                  - self.glue.emitted_volume) * 1e6),
                 fallen_below_20mm_ml=float(np.count_nonzero(P[:, 2] < top_a-.020)*self.spec.spacing**3*1e6),
                 final_bridge_force_z_N=float(np.mean([f["bridge_force_N"] for f in last])),
                 actual_speed_ratio=max(float((actual_speed / np.tile(FR3_SPEED, 2)).max()),
                                        self.cell.peak_arm_speed_ratio),
                 # The legacy press field samples normal pinch force at frame boundaries.
                 final_press_mean_N=float(np.mean([f["finger_normal_N"] for f in last])),
                 final_pinch_normal_mean_N=float(np.mean([f["pinch_mean_N"] for f in last])),
                 final_hand_force_z_mean_N=float(np.mean([f["hand_z_mean_N"] for f in last])),
                 final_film_force_z_mean_N=float(np.mean([f["film_z_mean_N"] for f in last])),
                 downward_grip_integrated_s=self.cell.dt * sum(
                     f["downward_steps"] for f in self.frames if f["t"] > T["press"] + 1e-7),
                 final_hand_force_xyz_N=np.mean([f["hand_force"] for f in last], axis=0).tolist(),
                 final_upper_grip_contact_fraction=float(sum(f["upper_grip_normal_N"] for f in last)
                                                         / max(sum(f["finger_normal_N"] for f in last), 1e-12)),
                 downward_grip_duration_s=sum(f["upper_grip_normal_N"] > 0.8 * f["finger_normal_N"]
                                              and f["hand_force"][2] < -0.1 for f in self.frames
                                              if f["t"] >= T["press"]) / self.fps,
                 final_film_support_mean_N=float(np.mean([f["film_force"][2] for f in last])),
                 board_alignment_mm=float(np.linalg.norm(pb[:2] - np.asarray(a["center"])[:2]) * 1000),
                 glue_ml=float(self.glue.emitted_volume * 1e6), particles=int(self.glue.emitted),
                 inflow_volume_error_ml=float(abs(self.glue.requested_volume - self.glue.emitted_volume) * 1e6),
                 squeeze_out_front=int((near & (P[:, 0] > x1 + 0.0005)).sum()),
                 squeeze_out_back=int((near & (P[:, 0] < x0 - 0.0005)).sum()),
                 glue_inside_a_over_1mm=int(inside_a.sum()), glue_inside_b_over_1mm=int(inside_b.sum()),
                 board_b_bottom_above_a_mm=float((pb[2] - sc["board_b"]["size"][2] / 2 - top_a) * 1e3),
                 board_b_pose=np.round(pb, 4).tolist())
        r["wet_joint_unmet"] = _unmet_acceptance(r, self.cfg["verify"]) if self.complete() else None
        return r

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False), encoding="utf-8")
        counts = np.array([len(f["glue"]) for f in self.frames])
        lower = np.r_[self.cfg["scene"]["board_a"]["center"], 0., 0., 0., 1.]
        np.savez_compressed(
            out / "record.npz", fps=self.fps, t=np.array([f["t"] for f in self.frames]),
            q=np.stack([f["q"] for f in self.frames]), joint_names=np.array(self.cell.names),
            board=np.stack([f["board"] for f in self.frames]), bottle=np.stack([f["bottle"] for f in self.frames]),
            glue=np.concatenate([f["glue"] for f in self.frames]) if counts.sum() else np.zeros((0, 3), np.float32),
            glue_counts=counts, film=np.stack([f["film"] for f in self.frames]),
            lower_board=np.stack([f.get("lower_board", lower) for f in self.frames]),
            jaw_open=np.array([f.get("jaw_open", 0.) for f in self.frames]),
            wet_edge=np.stack([f["wet_edge"] for f in self.frames]),
            bridge_force_z_N=np.array([f["bridge_force_N"] for f in self.frames]))
        report = self.report()
        (out / "simulation.json").write_text(json.dumps(report, indent=2) + "\n")
        logger.info("record: {} frames -> {}; {}", len(self.frames), out, report)
        return report


def _unmet_acceptance(r: dict, v: dict) -> list[str]:
    """Wet-joint acceptance on the final frame: a thin joint, distributed squeeze-out on both faces and a sustained
    downward press through the upper-edge grasp."""
    unmet = []
    gap = r["joint_gap_p95_mm"]
    if gap is None or gap > v["max_joint_gap_mm"]:
        unmet.append(f"95th percentile wet gap {gap} mm")
    for key, threshold in (("side_excess_fraction", "min_side_excess_fraction"),
                           ("side_balance_fraction", "min_side_balance_fraction")):
        if r[key] < v[threshold]:
            unmet.append(f"{key} {r[key]:.3f}")
    if min(r["side_coverage_fraction"]) < v["min_side_coverage_fraction"]:
        unmet.append(f"side coverage {r['side_coverage_fraction']}")
    if r["final_upper_grip_contact_fraction"] < 0.8 or r["downward_grip_duration_s"] < 3.0:
        unmet.append(f"downward upper-edge grip for {r['downward_grip_duration_s']:.2f} s")
    if r["downward_grip_integrated_s"] < 3.0:
        unmet.append(f"integrated downward grip for {r['downward_grip_integrated_s']:.2f} s")
    return unmet


def build(cfg: dict) -> DemoSetup:
    started = time.perf_counter()
    shot = Shot(cfg)
    logger.info("built the glue-two-boards shot in {:.1f}s", time.perf_counter() - started)
    out = Path(cfg["output"]["dir"])
    if not out.is_absolute():
        out = ROOT / out

    def step(t, inputs):
        shot.step_frame()

    def close():
        shot.save(out)

    def verify():
        """Require a complete press to meet the wet-joint criteria as well as numerical checks."""
        r, v = shot.report(), cfg["verify"]
        problems = []
        if r["min_joint_margin"] < v["min_joint_margin"]:
            problems.append(f"joint margin {r['min_joint_margin']:.3f}")
        if r["max_penetration_mm"] > v["max_penetration_mm"]:
            problems.append(f"board penetration {r['max_penetration_mm']:.2f} mm")
        if r["actual_speed_ratio"] > 1.0:
            problems.append(f"arm speed ratio {r['actual_speed_ratio']:.3f}")
        if r["max_nozzle_error_mm"] > 3.0:
            problems.append(f"nozzle tracking error {r['max_nozzle_error_mm']:.2f} mm")
        if r["inflow_volume_error_ml"] > 0.003:
            problems.append(f"inflow volume error {r['inflow_volume_error_ml']:.5f} ml")
        if r["global_volume_error_ml"] > 1e-6 or r["film_balance_error_ml"] > 1e-6:
            problems.append("MPM/film volume ledger does not close")
        if r["glue_inside_a_over_1mm"]:
            problems.append(f"{r['glue_inside_a_over_1mm']} particles inside board A")
        if r["glue_inside_b_over_1mm"]:
            problems.append(f"{r['glue_inside_b_over_1mm']} particles inside board B")
        if shot.complete():
            problems.extend(r["wet_joint_unmet"])
            if r["board_alignment_mm"] > v["max_alignment_mm"]:
                problems.append(f"board alignment {r['board_alignment_mm']:.2f} mm")
            if not (r["squeeze_out_front"] + r["squeeze_out_back"] or r["wet_edge_ml"] >= shot.spec.spacing**3*1e6):
                problems.append("no resolved squeeze-out")
            if r["joint_overpacking_ratio"] > v["max_joint_overpacking_ratio"]:
                problems.append(f"wet-film overpacking {r['joint_overpacking_ratio']:.2f}")
            if r["wood_intrusion_over_50um_ml"] > 0.01 * r["glue_ml"]:
                problems.append(f"sub-grid wood intrusion {r['wood_intrusion_over_50um_ml']:.3f} ml")
        if problems:
            raise RuntimeError("verify: " + "; ".join(problems))
        if shot.lift is not None and shot.lift.time >= shot.lift.duration-1e-7:
            shot.lift.verify(shot.dry_lift, r["lift_volume_error_ml"])

    # `--duration` (sim.duration) shortens the shot. The runner floors duration/dt, so ask for half a frame more
    # to run exactly round(duration * fps) frames (17.4 s at 25 fps is 435 frames).
    lift_s = sum(cfg.get("lift", {}).get(k, 0.) for k in ("release_s", "rise_s", "hold_s"))
    frames = round(float(cfg["sim"].get("duration", cfg["shot"]["duration"]+lift_s)) * shot.fps)
    return DemoSetup(dt=1.0 / shot.fps, duration=(frames + 0.5) / shot.fps,
                     every=1, step=step, verify=verify, close=close, runtime_backend=shot)
