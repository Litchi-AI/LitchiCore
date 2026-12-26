"""Rigid wax-apple placement on a fixed table with an open five-piece tray."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.newton_mjcf import contact_forces
from litchisim.engine.robot.dynamic_dual_sharpa import (
    Action,
    Adapter,
    DT,
    FINGERS,
    FORCE_LIMIT_N,
    Obs,
    PINCH_OPEN,
    SIDES,
    Verdict,
    build_robot,
    is_hard_safety_event,
    vec,
)

DEMOS = Path(__file__).resolve().parents[2]
TABLE_Z = 1.2505
START = np.array([0.80, 0.09, TABLE_Z + 0.0195])
# Nominal pre-grasp seed for the right arm at the shared worktable.
RIGHT_HOME = [-0.78812, -0.99130, -1.72470, -2.04539, -1.52139, 1.87889, 1.57985]
TRAY = START[:2] + [0, -0.18]
FLOOR_Z = TABLE_Z + 0.006
TRAY_MIN = np.r_[TRAY - 0.07, FLOOR_Z]
TRAY_MAX = np.r_[TRAY + 0.07, FLOOR_Z + 0.04]
SUBSTEPS = 10
PHYSICS_DT = DT / SUBSTEPS
DWELL_TICKS = 12
PEN_LIMIT = 0.003
LIFT_CLEARANCE_M = 0.008
FREEFALL_SUBSTEPS = 3
T3_WINDOW_SUBSTEPS = 48


def update_drop_state(
    *,
    com_z: float,
    rest_z: float,
    inside: bool,
    fruit_hand: bool,
    fruit_table: bool,
    fruit_tray: bool,
    lifted: bool,
    dropped: bool,
    unsupported_outside_substeps: int,
) -> tuple[bool, bool, int, bool]:
    """Advance lift and drop state across one physics substep.

    Detects low-height drops (>= 8 mm lift off table), loss-of-grasp free-fall
    outside the tray (>= 3 unsupported substeps), and falling below the table.
    """
    lifted = (
        lifted
        or (not fruit_table and not fruit_tray and com_z - rest_z >= LIFT_CLEARANCE_M - 1e-9)
        or (com_z - rest_z >= 0.015 - 1e-9)
    )
    if lifted and not inside and not fruit_hand and not fruit_table and not fruit_tray:
        unsupported_outside_substeps += 1
    else:
        unsupported_outside_substeps = 0
    drop = False
    if not dropped and not inside and (
        (lifted and (fruit_table or com_z < rest_z + 0.005))
        or (lifted and unsupported_outside_substeps >= FREEFALL_SUBSTEPS)
        or com_z < TABLE_Z
    ):
        dropped = drop = True
    return lifted, dropped, unsupported_outside_substeps, drop


def perturbation(seed, tier):
    if tier not in ("T0", "T1", "T3"):
        raise ValueError(f"Unknown tier {tier}")
    rng = np.random.default_rng(seed)
    xy, yaw, mass, mu = np.zeros(2), 0.0, 0.06, 0.8
    if tier == "T1":
        xy = rng.uniform(-0.05, 0.05, 2)
        yaw = rng.uniform(-5, 5)
        mass *= rng.uniform(0.8, 1.2)
        mu *= rng.uniform(0.8, 1.2)
    return xy, yaw, mass, mu, (int(rng.integers(90, 115)) * SUBSTEPS if tier == "T3" else None)


def evaluate(trace, tier: str | None = None):
    """Evaluate recorded physics samples; each row represents one completed tick."""
    ticks = trace["tick"]
    if not len(ticks):
        reason = "t3_disturbance_not_triggered" if tier == "T3" else "outside_container"
        return Verdict(False, 0, reason, {"t3_disturbance_applied": False})
    com = trace["com_substeps"]
    speed = trace["speed_substeps"]
    spin = trace["spin_substeps"]
    hand_contact = trace["hand_contact_substeps"]
    tray_contact = trace["tray_contact_substeps"]
    inside = np.all((com >= TRAY_MIN) & (com <= TRAY_MAX), axis=-1)
    settled = np.all(inside & (speed < 0.02) & (spin < 0.2) & (~hand_contact) & tray_contact, axis=1)
    finite = (
        trace["finite"]
        & np.all(np.isfinite(com), axis=(1, 2))
        & np.all(np.isfinite(speed) & np.isfinite(spin), axis=1)
        & np.isfinite(trace["penetration"])
        & np.isfinite(trace["peak_force"])
    )
    failures = []
    for name, mask in (
        ("nonfinite", ~finite),
        ("penetration", trace["penetration"] >= PEN_LIMIT),
        ("finger_force", trace["peak_force"] > FORCE_LIMIT_N),
        ("drop", trace["drop"]),
    ):
        bad = np.flatnonzero(mask)
        if len(bad):
            failures.append((int(ticks[bad[0]]), name))
    if trace["unsafe"][-1]:
        recovered = np.flatnonzero(~trace["unsafe"])
        start = int(recovered[-1] + 1) if len(recovered) else 0
        failures.append((int(ticks[start]), "unrecovered_safety"))
    t3_triggered = bool(np.any(trace["t3_triggered"])) if "t3_triggered" in trace else False
    if tier == "T3" and not t3_triggered:
        failures.append((int(ticks[-1]), "t3_disturbance_not_triggered"))
    dwell = 0
    for ok in settled[::-1]:
        if not ok:
            break
        dwell += 1
    if not inside[-1, -1]:
        failures.append((int(ticks[-1]), "outside_container"))
    elif dwell < DWELL_TICKS:
        failures.append((int(ticks[-1]), "settle_dwell"))
    metrics = dict(
        dwell_ticks=dwell,
        drops=int(trace["drop"].sum()),
        nonfinite_ticks=int((~finite).sum()),
        peak_force_n=float(np.max(trace["peak_force"])),
        max_penetration_m=float(np.max(trace["penetration"])),
        unrecovered_safety_failures=int(bool(trace["unsafe"][-1])),
        final_com_m=com[-1, -1].tolist(),
        inside=bool(inside[-1, -1]),
        released_final=bool(not hand_contact[-1, -1]),
        tray_supported_final=bool(tray_contact[-1, -1]),
        t3_disturbance_applied=t3_triggered,
    )
    tick, reason = min(failures, key=lambda item: item[0]) if failures else (None, None)
    return Verdict(not failures, tick, reason, metrics)


def build_scene_root(demos: Path, hull: Path, *, xy, yaw: float, mass: float, mu: float):
    """Build the pick-and-place MJCF root with unmasked contact friction priorities.

    Priority hierarchy (Newton/MuJoCo contact_params):
    - finger geoms: priority 2, sliding friction scaled by mu / 0.8 (T1) and 0.25x (T3)
    - fruit: priority 1, sliding friction = mu (governs fruit <-> table/tray)
    - table/tray: priority 0
    """
    mu_scale = mu / 0.8

    def scene(root):
        world = root.find("worldbody")

        def box(name, center, size, color):
            ET.SubElement(
                world, "geom", type="box", name=name, pos=vec(center), size=vec(size), rgba=color
            )

        for geom in world.iter("geom"):
            gname = geom.get("name", "")
            if any(gname.startswith(f"{s}_{f}_") for s in SIDES for f in FINGERS):
                geom.set("priority", "2")
                parts = [float(x) for x in geom.get("friction", "0.8 0.003 0.0001").split()]
                parts[0] *= mu_scale
                geom.set("friction", vec(parts))

        # The carrier base and the table feet share the same floor datum (z=0).
        box("platform", [0.34, 0, -0.02], [0.83, 0.70, 0.02], ".32 .34 .36 1")
        leg_half_height = (TABLE_Z - 0.03) / 2
        for i in (-1, 1):
            for j in (-1, 1):
                box(f"table_leg_{i}_{j}", [START[0] + i * 0.15, j * 0.19, leg_half_height],
                    [0.025, 0.025, leg_half_height], ".32 .39 .40 1")
        box(
            "table",
            [*((START[:2] + TRAY) / 2), TABLE_Z - 0.015],
            [0.18, 0.22, 0.015],
            ".44 .31 .21 1",
        )
        box("tray_floor", [*TRAY, FLOOR_Z - 0.003], [0.076, 0.076, 0.003], ".25 .55 .52 1")
        for i in (0, 1):
            for sign in (-1, 1):
                center = np.r_[TRAY, FLOOR_Z + 0.02]
                center[i] += sign * 0.073
                half = np.array([0.076, 0.076, 0.02])
                half[i] = 0.003
                box(f"wall_{i}_{sign}", center, half, ".21 .46 .43 1")
        ET.SubElement(root.find("asset"), "mesh", name="apple_hull", file=str(hull))
        quat = Rotation.from_euler("z", yaw - 65.0, degrees=True) * Rotation.from_quat(
            [0.41052188, -0.25558962, 0.48944082, -0.72566756]
        )
        body = ET.SubElement(
            world,
            "body",
            name="apple",
            pos=vec(START + np.r_[xy, 0]),
            quat=vec(quat.as_quat(scalar_first=True)),
        )
        ET.SubElement(body, "freejoint", name="fruit_free")
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh="apple_hull",
            name="fruit",
            mass=str(mass),
            rgba=".77 .09 .1 1",
            priority="1",
            friction=vec([mu, 0.005, 0.0001]),
        )

    return build_robot(demos, scene)


class WaxApplePickPlaceEnv:
    def __init__(self, tier="T0", device="cuda:0", temp_dir=None):
        self.tier = tier
        self.active_tier = tier
        self.device = device
        self.temp_dir = temp_dir
        self.renderer = None

    def reset(self, seed: int = 0, tier: Literal["T0", "T1", "T3"] | None = None, oracle: bool = True) -> Obs:
        import newton as nt
        import warp as wp
        import trimesh

        self.close()
        tier = self.tier if tier is None else tier
        self.active_tier = tier
        xy, yaw, mass, mu, self.disturb = perturbation(seed, tier)
        self.oracle = oracle
        with TemporaryDirectory(dir=self.temp_dir) as scratch:
            scratch_dir = Path(scratch).resolve()
            hull = scratch_dir / "apple.stl"
            trimesh.load_scene(DEMOS.parent / "data/runtime/wax_apple_cut/wax_apple.glb").to_geometry().convex_hull.export(
                hull
            )
            xml = scratch_dir / "scene.xml"
            ET.ElementTree(build_scene_root(DEMOS, hull, xy=xy, yaw=yaw, mass=mass, mu=mu)).write(xml)
            self.m = mj.MjModel.from_xml_path(str(xml))
            self.d = mj.MjData(self.m)
            builder = nt.ModelBuilder()
            builder.add_mjcf(
                str(xml), ctrl_direct=True, parse_visuals=False, collapse_fixed_joints=True, parse_sites=False
            )
            builder.approximate_meshes("convex_hull", raise_on_failure=True)
            self.model = builder.finalize(device=self.device)
        self.solver = nt.solvers.SolverMuJoCo(
            self.model, use_mujoco_contacts=False, nconmax=256, njmax=1024, iterations=15, ls_iterations=30
        )
        self.pipe = nt.CollisionPipeline(self.model, broad_phase="sap", rigid_contact_max=256)
        self.contacts = self.pipe.contacts()
        self.state, self.other = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.sim = self.solver.mjw_data
        self.forces = wp.zeros(256, dtype=wp.spatial_vector, device=self.device)
        self.force_ids = wp.array(np.arange(256), dtype=wp.int32, device=self.device)
        labels = [s.split("/")[-1] for s in self.model.shape_label]
        self.labels = [labels[i] for i in self.solver.mjc_geom_to_newton_shape.numpy().ravel()]
        self.geom_finger = [
            next(((s, f) for s in SIDES for f in FINGERS if name.startswith(f"{s}_{f}_")), None)
            for name in self.labels
        ]
        self.robot_geoms = {
            i for i, name in enumerate(self.labels) if name.startswith(("left_", "right_"))
        }
        self.geom_mu = self.solver.mjw_model.geom_friction
        self.original_mu = self.geom_mu.numpy()
        self.hand_geoms = np.array([i for i, label in enumerate(self.geom_finger) if label])
        joints = [s.split("/")[-1] for s in self.model.joint_label]
        names = [self.m.joint(i).name for i in self.m.actuator_trnid[:, 0]]
        if joints != names + ["fruit_free"] or not np.array_equal(
            self.solver.mjc_actuator_to_newton_idx.numpy().ravel(), np.arange(58)
        ):
            raise ValueError("Unexpected Newton robot or free joint layout")
        q = self.model.joint_q.numpy()
        q[:7] = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]
        q[29:36] = RIGHT_HOME
        q[36:58] = PINCH_OPEN
        self.adapter = Adapter(self.m, q[:58])
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q[:58]).astype(np.float32))
        self.state.joint_q.assign(q)
        nt.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.graphs = []
        # Warm up all kernels, then capture ping-pong buffers in both directions.
        with wp.ScopedDevice(self.device):
            for _ in range(2):
                self._physics()
            for _ in range(2):
                with wp.ScopedCapture() as cap:
                    self._physics()
                self.graphs.append(cap.graph)
        self.tick = 0
        self.history = []
        self.lifted = False
        self.dropped = False
        self.unsupported_outside_substeps = 0
        self.t3_triggered = False
        # Settle the freely resting fruit and initialize the contact sensor.
        for i in range(60):
            wp.capture_launch(self.graphs[i % 2])
        self._sync(self.state.joint_q.numpy())
        self.rest_z = self.d.body("apple").xipos[2]
        self.force = self._finger_dict(0.0)
        self.contact = self._finger_dict("unknown")
        return self._obs(self.adapter.bias_events)

    @staticmethod
    def _finger_dict(value):
        return {s: dict.fromkeys(FINGERS, value) for s in SIDES}

    @staticmethod
    def _copy_finger_dict(mapping):
        return {s: dict(mapping[s]) for s in SIDES}

    def _physics(self):
        self.pipe.collide(self.state, self.contacts)
        self.solver.step(self.state, self.other, self.control, self.contacts, PHYSICS_DT)
        contact_forces(self.solver, self.force_ids, False, self.forces)
        self.state, self.other = self.other, self.state

    def _sync(self, q):
        self.d.qpos[:61] = q[:61]
        self.d.qpos[61:] = q[[64, 61, 62, 63]]
        mj.mj_kinematics(self.m, self.d)

    def placement_diagnostics(self):
        """Measured scene geometry for the evaluator, independent of policy observations."""
        # The host mirror is current at reset and after each physics substep.
        return dict(object_pose=self.d.qpos[[58, 59, 60, 62, 63, 64, 61]],
                    container_min=TRAY_MIN.copy(), container_max=TRAY_MAX.copy())

    def _obs(self, events):
        q = self.state.joint_q.numpy()
        q_robot = q[:58].copy()
        dq_robot = self.state.joint_qd.numpy()[:58].copy()
        force_snapshot = self._copy_finger_dict(self.force)
        contact_snapshot = self._copy_finger_dict(self.contact)
        if not np.isfinite(q_robot).all():
            return Obs(
                self.tick * DT,
                self.tick,
                q_robot,
                dq_robot,
                self.adapter.applied_ctrl.copy(),
                {s: np.full(7, np.nan) for s in SIDES},
                {s: np.full(6, np.nan) for s in SIDES},
                force_snapshot,
                contact_snapshot,
                events,
                None,
            )
        pose = self.adapter.poses(q_robot)
        err = {
            s: np.r_[
                self.adapter.goals[s][:3] - p[:3],
                (Rotation.from_quat(self.adapter.goals[s][3:]) * Rotation.from_quat(p[3:]).inv()).as_rotvec(),
            ]
            for s, p in pose.items()
        }
        oracle = self.placement_diagnostics() if self.oracle else None
        return Obs(
            self.tick * DT,
            self.tick,
            q_robot,
            dq_robot,
            self.adapter.applied_ctrl.copy(),
            pose,
            err,
            force_snapshot,
            contact_snapshot,
            events,
            oracle,
        )

    def step(self, action: Action) -> Obs:
        import warp as wp

        q_now = self.state.joint_q.numpy()[:58]
        _, events = self.adapter.command(action, q_now, self.force)
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q_now).astype(np.float32))
        events += self.adapter.bias_events
        self.force = self._finger_dict(0.0)
        self.contact = self._finger_dict("none")
        peak = penetration = 0.0
        worst_pair = ("", "")
        peaks = np.zeros((2, 5))
        finite = True
        positions = np.empty((SUBSTEPS, 3))
        speeds, spins = np.empty(SUBSTEPS), np.empty(SUBSTEPS)
        hand_contacts = np.zeros(SUBSTEPS, dtype=bool)
        tray_contacts = np.zeros(SUBSTEPS, dtype=bool)
        drop = False
        for i in range(SUBSTEPS):
            nstep = self.tick * SUBSTEPS + i
            if self.disturb is not None and nstep in (self.disturb, self.disturb + T3_WINDOW_SUBSTEPS):
                mu = self.original_mu.copy()
                if nstep == self.disturb:
                    mu[..., self.hand_geoms, 0] *= 0.25
                else:
                    self.t3_triggered = True
                self.geom_mu.assign(mu)
            wp.capture_launch(self.graphs[i % 2])
            state = self.other if i % 2 == 0 else self.state
            q, v = state.joint_q.numpy(), state.joint_qd.numpy()
            self._sync(q)
            com = self.d.body("apple").xipos.copy()
            inside = bool(np.all((com >= TRAY_MIN) & (com <= TRAY_MAX)))
            # Newton free joint velocities are world-frame COM linear/angular velocities.
            speed, spin = np.linalg.norm(v[-6:-3]), np.linalg.norm(v[-3:])
            positions[i], speeds[i], spins[i] = com, speed, spin
            n = int(self.sim.nacon.numpy()[0])
            dist = self.sim.contact.dist.numpy()[:n]
            fn = self.forces.numpy()[:n, 0]
            finite &= np.isfinite(np.r_[q, v, self.sim.actuator_force.numpy().ravel(), dist, fn]).all()
            pairs = self.sim.contact.geom.numpy()[:n]
            if n and -dist.min() > penetration:
                penetration = -float(dist.min())
                worst_pair = tuple(self.labels[j] for j in pairs[dist.argmin()])
            instant = self._finger_dict(0.0)
            fruit_hand = fruit_tray = fruit_table = False
            for (a, b), d_ab, force in zip(pairs, dist, fn, strict=True):
                if self.labels[a] == "fruit" or self.labels[b] == "fruit":
                    other_idx = b if self.labels[a] == "fruit" else a
                    other_lbl = self.labels[other_idx]
                    if other_idx in self.robot_geoms and (force > 0 or d_ab <= 0.0):
                        fruit_hand = True
                    elif other_lbl == "tray_floor" and force > 0:
                        fruit_tray = True
                    elif other_lbl == "table" and force > 0:
                        fruit_table = True
                for fingertip, other in ((a, b), (b, a)):
                    finger = self.geom_finger[fingertip]
                    if finger and force > 0:
                        s, f = finger
                        instant[s][f] += float(force)
                        if self.labels[other] == "fruit":
                            self.contact[s][f] = "object"
                        elif self.contact[s][f] == "none":
                            self.contact[s][f] = "other"
            hand_contacts[i] = fruit_hand
            tray_contacts[i] = fruit_tray
            self.lifted, self.dropped, self.unsupported_outside_substeps, step_drop = update_drop_state(
                com_z=float(com[2]),
                rest_z=float(self.rest_z),
                inside=inside,
                fruit_hand=fruit_hand,
                fruit_table=fruit_table,
                fruit_tray=fruit_tray,
                lifted=self.lifted,
                dropped=self.dropped,
                unsupported_outside_substeps=self.unsupported_outside_substeps,
            )
            drop |= step_drop
            for s in SIDES:
                for f, val in instant[s].items():
                    self.force[s][f] += val / SUBSTEPS
                    peak = max(peak, val)
                    a, b = SIDES.index(s), FINGERS.index(f)
                    peaks[a, b] = max(peaks[a, b], val)
        self.tick += 1
        hard_events = sum(is_hard_safety_event(e) for e in events)
        self.history.append(
            dict(
                tick=self.tick,
                com=com,
                com_substeps=positions,
                speed_substeps=speeds,
                spin_substeps=spins,
                hand_contact_substeps=hand_contacts,
                tray_contact_substeps=tray_contacts,
                t3_triggered=self.t3_triggered,
                finite=finite,
                speed=speed,
                spin=spin,
                peak_force=peak,
                peak_by_finger=peaks,
                penetration=penetration,
                pair=worst_pair,
                drop=drop,
                unsafe=hard_events > 0,
                hard_events=hard_events,
                forces=np.array([list(self.force[s].values()) for s in SIDES]),
                events=len(events),
            )
        )
        return self._obs(events)

    def trace(self) -> dict[str, np.ndarray]:
        if not self.history:
            return {"tick": np.array([], dtype=int)}
        return {key: np.stack([row[key] for row in self.history]) for key in self.history[0]}

    def judge(self) -> Verdict:
        return evaluate(self.trace(), tier=self.active_tier)

    def render_rgb(self, width=640, height=480) -> np.ndarray:
        if self.renderer is None or (width, height) != (self.renderer.width, self.renderer.height):
            self.close()
            self.m.vis.global_.offwidth = max(width, self.m.vis.global_.offwidth)
            self.m.vis.global_.offheight = max(height, self.m.vis.global_.offheight)
            self.renderer = mj.Renderer(self.m, width=width, height=height)
        self.m.vis.headlight.ambient[:] = 0.5
        self.m.vis.headlight.diffuse[:] = 0.8
        self._sync(self.state.joint_q.numpy())
        mjcf.kinematics(self.m, self.d)
        cam = mj.MjvCamera()
        cam.lookat[:] = [START[0], (START[1] + TRAY[1]) / 2, TABLE_Z + 0.075]
        cam.distance, cam.azimuth, cam.elevation = 0.75, 110, -30
        opt = mj.MjvOption()
        opt.geomgroup[:] = 1
        self.renderer.update_scene(self.d, camera=cam, scene_option=opt)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
