"""Observation/action boundary for the native two-way courier bag simulation."""

from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
import copy
from importlib.metadata import version
from inspect import getfile
from io import BytesIO
import warnings
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import yaml

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.dynamic_dual_sharpa import Adapter, JointHand, GROUPS, FORCE_LIMIT_N
from .env import BAG_PROFILES, CourierBagEnv, transform_workpiece_points
from .tools.physics_anim import active_physics_env_vars
from .metrics import check_unloaded
from .peel_kinematics import patch_masks, patch_scene


COURIER_TIERS = ("T0", "T1", "T1_pose", "T2_flat_overhang", "T3_slip", "T2_tabletop")
DEPRECATED_TIER_ALIASES = {"T2_flat": "T2_flat_overhang"}


def _canonical_tier(tier):
    if tier == "T3":
        return "T3_slip"
    if tier in DEPRECATED_TIER_ALIASES:
        canonical = DEPRECATED_TIER_ALIASES[tier]
        warnings.warn(f"{tier} is deprecated; use {canonical}", DeprecationWarning, stacklevel=3)
        return canonical
    if tier not in COURIER_TIERS:
        raise ValueError(f"Unsupported tier {tier!r}")
    return tier


def material_scale(seed, tier):
    tier = _canonical_tier(tier)
    return float(np.random.default_rng(seed).uniform(0.85, 1.15)) if tier in ("T1", "T1_pose") else 1.0


def pose_perturbation(seed, tier):
    """Deterministic workpiece XY (±2 cm) and yaw (±4 deg) perturbation for T1_pose."""
    tier = _canonical_tier(tier)
    if tier != "T1_pose":
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
    return (
        float(rng.uniform(-0.02, 0.02)),
        float(rng.uniform(-0.02, 0.02)),
        float(rng.uniform(-4.0, 4.0)),
    )


_THUMB_PRELOAD_GEOMS = frozenset(("right_thumb_elastomer", "right_thumb_DP", "right_thumb_PP"))
_INDEX_PRELOAD_GEOMS = frozenset(("right_index_elastomer", "right_index_DP", "right_index_MP"))
_ELASTOMER_PINCH_PAIR = frozenset(("right_thumb_elastomer", "right_index_elastomer"))
_ELASTOMER_PAD_COMPRESS_LIMIT_M = 0.0012


def _grasp_pad_pair(pair):
    """Allow opposing jaw overtravel from the virtual preload target q_ref - tau / kp."""
    a, b = pair
    return (a in _THUMB_PRELOAD_GEOMS and b in _INDEX_PRELOAD_GEOMS) or (
        b in _THUMB_PRELOAD_GEOMS and a in _INDEX_PRELOAD_GEOMS
    )


def _resolve_workpiece_pose(setting, seed, tier):
    if setting is None:
        return pose_perturbation(seed, tier)
    if isinstance(setting, bool):
        if not setting or tier not in ("T1", "T1_pose"):
            return (0.0, 0.0, 0.0)
        return pose_perturbation(seed, "T1_pose")
    workpiece_pose = tuple(float(v) for v in setting)
    if len(workpiece_pose) != 3:
        raise ValueError("pose_perturbation tuple must be (dx_m, dy_m, yaw_deg)")
    return workpiece_pose


def _preroll_source_paths(solver_type) -> tuple[Path, ...]:
    courier = Path(__file__).resolve().parent
    demos = courier.parents[1]
    adapter = Path(getfile(Adapter))
    sources = (
        *(courier / name for name in (
            "coap_env.py", "env.py", "bag.py", "strip_contact.py", "metrics.py", "choreography.py",
            "peel_kinematics.py", "export_replay.py", "geometry_audit.py", "tools/physics_anim.py",
            "tools/previz_contact.py", "tools/previz.py", "tools/previz_robot.py", "tools/keyframes.py",
            "tools/animate.py",
        )),
        demos / "laboratory/trash_bag/mesh.py",
        *(adapter.parents[1] / "backend/custom/thin_film_vbd" / name for name in (
            "membrane.py", "bindings.py", "self_exclude.py", "adaptive.py",
        )),
        demos / "food/wax_apple_cut/dual_sharpa.py",
        adapter.parent / "workcell/kinematics.py",
        adapter.parent / "workcell/motion.py",
        adapter,
        Path(getfile(solver_type)),
    )
    return tuple(dict.fromkeys(path.resolve() for path in sources))


def _preroll_key(env, animation_bytes, placement_bytes):
    robot = np.empty(mj.mj_sizeModel(env.robot), dtype=np.uint8)
    mj.mj_saveModel(env.robot, buffer=robot)
    identity = (
        env.cfg, active_physics_env_vars(), env.spec.iterations, env.spec.bending_damping_s, env.hand_friction_scale,
        env.bag_profile, env.tabletop_flush,
        env.workpiece_pose,
        str(env.device),
        tuple(version(name) for name in ("mujoco", "newton", "warp-lang")),
        sha256(robot).hexdigest(),
        sha256(env.open_q.tobytes()).hexdigest(),
        sha256(animation_bytes).hexdigest(),
        sha256(placement_bytes).hexdigest() if placement_bytes is not None else None,
        [sha256(path.read_bytes()).hexdigest() for path in _preroll_source_paths(type(env.sim.solver))],
    )
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _restore_preroll(env, snapshot):
    spec, sim = env.spec, env.sim
    rows = json.loads(str(snapshot["trace"]))
    check_unloaded(rows, spec.preroll_frames, spec.substeps)
    count = spec.preroll_frames * spec.substeps
    # The Warp clock adds a float32 timestep at every substep.
    elapsed = np.full(count + 1, sim.substep_dt, dtype=np.float32)
    elapsed[0] = sim.t0
    clock = snapshot["clock"]
    step_count = snapshot["step_count"]
    rigid = snapshot["rigid"]
    state = mj.mjtState.mjSTATE_INTEGRATION
    if (
        clock.shape != (1,)
        or clock[0] != np.add.accumulate(elapsed)[-1]
        or step_count.shape != (1,)
        or step_count[0] != count
        or rigid.shape != (mj.mj_stateSize(env.robot, state),)
        or not np.isfinite(rigid).all()
        or not np.isclose(rigid[0], spec.preroll_frames / spec.fps, rtol=0, atol=1e-8)
    ):
        raise ValueError("Invalid pristine snapshot timing or rigid state")

    opening = env.set_pristine_placement(snapshot["x"], snapshot["v"])
    history = snapshot["kappa"]
    if (
        history.shape != opening.shape
        or not np.isfinite(history).all()
        or np.any(history < 0)
        or np.any(history + 1e-7 < opening)
        or np.max(history) >= 0.5 * sim.d0
        or not np.isclose(np.max(history) / sim.d0, rows[-1]["ratio"], rtol=1e-6, atol=0)
    ):
        raise ValueError("Invalid pristine snapshot cohesive history")
    for name in ("clock", "step_count", "kappa"):
        getattr(sim, name).assign(snapshot[name])
    mj.mj_setState(env.robot, env.data, rigid, state)
    mjcf.kinematics(env.robot, env.data)
    env.trace.extend(rows)
    env.tick = len(rows)


@dataclass(frozen=True)
class CourierMotorAction:
    """Joint-space Interface B with explicit elbow branch and native hand commands."""

    arms: dict
    hands: dict

    def targets(self, rig):
        sides = {"left", "right"}
        if set(self.arms) != sides or set(self.hands) != sides:
            raise ValueError("Courier actions require two arms and two hands")
        q = np.empty_like(rig.open_q)
        for side in sides:
            arm = np.asarray(self.arms[side], dtype=float)
            if arm.shape != (7,) or not isinstance(self.hands[side], JointHand):
                raise ValueError("Expected seven arm joints and a JointHand per side")
            q[rig.arm[side]] = arm
            q[rig.hand[side]] = self.hands[side].q_target
        return q


@dataclass
class StepObservation:
    tick: int
    t: float
    q: np.ndarray
    dq: np.ndarray
    tcp_pose: dict
    left_force: float
    vertical_force: float | None
    strip_pad_peak: tuple | None
    bilateral: bool | None
    broken: int | None
    ties: int | None
    ratio: float | None
    finite: bool
    safety_events: tuple
    oracle: dict | None
    calibration: object
    housing: str | None
    early_stop: bool
    pad_force_n: dict = field(default_factory=dict)
    wrist_wrench: dict = field(default_factory=dict)
    rgbd_estimate: dict | None = None


@dataclass
class _SlipDisturbance:
    trigger_broken: int
    duration: int
    start: int | None = None
    end: int | None = None
    dropped: bool = False
    reacquired: bool = False
    lost_ticks: int = 0
    recovery_attempts: int = 0
    jaws_opened: bool = False

    @classmethod
    def for_seed(cls, seed):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3]))
        return cls(int(rng.integers(4, 9)), int(rng.integers(26, 35)))

    def before_frame(self, native):
        tick = native.tick - native.spec.preroll_frames
        prev = native.trace[-1]
        if tick == self.end:
            native.set_right_hand_friction_scale(1.0)
        if self.start is None and prev["first_pinch_step"] is not None:
            broken = prev["broken"]
            if broken < len(native.sim.tie_springs) and (broken >= self.trigger_broken or tick >= 215):
                native.set_right_hand_friction_scale(0.01)
                self.start, self.end = tick, tick + self.duration

    def after_frame(self, native, row):
        if self.start is None or row["broken"] >= len(native.sim.tie_springs):
            return
        if row["first_pinch_step"] is not None:
            self.reacquired |= self.dropped
            self.lost_ticks = 0
            self.jaws_opened = False
        else:
            self.lost_ticks += 1
            if self.lost_ticks >= 3:
                self.dropped = True
                self.reacquired = False
                if not self.jaws_opened:
                    a, b = native.geoms[native.pads]
                    gap = mj.mj_geomDistance(native.robot, native.data, a, b, 0.05, None)
                    if gap >= 0.008:
                        self.recovery_attempts += 1
                        self.jaws_opened = True


class CourierBagCoapEnv:
    courier_progress = True

    def __init__(
        self,
        *,
        placement=None,
        flat_placement=None,
        tabletop_placement=None,
        cache_dir=None,
        use_preroll_cache=False,
        early_stop=False,
        device="cuda:0",
        record=None,
        bag_profile="nominal",
        pose_perturbation=None,
        iterations=None,
        bending_damping_s=None,
        hand_friction_scale=None,
        finger_force_limit_n=15.0,
        left_press_force_limit_n=25.0,
        obs_delay_ticks=0,
        obs_noise_std=None,
        obs_noise_seed=None,
        perception_fn=None,
    ):
        if bag_profile not in BAG_PROFILES:
            raise ValueError(f"Unsupported bag_profile {bag_profile!r}; expected one of {sorted(BAG_PROFILES)}")
        self.placement = Path(placement) if placement else None
        self.tabletop_placement = Path(tabletop_placement) if tabletop_placement else None
        self.tier = None
        self._slip = None
        self.flat_placement = Path(flat_placement) if flat_placement else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if use_preroll_cache and self.cache_dir is None:
            raise ValueError("Caching requires an explicit cache_dir")
        self.use_preroll_cache = use_preroll_cache
        self.early_stop = early_stop
        self.device = device
        self.record = record
        self.bag_profile = bag_profile
        self.pose_perturbation = pose_perturbation
        self.iterations = iterations
        self.bending_damping_s = bending_damping_s
        self.hand_friction_scale = hand_friction_scale
        for limit in (finger_force_limit_n, left_press_force_limit_n):
            if limit is not None and (not np.isfinite(limit) or limit <= 0):
                raise ValueError("Force limits must be finite and positive")
        if type(obs_delay_ticks) is not int or obs_delay_ticks < 0:
            raise ValueError("obs_delay_ticks must be a nonnegative integer")
        self.finger_force_limit_n = finger_force_limit_n
        self.left_press_force_limit_n = left_press_force_limit_n
        self.perception_fn = perception_fn
        self.obs_noise_std = obs_noise_std
        for std in (obs_noise_std.values() if isinstance(obs_noise_std, dict) else [obs_noise_std]):
            if std is not None and (not np.isfinite(std) or std < 0):
                raise ValueError("Observation noise must be finite and nonnegative")
        self.obs_noise_seed = obs_noise_seed
        self._sensor_history = deque(maxlen=obs_delay_ticks + 1)
        self._strip_history = deque(maxlen=12)

    def reset(self, seed, tier="T0", oracle=True):
        root = Path(__file__).resolve().parents[3]
        tier = _canonical_tier(tier)
        self._rng = np.random.default_rng(self.obs_noise_seed if self.obs_noise_seed is not None else seed)
        self._sensor_history.clear()
        self._strip_history.clear()
        self.peak_finger_force_n = self.peak_left_press_force_n = 0.0
        placement = self.flat_placement if tier == "T2_flat_overhang" else self.placement
        if tier == "T2_tabletop":
            placement = self.tabletop_placement or self.flat_placement
        self._slip = _SlipDisturbance.for_seed(seed) if tier == "T3_slip" else None
        if tier == "T2_flat_overhang" and placement is None:
            raise ValueError("T2_flat_overhang requires an explicit flat_placement")
        cfg = yaml.safe_load((root / "configs/courier_bag.yaml").read_text())
        scale = material_scale(seed, tier)
        cfg["contact"]["friction"] *= scale
        strength = material_scale(np.random.SeedSequence([seed, 1]), tier)
        workpiece_pose = _resolve_workpiece_pose(self.pose_perturbation, seed, tier)
        animation_bytes = (root / cfg["shot"]["anim"]).read_bytes()
        with np.load(BytesIO(animation_bytes), allow_pickle=False) as anim:
            self.native = e = CourierBagEnv(
                cfg,
                anim,
                root / "demos",
                self.device,
                tie_strength_scale=strength,
                iterations=self.iterations,
                bending_damping_s=self.bending_damping_s,
                hand_friction_scale=scale if self.hand_friction_scale is None else self.hand_friction_scale,
                tabletop_flush=tier == "T2_tabletop",
                bag_profile=self.bag_profile,
                workpiece_pose=workpiece_pose,
            )
        self._hand_geoms = {}
        for geom in e.geoms:
            body = e.robot.body(e.robot.geom_bodyid[geom]).name
            name = e.robot.geom(int(geom)).name or body
            side = body.split("_")[0]
            finger = next((f for f in GROUPS if name.startswith(f"{side}_{f}_")
                           or body.startswith(f"{side}_{f}_")), None)
            self._hand_geoms[int(geom)] = (side, finger)
        self.oracle_enabled = oracle
        self.terminal = False
        self.failure = None
        self.failure_tick = None
        self.cache_hit = False
        from .geometry_audit import FrameAudit

        self.audit = (
            FrameAudit(e.robot, e.sim.tris_local) if not (self.early_stop or self.use_preroll_cache) else None
        )
        self.events = ()
        self.previous_target = e.open_q.copy()
        self.ik = Adapter(e.robot, e.open_q)
        placement_bytes = None
        if placement:
            placement_bytes = placement.read_bytes()
            with np.load(BytesIO(placement_bytes), allow_pickle=False) as initial:
                pos = initial["position"]
                vel = initial["velocity"]
                dx, dy, yaw_deg = workpiece_pose
                if dx or dy or yaw_deg:
                    yaw_rad = float(np.radians(yaw_deg))
                    pos = transform_workpiece_points(pos, dx, dy, yaw_rad, rotate_only=False)
                    vel = transform_workpiece_points(vel, dx, dy, yaw_rad, rotate_only=True)
                e.set_pristine_placement(pos, vel)
        cache = None
        if self.use_preroll_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache = self.cache_dir / (_preroll_key(e, animation_bytes, placement_bytes) + ".npz")
        if cache and cache.exists():
            with np.load(cache, allow_pickle=False) as snapshot:
                _restore_preroll(e, snapshot)
                self.cache_hit = True
        else:
            self.record_frame()
            for _ in range(e.spec.preroll_frames):
                e.step(e.open_q, preroll=True)
                self.record_frame()
            check_unloaded(e.trace, e.spec.preroll_frames, e.spec.substeps)
            if np.any(e.sim.damage.numpy() != 0) or np.any(e.last_load):
                raise ValueError("Settled state has cohesive damage or a hand reaction")
            if cache:
                state = mj.mjtState.mjSTATE_INTEGRATION
                rigid = np.empty(mj.mj_stateSize(e.robot, state))
                mj.mj_getState(e.robot, e.data, rigid, state)
                with NamedTemporaryFile(dir=self.cache_dir, suffix=".npz", delete=False) as tmp:
                    np.savez(
                        tmp,
                        trace=json.dumps(e.trace),
                        x=e.sim.positions(),
                        v=e.sim.state[0].particle_qd.numpy(),
                        rigid=rigid,
                        **{n: getattr(e.sim, n).numpy() for n in ("clock", "step_count", "kappa")},
                    )
                Path(tmp.name).replace(cache)
        self.patch, self.base, self.strip = patch_masks(e.sim.pattern)
        self.calibration = SimpleNamespace(
            robot=copy.copy(e.robot),
            open_q=e.open_q.copy(),
            reference=e.commands[68].copy(),
            arm=copy.deepcopy(e.arm),
            hand=copy.deepcopy(e.hand),
            geoms=e.geoms.copy(),
        )
        self.tier = tier
        self.pinched = False
        self.previous_strip = e.sim.film()[self.strip]
        normal = patch_scene(e.sim.film(), self.patch, self.base, self.strip)["normal"]
        if tier in ("T0", "T3_slip") and abs(normal[2]) > 0.65:
            raise ValueError(f"{tier} did not settle upright: measured normal {normal.tolist()}")
        if tier in ("T2_flat_overhang", "T2_tabletop") and abs(normal[2]) <= 0.65:
            raise ValueError(f"{tier} did not settle flat: measured normal {normal.tolist()}")
        if tier == "T2_tabletop":
            gap = float(e.sim.film()[self.patch, 2].mean()) - e.spec.stand_box[0][4]
            if not 0.0 <= gap <= 0.0035:
                raise ValueError(f"Tabletop tab settled {gap:.6f} m above the platen")
        return self.observe()

    def record_frame(self):
        e = self.native
        if self.audit and (not e.trace or e.trace[-1]["finite"]):
            self.audit.observe(e.tick, e.data.qpos, e.sim.film())
        if self.record:
            self.record(e)

    def _contact_sensors(self, poses):
        """World-axis wrist wrenches about each TCP, and per-digit contact loads in N."""
        e = self.native
        wrench = {side: np.zeros(6) for side in ("left", "right")}
        pads = {side: dict.fromkeys(GROUPS, 0.0) for side in wrench}
        for geom, load in zip(e.geoms, e.last_load):
            side, finger = self._hand_geoms[geom]
            wrench[side] += load  # Film moments are about the world origin.
            if finger:
                pads[side][finger] += float(np.linalg.norm(load[:3]))
        local = np.zeros(6)
        for index, contact in enumerate(e.data.contact):
            if not any(g in self._hand_geoms for g in contact.geom):
                continue
            mjcf.contact_force(e.robot, e.data, index, local)
            force, torque = local.reshape(2, 3) @ contact.frame.reshape(3, 3)
            for geom, sign in zip(contact.geom, (-1, 1)):
                if geom in self._hand_geoms:
                    side, finger = self._hand_geoms[geom]
                    wrench[side][:3] += sign * force
                    wrench[side][3:] += sign * (torque + np.cross(contact.pos, force))
                    if finger:
                        pads[side][finger] += float(np.linalg.norm(force))
        for side, pose in poses.items():
            wrench[side][3:] -= np.cross(pose[:3], wrench[side][:3])
        return pads, wrench

    def _sensor_sample(self, tick, channels):
        if not self._sensor_history or self._sensor_history[-1][0] != tick:
            channels = copy.deepcopy(channels)
            channels["rgbd_estimate"] = copy.deepcopy(self.perception_fn(self)) if self.perception_fn else None
            for key, value in channels.items():
                std = self.obs_noise_std
                if isinstance(std, dict):
                    std = std.get(key)
                if std and value is not None:
                    channels[key] = self._add_noise(value, std)
                    if key == "tcp_pose":
                        for pose in channels[key].values():
                            pose[3:] /= np.linalg.norm(pose[3:])
            self._sensor_history.append((tick, channels))
        return copy.deepcopy(self._sensor_history[0][1])

    def _add_noise(self, value, std):
        if isinstance(value, dict):
            return {k: self._add_noise(v, std) for k, v in value.items()}
        if isinstance(value, (float, np.floating, np.ndarray)) and np.issubdtype(np.asarray(value).dtype, np.number):
            return value + self._rng.normal(0, std, np.shape(value))
        return value

    def courier_diagnostics(self):
        return self._last_courier_diagnostics.copy()

    def observe(self):
        e = self.native
        r = e.trace[-1]
        scene = None
        housing = None
        tcp_pose = {}
        self.approach_clear = False
        loads = np.linalg.norm(e.strip_load.numpy(), axis=1)
        if r["finite"]:
            film = e.sim.film()
            if self.oracle_enabled:
                scene = patch_scene(film, self.patch, self.base, self.strip)
            tcp_pose = self.ik.poses(e.data.qpos)
            housing = next(
                (e.robot.geom(g).name for k, g in enumerate(e.geoms)
                 if e.right[k] and k not in e.pads and loads[k] > 0.1),
                None,
            )
            centers = e.data.geom_xpos[e.geoms[e.pads]]
            # Keep the ground-truth approach check on the evaluator side.
            distances = np.linalg.norm(centers[:, None] - film[self.patch], axis=2).min(axis=1)
            self.approach_clear = bool(max(distances) < 0.030 and not housing)
        pads, wrench = self._contact_sensors(tcp_pose)
        self._right_wrench_z = float(wrench["right"][2])
        self._pad_force_n = pads
        self._left_force = float(np.linalg.norm(wrench["left"][:3]))
        self.peak_left_press_force_n = max(self.peak_left_press_force_n, self._left_force)
        self.peak_finger_force_n = max(self.peak_finger_force_n, *(max(v.values()) for v in pads.values()))
        tick = e.tick - e.spec.preroll_frames
        bilateral = r["first_pinch_step"] is not None
        ties = len(e.sim.tie_springs)
        self._last_courier_diagnostics = dict(tick=tick, left_force=r["left_force"], bilateral=bilateral,
                                              broken=r["broken"], ties=ties, housing=housing,
                                              approach_clear=self.approach_clear)
        oracle = self.oracle_enabled
        sensors = self._sensor_sample(tick, dict(q=e.data.qpos, dq=e.data.qvel, tcp_pose=tcp_pose,
                                      left_force=r["left_force"] if oracle else self._left_force,
                                      pad_force_n=pads, wrist_wrench=wrench))
        return StepObservation(
            tick=tick, t=e.data.time, **sensors, finite=r["finite"], safety_events=self.events,
            vertical_force=float(e.last_load[~e.right, 2].sum()) if oracle else None,
            strip_pad_peak=tuple(r["strip_pad_peak"]) if oracle else None,
            bilateral=bilateral if oracle else None, broken=r["broken"] if oracle else None,
            ties=ties if oracle else None, ratio=r["ratio"] if oracle else None, oracle=scene,
            calibration=self.calibration, housing=housing if oracle else None, early_stop=self.early_stop,
        )

    def _tabletop_index_load(self):
        return max(self._pad_force_n["right"]["index"], self._right_wrench_z)

    def _tabletop_preload(self, measured, pair):
        return (self.tier == "T2_tabletop" and not measured and "right_index_elastomer" in pair
                and ("support_0" in pair or "support_1" in pair) and self._tabletop_index_load() < 8.0)

    def _apply_force_limits(self, safe, lo, hi):
        e = self.native
        events = list(self.events)
        if self.finger_force_limit_n is not None:
            # The adapter only uses its force argument as a threshold gate.
            gates = {s: {f: FORCE_LIMIT_N if n >= self.finger_force_limit_n else 0.0
                         for f, n in fingers.items()} for s, fingers in self._pad_force_n.items()}
            self.ik._apply_force_veto(safe, e.data.qpos, gates, lo, hi, lo, hi, events)
        if self.left_press_force_limit_n is not None and self._left_force >= self.left_press_force_limit_n:
            measured_z = self.ik.poses(e.data.qpos)["left"][2]
            if self.ik.poses(safe)["left"][2] < measured_z:
                ids = e.arm["left"]
                safe[ids] = np.clip(e.data.qpos[ids], lo[ids], hi[ids])
                events.append("left.press_force_cap")
        if self.tier == "T2_tabletop" and self._tabletop_index_load() >= 8.0:
            measured_z = self.ik.poses(e.data.qpos)["right"][2]
            pad_z = self.ik.data.geom("right_index_elastomer").xpos[2]
            target_z = self.ik.poses(safe)["right"][2]
            pad_lowered = self.ik.data.geom("right_index_elastomer").xpos[2] < pad_z
            if target_z < measured_z or pad_lowered:
                ids = e.arm["right"]
                safe[ids] = np.clip(e.data.qpos[ids], lo[ids], hi[ids])
                if pad_lowered:
                    finger = self.ik.hand["right"][GROUPS["index"]]
                    safe[finger] = np.clip(e.data.qpos[finger], lo[finger], hi[finger])
                events.append("right.tabletop_index_force_cap")
        self.events = tuple(events)

    def step(self, target):
        if self.terminal:
            raise RuntimeError("Episode already stopped")
        e = self.native
        q = target.targets(e)
        if q.shape != e.open_q.shape or not np.isfinite(q).all():
            raise ValueError("Expected a finite full dual-arm motor command")
        lo, hi = e.robot.jnt_range.T
        if np.any(q < lo - 1e-8) or np.any(q > hi + 1e-8):
            raise ValueError("Command outside joint limits")
        # Limit servo target slew on both arms and hands (rad/s).
        max_step = 3.0 / e.spec.fps
        safe = self.previous_target + np.clip(q - self.previous_target, -max_step, max_step)
        self.events = ("slew_limited",) if np.any(abs(q - self.previous_target) > max_step) else ()
        self._apply_force_limits(safe, lo, hi)
        poses = self.ik.poses(safe)
        # Contact preload can intentionally put equilibrium targets beyond a contact
        # surface. Check the measured articulated contacts before advancing either arm.
        mjcf.kinematics(e.robot, self.ik.data)
        for measured, data in ((True, e.data), (False, self.ik.data)):
            for contact in data.contact:
                if contact.dist >= -e.spec.hand_margin_m:
                    continue
                pair = tuple(
                    e.robot.geom(int(g)).name or e.robot.body(e.robot.geom_bodyid[g]).name
                    for g in contact.geom
                )
                # Compliant silicone fingertip pads deform up to ~1.2 mm when pinching a 90 um
                # film or catching a slip; rigid housings, links, and supports keep hand_margin_m.
                if (
                    measured
                    and frozenset(pair) == _ELASTOMER_PINCH_PAIR
                    and contact.dist >= -_ELASTOMER_PAD_COMPRESS_LIMIT_M
                ):
                    continue
                # A finite-stiffness motor needs overtravel on the pressing fingers
                # and closing jaws. Only waive target overlap for these contacts.
                preload = any(n == "support_1" for n in pair) and any(
                    n.startswith(("left_middle_", "left_index_", "left_ring_", "left_pinky_")) for n in pair
                )
                grasp = _grasp_pad_pair(pair)
                if measured or not (preload or grasp or self._tabletop_preload(measured, pair)):
                    source = "measured" if measured else "target"
                    if self.failure is None:
                        self.failure = f"{source}_rigid_contact:{pair[0]}/{pair[1]}:{contact.dist:.6g}m"
                    break
        for side, pose in poses.items():
            if not np.all(([-0.85, -1.25, 0.0] <= pose[:3]) & (pose[:3] <= [1.1, 1.25, 2.1])):
                self.failure = self.failure or f"{side}_workspace"
        if self.failure:
            if self.failure_tick is None:
                self.failure_tick = e.tick - e.spec.preroll_frames
            self.events += (self.failure,)
            if self.early_stop:
                self.terminal = True
                return self.observe()
            # Keep recording the uncut acceptance horizon with a compliant hold.
            safe = np.clip(e.data.qpos, lo, hi)

        self.previous_strip = e.sim.film()[self.strip]
        self._strip_history.append(self.previous_strip)
        if self._slip:
            self._slip.before_frame(e)
        row = e.step(safe)
        if self._slip:
            self._slip.after_frame(e, row)
        self.previous_target = safe
        self.record_frame()
        obs = self.observe()
        diag = self.courier_diagnostics()
        self.pinched |= diag["bilateral"]
        if self.early_stop and not self.pinched:
            if diag["housing"] or obs.tick >= (210 if self.tier == "T2_tabletop" else 162):
                self.failure = "housing:" + diag["housing"] if diag["housing"] else "pinch_deadline"
                self.failure_tick = obs.tick
        self.terminal = bool((self.early_stop and self.failure) or obs.tick >= e.scripted_frames)
        return obs

    def judge(self):
        e = self.native
        metrics = e.judge()
        x = e.sim.film()[self.strip]
        velocity = (x - self.previous_strip) * e.spec.fps
        speed = float(np.sqrt(np.mean(np.sum(velocity**2, axis=1))))
        xmin, xmax, ymin, ymax = e.spec.table_box
        cleared = bool(
            np.all((x[:, 0] >= xmin) & (x[:, 0] <= xmax) & (x[:, 1] >= ymin) & (x[:, 1] <= ymax))
            and x[:, 2].min() >= -0.001
            and np.mean(x[:, 2] < 0.01) > 0.1
            and max(e.trace[-1]["strip_pad_peak"]) < 0.1
        )
        resting = cleared and speed < 0.02
        speed_12 = speed
        if self._strip_history:
            delta = np.diff([*self._strip_history, x], axis=0) * e.spec.fps
            speed_12 = float(np.sqrt(np.mean(np.sum(delta**2, axis=2))))
        dx, dy, yaw_deg = e.workpiece_pose
        metrics.update(
            bench_release=resting,
            strip_cleared_worktop=cleared,
            strip_rms_speed_12f_m_s=speed_12,
            tier_canonical=self.tier,
            physics_env_vars=active_physics_env_vars(),
            iterations=e.spec.iterations,
            bending_damping_s=e.spec.bending_damping_s,
            hand_friction_scale=e.hand_friction_scale,
            hand_film_mu_eff=e.hand_film_mu_eff,
            peak_finger_force_n=self.peak_finger_force_n,
            peak_left_press_force_n=self.peak_left_press_force_n,
            strip_rms_speed_m_s=speed,
            cache_hit=self.cache_hit,
            friction=e.spec.friction,
            tie_peak_n=e.spec.tie_peak_n,
            tie_energy_j=e.spec.tie_energy_j,
            bag_profile=e.bag_profile,
            workpiece_pose_dx_m=dx,
            workpiece_pose_dy_m=dy,
            workpiece_pose_yaw_deg=yaw_deg,
        )
        if self.failure is not None:
            tick = self.failure_tick
            row = e.trace[tick + e.spec.preroll_frames - 1]
            metrics["failure_witness"] = dict(
                reason=self.failure,
                shot_tick=tick,
                recorded_frame=tick + e.spec.preroll_frames,
                left_force_n=row["left_force"],
                strip_pad_peak_n=row["strip_pad_peak"],
                bilateral=row["first_pinch_step"] is not None,
                broken=row["broken"],
            )
        final_tick = e.tick - e.spec.preroll_frames
        failure, failure_tick = self.failure, self.failure_tick
        geometry_ok = True
        if self.audit:
            metrics["geometry"] = self.audit.summary()
            geometry_ok = (
                not self.audit.events and self.audit.frames == 1 + e.spec.preroll_frames + e.scripted_frames
            )
            if not geometry_ok:
                geometry_tick = (self.audit.events[0]["frame"] - e.spec.preroll_frames
                                 if self.audit.events else final_tick)
                if failure_tick is None or geometry_tick < failure_tick:
                    failure, failure_tick = "geometry_audit", geometry_tick
        tear_passed = metrics.pop("passed")
        slip = self._slip
        injected = slip is not None and slip.start is not None
        dropped = bool(slip and slip.dropped)
        reacquired = bool(slip and slip.reacquired)
        if self.tier == "T3_slip" and not injected:
            failure = failure or "t3_disturbance_not_triggered"
        elif dropped and not reacquired:
            failure = failure or "unrecovered_slip"
        metrics.update(
            slip_disturbance_injected=injected,
            slip_disturbance_start_tick=slip.start if slip else None,
            slip_disturbance_end_tick=slip.end if slip else None,
            slip_disturbance_window=(slip.start, slip.end) if injected else None,
            slip_detected_drop=dropped,
            slip_contact_lost=dropped,
            slip_reacquired=reacquired,
            slip_recovered=bool(reacquired and tear_passed),
            recovery_attempts=slip.recovery_attempts if slip else 0,
        )
        passed = bool(tear_passed and resting and failure is None)
        metrics["primary_task_passed"] = bool(tear_passed and cleared and failure is None)
        metrics["tear_passed"] = tear_passed
        metrics["acceptance_passed"] = passed and self.audit is not None
        return SimpleNamespace(
            passed=passed,
            metrics=metrics,
            failed_predicate=None if passed else failure or "tear_or_release",
            first_failure_tick=None if passed else (final_tick if failure_tick is None else failure_tick),
        )
