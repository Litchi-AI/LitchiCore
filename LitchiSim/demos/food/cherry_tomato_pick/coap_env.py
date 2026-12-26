"""Dynamic dual-FR3 + Sharpa Wave CoAP environment for cherry-tomato harvesting."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from numbers import Integral
import os
from pathlib import Path
import tempfile
from tempfile import TemporaryDirectory
from typing import Any, Literal
import xml.etree.ElementTree as ET

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.newton_mjcf import read_state, sync_parameters

if not os.environ.get("DISPLAY") and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.dynamic_dual_sharpa import (
    Action, Adapter, DT, FINGERS, FORCE_LIMIT_N, Obs, PINCH_OPEN, SIDES, Verdict,
    build_robot, is_hard_safety_event, vec,
)
from litchisim.tasks.cherry_tomato_pick.assets import cherry_tomato_all_fruit_visual_assets

from .backend import VisualMeshAsset, _AttachmentFailureState, _split_target_pedicel_visual
from .camera import _intrinsic_matrix, _look_at_quaternion
from .tableware import Tableware

DEMOS = Path(__file__).resolve().parents[2]
DELTA_XYZ = np.array([0.410, -0.025, 1.2095], dtype=float)
TABLE_Z, FLOOR_TOP_Z = 1.2505, 1.2545
DETACHABLE_FRUITS: tuple[str, ...] = ("tomato_10", "tomato_09", "tomato_02", "tomato_07")
LEFT_READY_ARM = np.array([0.71778, -0.70126, 1.41060, -1.87175, 0.95257, 1.26185, -1.71108], dtype=float)
RIGHT_READY_ARM = np.array([-0.71783, -0.70136, -1.41067, -1.87175, -0.95263, 1.26184, 1.71106], dtype=float)
NOMINAL_CLUSTER_QUAT_XYZW = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
OVERHEAD_CAM_TARGET = np.array([0.760, 0.060, 1.285], dtype=float)
PEN_LIMIT_M, BRUISE_WARN_N, BRUISE_LIMIT_N = 0.003, 8.0, 10.0
FRUIT_BRUISE_ADVISORY = "advisory.fruit_bruise_warning"
BREAK_FORCE_NOMINAL_N, EMA_TAU_S, MIN_OVERLOAD_S = 2.0, 0.030, 0.080
SETTLE_DWELL_TICKS, SETTLE_SPEED_MPS = 12, 0.05
BILATERAL_HOLD_TICKS, POST_DETACH_RETAIN_TICKS = 3, 4
T3_WINDOW_SUBSTEPS, T3_LATERAL_FORCE_N = 24, 0.8
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOVX_DEG, CAMERA_FOVY_DEG = 320, 200, 94.0, 68.0
CAMERA_K = _intrinsic_matrix(
    CAMERA_WIDTH, CAMERA_HEIGHT, np.deg2rad(CAMERA_FOVX_DEG), np.deg2rad(CAMERA_FOVY_DEG)
)
PRIVILEGED_CHERRY_TOMATO_FIELDS: tuple[str, ...] = (
    "oracle", "detached", "any_wrong_detached", "attachment_load", "attachment_force_n",
    "pedicel_tensile_n", "peak_fruit_force_n", "bruise_count", "support_engaged",
    "cluster_clearance_m", "fruit_pose", "all_fruit_poses", "stem_pose", "calyx_world", "box_bounds",
)


@dataclass(frozen=True)
class CherryTomatoObs(Obs):
    """Observation carrier for CherryTomatoCoapEnv with strict oracle gating."""

    target_fruit: str = "tomato_10"
    target_fruits: tuple[str, ...] = ("tomato_10",)
    target_box: int = 1
    target_box_one_hot: tuple[int, int, int] = (0, 1, 0)
    wrist_wrench: dict[str, np.ndarray] = field(default_factory=dict)
    rgbd_estimate: dict[str, Any] | None = None
    detached: dict[str, bool] | None = None
    any_wrong_detached: bool | None = None
    attachment_load: dict[str, float] | None = None
    attachment_force_n: dict[str, float] | None = None
    pedicel_tensile_n: dict[str, float] | None = None
    peak_fruit_force_n: dict[str, float] | None = None
    bruise_count: int | None = None
    support_engaged: bool | None = None
    cluster_clearance_m: float | None = None
    fruit_pose: np.ndarray | None = None
    all_fruit_poses: dict[str, np.ndarray] | None = None
    stem_pose: np.ndarray | None = None
    calyx_world: dict[str, np.ndarray] | None = None
    box_bounds: dict[str, Any] | None = None


@dataclass(frozen=True)
class CherryTomatoEnvConfig:
    """Immutable configuration for CherryTomatoCoapEnv."""

    delta_xyz: tuple[float, float, float] = (0.410, -0.025, 1.2095)
    substeps: int = 10
    target_fruit: str = "tomato_10"
    target_box: int = 1
    vision_stride: int = 2
    depth_noise_sigma_m: float = 0.0
    depth_dropout: float = 0.0
    obs_delay_ticks: int = 0
    force_noise_sigma_n: float = 0.0
    render_cameras: bool = False
    camera_backend: str = "mujoco"
    ovrtx_samples_per_pixel: int = 8
    ovrtx_denoiser: bool = True
    strict_bruise_gate: bool = False
    device: str = "cuda:0"
    temp_dir: str | None = None

    def __post_init__(self) -> None:
        if len(self.delta_xyz) != 3 or not np.isfinite(self.delta_xyz).all():
            raise ValueError("delta_xyz must have 3 finite coordinates")
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < mn
               for v, mn in ((self.substeps, 1), (self.vision_stride, 1), (self.obs_delay_ticks, 0), (self.ovrtx_samples_per_pixel, 1))):
            raise ValueError("substeps, vision_stride, ovrtx_samples_per_pixel must be >= 1 and obs_delay_ticks >= 0")
        if self.target_fruit not in DETACHABLE_FRUITS or self.target_box not in (0, 1, 2):
            raise ValueError("invalid target_fruit or target_box")
        if self.camera_backend not in ("mujoco", "ovrtx"):
            raise ValueError(f"camera_backend must be 'mujoco' or 'ovrtx', got {self.camera_backend!r}")
        if not self.device.startswith("cuda"):
            raise ValueError("CherryTomatoCoapEnv requires CUDA for Newton contact and weld-force evaluation")
        if any(not np.isfinite(v) or v < 0 for v in (self.depth_noise_sigma_m, self.force_noise_sigma_n)):
            raise ValueError("noise sigmas must be finite and nonnegative")
        if not np.isfinite(self.depth_dropout) or not (0.0 <= self.depth_dropout <= 1.0):
            raise ValueError("depth_dropout must lie in [0, 1]")


def _write_obj_preserve_uv(path: Path, vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, uvs: np.ndarray) -> None:
    lines = [f"v {x:.8g} {y:.8g} {z:.8g}\n" for x, y, z in np.asarray(vertices, dtype=np.float64)]
    lines.extend(f"vt {u:.8g} {1.0 - v:.8g}\n" for u, v in np.asarray(uvs, dtype=np.float64))
    lines.extend(f"vn {x:.8g} {y:.8g} {z:.8g}\n" for x, y, z in np.asarray(normals, dtype=np.float64))
    lines.extend(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n" for a, b, c in np.asarray(faces, dtype=np.int64) + 1)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(lines), encoding="ascii")
    os.replace(tmp, path)


def _export_visual_meshes(metadata: dict[str, Any], assets: dict[str, Any]) -> dict[str, Path]:
    stem_npz = Path(assets["stem"])
    key = sha256(json.dumps({"stem": str(stem_npz), "meta": metadata.get("split_obj_sha256", {}), "v": 1}, sort_keys=True).encode()).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / f"litchisim-cherry-tomato-coap-vis-{key}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    stem_obj = cache_dir / "stem_with_calyxes.obj"
    if not stem_obj.is_file():
        data = np.load(stem_npz)
        branch_part = VisualMeshAsset(
            np.asarray(data["vertices"], dtype=np.float32), np.asarray(data["faces"], dtype=np.int32),
            np.asarray(data["normals"], dtype=np.float32), np.asarray(data["uvs"], dtype=np.float32),
            np.zeros((1, 1, 3), dtype=np.uint8), Path(assets["albedo"]), "branch",
        )
        calyxes: list[VisualMeshAsset] = []
        for fname in DETACHABLE_FRUITS:
            pt = np.asarray(metadata["part_centers_relative_to_target_m"][fname]) + np.asarray(metadata["attachment_local_points_m"][fname])
            branch_part, calyx = _split_target_pedicel_visual(branch_part, pt)
            if calyx is not None:
                calyxes.append(calyx)
        verts, norms, uvs_l, faces_l, off = [], [], [], [], 0
        for part in (branch_part, *calyxes):
            verts.append(part.vertices); norms.append(part.normals); uvs_l.append(part.uvs)
            faces_l.append(part.faces + off); off += len(part.vertices)
        _write_obj_preserve_uv(stem_obj, np.concatenate(verts), np.concatenate(faces_l), np.concatenate(norms), np.concatenate(uvs_l))
    out["stem"] = stem_obj
    for fname, npz_path in assets["fruits"].items():
        fobj = cache_dir / f"{fname}.obj"
        if not fobj.is_file():
            data = np.load(npz_path)
            _write_obj_preserve_uv(fobj, data["vertices"], data["faces"], data["normals"], data["uvs"])
        out[fname] = fobj
    return out


def _fruit_radius(metadata: dict[str, Any], name: str) -> float:
    return float(0.5 * np.mean(np.asarray(metadata["fruit_extents_m"][name], dtype=float)))


def _body_pose_xyzw(data: mj.MjData, body_id: int) -> np.ndarray:
    p, q = data.xpos[body_id], data.xquat[body_id]
    return np.array([p[0], p[1], p[2], q[1], q[2], q[3], q[0]], dtype=float)


def _xyaxes(quat_xyzw: np.ndarray) -> np.ndarray:
    rot = Rotation.from_quat(quat_xyzw).as_matrix()
    return np.r_[rot[:, 0], rot[:, 1]]


def _find_mjc_id(model: mj.MjModel, obj_type: int, count: int, suffix: str) -> int:
    for idx in range(count):
        name = mj.mj_id2name(model, obj_type, idx) or ""
        if name == suffix or name.endswith(f"_{suffix}"):
            return idx
    raise KeyError(f"Could not resolve MuJoCo object with suffix {suffix!r}")


def _sample_tier(
    seed: int, tier: str, config: CherryTomatoEnvConfig,
    target_fruit: str | None, target_fruits: tuple[str, ...] | list[str] | None, target_box: int | None,
) -> dict[str, Any]:
    if tier not in ("T0", "T1", "T2", "T3"):
        raise ValueError(f"Unknown tier {tier!r}; expected one of T0, T1, T2, T3")
    rng = np.random.default_rng(seed)
    plate_xy, cluster_xy, box_xy = np.zeros(2), np.zeros(2), np.zeros(2)
    yaw_deg = roll_deg = pitch_deg = 0.0
    break_scale = fruit_mass_scale = branch_mass_scale = mu_scale = 1.0
    cam_pos_jitter, cam_rot_jitter_deg = np.zeros(3), np.zeros(3)
    depth_sigma, depth_dropout = config.depth_noise_sigma_m, config.depth_dropout
    if tier in ("T1", "T3"):
        plate_xy = rng.uniform(-0.025, 0.025, 2)
        cluster_xy, box_xy = plate_xy.copy(), rng.uniform(-0.015, 0.015, 2)
        yaw_deg, roll_deg, pitch_deg = float(rng.uniform(-12, 12)), float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))
        break_scale, fruit_mass_scale, mu_scale = float(rng.uniform(0.80, 1.20)), float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.85, 1.15))
        depth_sigma, depth_dropout = max(depth_sigma, 0.0008 if tier == "T1" else 0.0015), max(depth_dropout, 0.02 if tier == "T3" else 0.0)
    elif tier == "T2":
        plate_xy = rng.uniform(-0.040, 0.040, 2)
        cluster_xy = plate_xy + rng.uniform(-0.010, 0.010, 2)
        box_xy = rng.uniform(-0.015, 0.015, 2)
        yaw_deg, roll_deg, pitch_deg = float(rng.uniform(-28, 28)), float(rng.uniform(-6, 6)), float(rng.uniform(-6, 6))
        break_scale, fruit_mass_scale = float(rng.uniform(0.75, 1.30)), float(rng.uniform(0.80, 1.20))
        branch_mass_scale, mu_scale = float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.85, 1.15))
        cam_pos_jitter, cam_rot_jitter_deg = rng.uniform(-0.0015, 0.0015, 3), rng.uniform(-0.4, 0.4, 3)
        depth_sigma = max(depth_sigma, 0.0015)

    if target_fruits is not None:
        resolved_targets = tuple(str(f) for f in target_fruits)
        if not resolved_targets or any(f not in DETACHABLE_FRUITS for f in resolved_targets) or len(set(resolved_targets)) != len(resolved_targets):
            raise ValueError(f"target_fruits must be unique non-empty subset of {DETACHABLE_FRUITS}")
    elif target_fruit is not None:
        if target_fruit not in DETACHABLE_FRUITS: raise ValueError(f"target_fruit must be in {DETACHABLE_FRUITS}")
        resolved_targets = (target_fruit,)
    else:
        resolved_targets = (config.target_fruit,) if tier == "T0" else (DETACHABLE_FRUITS[int(seed) % len(DETACHABLE_FRUITS)],)
    if target_box is not None:
        if target_box not in (0, 1, 2): raise ValueError("target_box must be 0, 1, or 2")
        resolved_box = int(target_box)
    else:
        resolved_box = int(config.target_box) if tier == "T0" else int((int(seed) // len(DETACHABLE_FRUITS)) % 3)
    return dict(plate_xy_delta=plate_xy, cluster_xy_delta=cluster_xy, box_xy_delta=box_xy, yaw_deg=yaw_deg,
                roll_deg=roll_deg, pitch_deg=pitch_deg, break_force_n=BREAK_FORCE_NOMINAL_N * break_scale,
                fruit_mass_scale=fruit_mass_scale, branch_mass_scale=branch_mass_scale, mu_scale=mu_scale,
                cam_pos_jitter=cam_pos_jitter, cam_rot_jitter_deg=cam_rot_jitter_deg, depth_sigma=depth_sigma,
                depth_dropout=depth_dropout, target_fruits=resolved_targets, target_box=resolved_box)


def _build_scene_root(
    metadata: dict[str, Any], assets: dict[str, Any], mesh_paths: dict[str, Path],
    tableware: Tableware, params: dict[str, Any], physics_dt: float, delta_xyz: np.ndarray,
) -> ET.Element:
    mu_scale = params["mu_scale"]
    nom_rot = Rotation.from_quat(NOMINAL_CLUSTER_QUAT_XYZW)
    pert_rot = Rotation.from_euler("xyz", [params["roll_deg"], params["pitch_deg"], params["yaw_deg"]], degrees=True)
    cluster_rot = pert_rot * nom_rot
    cluster_quat_wxyz = cluster_rot.as_quat(scalar_first=True)
    # Pivot yaw/roll/pitch around the bunch geometric midpoint rather than endpoint tomato_10
    # so tilted/rotated T1-T3 bunches remain centered inside the flat inner plate floor.
    nom_branch_pos = np.array([0.37492, 0.01933, 0.08386]) + delta_xyz
    fruit_offs = [np.asarray(metadata["part_centers_relative_to_target_m"][f], dtype=float) for f in metadata["fruit_names"]]
    bunch_mid_local = np.mean(fruit_offs, axis=0)
    branch_pos = (
        nom_branch_pos
        + nom_rot.apply(bunch_mid_local)
        + np.r_[params["cluster_xy_delta"], 0.0]
        - cluster_rot.apply(bunch_mid_local)
    )
    min_fruit_z = min(
        float((branch_pos + cluster_rot.apply(np.asarray(metadata["part_centers_relative_to_target_m"][f], dtype=float)))[2])
        - _fruit_radius(metadata, f)
        for f in metadata["fruit_names"]
    )
    # Ground the lowest berry unconditionally 0.5 mm above plate_floor (eliminates unintended
    # 13-21 mm midair free-fall ballistic impact at spawn while preserving tilted T2 geometry).
    branch_pos[2] += (float(tableware.floor) + 0.0005) - min_fruit_z

    def add_scene(root: ET.Element) -> None:
        opt = root.find("option")
        opt.set("timestep", f"{physics_dt:.10f}")
        opt.attrib.update(gravity="0 0 -9.81", cone="elliptic", impratio="10", integrator="implicitfast")
        world, asset, equality = root.find("worldbody"), root.find("asset"), ET.SubElement(root, "equality")
        sub = ET.SubElement
        for geom in world.iter("geom"):
            if any(geom.get("name", "").startswith(f"{s}_{f}_") for s in SIDES for f in FINGERS):
                geom.set("priority", "2")
                parts = [float(x) for x in geom.get("friction", "0.8 0.003 0.0001").split()]
                parts[0] *= mu_scale
                geom.set("friction", vec(parts))

        sub(asset, "texture", name="tex_stem", type="2d", file=str(Path(assets["albedo"]).resolve()))
        sub(asset, "texture", name="tex_fruit", type="2d", file=str(Path(assets["fruit_albedo"]).resolve()))
        sub(asset, "material", name="mat_stem", texture="tex_stem", specular="0.15", shininess="0.2")
        sub(asset, "material", name="mat_fruit", texture="tex_fruit", specular="0.35", shininess="0.5")
        sub(asset, "mesh", name="stem_vis", file=str(mesh_paths["stem"].resolve()))
        for fname in metadata["fruit_names"]:
            sub(asset, "mesh", name=f"{fname}_vis", file=str(mesh_paths[fname].resolve()))

        def add_box(name: str, center, half, rgba: str) -> None:
            sub(world, "geom", name=name, type="box", pos=vec(center), size=vec(half), rgba=rgba)

        table_z = float(tableware.floor - tableware.wall)
        add_box("platform", [0.34, 0.0, -0.02], [0.83, 0.70, 0.02], "0.32 0.34 0.36 1")
        add_box("worktable", [0.76, 0.04, table_z - 0.015], [0.30, 0.48, 0.015], "0.48 0.31 0.18 1")
        leg_h = (table_z - 0.03) / 2.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                add_box(f"table_leg_{sx}_{sy}", [0.76 + sx * 0.24, 0.04 + sy * 0.40, leg_h], [0.025, 0.025, leg_h], "0.35 0.38 0.40 1")

        pc, pr = tableware.plate_center, float(tableware.plate_radii[0])
        sub(world, "geom", name="plate_floor", type="cylinder", pos=vec([pc[0], pc[1], tableware.floor - tableware.wall / 2.0]), size=vec([0.92 * pr, tableware.wall / 2.0]), rgba="0.91 0.93 0.90 1")
        n_rim, rim_r = 24, 0.93 * pr
        for k in range(n_rim):
            ang = 2.0 * np.pi * k / n_rim
            sub(world, "geom", name=f"plate_rim_{k:02d}", type="box", pos=vec([pc[0] + rim_r * np.cos(ang), pc[1] + rim_r * np.sin(ang), tableware.floor + tableware.plate_height / 2.0]), quat=vec(Rotation.from_euler("z", ang).as_quat(scalar_first=True)), size=vec([0.008, float(np.pi * rim_r / n_rim), tableware.plate_height / 2.0]), rgba="0.91 0.93 0.90 1")

        w, t, h, fz = tableware.width, tableware.wall, tableware.height, tableware.floor
        for idx, (bx, by) in enumerate(tableware.centers):
            add_box(f"tomato_box_{idx}_floor", [bx, by, fz - t / 2.0], [w / 2.0, w / 2.0, t / 2.0], "0.92 0.93 0.91 1")
            for sgn, tag in ((-1, "xm"), (1, "xp")):
                add_box(f"tomato_box_{idx}_{tag}", [bx + sgn * (w - t) / 2.0, by, fz + h / 2.0], [t / 2.0, w / 2.0, h / 2.0], "0.92 0.93 0.91 1")
            for sgn, tag in ((-1, "ym"), (1, "yp")):
                add_box(f"tomato_box_{idx}_{tag}", [bx, by + sgn * (w - t) / 2.0, fz + h / 2.0], [(w - 2 * t) / 2.0, t / 2.0, h / 2.0], "0.92 0.93 0.91 1")

        branch = sub(world, "body", name="branch", pos=vec(branch_pos), quat=vec(cluster_quat_wxyz))
        sub(branch, "freejoint", name="branch_free")
        sub(branch, "inertial", pos=vec(metadata["part_centers_relative_to_target_m"]["stem"]), mass=f"{0.210 * params['branch_mass_scale']:.6f}", diaginertia="8.0e-4 2.0e-4 9.0e-4")
        sub(branch, "geom", name="stem_visual", type="mesh", mesh="stem_vis", material="mat_stem", contype="0", conaffinity="0", group="1")
        sub(branch, "geom", name="branch_rachis_main", type="capsule", fromto="0.0259 -0.175 -0.0151 0.0259 -0.018 -0.0151", size="0.004", friction=vec([1.1 * mu_scale, 0.02, 0.002]), solref="0.006 1.0", group="4", rgba="0.2 0.55 0.2 1")
        for fname in metadata["fruit_names"]:
            if fname in DETACHABLE_FRUITS:
                continue
            off = np.asarray(metadata["part_centers_relative_to_target_m"][fname], dtype=float)
            sub(branch, "geom", name=f"{fname}_vis_geom", type="mesh", mesh=f"{fname}_vis", material="mat_fruit", pos=vec(off), contype="0", conaffinity="0", group="1")
            sub(branch, "geom", name=f"{fname}_col", type="sphere", pos=vec(off), size=f"{_fruit_radius(metadata, fname):.6f}", priority="1", friction=vec([1.05 * mu_scale, 0.02, 0.002]), solref="0.006 1.0", solimp="0.90 0.97 0.0015", group="4", rgba="0.80 0.12 0.08 1")

        for fname in DETACHABLE_FRUITS:
            off = np.asarray(metadata["part_centers_relative_to_target_m"][fname], dtype=float)
            calyx_local = np.asarray(metadata["attachment_local_points_m"][fname], dtype=float)
            fbody = sub(world, "body", name=fname, pos=vec(branch_pos + cluster_rot.apply(off)), quat=vec(cluster_quat_wxyz))
            sub(fbody, "freejoint", name=f"{fname}_free")
            sub(fbody, "inertial", pos="0 0 0", mass=f"{0.020 * params['fruit_mass_scale']:.6f}", diaginertia="1.5e-5 1.5e-5 1.5e-5")
            sub(fbody, "geom", name=f"{fname}_vis_geom", type="mesh", mesh=f"{fname}_vis", material="mat_fruit", contype="0", conaffinity="0", group="1")
            sub(fbody, "geom", name=f"{fname}_col", type="sphere", size=f"{_fruit_radius(metadata, fname):.6f}", priority="1", friction=vec([1.05 * mu_scale, 0.02, 0.002]), solref="0.006 1.0", solimp="0.90 0.97 0.0015", group="4", rgba="0.85 0.10 0.08 1")
            # MuJoCo <weld>: anchor is in body2 (fruit) frame; relpose[0:3] is anchor in body1 (branch) frame.
            sub(equality, "weld", name=f"pedicel_{fname}", body1="branch", body2=fname, anchor=vec(calyx_local), relpose=vec([*(off + calyx_local), 1.0, 0.0, 0.0, 0.0]), solref="0.008 1.0", solimp="0.95 0.99 0.001")

        cam_pos = (np.array([0.10, 0.0, 0.48]) + delta_xyz) + params["cam_pos_jitter"]
        q_ov = (Rotation.from_euler("xyz", params["cam_rot_jitter_deg"], degrees=True) * Rotation.from_quat(_look_at_quaternion(cam_pos, OVERHEAD_CAM_TARGET, np.array([0.0, 0.0, 1.0])))).as_quat()
        sub(world, "camera", name="overhead_435le", pos=vec(cam_pos), xyaxes=vec(_xyaxes(q_ov)), fovy=str(CAMERA_FOVY_DEG))
        # Mount each Orbbec Gemini 305 outboard on the palm/finger side of hand_C_MC
        # (left Sharpa palm faces -Y, right Sharpa palm faces +Y) with full clearance from
        # the palm/thumb housing, looking forward toward the fingertip pinch zone.
        for side in SIDES:
            y_sign = -1.0 if side == "left" else 1.0
            wrist_pos = np.array([0.040, y_sign * 0.105, 0.055], dtype=float)
            q_wrist = _look_at_quaternion(
                wrist_pos,
                np.array([0.055, y_sign * 0.025, 0.230], dtype=float),
                np.array([0.0, y_sign, 0.0], dtype=float),
            )
            palm = world.find(f'.//body[@name="{side}_hand_C_MC"]')
            sub(palm, "camera", name=f"{side}_wrist_305", pos=vec(wrist_pos), xyaxes=vec(_xyaxes(q_wrist)), fovy=str(CAMERA_FOVY_DEG))
        sub(world, "light", pos="0.85 -0.35 2.30", dir="-0.1 0.15 -1.0", ambient="0.40 0.40 0.40", diffuse="0.75 0.75 0.75")

    return build_robot(DEMOS, add_scene)


class CherryTomatoCoapEnv:
    """Bimanual cherry-tomato harvesting environment on the 58-DoF dual-FR3 + Sharpa Wave carrier."""

    cherry_tomato_progress = True

    def __init__(
        self,
        config: CherryTomatoEnvConfig | None = None,
        *,
        tier: str = "T0",
        external_rgbd_fn: Callable[..., dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        base = config or CherryTomatoEnvConfig()
        overrides = {k: v for k, v in kwargs.items() if v is not None}
        self.config = replace(base, **overrides) if overrides else base
        self._target_fruit_override = overrides.get("target_fruit")
        self._target_box_override = overrides.get("target_box")
        self.tier, self.active_tier, self.renderer, self._renderer_unavailable = tier, tier, None, False
        self._external_rgbd_fn = external_rgbd_fn
        self._m: mj.MjModel | None = None
        self._d: mj.MjData | None = None
        self.sim: mj.MjModel | None = None
        self.data: mj.MjData | None = None
        self._assets = cherry_tomato_all_fruit_visual_assets()
        self._metadata = json.loads(Path(self._assets["metadata"]).read_text(encoding="utf-8"))
        self._mesh_paths = _export_visual_meshes(self._metadata, self._assets)
        self._fruit_radii = {f: _fruit_radius(self._metadata, f) for f in DETACHABLE_FRUITS}
        self._last_diagnostics: dict[str, Any] = {}

    @property
    def m(self) -> mj.MjModel | None:
        return self._m if self._m is not None else self.sim

    @m.setter
    def m(self, value: mj.MjModel | None) -> None:
        self._m = value

    @property
    def d(self) -> mj.MjData | None:
        return self._d if self._d is not None else self.data

    @d.setter
    def d(self, value: mj.MjData | None) -> None:
        self._d = value

    def set_external_rgbd_fn(self, fn: Callable[..., dict[str, Any]] | None) -> None:
        self._external_rgbd_fn = fn

    def reset(
        self, seed: int = 0, tier: Literal["T0", "T1", "T2", "T3"] | None = None, oracle: bool = False,
        target_fruit: str | None = None, target_fruits: tuple[str, ...] | list[str] | None = None, target_box: int | None = None,
    ) -> CherryTomatoObs:
        import newton as nt

        self.close()
        self.active_tier, self.oracle, self._seed = (self.tier if tier is None else tier), bool(oracle), int(seed)
        self._noise_rng = np.random.default_rng(np.random.SeedSequence([self._seed, 17]))
        self._params = _sample_tier(
            self._seed, self.active_tier, self.config,
            self._target_fruit_override if target_fruit is None else target_fruit,
            target_fruits,
            self._target_box_override if target_box is None else target_box,
        )
        self.target_fruits, self.target_box = self._params["target_fruits"], self._params["target_box"]
        self._active_target_idx, self._completed_targets = 0, []
        delta_xyz = np.asarray(self.config.delta_xyz, dtype=float)
        self.tableware = Tableware(dict(
            plate_center_xy=(np.array([0.350, -0.075]) + delta_xyz[:2] + self._params["plate_xy_delta"]).tolist(),
            plate_radii_m=[0.140, 0.140],
            box_centers_xy=(np.array([[0.245, 0.300], [0.340, 0.300], [0.435, 0.300]]) + delta_xyz[:2] + self._params["box_xy_delta"]).tolist(),
            box_width_m=0.085, wall_thickness_m=0.004, floor_top_z_m=float(0.045 + delta_xyz[2]),
            box_height_m=0.045, plate_rim_height_m=0.014,
        ))
        self._physics_dt = DT / self.config.substeps
        root = _build_scene_root(self._metadata, self._assets, self._mesh_paths, self.tableware, self._params, self._physics_dt, delta_xyz)
        with TemporaryDirectory(dir=self.config.temp_dir) as tmp:
            xml = Path(tmp) / "scene.xml"
            ET.ElementTree(root).write(xml)
            self.m = mj.MjModel.from_xml_path(str(xml))
            self.d = mj.MjData(self.m)
            builder = nt.ModelBuilder()
            nt.solvers.SolverMuJoCo.register_custom_attributes(builder)
            builder.add_mjcf(str(xml), ctrl_direct=True, parse_visuals=False, collapse_fixed_joints=True, convert_mjc_equality_constraints=False)
            builder.approximate_meshes("convex_hull", raise_on_failure=True)
            self.model = builder.finalize(device=self.config.device)

        self.solver = nt.solvers.SolverMuJoCo(self.model, use_mujoco_cpu=False, use_mujoco_contacts=True, enable_multiccd=True, njmax=512, nconmax=192)
        self.sim, self.data = self.solver.mj_model, self.solver.mj_data
        self.control, self.states, self.substep = self.model.control(), [self.model.state(), self.model.state()], 0

        q = self.model.joint_q.numpy().copy()
        ctrl_lo, ctrl_hi = self.m.actuator_ctrlrange.T
        q[0:7], q[29:36] = LEFT_READY_ARM, RIGHT_READY_ARM
        q[7:29], q[36:58] = np.clip(PINCH_OPEN, ctrl_lo[7:29], ctrl_hi[7:29]), np.clip(PINCH_OPEN, ctrl_lo[36:58], ctrl_hi[36:58])
        self.states[0].joint_q.assign(q)
        nt.eval_fk(self.model, self.states[0].joint_q, self.states[0].joint_qd, self.states[0])
        self.adapter = Adapter(self.m, q[:58])
        self.adapter.clearance_m = 0.012  # Instance override ONLY for bimanual cluster co-grasp.
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q[:58]).astype(np.float32))

        shape_labels = [lbl.split("/")[-1] for lbl in self.model.shape_label]
        self._geom_names = [shape_labels[i] for i in self.solver.mjc_geom_to_newton_shape.numpy().ravel()]
        self._geom_finger = [next(((s, f) for s in SIDES for f in FINGERS if n.startswith(f"{s}_{f}_")), None) for n in self._geom_names]
        self._geom_hand_side = [next((s for s in SIDES if n.startswith(f"{s}_") and "fr3v2_link" not in n), None) for n in self._geom_names]
        self._robot_geoms = {i for i, n in enumerate(self._geom_names) if n.startswith(("left_", "right_"))}
        self._nt_branch_body_id = [lbl.split("/")[-1] for lbl in self.model.body_label].index("branch")
        self._branch_body_id = _find_mjc_id(self.sim, mj.mjtObj.mjOBJ_BODY, self.sim.nbody, "branch")
        self._branch_geoms = {i for i in range(self.sim.ngeom) if int(self.sim.geom_bodyid[i]) == self._branch_body_id}
        self._fruit_body_ids = {f: _find_mjc_id(self.sim, mj.mjtObj.mjOBJ_BODY, self.sim.nbody, f) for f in DETACHABLE_FRUITS}
        self._fruit_geom_ids = {f: self._geom_names.index(f"{f}_col") for f in DETACHABLE_FRUITS}
        self._fruit_dof_adr = {f: int(self.sim.jnt_dofadr[_find_mjc_id(self.sim, mj.mjtObj.mjOBJ_JOINT, self.sim.njnt, f"{f}_free")]) for f in DETACHABLE_FRUITS}
        self._eq_ids = {f: next(i for i in range(self.sim.neq) if int(self.sim.eq_obj2id[i]) == self._fruit_body_ids[f]) for f in DETACHABLE_FRUITS}
        self._hand_body_ids = {s: _find_mjc_id(self.sim, mj.mjtObj.mjOBJ_BODY, self.sim.nbody, f"{s}_fr3v2_link7") for s in SIDES}
        self._orig_fruit_mu = {f: self.sim.geom_friction[self._fruit_geom_ids[f]].copy() for f in DETACHABLE_FRUITS}

        for eq_id in self._eq_ids.values():
            self.sim.eq_active0[eq_id] = self.data.eq_active[eq_id] = 1
        if hasattr(self.model, "mujoco") and hasattr(self.model.mujoco, "equality_constraint_enabled"):
            en = self.model.mujoco.equality_constraint_enabled.numpy().copy(); en[:] = 1
            self.model.mujoco.equality_constraint_enabled.assign(en)

        self._break_force_n = {f: float(self._params["break_force_n"]) for f in DETACHABLE_FRUITS}
        self._failure_states = {f: _AttachmentFailureState(self._physics_dt, EMA_TAU_S, MIN_OVERLOAD_S) for f in DETACHABLE_FRUITS}
        self._detached = dict.fromkeys(DETACHABLE_FRUITS, False)
        self._attachment_load, self._attachment_force_n = dict.fromkeys(DETACHABLE_FRUITS, 0.0), dict.fromkeys(DETACHABLE_FRUITS, 0.0)
        self._pedicel_tensile_n, self._peak_fruit_force_n = dict.fromkeys(DETACHABLE_FRUITS, 0.0), dict.fromkeys(DETACHABLE_FRUITS, 0.0)
        self._post_detach_retained_ticks, self._settle_ticks = dict.fromkeys(DETACHABLE_FRUITS, 0), dict.fromkeys(DETACHABLE_FRUITS, 0)
        self._bruise_count = self._bruise_warning_ticks = self.tick = self._harvest_bilateral_ticks = 0
        self._bilateral_before_break = dict.fromkeys(self.target_fruits, 0)
        self._supported_targets: set[str] = set()
        self._bruised_fruits, self._obs_queue, self._rgbd_cache, self._t3_start_substep, self._history = set(), deque(), None, None, []
        self.force = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        self.contact = {s: dict.fromkeys(FINGERS, "none") for s in SIDES}
        self._fruit_released = dict.fromkeys(self.target_fruits, True)
        self._wrist_wrench = {s: np.zeros(6, dtype=float) for s in SIDES}
        self._support_engaged_now = self._t3_triggered = False
        self._peak_penetration_m = self._peak_finger_force_n = 0.0
        self._advance_substep()
        self._rest_branch_z = float(self.data.xpos[self._branch_body_id, 2])
        self._rest_fruit_z = {f: float(self.data.xpos[self._fruit_body_ids[f], 2]) for f in DETACHABLE_FRUITS}
        self._sync_visual_data()
        obs = self._build_obs(self.adapter.bias_events)
        self._obs_queue.extend([obs] * self.config.obs_delay_ticks)
        self._record_tick(obs, self.adapter.bias_events, finite=True)
        return obs

    @property
    def active_target_fruit(self) -> str:
        return self.target_fruits[self._active_target_idx]

    def _support_side(self, target_name: str) -> str: return "right" if target_name in ("tomato_02", "tomato_07") else "left"
    def _harvest_side(self, target_name: str) -> str: return "left" if target_name in ("tomato_02", "tomato_07") else "right"

    def _harvest_bilateral(self, fruit: str, forces: dict[str, dict[str, float]]) -> bool:
        fingers = forces[self._harvest_side(fruit)]
        return fingers["thumb"] > 0.3 and max(fingers[f] for f in ("index", "middle", "ring")) > 0.3

    def _sync_visual_data(self) -> None:
        self.d.qpos[:], self.d.qvel[:] = self.data.qpos[:], self.data.qvel[:]
        mjcf.kinematics(self.m, self.d)
    def _advance_substep(self) -> None:
        i = self.substep % 2
        sync_parameters(self.solver, "geom_friction")
        self.solver.step(self.states[i], self.states[1 - i], self.control, None, self._physics_dt)
        read_state(self.solver, self.data)
        self.substep += 1

    def _weld_force_world(self, fname: str) -> np.ndarray:
        eq_id, nefc = self._eq_ids[fname], int(self.data.nefc)
        eq_rows = np.flatnonzero((self.data.efc_type[:nefc] == int(mj.mjtConstraint.mjCNSTR_EQUALITY)) & (self.data.efc_id[:nefc] == eq_id))
        if len(eq_rows) == 0: return np.zeros(3, dtype=float)
        dof, efc_force = self._fruit_dof_adr[fname], self.data.efc_force[:nefc]
        if not mj.mj_isSparse(self.sim):
            return np.asarray(self.data.efc_J[: nefc * self.sim.nv].reshape(nefc, self.sim.nv)[eq_rows, dof : dof + 3].T @ efc_force[eq_rows], dtype=float)
        f_world = np.zeros(3, dtype=float)
        for row in eq_rows:
            adr, nnz = int(self.data.efc_J_rowadr[row]), int(self.data.efc_J_rownnz[row])
            for c, v in zip(self.data.efc_J_colind[adr : adr + nnz], self.data.efc_J[adr : adr + nnz]):
                if dof <= c < dof + 3: f_world[c - dof] += float(v * efc_force[row])
        return f_world

    def _disable_weld(self, fname: str) -> None:
        eq_id = self._eq_ids[fname]
        self.data.eq_active[eq_id] = self.sim.eq_active0[eq_id] = 0
        if hasattr(self.model, "mujoco") and hasattr(self.model.mujoco, "equality_constraint_enabled"):
            en = self.model.mujoco.equality_constraint_enabled.numpy().copy(); en[..., eq_id] = 0
            self.model.mujoco.equality_constraint_enabled.assign(en)
        mjw_data = getattr(self.solver, "mjw_data", None)
        if mjw_data is not None and hasattr(mjw_data, "eq_active"):
            eq_arr = mjw_data.eq_active.numpy().copy(); eq_arr[..., eq_id] = 0; mjw_data.eq_active.assign(eq_arr)

    def _substep_contacts(self):
        finger_forces = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        finger_contact = {s: dict.fromkeys(FINGERS, "none") for s in SIDES}
        wrist_wrench = {s: np.zeros(6, dtype=float) for s in SIDES}
        fruit_total_force = dict.fromkeys(DETACHABLE_FRUITS, 0.0)
        fruit_finger_forces = {f: {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES} for f in DETACHABLE_FRUITS}
        support_finger_forces = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        max_pen, target = 0.0, self.active_target_fruit
        sup_side, harv_side = self._support_side(target), self._harvest_side(target)
        fruit_by_geom = {gid: fname for fname, gid in self._fruit_geom_ids.items()}
        wrench = np.zeros(6, dtype=float)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            if c.dist < 0.0: max_pen = max(max_pen, float(-c.dist))
            mjcf.contact_force(self.sim, self.data, ci, wrench)
            f_mag = float(np.linalg.norm(wrench[:3]))
            if f_mag <= 1e-4: continue
            f_norm = float(max(0.0, wrench[0]))
            f_w, t_w = c.frame.reshape(3, 3).T @ wrench[:3], c.frame.reshape(3, 3).T @ wrench[3:]
            g1, g2 = int(c.geom1), int(c.geom2)
            for ga, gb, sign in ((g1, g2, -1.0), (g2, g1, 1.0)):
                hs = self._geom_hand_side[ga]
                if hs is not None and gb not in self._robot_geoms:
                    f_on = sign * f_w
                    wrist_wrench[hs][:3] += f_on
                    wrist_wrench[hs][3:] += sign * t_w + np.cross(c.pos - self.data.xpos[self._hand_body_ids[hs]], f_on)
                fin = self._geom_finger[ga]
                if fin is not None and f_norm > 0.0 and self._geom_hand_side[gb] != fin[0]:
                    s, f = fin
                    finger_forces[s][f] += f_norm
                    is_obj = (s == harv_side and gb == self._fruit_geom_ids[target]) or (s == sup_side and (gb in self._branch_geoms or gb == self._fruit_geom_ids["tomato_07"]))
                    if is_obj: finger_contact[s][f] = "object"
                    elif finger_contact[s][f] == "none": finger_contact[s][f] = "other"
                    if gb in fruit_by_geom: fruit_finger_forces[fruit_by_geom[gb]][s][f] += f_mag
                    if gb in self._branch_geoms or gb == self._fruit_geom_ids["tomato_07"]: support_finger_forces[s][f] += f_mag
                if ga in fruit_by_geom and gb in self._robot_geoms: fruit_total_force[fruit_by_geom[ga]] += f_mag
        return finger_forces, finger_contact, wrist_wrench, fruit_total_force, fruit_finger_forces, support_finger_forces, max_pen

    def step(self, action: Action) -> CherryTomatoObs:
        q_now = self.data.qpos[:58].copy()
        _, events = self.adapter.command(action, q_now, self.force)
        self.control.mujoco.ctrl.assign(self.adapter.gravity_ctrl(q_now).astype(np.float32))
        all_events = list(events) + list(self.adapter.bias_events)
        substeps = self.config.substeps
        avg_force = {s: dict.fromkeys(FINGERS, 0.0) for s in SIDES}
        avg_wrench = {s: np.zeros(6, dtype=float) for s in SIDES}
        tick_contact = {s: dict.fromkeys(FINGERS, "none") for s in SIDES}
        tick_peak_force, tick_bruise_warn, finite = 0.0, False, True
        support_active_tick = bilateral_active_tick = False

        for _ in range(substeps):
            if self.active_tier == "T3" and self._t3_start_substep is not None:
                elapsed = self.substep - self._t3_start_substep
                disturbed = self._t3_target
                tgt_gid = self._fruit_geom_ids[disturbed]
                if elapsed < T3_WINDOW_SUBSTEPS:
                    self.sim.geom_friction[tgt_gid, 0] = self._orig_fruit_mu[disturbed][0] * 0.25
                    body_f = self.states[self.substep % 2].body_f
                    bf = body_f.numpy()
                    bf[self._nt_branch_body_id, :3] = [0.0, T3_LATERAL_FORCE_N, 0.0]
                    body_f.assign(bf)
                    self._t3_triggered = True
                elif elapsed == T3_WINDOW_SUBSTEPS:
                    self.sim.geom_friction[tgt_gid] = self._orig_fruit_mu[disturbed]
                    for state in self.states:
                        bf = state.body_f.numpy()
                        bf[self._nt_branch_body_id, :3] = 0.0
                        state.body_f.assign(bf)

            self._advance_substep()
            finite &= bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
            ff, fc, ww, fruit_f, fruit_ff, sup_ff, pen = self._substep_contacts()
            self._peak_penetration_m = max(self._peak_penetration_m, pen)
            for s in SIDES:
                avg_wrench[s] += ww[s] / substeps
                for f in FINGERS:
                    val = ff[s][f]; avg_force[s][f] += val / substeps; tick_peak_force = max(tick_peak_force, val)
                    if fc[s][f] == "object": tick_contact[s][f] = "object"
                    elif fc[s][f] == "other" and tick_contact[s][f] == "none": tick_contact[s][f] = "other"

            target = self.active_target_fruit
            if sum(1 for v in sup_ff[self._support_side(target)].values() if v > 0.3) >= 2: support_active_tick = True
            u_pull = self.data.xmat[self._branch_body_id].reshape(3, 3) @ np.array([0.0, 0.0, 1.0])
            for fname in DETACHABLE_FRUITS:
                f_total = fruit_f[fname]
                self._peak_fruit_force_n[fname] = max(self._peak_fruit_force_n[fname], f_total)
                if f_total > BRUISE_WARN_N: tick_bruise_warn = True
                if f_total > BRUISE_LIMIT_N and fname not in self._bruised_fruits:
                    self._bruised_fruits.add(fname); self._bruise_count += 1
                if self._detached[fname]:
                    self._attachment_force_n[fname] = self._pedicel_tensile_n[fname] = self._attachment_load[fname] = 0.0; continue
                f_eq = self._weld_force_world(fname)
                tensile = max(0.0, float(-np.dot(f_eq, u_pull)))
                self._attachment_force_n[fname], self._pedicel_tensile_n[fname] = float(np.linalg.norm(f_eq)), tensile
                if fname == target:
                    armed = self._harvest_bilateral(fname, fruit_ff[fname])
                    if armed:
                        bilateral_active_tick = True
                        if self.active_tier == "T3" and self._t3_start_substep is None:
                            self._t3_start_substep = self.substep
                            self._t3_target = fname
                else:
                    # Non-target arming: preserve bilateral wrong-fruit grasps and lifted/midair
                    # unilateral yanks (> 3 mm above rest), while preventing rigid-branch hover-gap
                    # downward plate presses from generating artificial weld tension.
                    bilateral_any = any(
                        fruit_ff[fname][s]["thumb"] > 0.3
                        and max(fruit_ff[fname][s][f] for f in ("index", "middle", "ring")) > 0.3
                        for s in SIDES
                    )
                    lifted = (
                        float(self.data.xpos[self._branch_body_id, 2]) - self._rest_branch_z > 0.003
                        or float(self.data.xpos[self._fruit_body_ids[fname], 2]) - self._rest_fruit_z[fname] > 0.003
                    )
                    armed = bilateral_any or (f_total > 0.5 and lifted)
                broken = self._failure_states[fname].update(tensile / self._break_force_n[fname], armed=armed)
                self._attachment_load[fname] = float(self._failure_states[fname].filtered_load)
                if broken:
                    self._detached[fname] = True; self._disable_weld(fname)
                    if fname == target:
                        self._bilateral_before_break[fname] = self._harvest_bilateral_ticks
                        if support_active_tick or self._support_engaged_now:
                            self._supported_targets.add(fname)

        self._peak_finger_force_n = max(self._peak_finger_force_n, tick_peak_force)
        if tick_bruise_warn:
            self._bruise_warning_ticks += 1
            all_events.append(FRUIT_BRUISE_ADVISORY)
        self.force, self.contact, self._wrist_wrench, self._support_engaged_now = avg_force, tick_contact, avg_wrench, support_active_tick
        target = self.active_target_fruit
        if support_active_tick and bilateral_active_tick:
            self._supported_targets.add(target)
        if not self._detached[target]:
            self._harvest_bilateral_ticks = self._harvest_bilateral_ticks + 1 if bilateral_active_tick else 0

        self._fruit_released = {f: fruit_f[f] == 0.0 for f in self.target_fruits}

        for fname in self.target_fruits:
            pos = self.data.xpos[self._fruit_body_ids[fname]]
            spd = float(np.linalg.norm(self.data.qvel[self._fruit_dof_adr[fname] : self._fruit_dof_adr[fname] + 3]))
            if self._post_detach_retained_ticks[fname] < POST_DETACH_RETAIN_TICKS:
                retained = (
                    self._detached[fname] and pos[2] > self.tableware.floor + 0.025 and spd < 1.2
                    and self._harvest_bilateral(fname, fruit_ff[fname])
                )
                self._post_detach_retained_ticks[fname] = self._post_detach_retained_ticks[fname] + 1 if retained else 0
            in_box = self._inside_box(pos, fname, self.target_box)
            settled = self._detached[fname] and in_box and spd < SETTLE_SPEED_MPS and self._fruit_released[fname]
            self._settle_ticks[fname] = self._settle_ticks[fname] + 1 if settled else 0
            if self._settle_ticks[fname] >= SETTLE_DWELL_TICKS and fname not in self._completed_targets:
                self._completed_targets.append(fname)
                if fname == self.active_target_fruit and self._active_target_idx + 1 < len(self.target_fruits):
                    self._active_target_idx += 1; self._harvest_bilateral_ticks = 0

        self.tick += 1; self._sync_visual_data()
        obs = self._build_obs(tuple(all_events))
        self._record_tick(obs, tuple(all_events), finite=finite)
        self._obs_queue.append(obs)
        return self._obs_queue.popleft()

    def _ensure_renderer(self) -> mj.Renderer | None:
        if self._renderer_unavailable:
            return None
        if self.renderer is None:
            try:
                self.m.vis.global_.offwidth = max(CAMERA_WIDTH, self.m.vis.global_.offwidth)
                self.m.vis.global_.offheight = max(CAMERA_HEIGHT, self.m.vis.global_.offheight)
                self.renderer = mj.Renderer(self.m, height=CAMERA_HEIGHT, width=CAMERA_WIDTH)
            except Exception:
                self._renderer_unavailable = True
                return None
        return self.renderer

    def _apply_depth_noise(self, depth: np.ndarray, sigma: float, dropout: float) -> np.ndarray:
        out = np.asarray(depth, dtype=np.float32).copy()
        valid = np.isfinite(out) & (out > 0.0)
        out = np.where(valid, out, 0.0)
        if sigma > 0.0:
            noisy = np.clip(out + self._noise_rng.normal(0.0, sigma, out.shape).astype(np.float32), 0.0, 10.0)
            out = np.where(valid, noisy, 0.0)
        if dropout > 0.0:
            out[self._noise_rng.random(out.shape) < dropout] = 0.0
        return out

    def render_rgb(self, camera: str = "overhead_435le") -> np.ndarray:
        if self._external_rgbd_fn is not None or self.config.camera_backend == "ovrtx":
            views = self.render_rgbd(cameras=(camera,)).get("cameras", {})
            if camera in views and "rgb" in views[camera]:
                return np.asarray(views[camera]["rgb"], dtype=np.uint8).copy()
        renderer = self._ensure_renderer()
        if renderer is None:
            return np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
        self._sync_visual_data()
        opt = mj.MjvOption(); opt.geomgroup[1], opt.geomgroup[3], opt.geomgroup[4] = 1, 1, 0
        renderer.update_scene(self.d, camera=camera, scene_option=opt)
        return renderer.render().copy()

    def render_rgbd(self, cameras: tuple[str, ...] = ("overhead_435le", "left_wrist_305", "right_wrist_305")) -> dict[str, Any]:
        self._sync_visual_data()
        sigma, dropout = self._params["depth_sigma"], self._params["depth_dropout"]
        if self._external_rgbd_fn is not None:
            ext_out = self._external_rgbd_fn(self, cameras=cameras)
            raw_cams = ext_out.get("cameras", {})
            already_noisy = bool(ext_out.get("noise_applied", False))
            views: dict[str, Any] = {}
            for cname in cameras:
                if cname not in raw_cams:
                    continue
                entry = dict(raw_cams[cname])
                if "depth_m" in entry:
                    d_arr = np.asarray(entry["depth_m"], dtype=np.float32)
                    entry["depth_m"] = d_arr.copy() if already_noisy else self._apply_depth_noise(d_arr, sigma, dropout)
                views[cname] = entry
            return {"captured_tick": self.tick, "cameras": views}
        if self.config.camera_backend == "ovrtx":
            raise RuntimeError("camera_backend='ovrtx' requires an external_rgbd_fn (e.g. CherryTomatoOVRTXCamera)")

        renderer = self._ensure_renderer()
        opt = mj.MjvOption(); opt.geomgroup[1], opt.geomgroup[3], opt.geomgroup[4] = 1, 1, 0
        views = {}
        for cname in cameras:
            cid = int(self.m.camera(cname).id)
            t_wc = np.eye(4, dtype=float)
            t_wc[:3, :3], t_wc[:3, 3] = self.d.cam_xmat[cid].reshape(3, 3), self.d.cam_xpos[cid]
            entry = {"K": CAMERA_K.copy(), "T_world_cam": t_wc}
            if renderer is not None:
                renderer.update_scene(self.d, camera=cname, scene_option=opt)
                rgb = renderer.render().copy()
                renderer.enable_depth_rendering()
                try: depth = renderer.render().astype(np.float32).copy()
                finally: renderer.disable_depth_rendering()
                entry["rgb"], entry["depth_m"] = rgb, self._apply_depth_noise(depth, sigma, dropout)
            views[cname] = entry
        return {"captured_tick": self.tick, "cameras": views}

    def _box_bounds_dict(self) -> dict[str, Any]:
        half, h, fz = self.tableware.width / 2.0 - self.tableware.wall, self.tableware.height, self.tableware.floor
        mins = np.array([[cx - half, cy - half, fz] for cx, cy in self.tableware.centers], dtype=float)
        maxs = np.array([[cx + half, cy + half, fz + h] for cx, cy in self.tableware.centers], dtype=float)
        return dict(centers=self.tableware.centers.copy(), min=mins, max=maxs, floor_top_z_m=float(fz), rim_top_z_m=float(fz + h), target_box=int(self.target_box), target_min=mins[self.target_box].copy(), target_max=maxs[self.target_box].copy())

    def _build_obs(self, events: tuple[str, ...]) -> CherryTomatoObs:
        q, dq = self.data.qpos[:58].copy(), self.data.qvel[:58].copy()
        ok = bool(np.isfinite(q).all())
        pose = self.adapter.poses(q) if ok else {s: np.full(7, np.nan) for s in SIDES}
        err = ({s: np.r_[self.adapter.goals[s][:3] - p[:3], (Rotation.from_quat(self.adapter.goals[s][3:]) * Rotation.from_quat(p[3:]).inv()).as_rotvec()] for s, p in pose.items()} if ok else {s: np.full(6, np.nan) for s in SIDES})
        force_out, wrench_out = {s: dict(self.force[s]) for s in SIDES}, {s: self._wrist_wrench[s].copy() for s in SIDES}
        if self.config.force_noise_sigma_n > 0.0:
            sig = self.config.force_noise_sigma_n
            for s in SIDES:
                wrench_out[s][:3] += self._noise_rng.normal(0.0, sig, 3)
                for f in FINGERS: force_out[s][f] = float(max(0.0, force_out[s][f] + self._noise_rng.normal(0.0, sig)))
        contact_out = ({s: dict(self.contact[s]) for s in SIDES} if self.oracle else {s: {f: ("other" if v == "object" else v) for f, v in self.contact[s].items()} for s in SIDES})
        should_render = self.config.render_cameras or (not self.oracle)
        if should_render and (self._rgbd_cache is None or self.tick % self.config.vision_stride == 0): self._rgbd_cache = self.render_rgbd()
        active, one_hot = self.active_target_fruit, tuple(1 if i == self.target_box else 0 for i in range(3))
        # The internal target advances on ground-truth box settling. A vision policy
        # receives the fixed task goals and determines its own progress.
        observed_target = active if self.oracle else self.target_fruits[0]
        if not self.oracle:
            events = tuple(event for event in events if event != FRUIT_BRUISE_ADVISORY)
        common = dict(t=self.tick * DT, tick=self.tick, q=q, dq=dq, q_target_applied=self.adapter.applied_ctrl.copy(),
                      tcp_pose=pose, tcp_err=err, finger_force_n=force_out, finger_contact=contact_out,
                      safety_events=tuple(events), target_fruit=observed_target, target_fruits=self.target_fruits,
                      target_box=self.target_box, target_box_one_hot=one_hot, wrist_wrench=wrench_out,
                      rgbd_estimate=self._rgbd_cache if should_render else None)
        if not self.oracle: return CherryTomatoObs(**common, oracle=None)
        all_poses = {f: _body_pose_xyzw(self.data, self._fruit_body_ids[f]) for f in DETACHABLE_FRUITS}
        stem_pose = _body_pose_xyzw(self.data, self._branch_body_id)
        r_b, b_pos = self.data.xmat[self._branch_body_id].reshape(3, 3), self.data.xpos[self._branch_body_id]
        calyx_w = {f: b_pos + r_b @ (np.asarray(self._metadata["part_centers_relative_to_target_m"][f]) + np.asarray(self._metadata["attachment_local_points_m"][f])) for f in DETACHABLE_FRUITS}
        box_bounds = self._box_bounds_dict()
        oracle_dict = dict(fruit_pose=all_poses[active].copy(), stem_pose=stem_pose.copy(), calyx_world={k: v.copy() for k, v in calyx_w.items()}, box_bounds=box_bounds, detached=dict(self._detached))
        return CherryTomatoObs(**common, oracle=oracle_dict, detached=dict(self._detached),
                               any_wrong_detached=any(self._detached[f] for f in DETACHABLE_FRUITS if f not in self.target_fruits),
                               attachment_load=dict(self._attachment_load), attachment_force_n=dict(self._attachment_force_n),
                               pedicel_tensile_n=dict(self._pedicel_tensile_n), peak_fruit_force_n=dict(self._peak_fruit_force_n),
                               bruise_count=int(self._bruise_count), support_engaged=bool(self._support_engaged_now),
                               cluster_clearance_m=float(self.data.xpos[self._fruit_body_ids[active], 2] - self._rest_fruit_z[active]),
                               fruit_pose=all_poses[active].copy(), all_fruit_poses=all_poses, stem_pose=stem_pose, calyx_world=calyx_w, box_bounds=box_bounds)

    def _inside_box(self, pos: np.ndarray, fname: str, box_idx: int) -> bool:
        # Allow 2 mm wall-contact compression (matching Tableware.inside's 4 mm floor tolerance)
        # so a sphere resting physically against the inner box wall is not falsely flagged outside.
        return self.tableware.inside(pos, max(0.0, self._fruit_radii[fname] - 0.002), box_idx)

    def _record_tick(self, obs: CherryTomatoObs, events: tuple[str, ...], *, finite: bool) -> None:
        active, pos, box_xy = self.active_target_fruit, self.data.xpos[self._fruit_body_ids[self.active_target_fruit]].copy(), self.tableware.centers[self.target_box]
        over_box = bool(np.max(np.abs(pos[:2] - box_xy)) < 0.030 and self.tableware.floor + 0.045 <= pos[2] <= self.tableware.floor + 0.140)
        inside_box = self._inside_box(pos, active, self.target_box)
        any_wrong = any(self._detached[f] for f in DETACHABLE_FRUITS if f not in self.target_fruits)
        self._last_diagnostics = dict(tick=int(self.tick), support_engaged=bool(self._support_engaged_now),
                                      harvest_bilateral_ticks=int(self._harvest_bilateral_ticks), target_detached=bool(self._detached[active]),
                                      any_wrong_detached=bool(any_wrong), post_detach_retained_ticks=int(self._post_detach_retained_ticks[active]),
                                      over_target_box=over_box,
                                      released_over_box=self._detached[active] and self._fruit_released[active] and (over_box or inside_box),
                                      inside_target_box=inside_box,
                                      settle_ticks=int(self._settle_ticks[active]),
                                      peak_fruit_force_n=float(max(self._peak_fruit_force_n.values(), default=0.0)),
                                      bruise_count=int(self._bruise_count), active_target_fruit=active,
                                      completed_targets=tuple(self._completed_targets), target_fruits=self.target_fruits)
        branch_pos = self.data.xpos[self._branch_body_id].copy()
        cluster_off = bool(np.linalg.norm(branch_pos[:2] - self.tableware.plate_center) > float(self.tableware.plate_radii[0]) + 0.04 or branch_pos[2] < TABLE_Z - 0.02)
        fruit_dropped = wrong_box = False
        for fname in self.target_fruits:
            fp = self.data.xpos[self._fruit_body_ids[fname]]
            if self._detached[fname]:
                on_plate = float(np.linalg.norm(fp[:2] - self.tableware.plate_center)) <= float(self.tableware.plate_radii[0]) + 0.01
                if fp[2] < TABLE_Z - 0.01 or (fp[2] < self.tableware.floor + 0.025 and not on_plate and not self._inside_box(fp, fname, self.target_box)): fruit_dropped = True
                if any(b != self.target_box and self._inside_box(fp, fname, b) for b in (0, 1, 2)): wrong_box = True
        self._history.append(dict(tick=int(self.tick), finite=bool(finite and np.isfinite(obs.q).all() and np.isfinite(obs.dq).all()),
                                  hard_safety=any(is_hard_safety_event(e) for e in events), any_wrong_detached=any_wrong,
                                  cluster_off_plate=cluster_off, fruit_dropped=fruit_dropped, wrong_box=wrong_box))

    def cherry_tomato_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)

    def judge(self) -> Verdict:
        failures: list[tuple[int, str]] = []
        if not self._history:
            return Verdict(False, 0, "empty_episode", {})
        for key, name in (("finite", "nonfinite_state"), ("hard_safety", "unrecovered_safety_event"), ("any_wrong_detached", "wrong_fruit_detached"), ("cluster_off_plate", "cluster_dropped_off_plate"), ("fruit_dropped", "fruit_dropped"), ("wrong_box", "wrong_box_deposited")):
            for row in self._history:
                if (not row[key]) if key == "finite" else bool(row[key]):
                    failures.append((row["tick"], name)); break
        if self._peak_penetration_m >= PEN_LIMIT_M: failures.append((self.tick, "penetration_exceeded"))
        if self._peak_finger_force_n > FORCE_LIMIT_N: failures.append((self.tick, "finger_force_exceeded"))
        if self.config.strict_bruise_gate and self._bruise_count > 0: failures.append((self.tick, "fruit_bruised"))
        if self.active_tier == "T3" and not self._t3_triggered: failures.append((self.tick, "t3_disturbance_not_triggered"))
        supported_all = all(f in self._supported_targets for f in self.target_fruits)
        min_bilateral = min(self._bilateral_before_break.values())
        if not all(self._detached[f] for f in self.target_fruits):
            failures.append((self.tick, "not_detached"))
        else:
            if not supported_all: failures.append((self.tick, "support_not_engaged"))
            if min_bilateral < BILATERAL_HOLD_TICKS: failures.append((self.tick, "insufficient_bilateral_hold"))
            if any(self._post_detach_retained_ticks[f] < POST_DETACH_RETAIN_TICKS for f in self.target_fruits): failures.append((self.tick, "insufficient_post_detach_retention"))
            if any(self._settle_ticks[f] < SETTLE_DWELL_TICKS for f in self.target_fruits):
                all_inside = all(
                    self._inside_box(self.data.xpos[self._fruit_body_ids[f]], f, self.target_box)
                    for f in self.target_fruits
                )
                failures.append((self.tick, "insufficient_settle_dwell" if all_inside else "outside_target_box"))
        metrics = dict(
            target_fruits=self.target_fruits, completed_targets=tuple(self._completed_targets), target_box=self.target_box,
            detached=dict(self._detached), peak_penetration_m=float(self._peak_penetration_m),
            peak_finger_force_n=float(self._peak_finger_force_n), peak_fruit_force_n=dict(self._peak_fruit_force_n),
            bruised=bool(self._bruise_count > 0), bruise_count=int(self._bruise_count),
            bruise_warning_ticks=int(self._bruise_warning_ticks), support_engaged_during_pull=supported_all,
            max_bilateral_before_break=max(self._bilateral_before_break.values()),
            bilateral_before_break=dict(self._bilateral_before_break),
            post_detach_retained_ticks=dict(self._post_detach_retained_ticks), settle_ticks=dict(self._settle_ticks),
            t3_disturbance_applied=bool(self._t3_triggered),
        )
        tick, reason = min(failures, key=lambda x: x[0]) if failures else (None, None)
        return Verdict(not failures, tick, reason, metrics)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close(); self.renderer = None
        if self._external_rgbd_fn is not None and hasattr(self._external_rgbd_fn, "close"):
            self._external_rgbd_fn.close()
