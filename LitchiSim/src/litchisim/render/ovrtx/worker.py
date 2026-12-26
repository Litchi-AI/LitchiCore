#!/usr/bin/env python3
"""Isaac Lab-side worker for ``litchisim.ovrtx/v1`` bundles.

This file runs in a subprocess using the managed OVRTX interpreter. Keeping
imports self-contained also permits an explicitly selected external interpreter.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import h5py
import numpy as np
from PIL import Image
import torch

# The pinned source packages do not ship the workspace's apps/*.kit files.
# Use its public asset-root override with the same default as that revision's
# isaaclab.python.kit; replay geometry itself comes from the local bundle.
os.environ.setdefault(
    "ISAACSIM_ASSET_ROOT",
    "https://omniverse-content-staging.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1",
)

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.renderers import OVRTXRendererCfg


SCHEMA_ID = "litchisim.ovrtx/v1"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--lighting-preset", required=True)
    parser.add_argument("--key-intensity", type=float, required=True)
    parser.add_argument("--key-angle-deg", type=float, required=True)
    parser.add_argument("--ambient-intensity", type=float, required=True)
    parser.add_argument("--color-temperature-k", type=float, required=True)
    parser.add_argument(
        "--dome-visible-in-primary-ray",
        choices=("true", "false"),
        required=True,
    )
    parser.add_argument("--background-rgb")
    return parser.parse_args()


def _parse_background(value: str | None) -> tuple[float, float, float] | None:
    if value is None:
        return None
    result = tuple(float(item) for item in value.split(","))
    if len(result) != 3 or any(item < 0.0 or item > 1.0 for item in result):
        raise ValueError("--background-rgb requires R,G,B values in [0, 1]")
    return result


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "torch"):
        value = value.torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _read_outputs(camera: Any) -> tuple[np.ndarray, np.ndarray]:
    outputs = camera.data.output
    rgb = _to_numpy(outputs["rgb"])[0]
    depth = _to_numpy(outputs["distance_to_image_plane"])[0]
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise RuntimeError(f"unexpected OVRTX RGB shape: {rgb.shape}")
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    depth = np.ascontiguousarray(depth, dtype=np.float32)
    depth[~np.isfinite(depth) | (depth <= 0.0)] = np.nan
    return rgb, depth


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _git_revision() -> str | None:
    distribution = importlib.metadata.distribution("isaaclab")
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        if commit:
            return commit
    # Older editable checkout installations have no VCS metadata on the wheel.
    if (Path.cwd() / "source" / "isaaclab").is_dir():
        try:
            return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return None


def _collection_order(collection: Any, objects: list[dict[str, Any]]) -> list[int]:
    capture_indices = {item["prim_name"]: int(item["index"]) for item in objects}
    order = []
    for body_name in collection.body_names:
        prim_name = str(body_name).split("/")[-1]
        if prim_name not in capture_indices:
            raise RuntimeError(f"Newton body {body_name!r} has no bundle object")
        order.append(capture_indices[prim_name])
    if len(order) != len(objects):
        raise RuntimeError(
            f"Newton created {len(order)} bodies for {len(objects)} bundle objects"
        )
    return order


def _build_scene_cfg(
    bundle: Path,
    manifest: dict[str, Any],
    camera_spec: dict[str, Any],
    first_object_poses: np.ndarray,
    first_camera_pose: np.ndarray,
    output: Path,
    lighting: dict[str, Any],
) -> InteractiveSceneCfg:
    scene_cfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=2.0,
        replicate_physics=False,
        filter_collisions=False,
    )
    rigid_objects: dict[str, RigidObjectCfg] = {}
    for item in manifest["objects"]:
        pose = first_object_poses[int(item["index"])]
        rigid_objects[item["prim_name"]] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{item['prim_name']}",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str((bundle / item["asset"]).resolve()),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=True,
                ),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=tuple(float(value) for value in pose[:3]),
                rot=tuple(float(value) for value in pose[3:]),
            ),
            disable_shape_checks=True,
        )
    scene_cfg.replay_objects = RigidObjectCollectionCfg(rigid_objects=rigid_objects)
    scene_cfg.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in first_camera_pose[:3]),
            rot=tuple(float(value) for value in first_camera_pose[3:]),
            convention="opengl",
        ),
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=float(camera_spec["focal_length"]),
            horizontal_aperture=float(camera_spec["horizontal_aperture"]),
            clipping_range=tuple(
                float(value) for value in camera_spec["clipping_range_m"]
            ),
        ),
        width=int(camera_spec["width"]),
        height=int(camera_spec["height"]),
        update_period=0.0,
        background_color=lighting["background_rgb"],
        renderer_cfg=OVRTXRendererCfg(
            temp_usd_dir=str((output / "debug_usd").resolve()),
            log_level="warn",
            log_file_path=str((output / "ovrtx.log").resolve()),
        ),
    )
    scene_cfg.key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        spawn=sim_utils.DistantLightCfg(
            intensity=lighting["key_intensity"],
            color=(1.0, 1.0, 1.0),
            angle=lighting["key_angle_deg"],
            enable_color_temperature=lighting["color_temperature_k"] is not None,
            color_temperature=lighting["color_temperature_k"] or 6500.0,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            rot=tuple(lighting["key_rotation_xyzw"]),
        ),
    )
    scene_cfg.ambient_light = AssetBaseCfg(
        prim_path="/World/AmbientLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=lighting["ambient_intensity"],
            color=(1.0, 1.0, 1.0),
            enable_color_temperature=lighting["color_temperature_k"] is not None,
            color_temperature=lighting["color_temperature_k"] or 6500.0,
            visible_in_primary_ray=lighting["dome_visible_in_primary_ray"],
        ),
    )
    return scene_cfg


def main() -> None:
    args = _parse_args()
    bundle = args.bundle.expanduser().resolve()
    output = args.output.expanduser().resolve()
    lighting = {
        "preset": args.lighting_preset,
        "key_intensity": float(args.key_intensity),
        "key_angle_deg": float(args.key_angle_deg),
        "ambient_intensity": float(args.ambient_intensity),
        "color_temperature_k": (
            float(args.color_temperature_k)
            if float(args.color_temperature_k) > 0.0
            else None
        ),
        "background_rgb": _parse_background(args.background_rgb),
        "dome_visible_in_primary_ray": (
            args.dome_visible_in_primary_ray == "true"
        ),
        "key_rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_ID:
        raise ValueError(f"worker requires {SCHEMA_ID}, got {manifest.get('schema')!r}")
    camera_specs = {item["name"]: item for item in manifest["cameras"]}
    if args.camera not in camera_specs:
        raise ValueError(
            f"camera {args.camera!r} not found; choose one of {sorted(camera_specs)}"
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty OVRTX output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "rgb").mkdir(parents=True, exist_ok=True)
    (output / "depth").mkdir(parents=True, exist_ok=True)
    (output / "debug_usd").mkdir(parents=True, exist_ok=True)

    camera_index = int(camera_specs[args.camera]["index"])
    trajectory = bundle / manifest["trajectory"]
    with h5py.File(trajectory, "r") as source:
        total_frames = len(source["time_s"])
        start = int(args.start)
        end = total_frames if args.end is None else int(args.end)
        if start < 0 or end <= start or end > total_frames:
            raise ValueError(
                f"invalid frame range [{start}, {end}) for {total_frames} frames"
            )
        object_poses = source["world_from_object_xyzw"][start:end]
        camera_poses = source["world_from_camera_xyzw"][start:end, camera_index]
        times = source["time_s"][start:end]

    camera_spec = camera_specs[args.camera]
    scene_cfg = _build_scene_cfg(
        bundle,
        manifest,
        camera_spec,
        object_poses[0],
        camera_poses[0],
        output,
        lighting,
    )
    sim = None
    started = time.perf_counter()
    try:
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=1.0 / float(manifest["fps"]),
                render_interval=1,
                device=args.device,
                gravity=(0.0, 0.0, 0.0),
                physics=NewtonCfg(use_cuda_graph=False),
            )
        )
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        scene.reset()
        collection = scene.rigid_object_collections["replay_objects"]
        camera = scene.sensors["camera"]
        order = _collection_order(collection, manifest["objects"])
        pose_tensor = torch.empty(
            (1, len(order), 7), dtype=torch.float32, device=sim.device
        )
        # Reorder/convert once on the host. Copy directly into persistent device
        # storage instead of allocating an intermediate CUDA tensor each frame.
        ordered_poses = torch.from_numpy(
            np.ascontiguousarray(object_poses[:, order], dtype=np.float32)
        )
        del object_poses
        if torch.device(sim.device).type == "cuda":
            torch.cuda.synchronize(sim.device)
        startup_s = time.perf_counter() - started

        def write_state(frame_index: int) -> None:
            pose_tensor[0].copy_(ordered_poses[frame_index])
            collection.write_body_pose_to_sim_index(body_poses=pose_tensor)
            pose = camera_poses[frame_index]
            camera.set_world_poses(
                positions=pose[None, :3],
                orientations=pose[None, 3:],
                convention="opengl",
            )
            sim.render_context.reset_scene_state_cadence()

        warmup_started = time.perf_counter()
        write_state(0)
        warmup_used = 0
        for warmup_index in range(max(1, int(args.warmup_frames))):
            camera.update(dt=1.0 / float(manifest["fps"]), force_recompute=True)
            rgb, depth = _read_outputs(camera)
            warmup_used = warmup_index + 1
            if rgb.any() and np.isfinite(depth).any():
                break
            sim.render_context.reset_scene_state_cadence()
        else:
            raise RuntimeError("OVRTX warmup did not produce valid RGB-D")
        warmup_s = time.perf_counter() - warmup_started

        frame_count = len(times)
        render_readback_s = 0.0
        export_s = 0.0
        replay_started = time.perf_counter()
        with h5py.File(output / "ovrtx.h5", "x") as data:
            height, width = rgb.shape[:2]
            rgb_data = data.create_dataset(
                "rgb",
                shape=(frame_count, height, width, 3),
                chunks=(1, height, width, 3),
                compression="lzf",
                dtype=np.uint8,
            )
            depth_data = data.create_dataset(
                "depth_m",
                shape=(frame_count, height, width),
                chunks=(1, height, width),
                compression="lzf",
                shuffle=True,
                dtype=np.float32,
            )
            data.create_dataset("time_s", data=times)
            data.attrs["fps"] = float(manifest["fps"])
            data.attrs["camera"] = args.camera
            data.attrs["depth_semantics"] = (
                "distance_to_image_plane, metres, invalid=NaN"
            )
            for frame_index in range(frame_count):
                frame_started = time.perf_counter()
                write_state(frame_index)
                camera.update(
                    dt=1.0 / float(manifest["fps"]), force_recompute=True
                )
                rgb, depth = _read_outputs(camera)
                # CPU readback completes the requested GPU outputs. This is
                # state publication + rendering + readback, not enqueue time
                # or a device-only renderer benchmark.
                render_readback_s += time.perf_counter() - frame_started
                export_started = time.perf_counter()
                if not rgb.any() or not np.isfinite(depth).any():
                    raise RuntimeError(f"OVRTX frame {frame_index} is invalid")
                rgb_data[frame_index] = rgb
                depth_data[frame_index] = depth
                if not args.no_png:
                    Image.fromarray(rgb).save(
                        output / "rgb" / f"{frame_index:06d}.png"
                    )
                    depth_mm = np.rint(
                        np.clip(
                            np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0),
                            0.0,
                            65.535,
                        )
                        * 1000.0
                    ).astype(np.uint16)
                    Image.fromarray(depth_mm).save(
                        output / "depth" / f"{frame_index:06d}.png"
                    )
                export_s += time.perf_counter() - export_started
                if frame_index == 0 or (frame_index + 1) % 50 == 0:
                    print(f"rendered {frame_index + 1} OVRTX RGB-D frames", flush=True)

        replay_s = time.perf_counter() - replay_started
        elapsed = time.perf_counter() - started
        result = {
            "schema": "litchisim.ovrtx-output/v1",
            "source_bundle": str(bundle),
            "source_schema": manifest["schema"],
            "camera": args.camera,
            "frames": frame_count,
            "source_frame_range": [start, end],
            "fps": float(manifest["fps"]),
            "resolution": [int(camera_spec["width"]), int(camera_spec["height"])],
            "warmup_frames_discarded": warmup_used,
            "elapsed_s": elapsed,
            "timing": {
                "startup_s": startup_s,
                "warmup_s": warmup_s,
                "replay_wall_s": replay_s,
                "state_render_readback_s": render_readback_s,
                "validation_and_frame_export_s": export_s,
                "replay_frames_per_s": frame_count / replay_s,
                "scope": (
                    "offline kinematic replay; state publication, rendering and "
                    "synchronous CPU RGB-D readback; replay wall also includes "
                    "validation, HDF5/optional PNG export and progress output"
                ),
            },
            "device": args.device,
            "renderer": "Isaac Lab OVRTX",
            "physics": "Isaac Lab Newton kinematic replay; no simulation steps",
            "isaaclab_revision": _git_revision(),
            "packages": {
                name: _package_version(name)
                for name in (
                    "isaaclab",
                    "isaaclab-ov",
                    "newton",
                    "ovrtx",
                    "warp-lang",
                )
            },
            "lighting": lighting,
            "rgb": "rgb/%06d.png" if not args.no_png else None,
            "depth_mm": "depth/%06d.png" if not args.no_png else None,
            "hdf5": "ovrtx.h5",
        }
        with (output / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(result, sort_keys=True))
    finally:
        if sim is not None:
            try:
                sim.stop()
            finally:
                sim.clear_instance()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
