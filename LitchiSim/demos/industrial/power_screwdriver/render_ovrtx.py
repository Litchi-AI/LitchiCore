"""Capture the manual flat-blade driver task and render its measured OVRTX motion."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend


class ScrewdriverCapture(OVRTXCaptureFrontend):
    """Record actual rigid link poses and contact observations."""

    def __init__(self, output: Path, fps: float):
        super().__init__(
            output,
            default_camera="overview",
            meta={"demo": "power-screwdriver", "fps": fps},
        )
        self.values = {}
        self.samples = []

    def add_mesh(self, name, vertices, indices, **kwargs):
        colors = kwargs.get("vertex_colors")
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            kwargs["vertex_colors"] = colors / 255 if colors.max() > 1 else colors
        super().add_mesh(name, vertices, indices, **kwargs)
        # USD textures use the OBJ/OpenGL V direction; scene snapshot UVs have
        # already been inverted for Rerun. Undo that adapter conversion here.
        if kwargs.get("albedo_texture") is not None:
            self.meshes[name]["texcoords"][:, 1] = (
                1 - self.meshes[name]["texcoords"][:, 1]
            )
        self.update_pose(name, np.zeros(3), np.array([0, 0, 0, 1]))

    def update_scalar(self, name, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite screwdriver observation: {name}")
        self.values[name] = value

    def frame(self, time_s):
        super().frame(time_s)
        self.samples.append({"time_s": float(time_s), **self.values})

    def add_view(self, name, spec, resolution):
        position = np.asarray(spec["position"], dtype=float)
        direction = np.asarray(spec["look_target"], dtype=float) - position
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        quaternion = Rotation.from_matrix(
            np.column_stack((right, up, -direction))
        ).as_quat()
        width, height = resolution
        horizontal = 20.955
        fy = 0.5 * height / math.tan(math.radians(spec.get("vertical_fov_deg", 38)) / 2)
        self.add_camera(
            name,
            width=width,
            height=height,
            intrinsic_matrix=np.array(
                [[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1]]
            ),
            horizontal_aperture=horizontal,
            vertical_aperture=horizontal * height / width,
            focal_length=fy * horizontal / width,
            clipping_range_m=(0.005, 20),
        )
        self.update_camera_pose(name, position, quaternion)

    def export_animation(self, fps):
        return export_captured_animation(self.out_dir, fps)


def export_captured_animation(bundle, fps):
    """Export recorded rigid/hand streams without running the solver again."""
    bundle = Path(bundle)
    from pxr import Gf, Sdf, Usd, UsdShade

    manifest = json.loads((bundle / "manifest.json").read_text())
    with h5py.File(bundle / "trajectory.h5") as trace:
        poses = trace["world_from_object_xyzw"][:]
    stage = Usd.Stage.Open(str(bundle / "scene.usda"))
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    stage.SetInterpolationType(Usd.InterpolationTypeHeld)
    for index, item in enumerate(manifest["objects"]):
        name = item["name"]
        path = "/World/envs/env_0/" + item["prim_name"]
        prim = stage.GetPrimAtPath(path)
        for frame, frame_poses in enumerate(poses):
            pose = frame_poses[index]
            prim.GetAttribute("xformOp:translate").Set(
                Gf.Vec3d(*pose[:3].tolist()), frame
            )
            prim.GetAttribute("xformOp:orient").Set(
                Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame
            )
        # Shade the untextured steel surfaces and the brass nut.
        if name not in {
            "bottom_stop",
            "fixed_nut",
            "screw",
            "screwdriver_bit",
            "screwdriver_shaft",
            "screwdriver_taper",
        }:
            continue
        source_material = UsdShade.MaterialBindingAPI(
            stage.GetPrimAtPath(path + "/Geometry")
        ).ComputeBoundMaterial()[0]
        source_shader = source_material.ComputeSurfaceSource()[0]
        color = source_shader.GetInput("diffuseColor").Get()
        material = UsdShade.Material.Define(stage, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(
            stage, material.GetPath().AppendChild("Surface")
        )
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.85)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.32)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path + "/Geometry")).Bind(
            material
        )
    from demos.industrial.workshop import add_workshop

    add_workshop(
        stage,
        bench_size=(1.42, 1.04, 0.060),
        bench_center=(0.0, 0.0, -0.031),
        wall_side=1,
    )
    path = bundle / "episode.usdc"
    stage.GetRootLayer().Export(str(path))
    return path


def configure_presentation(stage, cameras=None):
    """Apply camera overrides without modifying the recorded motion."""
    from pxr import Gf, UsdGeom

    cameras = cameras or {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Camera" or prim.GetName() not in cameras:
            continue
        spec = cameras[prim.GetName()]
        position = np.asarray(spec["position"], dtype=float)
        direction = np.asarray(spec["look_target"]) - position
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, [0, 0, 1])
        right /= np.linalg.norm(right)
        quaternion = Rotation.from_matrix(
            np.column_stack((right, np.cross(right, direction), -direction))
        ).as_quat()
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*position.tolist()))
        prim.GetAttribute("xformOp:orient").Set(
            Gf.Quatd(float(quaternion[3]), Gf.Vec3d(*quaternion[:3].tolist()))
        )
        camera = UsdGeom.Camera(prim)
        focal = camera.GetVerticalApertureAttr().Get() / (
            2 * math.tan(math.radians(spec["vertical_fov_deg"]) / 2)
        )
        camera.GetFocalLengthAttr().Set(focal)


def _runtime_config(cfg, cache):
    """Keep generated asset files below this explicit execution output."""
    old = str(cfg["assets"]["cache_dir"]).rstrip("/")

    def relocate(value):
        if isinstance(value, str) and (value == old or value.startswith(old + "/")):
            return str(cache) + value[len(old) :]
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        return value

    return relocate(cfg)


def export_sequence(cfg, config_path, output, every, resolution, asset_cache=None):
    from .manual import build

    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    runtime_cfg = _runtime_config(cfg, asset_cache or output / "cache/assets")
    setup = build(runtime_cfg, config_path)
    world = setup._world
    fps = 1 / (setup.dt * every)
    steps = round(setup.duration / setup.dt)
    if steps % every:
        raise ValueError("capture stride must divide the full duration")
    capture = ScrewdriverCapture(output / "bundle", fps)
    capture.add_view("overview", cfg["render"]["camera"], resolution)
    capture.add_view("grip", cfg["render"]["ovrtx"]["grip_camera"], resolution)
    capture.add_view("closeup", cfg["render"]["ovrtx"]["closeup_camera"], resolution)
    verified = False
    try:
        setup.register(capture)
        setup.snapshot(capture, 0)
        capture.frame(0)
        for step in range(steps):
            setup.step(step * setup.dt, {})
            if (step + 1) % every == 0:
                setup.snapshot(capture, (step + 1) * setup.dt)
                capture.frame((step + 1) * setup.dt)
        setup.verify()
        verified = True
    finally:
        capture.close()
        setup.close()
        if not verified:
            (output / "capture-failed.json").write_text(
                json.dumps(
                    {"status": "failed", "observations": world.trace},
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    path = capture.export_animation(fps)
    return {
        "status": "passed",
        "stage": str(path),
        "fps": fps,
        "frames": len(capture.samples),
        "duration_s": setup.duration,
        "simulation_dt_s": setup.dt,
        "simulation_steps": steps,
        "native_steps": world.step_count,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "final": world.observe(),
        "peak_grip_force_N": world.peak_grip_force,
        "peak_slot_force_N": world.peak_slot_force,
        "maximum_thread_error_m": max(
            abs(item["thread_error_m"]) for item in world.trace
        ),
        "minimum_palm_down_cosine": min(
            item["palm_down_cosine"] for item in world.trace
        ),
        "maximum_palm_rotation_error_rad": max(
            item["palm_rotation_error_rad"] for item in world.trace
        ),
        "maximum_blade_tip_error_m": max(
            item["blade_tip_error_m"] for item in world.trace
        ),
        "maximum_tool_tilt_rad": max(item["tool_tilt_rad"] for item in world.trace),
        "maximum_screw_tilt_rad": max(item["screw_tilt_rad"] for item in world.trace),
        "maximum_screw_lateral_m": max(item["screw_lateral_m"] for item in world.trace),
        "manual_drive": {
            "seated_s": world.finish_at,
            "peak_arm_speed_rad_s": world.peak_arm_speed.tolist(),
            "peak_hand_overlap_m": world.peak_hand_overlap,
            "peak_applied_tool_or_screw_load": world.max_external_load,
            "model_actuators": world.model.nu,
            "equalities": [
                world.model.equality(i).name for i in range(world.model.neq)
            ],
        },
        "model_boundary": {
            "solver": "Newton SolverMuJoCo rigid contact and dynamic robot articulation",
            "thread": "passive feed/spin equality and dry friction; lateral translation and tilt are dynamic and contact the nut bore; individual flanks are not resolved",
            "actuation": "FR3 and Sharpa fingers twist and release one free rigid tool. The flat blade transmits torque through contact with an open-ended slot.",
            "fixtures": "fixed plate, nut, jaws, bottom stop and bench; no shaft rings, post or guide",
            "renderer": "native OVRTX replays measured rigid transforms without advancing physics",
        },
        "samples": capture.samples,
        "observations": world.trace,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs/power_screwdriver.yaml",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Replay an existing capture directory")
    parser.add_argument("--frames", nargs="+", help="Inclusive frame ranges for previews (e.g. 0 36:42)")
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument(
        "--asset-cache",
        type=Path,
        help="Optional shared generated-asset cache under Harness output",
    )
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--view", choices=("film", "overview", "closeup", "grip", "both"), default="film"
    )
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-device")
    parser.add_argument("--oidn-library", type=Path)
    args = parser.parse_args(argv)
    if (
        args.every < 1
        or args.samples < 1
        or min(args.width, args.height) < 1
        or args.width % 2
        or args.height % 2
    ):
        parser.error("stride, samples and even image dimensions must be positive")
    output = args.out.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"capture output must be fresh: {output}")
    if args.replay:
        if args.capture_only:
            parser.error("--replay cannot be combined with --capture-only")
        bundle = args.replay.resolve() / "bundle"
        manifest = json.loads((bundle / "manifest.json").read_text())
        if manifest["source"]["demo"] != "power-screwdriver":
            parser.error("expected a power-screwdriver capture")
        if (bundle.parent / "capture-failed.json").exists():
            print("WARNING: replaying a capture that failed physical verification", flush=True)
        stage = bundle / "episode.usdc"
        if not stage.is_file():
            stage = export_captured_animation(bundle, manifest["fps"])
        report = {"stage": stage, "fps": manifest["fps"], "frames": manifest["frames"]}
        output.mkdir(parents=True)
    else:
        config = args.config.expanduser().resolve()
        cfg = yaml.safe_load(config.read_text())
        report = export_sequence(
            cfg,
            config,
            output,
            args.every,
            (args.width, args.height),
            args.asset_cache.expanduser().resolve() if args.asset_cache else None,
        )
        (output / "capture.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if args.capture_only:
            print(report["stage"])
            return 0
    from litchisim.render.ovrtx.stage import render_usd

    from .presentation import build_look

    look = build_look(report["stage"], output, film=args.view == "film")
    views = ["overview", "closeup"] if args.view == "both" else [args.view]

    def render_range(view, first, last, dest):
        return render_usd(
            Path(report["stage"]),
            dest,
            start=first,
            end=last,
            write_png=bool(args.frames),
            fps=report["fps"],
            resolution=(args.width, args.height),
            samples=args.samples,
            camera_name="camera_" + ("overview" if view == "film" else view),
            environment=look,
            studio_lights=False,
            texture_streaming=False,
            path_tracing_caches=False,
            denoise=args.oidn_library is None,
            device=args.second_device
            if view == "closeup" and args.second_device
            else args.device,
            python=args.python,
            oidn_library=args.oidn_library,
        )

    def render(view):
        dest = output / view
        if not args.frames:
            return render_range(view, 0, report["frames"] - 1, dest)
        for span in args.frames:
            bounds = span.split(":")
            first, last = int(bounds[0]), int(bounds[-1])
            render_range(view, max(0, first - 3), last, dest / str(first))
        return dest

    if args.second_device and len(views) == 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, views))
    else:
        videos = [render(view) for view in views]
    print(json.dumps(dict(zip(views, map(str, videos))), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
