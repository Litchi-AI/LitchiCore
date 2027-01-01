"""Capture the scripted tomato harvest and render its solved poses with OVRTX."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend

from .scene import CAMERA_FRUSTUM, WRIST_CAMERA_FRUSTUMS, build


class TomatoCapture(OVRTXCaptureFrontend):
    """Record task signals and meshes, excluding diagnostic camera frustums."""

    def __init__(self, output: Path, fps: float):
        super().__init__(
            output,
            default_camera="overview",
            meta={
                "demo": "cherry-tomato-pick",
                "fps": fps,
            },
        )
        self.values = {}
        self.samples = []
        self.deformable = {}
        self.deformation_samples = []
        self.diagnostics = {CAMERA_FRUSTUM, *WRIST_CAMERA_FRUSTUMS.values()}

    def add_mesh(self, name, vertices, indices, **kwargs):
        colors = kwargs.get("vertex_colors")
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            kwargs["vertex_colors"] = colors / 255.0 if colors.max() > 1 else colors
        # Newton's prepared textures use top-left image coordinates; USD's st
        # convention starts at the bottom left. Preserve atlas seam vertices.
        if kwargs.get("texcoords") is not None:
            uv = np.asarray(kwargs["texcoords"], dtype=np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]
            kwargs["texcoords"] = uv
        super().add_mesh(name, vertices, indices, **kwargs)

    def add_deformable_mesh(self, name, vertices, indices, **kwargs):
        self.add_mesh(name, vertices, indices, **kwargs)
        self.deformable[name] = np.asarray(vertices, dtype=np.float32).copy()

    def update_mesh(self, name, vertices, normals=None):
        if name not in self.deformable:
            raise ValueError(f"unregistered deformable tomato mesh: {name}")
        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.shape != self.deformable[name].shape or not np.isfinite(vertices).all():
            raise ValueError(f"invalid fixed-topology tomato deformation: {name}")
        self.deformable[name] = vertices.copy()

    def add_lines(self, name, *args, **kwargs):
        if name not in self.diagnostics:
            raise NotImplementedError(f"unhandled physical line geometry: {name}")

    def update_lines(self, name, *args, **kwargs):
        if name not in self.diagnostics:
            raise NotImplementedError(f"unhandled physical line update: {name}")

    def update_scalar(self, name, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite tomato signal: {name}")
        self.values[name] = value

    def frame(self, time_s):
        super().frame(time_s)
        self.samples.append({"time_s": float(time_s), **self.values})
        self.deformation_samples.append({name: vertices.copy()
                                         for name, vertices in self.deformable.items()})

    def add_view(self, name, spec, resolution):
        from scipy.spatial.transform import Rotation

        position = np.asarray(spec["position"], dtype=float)
        direction = np.asarray(spec["look_target"], dtype=float) - position
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        quat = Rotation.from_matrix(np.column_stack((right, up, -direction))).as_quat()
        width, height = resolution
        aperture = 20.955
        fy = height / (2 * math.tan(math.radians(spec.get("vertical_fov_deg", 38)) / 2))
        self.add_camera(
            name,
            width=width,
            height=height,
            intrinsic_matrix=np.array(
                [[fy, 0, width / 2], [0, fy, height / 2], [0, 0, 1]]
            ),
            horizontal_aperture=aperture,
            vertical_aperture=aperture * height / width,
            focal_length=fy * aperture / width,
            clipping_range_m=(0.005, 20),
        )
        self.update_camera_pose(name, position, quat)

    def add_work_surface(self, ground_z):
        import trimesh

        # Display the existing infinite physical ground as a finite workbench.
        mesh = trimesh.creation.box(extents=[1.6, 1.6, 0.05])
        self.add_mesh(
            "environment/worktop",
            mesh.vertices,
            mesh.faces,
            color=(0.48, 0.52, 0.55),
            solid=True,
        )
        self.update_pose(
            "environment/worktop",
            np.array([0.2, 0, ground_z - 0.025]),
            np.array([0, 0, 0, 1]),
        )
        self.set_source_metadata(
            "environment/worktop",
            {
                "role": "environment",
                "dynamic": False,
                "physics": "display of configured infinite ground plane",
            },
        )

    def export_animation(self, fps):
        from pxr import Gf, Usd, UsdGeom, UsdShade

        manifest = json.loads((self.out_dir / "manifest.json").read_text())
        stage = Usd.Stage.Open(str(self.out_dir / "scene.usda"))
        stage.SetTimeCodesPerSecond(fps)
        stage.SetFramesPerSecond(fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(len(self.samples) - 1)
        stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        for index, item in enumerate(manifest["objects"]):
            prim = stage.GetPrimAtPath("/World/envs/env_0/" + item["prim_name"])
            if item["name"] in self.deformable:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(prim.GetPath().AppendChild("Geometry")))
                for frame, deformations in enumerate(self.deformation_samples):
                    points = deformations[item["name"]]
                    mesh.GetPointsAttr().Set(points.tolist(), frame)
                    mesh.GetExtentAttr().Set([points.min(axis=0).tolist(), points.max(axis=0).tolist()], frame)
            for frame, poses in enumerate(self._object_poses):
                pose = poses[index]
                prim.GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(*pose[:3].tolist()), frame
                )
                prim.GetAttribute("xformOp:orient").Set(
                    Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame
                )
            if item["metadata"].get("role") == "object":
                material, _ = UsdShade.MaterialBindingAPI(
                    stage.GetPrimAtPath(prim.GetPath().AppendChild("Geometry"))
                ).ComputeBoundMaterial()
                if material:
                    shader = UsdShade.Shader(
                        stage.GetPrimAtPath(material.GetPath().AppendChild("Surface"))
                    )
                    shader.GetInput("roughness").Set(0.30)
        # Keep calibrated wrist cameras synchronized with the same robot poses.
        for index, camera in enumerate(manifest["cameras"]):
            prim = stage.GetPrimAtPath("/World/envs/env_0/" + camera["prim_name"])
            if not prim:
                raise ValueError(f"missing camera transform: {camera['prim_name']}")
            for frame, poses in enumerate(self._camera_poses):
                pose = poses[index]
                prim.GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(*pose[:3].tolist()), frame
                )
                prim.GetAttribute("xformOp:orient").Set(
                    Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame
                )
        path = self.out_dir / "episode.usdc"
        stage.GetRootLayer().Export(str(path))
        return path


def export_sequence(cfg, config_path, output, fps, resolution, *, allow_incomplete=False):
    """Solve once, validate the harvest, then export the measured geometry."""
    cfg = copy.deepcopy(cfg)
    config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    # Offline OVRTX needs mesh poses, not the three Newton RGB-D rasterizers.
    cfg["camera"]["sensor"]["enabled"] = False
    cfg["wrist_cameras"]["sensor"]["enabled"] = False
    # OVRTX reads scene snapshots directly; keep the separate rasterizer's
    # non-colliding display shapes out of the per-step update path.
    cfg["render"]["update_newton_visuals"] = False
    cfg["recording"]["enabled"] = False
    cfg["assets"]["cache_dir"] = str(output.parent / "cache")
    steps = round(float(cfg["sim"]["duration"]) / float(cfg["sim"]["dt"]))
    stride = round(1 / (float(cfg["sim"]["dt"]) * fps))
    if (
        stride < 1
        or steps % stride
        or not math.isclose(stride * float(cfg["sim"]["dt"]) * fps, 1, rel_tol=1e-6)
    ):
        raise ValueError("capture FPS must divide simulation rate and duration")
    setup = build(cfg, config_path)
    capture = TomatoCapture(output, fps)
    views = cfg["render"]["ovrtx"]
    capture.add_view("overview", views["overview_camera"], resolution)
    capture.add_view("closeup", views["closeup_camera"], resolution)
    if not cfg.get("tableware", {}).get("tabletop", {}).get("enabled", False):
        capture.add_work_surface(float(cfg["solver"].get("ground_z", 0)))
    verified = False
    verification_error = None
    steps_ran = 0
    try:
        setup.register(capture)
        setup.snapshot(capture, 0)
        capture.frame(0)
        for step in range(steps):
            setup.step(step * setup.dt, {})
            steps_ran = step + 1
            stopped = setup.should_stop is not None and setup.should_stop()
            if steps_ran % stride == 0 or stopped or steps_ran == steps:
                t = (step + 1) * setup.dt
                setup.snapshot(capture, t)
                capture.frame(t)
                if math.isclose(t % 2.0, 0.0, abs_tol=1e-8) or stopped:
                    print(f"Tomato capture: {t:.3f}s, {len(capture.samples)} frames, "
                          f"phase={capture.values.get('task/phase_index')}, "
                          f"target={capture.values.get('task/harvest_target_index')}", flush=True)
            if stopped:
                break
        try:
            setup.verify()
        except RuntimeError as error:
            if not allow_incomplete:
                raise
            verification_error = str(error)
            print(f"Tomato task verification: {verification_error}", flush=True)
        verified = True
    finally:
        capture.close()
        setup.close()
        if not verified:
            (output.parent / "capture-failed.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "samples": capture.samples,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    return {
        "status": "passed" if verification_error is None else "incomplete",
        "verification_error": verification_error,
        "stage": str(capture.export_animation(fps)),
        "frames": len(capture.samples),
        "fps": fps,
        "duration_s": steps_ran * setup.dt,
        "simulation_dt_s": setup.dt,
        "simulation_steps": steps_ran,
        "harvest_sequence": cfg.get("harvest_sequence", {"enabled": False}),
        "config_sha256": config_sha256,
        "effective_config": cfg,
        "physics": {
            "robot": "prescribed dual-FR3/Wuji2 FK/IK with kinematic hand collisions",
            "fruit": (
                "independent rigid hulls for all split fruits on a supported branch"
                if cfg["scene"].get("interactive_cluster")
                else "independent selected harvest fruits, with support from scene.support_mode"
            ),
            "detachment": (
                "same-fruit pinch and motion, compliant pedicel, sustained tension and peel"
                if cfg["scene"].get("interactive_cluster")
                else "grasp and motion gates, sustained tensile overload, optional compliant beam"
            ),
            "grasp": "solved fingertip/fruit friction contacts; no fruit weld",
            "after_fracture": "configured scripted hold or deposit/return sequence; contact integration continues",
            "renderer": "native OVRTX replay; no simulation advancement",
        },
        "omitted_diagnostics": sorted(capture.diagnostics),
        "samples": capture.samples,
    }


def _presentation(report, cfg, output):
    """Compose the propagation bench only for the supported single-pick scene."""
    if not (cfg["scene"].get("interactive_cluster") and cfg.get("indoor_environment", {}).get("enabled")):
        return {}
    from .greenhouse import build_environment

    layer = build_environment(Path(report["stage"]), output, cfg)
    return dict(environment=layer, studio_lights=False, path_tracing_caches=False, texture_streaming=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs/cherry_tomato_pick.yaml",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=50)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--view", choices=("overview", "closeup", "both"), default="both"
    )
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--duration", type=float, help="Bound simulation seconds for a preview")
    parser.add_argument("--allow-incomplete", action="store_true", help="Export an explicitly incomplete preview when task verification fails")
    parser.add_argument("--python", type=Path, help="Isolated OVRTX worker interpreter")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-device")
    parser.add_argument("--oidn-library", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0 or args.samples < 1:
        parser.error("FPS and samples must be positive")
    if min(args.width, args.height) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must contain positive even dimensions")
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    config = args.config.expanduser().resolve()
    cfg = yaml.safe_load(config.read_text())
    if args.duration is not None:
        if not math.isfinite(args.duration) or args.duration <= 0:
            parser.error("duration must be finite and positive")
        cfg["sim"]["duration"] = args.duration
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    report = export_sequence(
        cfg, config, output / "bundle", args.fps, (args.width, args.height),
        allow_incomplete=args.allow_incomplete,
    )
    (output / "capture.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if args.capture_only:
        print(report["stage"])
        return 0
    from litchisim.render.ovrtx.stage import render_usd

    views = ("overview", "closeup") if args.view == "both" else (args.view,)

    look = _presentation(report, cfg, output)

    def render(view):
        device = (
            args.second_device
            if view == "closeup" and args.second_device
            else args.device
        )
        return render_usd(
            Path(report["stage"]),
            output / view,
            start=0,
            end=report["frames"] - 1,
            fps=args.fps,
            resolution=(args.width, args.height),
            samples=args.samples,
            light_scale=float(cfg["render"]["ovrtx"].get("light_scale", 1.0)),
            camera_name="camera_" + view,
            device=device,
            python=args.python,
            denoise=args.oidn_library is None,
            oidn_library=args.oidn_library,
            **look,
        )

    if args.second_device and len(views) == 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, views))
    else:
        videos = [render(view) for view in views]
    print(json.dumps(dict(zip(views, map(str, videos))), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
