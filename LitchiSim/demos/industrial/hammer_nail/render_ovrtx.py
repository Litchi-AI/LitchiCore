"""Capture the hammer-and-nail task and render its measured poses with OVRTX."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend


class HammerCapture(OVRTXCaptureFrontend):
    """Record native contact observations and the same rigid poses used for display."""

    def __init__(self, output: Path, fps: float):
        super().__init__(output, default_camera="overview", meta={"demo": "hammer-nail", "fps": fps})
        self.values = {}
        self.samples = []

    def add_mesh(self, name, vertices, indices, **kwargs):
        colors = kwargs.get("vertex_colors")
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)
            # Runtime NPZ/robot colors can be byte-encoded material factors.
            # USD displayColor requires normalized floating-point RGB.
            kwargs["vertex_colors"] = colors / 255.0 if colors.max() > 1.0 else colors
        super().add_mesh(name, vertices, indices, **kwargs)

    def update_scalar(self, name, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"nonfinite hammer observation {name}")
        self.values[name] = value

    def frame(self, time_s):
        super().frame(time_s)
        self.samples.append({"time_s": float(time_s), **self.values})

    def add_view(self, name, spec, resolution):
        position = np.asarray(spec["position"], dtype=float)
        direction = np.asarray(spec["look_target"], dtype=float) - position
        direction /= np.linalg.norm(direction)
        right = np.cross(direction, spec.get("up", [0, 0, 1]))
        right /= np.linalg.norm(right)
        up = np.cross(right, direction)
        quaternion = Rotation.from_matrix(np.column_stack((right, up, -direction))).as_quat()
        width, height = resolution
        horizontal = 20.955
        vertical = horizontal * height / width
        fy = 0.5 * height / math.tan(math.radians(spec.get("vertical_fov_deg", 38)) / 2)
        self.add_camera(name, width=width, height=height,
            intrinsic_matrix=np.array([[fy, 0, width/2], [0, fy, height/2], [0, 0, 1]]),
            horizontal_aperture=horizontal, vertical_aperture=vertical,
            focal_length=fy * horizontal / width, clipping_range_m=(0.005, 20.0))
        self.update_camera_pose(name, position, quaternion)

    def export_animation(self, fps):
        """Time-sample the captured transforms; no simulation runs here."""
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

        manifest = json.loads((self.out_dir / "manifest.json").read_text())
        stage = Usd.Stage.Open(str(self.out_dir / "scene.usda"))
        stage.SetTimeCodesPerSecond(fps)
        stage.SetFramesPerSecond(fps)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(len(self.samples) - 1)
        stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        objects = {item["name"]: item for item in manifest["objects"]}
        for index, item in enumerate(manifest["objects"]):
            path = "/World/envs/env_0/" + item["prim_name"]
            prim = stage.GetPrimAtPath(path)
            for frame, poses in enumerate(self._object_poses):
                pose = poses[index]
                prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pose[:3].tolist()), frame)
                prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame)

        # The measured hammer stores separate head/handle factors as two color
        # groups. Preserve that partition and give only the head a steel shader.
        material = UsdShade.Material.Define(stage, "/World/Looks/ToolSteel")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.60, .62, .66))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(.90)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.28)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        hammer = self.meshes["tools/hammer"]
        colors = hammer["vertex_colors"]
        head = (colors[:, 2] > colors[:, 0])[hammer["faces"]].all(axis=1)
        if not head.any() or head.all():
            raise ValueError("hammer asset must retain separate metal and handle colors")
        for name in ("tools/hammer", "tools/nail"):
            mesh_path = "/World/envs/env_0/" + objects[name]["prim_name"] + "/Geometry"
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
            if name == "tools/hammer":
                subset = UsdGeom.Subset.CreateGeomSubset(mesh, "MetalHead", UsdGeom.Tokens.face,
                    Vt.IntArray.FromNumpy(np.flatnonzero(head).astype(np.int32)), "materialBind")
                UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.nonOverlapping)
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            else:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        from demos.industrial.workshop import add_workshop

        table_index = objects["table_support"]["index"]
        add_workshop(
            stage, bench_size=np.ptp(self.meshes["table_support"]["vertices"], axis=0),
            bench_center=self._object_poses[0][table_index][:3], wall_side=-1,
        )
        path = self.out_dir / "episode.usdc"
        stage.GetRootLayer().Export(str(path))
        return path


def export_sequence(cfg, config_path, output, fps, resolution):
    from .scene import HammerTask

    task = HammerTask(cfg, config_path)
    setup = task.setup()
    stride = round(1 / (setup.dt * fps))
    steps = round(setup.duration / setup.dt)
    if stride < 1 or not math.isclose(stride * setup.dt * fps, 1, rel_tol=1e-6) or steps % stride:
        raise ValueError("capture FPS must divide both the simulation rate and the full duration")
    capture = HammerCapture(output, fps)
    render = cfg["render"]
    capture.add_view("overview", render["camera"], resolution)
    closeup = render.get("ovrtx", {}).get("closeup_camera", {
        "position": [0.80, 0.43, 0.39], "look_target": [0.41, 0.0, 0.115], "vertical_fov_deg": 34})
    capture.add_view("closeup", closeup, resolution)
    verified = False
    try:
        setup.register(capture)
        setup.snapshot(capture, 0.0)
        capture.frame(0.0)
        for step in range(steps):
            setup.step(step * setup.dt, {})
            if (step + 1) % stride == 0:
                setup.snapshot(capture, (step + 1) * setup.dt)
                capture.frame((step + 1) * setup.dt)
        setup.verify()
        verified = True
    finally:
        capture.close()
        setup.close()
        if not verified:
            (output.parent / "capture-failed.json").write_text(json.dumps({"status": "failed", "samples": capture.samples}, indent=2, allow_nan=False) + "\n")
    path = capture.export_animation(fps)
    # Frame samples alone miss brief impacts. Preserve the integration-rate
    # measurements within 40 ms of contact as well as the per-blow statistics.
    np.savetxt(output.parent / "contacts.csv", task.monitor.pulses, delimiter=",",
               header="time_s,axial_force_N,additional_depth_m", comments="")
    return {
        "status": "passed", "stage": str(path), "frames": len(capture.samples), "fps": fps,
        "duration_s": setup.duration, "simulation_dt_s": setup.dt, "simulation_steps": steps,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "model_boundary": {
            "tools": "MuJoCo free hammer, guided nail with axial dry friction",
            "grasp": "driven jaws with profiled inserts and Coulomb contact",
            "robot": "joint torque control with impact feedback",
            "renderer": "native OVRTX, recorded poses only",
        },
        "verification": task.report(), "impact_events": task.monitor.events,
        "samples": capture.samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[3] / "configs/hammer_nail.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=40)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--view", choices=("overview", "closeup", "both", "film"), default="both")
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--replay", type=Path, help="Existing HammerCapture episode.usdc, without a new solve")
    parser.add_argument("--frames", nargs="+", metavar="START:STOP", help="Source ranges, stop exclusive")
    parser.add_argument("--png", action="store_true", help="Keep lossless source frames alongside the video")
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
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.replay:
        if args.capture_only:
            parser.error("--capture-only and --replay cannot be combined")
        source = args.replay.expanduser().resolve()
    else:
        report = export_sequence(cfg, config, output / "bundle", args.fps, (args.width, args.height))
        (output / "capture.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.capture_only:
            print(report["stage"])
            return 0
        source = Path(report["stage"])

    from litchisim.render.ovrtx.stage import render_usd
    from .look import workshop

    stage, lighting, count = workshop(source, output, cfg, config, args.fps)
    ranges = []
    for span in args.frames or [f"0:{count}"]:
        first, stop = map(int, span.split(":"))
        if not 0 <= first < stop <= count:
            parser.error(f"invalid source range {span}")
        ranges.append((first, stop))

    views = ["overview", "closeup"] if args.view == "both" else [args.view]

    def render(view):
        videos = []
        for first, stop in ranges:
            folder = output / view
            if len(ranges) > 1:
                folder /= f"{first:06d}-{stop-1:06d}"
            videos.append(render_usd(
                stage, folder, start=first, end=stop - 1, fps=args.fps,
                resolution=(args.width, args.height), samples=args.samples,
                environment=lighting, studio_lights=False, denoise=args.oidn_library is None,
                texture_streaming=False, path_tracing_caches=False, write_png=args.png,
                camera_name="camera_" + view,
                device=args.second_device if view == "closeup" and args.second_device else args.device,
                python=args.python, oidn_library=args.oidn_library))
        return videos[0] if len(videos) == 1 else videos

    if args.second_device and len(views) == 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, views))
    else:
        videos = [render(view) for view in views]
    print(json.dumps(dict(zip(views, videos)), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
