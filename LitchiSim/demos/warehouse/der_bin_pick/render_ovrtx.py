"""Solve cable pickup and render the measured rod geometry through OVRTX."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from litchisim.engine.frontend.base import Frontend


def set_lens_path(camera, spec, fps):
    """Dolly from the crimp socket to a view of the suspended lead."""
    from pxr import Gf

    if "approach" not in spec:
        return
    start, end, distance_ratio, *look = spec["approach"]
    final = np.asarray(spec["position"], float)
    first = np.asarray(look, float) + distance_ratio * (final - spec["look_target"])
    op = camera.GetPrim().GetAttribute("xformOp:translate")
    for i in range(round(start * fps), round(end * fps) + 1):
        u = np.clip((i / fps - start) / (end - start), 0.0, 1.0)
        pos = first + (final - first) * u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        op.Set(Gf.Vec3d(*pos.tolist()), i)


class CableStage(Frontend):
    """Direct animated USD exporter; curves preserve the simulated centerlines."""

    def __init__(self, output, fps, cfg, resolution):
        from pxr import Gf, Usd, UsdGeom

        self.path = output
        self.stage = Usd.Stage.CreateNew(str(output))
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, "/World").GetPrim())
        self.meshes, self.curves, self.used = {}, {}, set()
        self.values, self.samples, self.line_samples, self.pose_samples = {}, [], [], []
        for name, spec in [
            ("CableCamera", cfg["render"]["camera"]),
            ("CableCloseup", cfg["render"]["closeup"]),
        ]:
            position = np.asarray(spec["position"], float)
            forward = np.asarray(spec["look_target"], float) - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            rotation = Rotation.from_matrix(
                np.column_stack((right, np.cross(right, forward), -forward))
            ).as_quat()
            camera = UsdGeom.Camera.Define(self.stage, "/World/" + name)
            camera.AddTranslateOp().Set(Gf.Vec3d(*position.tolist()))
            camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(float(rotation[3]), Gf.Vec3d(*rotation[:3].tolist()))
            )
            aperture = 20.955 * resolution[1] / resolution[0]
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateVerticalApertureAttr(aperture)
            camera.CreateFocalLengthAttr(
                aperture / (2 * math.tan(math.radians(spec["vertical_fov_deg"]) / 2))
            )
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20))
            set_lens_path(camera, spec, fps)

    def material(self, prim, color, vertex_colors=None, mesh=None):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

        path = prim.GetPath().AppendChild("Material")
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path.AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        diffuse.Set(Gf.Vec3f(*map(float, color)))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        if vertex_colors is not None:
            colors = np.asarray(vertex_colors, np.float32)[:, :3]
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            ).Set(Vt.Vec3fArray.FromNumpy(colors))
            reader = UsdShade.Shader.Define(self.stage, path.AppendChild("Color"))
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
            diffuse.ConnectToSource(reader.ConnectableAPI(), "result")
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), **kwargs):
        import trimesh
        from pxr import UsdGeom, Vt

        from litchisim.render.ovrtx.usd import safe_prim_name

        root = UsdGeom.Xform.Define(
            self.stage, "/World/" + safe_prim_name(name, self.used)
        )
        mesh = UsdGeom.Mesh.Define(self.stage, root.GetPath().AppendChild("Geometry"))
        vertices = np.asarray(vertices, np.float32)
        faces = np.asarray(indices, np.int32)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32))
        )
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        normals = np.asarray(
            trimesh.Trimesh(vertices, faces, process=False).vertex_normals, np.float32
        )
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if not name.startswith("robot/"):
            # Keep square edges on the moulded bin lips and connector details.
            tris = vertices[faces]
            normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-12)
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
        self.material(mesh.GetPrim(), color, kwargs.get("vertex_colors"), mesh)
        self.meshes[name] = {
            "translate": root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
            "orient": root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
            "pose": None,
            "path": str(root.GetPath()),
        }

    def add_lines(self, name, n_strips, points_per_strip, color, radius):
        from pxr import UsdGeom, Vt

        from litchisim.render.ovrtx.usd import safe_prim_name

        curve = UsdGeom.BasisCurves.Define(
            self.stage, "/World/" + safe_prim_name(name, self.used)
        )
        curve.CreateTypeAttr(UsdGeom.Tokens.cubic)
        curve.CreateBasisAttr(UsdGeom.Tokens.bspline)
        curve.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
        curve.CreateCurveVertexCountsAttr(
            Vt.IntArray([points_per_strip + 4] * n_strips)
        )
        curve.CreateWidthsAttr(Vt.FloatArray([2 * radius]))
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.material(curve.GetPrim(), color)
        self.curves[name] = {"curve": curve, "points": None}

    def update_lines(self, name, strips):
        points = np.asarray(strips, np.float32).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError(f"nonfinite cable geometry: {name}")
        self.curves[name]["points"] = points.copy()

    def update_pose(self, name, pos, quat):
        self.meshes[name]["pose"] = np.r_[pos, quat].astype(float)

    def update_scalar(self, name, value):
        if not math.isfinite(value):
            raise ValueError(f"nonfinite cable signal: {name}")
        self.values[name] = float(value)

    def frame(self, time_s):
        from pxr import Gf, Vt

        frame = len(self.samples)
        for item in self.meshes.values():
            pose = item["pose"]
            if pose is None or not np.isfinite(pose).all():
                raise ValueError("missing or invalid robot mesh pose")
            item["translate"].Set(Gf.Vec3d(*pose[:3].tolist()), frame)
            item["orient"].Set(
                Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6].tolist())), frame
            )
        for item in self.curves.values():
            item["curve"].GetPointsAttr().Set(
                Vt.Vec3fArray.FromNumpy(
                    np.pad(item["points"], ((2, 2), (0, 0)), mode="edge")
                ),
                frame,
            )
        self.samples.append({"time_s": float(time_s), **self.values})
        self.line_samples.append(
            np.stack([item["points"] for item in self.curves.values()])
        )
        self.pose_samples.append(
            np.stack([item["pose"] for item in self.meshes.values()])
        )

    def close(self):
        self.stage.SetStartTimeCode(0)
        self.stage.SetEndTimeCode(len(self.samples) - 1)
        self.stage.GetRootLayer().Save()


def export_sequence(cfg, config_path, output, fps, resolution):
    from .scene import build

    dt = float(cfg["sim"]["dt"])
    stride = round(1 / (fps * dt))
    steps = round(float(cfg["sim"]["duration"]) / dt)
    if stride < 1 or steps % stride or not math.isclose(stride * dt * fps, 1):
        raise ValueError("capture FPS must divide simulation rate and duration")
    setup = build(cfg)
    capture = CableStage(output, fps, cfg, resolution)
    verified = False
    try:
        setup.register(capture)
        setup.snapshot(capture, 0)
        capture.frame(0)
        for step in range(steps):
            setup.step(step * dt, {})
            if (step + 1) % stride == 0:
                setup.snapshot(capture, (step + 1) * dt)
                capture.frame((step + 1) * dt)
        setup.verify()
        verified = True
    finally:
        capture.close()
        if setup.close is not None:
            setup.close()
        if not verified:
            (output.parent / "capture-failed.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "samples": capture.samples,
                    },
                    indent=2,
                )
                + "\n"
            )
    np.savez_compressed(
        output.parent / "trajectory.npz",
        time_s=np.array([s["time_s"] for s in capture.samples]),
        cable_points=np.asarray(capture.line_samples),
        mesh_poses=np.asarray(capture.pose_samples),
    )
    return {
        "status": "passed",
        "stage": str(output),
        "frames": len(capture.samples),
        "fps": fps,
        "simulation_steps": steps,
        "simulation_dt_s": dt,
        "metrics": setup.runtime_backend.metrics,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "mesh_paths": {name: item["path"] for name, item in capture.meshes.items()},
        "physics": {
            "cables": "Newton VBD contact, grooved crimp, coiled leads and tray",
            "grasp": "kinematic pads, contact only, no weld",
            "robot": "prescribed Panda IK with collision pads driven by finger FK",
            "render": "OVRTX evaluates captured geometry without advancing physics",
        },
        "samples": capture.samples,
    }


def dress(output, report):
    """Write the render-only assembly station around a finished capture. Returns its layer and the record."""
    from litchisim.render.ovrtx.film import new_stage

    from .look import station, subject

    folder = output / "station"
    (folder / "maps").mkdir(parents=True)
    record = subject.Record(output, report)
    scene = station.Scene(
        new_stage(folder / "station.usdc", frames=record.frames, fps=record.fps)
    )
    station.finishes(scene, folder / "maps")
    for name in station.REPLACED:
        subject.hide(scene, record.paths[f"bench/{name}"])
    subject.robot(scene, record)
    subject.fittings(scene, record)
    subject.cables(scene, record)
    station.build(scene, folder / "maps")
    scene.save()
    return folder / "station.usdc", record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs/der_bin_pick.yaml",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--second-device")
    parser.add_argument("--oidn-library", type=Path)
    parser.add_argument(
        "--record",
        type=Path,
        help="render the finished capture in this directory instead of solving again",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=("overview", "closeup", "film"),
        default=("overview", "closeup"),
        help="film is the 1920x1080 take with its own camera, size and sampling",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="render the captured geometry in the neutral studio, without the station",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.fps) or args.fps <= 0 or args.samples < 1:
        parser.error("FPS and samples must be positive")
    if args.plain and "film" in args.views:
        parser.error("the film take needs the station")
    if min(args.width, args.height) < 1 or args.width % 2 or args.height % 2:
        parser.error("resolution must contain positive even dimensions")
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.record:
        for name in ("config.yaml", "episode.usdc", "trajectory.npz", "capture.json"):
            shutil.copyfile(args.record / name, output / name)
        report = json.loads((output / "capture.json").read_text())
        report["stage"] = str(output / "episode.usdc")
    else:
        config = args.config.expanduser().resolve()
        cfg = yaml.safe_load(config.read_text())
        (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        report = export_sequence(
            cfg, config, output / "episode.usdc", args.fps, (args.width, args.height)
        )
        (output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.capture_only:
        print(report["stage"])
        return 0
    from litchisim.render.ovrtx.stage import render_usd

    from .look import film

    look = {}
    if not args.plain:
        station, record = dress(output, report)
        look = dict(
            environment=station, studio_lights=False, path_tracing_caches=False
        )

    def render(view):
        if view == "film":
            return film.render(output, record, station, args)
        camera, device = (
            ("CableCamera", args.device)
            if view == "overview"
            else ("CableCloseup", args.second_device or args.device)
        )
        return render_usd(
            Path(report["stage"]),
            output / view,
            start=0,
            end=report["frames"] - 1,
            fps=report["fps"],
            resolution=(args.width, args.height),
            samples=args.samples,
            camera_name=camera,
            device=device,
            python=args.python,
            oidn_library=args.oidn_library,
            denoise=args.oidn_library is None,
            **look,
        )

    views = args.views
    if args.second_device:
        with ThreadPoolExecutor(max_workers=2) as pool:
            videos = list(pool.map(render, views))
    else:
        videos = list(map(render, views))
    print(json.dumps(dict(zip(views, map(str, videos))), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
