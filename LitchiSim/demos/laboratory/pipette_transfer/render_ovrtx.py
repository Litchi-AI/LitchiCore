"""Capture conservative dropper transfer and render native OVRTX previews."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from litchisim.engine.frontend.base import Frontend


class LaboratoryStage(Frontend):
    def __init__(self, output, fps, cfg, resolution):
        from pxr import Gf, Usd, UsdGeom

        self.pair = cfg.get("paired", False)
        self.path = output
        self.stage = Usd.Stage.CreateNew(str(output))
        self.stage.SetTimeCodesPerSecond(fps)
        self.stage.SetFramesPerSecond(fps)
        self.stage.SetInterpolationType(Usd.InterpolationTypeHeld)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, "/World").GetPrim())
        self.meshes, self.used, self.scalars, self.samples = {}, set(), {}, []
        for name, spec in [
            ("LaboratoryCamera", cfg["render"]["camera"]),
            ("DropperCloseup", cfg["render"]["closeup"]),
        ]:
            position = np.asarray(spec["position"], dtype=float)
            forward = np.asarray(spec["look_target"]) - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            rotation = Rotation.from_matrix(
                np.column_stack((right, up, -forward))
            ).as_quat()
            camera = UsdGeom.Camera.Define(self.stage, "/World/" + name)
            camera.AddTranslateOp().Set(Gf.Vec3d(*position))
            camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Quatd(float(rotation[3]), Gf.Vec3d(*rotation[:3]))
            )
            aperture = 20.955 * resolution[1] / resolution[0]
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateVerticalApertureAttr(aperture)
            camera.CreateFocalLengthAttr(
                aperture / (2 * math.tan(math.radians(spec["vertical_fov_deg"]) / 2))
            )
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.002, 20.0))

    def add_mesh(self, name, vertices, indices, color=(0.8, 0.8, 0.85), **kwargs):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        from litchisim.render.ovrtx.usd import safe_prim_name

        path = "/World/" + safe_prim_name(name, self.used)
        root = UsdGeom.Xform.Define(self.stage, path)
        mesh = UsdGeom.Mesh.Define(self.stage, path + "/Geometry")
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32))
        )
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        normals = kwargs.get("normals")
        if normals is None:
            normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
        normals = np.asarray(normals, dtype=np.float32)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        material = UsdShade.Material.Define(self.stage, path + "/Material")
        shader = UsdShade.Shader.Define(self.stage, path + "/Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*map(float, color))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        colors = kwargs.get("vertex_colors")
        if colors is not None:
            colors = np.asarray(colors, dtype=np.float32)[:, :3]
            if colors.max() > 1:
                colors /= 255.0
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            ).Set(Vt.Vec3fArray.FromNumpy(colors))
            reader = UsdShade.Shader.Define(self.stage, path + "/Material/Colors")
            reader.CreateIdAttr("UsdPrimvarReader_float3")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
            shader.GetInput("diffuseColor").ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
        if name.startswith("glass/"):
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.14)
            shader.GetInput("roughness").Set(0.045)
            shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.47)
        elif name.startswith("liquid/"):
            shader.GetInput("roughness").Set(0.075)
            shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.333)
        elif name.startswith("robot/"):
            shader.GetInput("roughness").Set(0.32)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        self.meshes[name] = dict(
            mesh=mesh,
            vertices=vertices,
            faces=faces,
            dynamic=False,
            translate=root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
            orient=root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble),
            pose=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )

    def add_deformable_mesh(self, name, vertices, indices, **kwargs):
        self.add_mesh(name, vertices, indices, **kwargs)
        self.meshes[name]["dynamic"] = True

    def update_dynamic_mesh(self, name, vertices, indices, **kwargs):
        self.meshes[name].update(
            vertices=np.asarray(vertices, dtype=np.float32),
            faces=np.asarray(indices, dtype=np.int32).reshape(-1, 3),
            dynamic=True,
        )

    def update_pose(self, name, pos, quat):
        self.meshes[name]["pose"] = np.r_[pos, quat].astype(float)

    def update_scalar(self, name, value):
        if not math.isfinite(value):
            raise ValueError(f"nonfinite observation: {name}")
        self.scalars[name] = float(value)

    def frame(self, t):
        from pxr import Gf, UsdGeom, Vt

        frame = len(self.samples)
        if self.pair:
            from .two_droppers import view
            from litchisim.render.scene_camera import look_rotation

            eye, aim = view(t)
            q = look_rotation(np.array(eye), aim, [0.0, 0.0, 1.0])
            cam = self.stage.GetPrimAtPath("/World/LaboratoryCamera")
            cam.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*eye), frame)
            cam.GetAttribute("xformOp:orient").Set(
                Gf.Quatd(float(q[3]), Gf.Vec3d(*q[:3])), frame
            )
        for name, item in self.meshes.items():
            pose = item["pose"]
            if (
                not np.isfinite(pose).all()
                or abs(np.linalg.norm(pose[3:]) - 1.0) > 1.0e-5
            ):
                raise ValueError("invalid laboratory pose: " + name)
            item["translate"].Set(Gf.Vec3d(*pose[:3]), frame)
            item["orient"].Set(Gf.Quatd(float(pose[6]), Gf.Vec3d(*pose[3:6])), frame)
            if not item["dynamic"]:
                continue
            v, f, mesh = item["vertices"], item["faces"], item["mesh"]
            if not np.isfinite(v).all():
                raise ValueError("nonfinite laboratory geometry: " + name)
            visible = bool(np.ptp(v, axis=0).max() > 1.0e-7)
            previous = item.get("visible")
            item["visible"] = visible
            UsdGeom.Imageable(mesh).CreateVisibilityAttr().Set(
                "inherited" if visible else "invisible", frame
            )
            if not visible and previous is False:
                continue
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v), frame)
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), frame
            )
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel()), frame)
            # Collapse absorbed/unreleased droplets as well as hiding them:
            # retained geometry must not remain in a renderer's shadow BVH.
            normals = (
                trimesh.Trimesh(v, f, process=False).vertex_normals.astype(np.float32)
                if visible
                else np.zeros_like(v)
            )
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals), frame)
            mesh.CreateExtentAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.array([v.min(0), v.max(0)], np.float32)),
                frame,
            )
        self.samples.append(dict(time_s=float(t), **self.scalars))

    def close(self):
        if self.samples:
            self.stage.SetStartTimeCode(0)
            self.stage.SetEndTimeCode(len(self.samples) - 1)
            self.stage.GetRootLayer().Save()


def capture(cfg, path, fps, resolution):
    from .scene import build

    setup = build(cfg)
    task = setup.runtime_backend
    stride = round(1 / (setup.dt * fps))
    if stride < 1 or not math.isclose(stride * setup.dt * fps, 1.0, rel_tol=1.0e-6):
        raise ValueError("capture FPS must divide the simulation step rate")
    frontend = LaboratoryStage(path, fps, cfg, resolution)
    try:
        setup.register(frontend)
        setup.snapshot(frontend, 0.0)
        frontend.frame(0.0)
        for i in range(round(setup.duration / setup.dt)):
            setup.step(i * setup.dt, {})
            if (i + 1) % stride == 0:
                setup.snapshot(frontend, (i + 1) * setup.dt)
                frontend.frame((i + 1) * setup.dt)
        result = setup.verify()
    finally:
        frontend.close()
        setup.close()
    if cfg.get("paired"):
        return dict(
            status="passed",
            frames=len(frontend.samples),
            fps=fps,
            measurements=result,
            robot_control="Panda effort control with Wuji compliance and free pipettes",
            bulb_model="spring cheeks with gas pressure feedback and gravitational liquid loading",
            events=task.events,
            samples=frontend.samples,
        )
    return dict(
        status="passed",
        frames=len(frontend.samples),
        fps=fps,
        liquid_model="isothermal_air_Poiseuille_tip_hydrostatic_reservoirs_capillary_detachment",
        drop_flight="native_Newton_SolverSemiImplicit",
        robot_control="scripted_FR3_IK_and_fixed_kinematic_instrument_attachment",
        bulb_model="prescribed_reduced_order_compression_no_solved_finger_contact",
        maximum_ik_error_m=task.robot.maximum_ik_error,
        robot_calibration=dict(
            bulb_squeeze_angle_rad=task.robot.squeeze_angle,
            open_hand_q=task.robot.rest.tolist(),
            compressed_hand_q=task.robot.closed.tolist(),
        ),
        maximum_liquid_balance_error_m3=task.max_balance_error,
        maximum_aspirated_ul=task.maximum_loaded * 1.0e9,
        received_ul=task.received * 1.0e9,
        spilled_ul=task.spilled * 1.0e9,
        minimum_tip_neck_clearance_m=task.minimum_neck_clearance,
        events=task.events,
        samples=frontend.samples,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "configs/pipette_transfer.yaml",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--view", choices=("overview", "closeup", "both"), default="both"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--oidn-library", type=Path)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--replay", type=Path, help="Reuse a verified capture directory")
    parser.add_argument(
        "--frames", nargs=2, type=int, action="append", metavar=("FIRST", "LAST"),
        help="Inclusive source range, repeatable for stills and clips",
    )
    parser.add_argument("--png", action="store_true", help="Keep lossless rendered frames")
    parser.add_argument(
        "--recorded-camera", action="store_true", help="Keep the original paired shot list"
    )
    args = parser.parse_args(argv)
    from .scene import effective_config

    cfg = effective_config(yaml.safe_load(args.config.read_text()), args.config)
    cfg["sim"]["device"] = args.device
    if args.fps is None:
        args.fps = cfg["render"]["fps"]
    if args.capture_only and args.replay:
        parser.error("--capture-only and --replay are mutually exclusive")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("FPS must be positive and finite")
    if (
        min(args.width, args.height, args.samples) < 1
        or args.width % 2
        or args.height % 2
    ):
        parser.error("use positive samples and positive even resolution")
    output = args.out.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite nonempty output: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    recording = args.replay.expanduser().resolve() if args.replay else output
    source = recording / "pipette_transfer.usdc"
    if args.replay:
        report = json.loads((recording / "capture.json").read_text())
        if (
            report["status"] != "passed"
            or report["fps"] != args.fps
            or yaml.safe_load((recording / "config.yaml").read_text()) != cfg
        ):
            parser.error("replay requires a passed capture with matching configuration and FPS")
    else:
        (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        try:
            report = capture(
                cfg, source, args.fps, (args.width, args.height)
            )
        except Exception as error:
            (output / "failure.json").write_text(
                json.dumps(dict(status="failed", error=repr(error)), indent=2) + "\n"
            )
            raise
        report["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
        (output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.capture_only:
        print(source)
        return
    from litchisim.render.ovrtx.stage import render_usd

    look = {}
    if cfg.get("paired"):
        from .bench import laboratory_layer

        look = dict(
            environment=laboratory_layer(source, output, report, args.recorded_camera),
            studio_lights=False,
            texture_streaming=False,
            max_bounces=12,
        )
    views = ["overview", "closeup"] if args.view == "both" else [args.view]
    for view in views:
        for first, last in args.frames or [(0, report["frames"] - 1)]:
            folder = output / view
            if args.frames:
                folder /= f"{first:06d}-{last:06d}"
            video = render_usd(
                source, folder, start=first, end=last,
                fps=args.fps,
                resolution=(args.width, args.height),
                samples=args.samples,
                camera_name="LaboratoryCamera" if view == "overview" else "DropperCloseup",
                device=args.device,
                python=args.python,
                ffmpeg=args.ffmpeg,
                oidn_library=args.oidn_library,
                denoise=args.oidn_library is None,
                path_tracing_caches=False,
                write_png=args.png,
                **look,
            )
            print(video, flush=True)


if __name__ == "__main__":
    main()
