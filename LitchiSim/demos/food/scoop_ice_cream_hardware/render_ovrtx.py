"""Path trace recorded bulk-material states with the camera fitted to the hardware crop."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from demos.food.scoop_ice_cream.render_ovrtx import ice_cream_surface, omni_ice_cream
from demos.household.courier_bag.export_replay import (
    _material,
    _mesh,
    _points,
    _vertex_normals,
    _xform_samples,
)
from litchisim.render.ovrtx.stage import render_usd

from . import counter
from .camera import fit_camera
from .capture import DEFAULT_CONFIG, capture
from .surface import TraySurface
from .workcell import LOOKS, robot_finish, static_parts, tool_parts


def studio(path):
    """Lights of the default freezer-counter scene."""
    counter.light(path)


def pedestal_studio(path):
    """Softboxes of the FR3 pedestal scene."""
    scene = Usd.Stage.CreateNew(str(path))
    sky = scene.DefinePrim("/Studio/Sky", "DomeLight")
    sky.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(480.0)
    hdri = counter.sky_texture(path)
    sky.CreateAttribute("inputs:texture:file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(hdri))
    sky.CreateAttribute("inputs:texture:format", Sdf.ValueTypeNames.Token).Set("latlong")
    UsdGeom.Xformable(sky).AddRotateZOp().Set(177.0)
    sky.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.98, 1.0))
    focus = Gf.Vec3d(0.48, 0, 0.1)
    for k, eye, w, h, power, color in (
        ("Window", (-0.01, -0.39, 0.83), 0.74, 0.52, 1650.0, (1.0, 0.96, 0.90)),
        ("Rim", (0.93, 0.58, 0.70), 0.66, 0.25, 1300.0, (0.89, 0.95, 1.0)),
        ("Front", (1.20, -0.24, 0.57), 0.62, 0.62, 640.0, (1.0, 1.0, 1.0)),
        ("Reflector", (0.18, 0.13, 0.80), 0.70, 0.075, 630.0, (1.0, 1.0, 1.0)),
    ):
        light = scene.DefinePrim("/Studio/" + k, "RectLight")
        for name, value in (("width", w), ("height", h), ("intensity", power)):
            light.CreateAttribute("inputs:" + name, Sdf.ValueTypeNames.Float).Set(value)
        light.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        light.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        UsdGeom.Xformable(light).AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), focus, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        )
    scene.GetRootLayer().Save()


def author(capture, stagepath, view, only=None):
    cfg = yaml.safe_load((capture / "config.yaml").read_text())
    if not json.loads((capture / "audit.json").read_text())["passed"]:
        raise ValueError("unverified native rollout")
    stage = Usd.Stage.CreateNew(str(stagepath))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    fps = cfg["render"]["fps"]
    with np.load(capture / "states.npz") as data:
        particles = data["particles"]
        tools = data["tool"]
        robots = data["robot"]
        rest = data["rest"]
    if only is not None and not 0 <= only < len(particles):
        raise ValueError(f"frame must be between 0 and {len(particles) - 1}")
    frame_ids = list(range(len(particles))) if only is None else [only]
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(frame_ids[0])
    stage.SetEndTimeCode(frame_ids[-1])
    models = json.loads((capture / "robot.json").read_text())
    _xform_samples(stage, "/World/Utensil", tools[frame_ids], frame_ids)
    for i in range(len(models)):
        _xform_samples(stage, "/World/Arm_" + str(i), robots[frame_ids, i], frame_ids)
    if "fr3" in cfg:
        pedestal_scene(stage, cfg, capture, models, particles, rest, tools, frame_ids)
    else:
        with np.load(capture / "robot.npz") as geom:
            vanilla = counter.dress(stage, cfg, models, geom)
        surface = TraySurface(rest, cfg)
        counter.write_surface(stage, ((j, surface(particles[j], tools[j])) for j in frame_ids), vanilla)
        counter.relative_assets(stage)
    aim_camera(stage, cfg, stagepath, view)
    stage.GetRootLayer().Save()
    return fps, frame_ids[0], frame_ids[-1]


def pedestal_scene(stage, cfg, capture, models, particles, rest, tools, frame_ids):
    materials = {
        name: _material(stage, name, color=c, roughness=r, metallic=m) for name, (c, r, m) in LOOKS.items()
    }
    style = cfg["render"]["ice_cream"]
    materials["vanilla"] = omni_ice_cream(stage, "/World/Looks/FrozenVanilla", style)

    def model(path, mesh, finish):
        # Preserve sharp transitions at the paper rim, panel edges and adapter.
        sharp = finish in {"kraft", "wood", "wall", "rubber"}
        normals = None if sharp else mesh.vertex_normals
        _mesh(stage, path, mesh.faces, materials[finish], mesh.vertices, normals=normals)

    for name, mesh, mat in static_parts(cfg):
        model("/World/" + name, mesh, mat)
    for name, mesh, mat in tool_parts(cfg):
        model("/World/Utensil/" + name, mesh, mat)
    with np.load(capture / "robot.npz") as geom:
        for i, (name, color) in enumerate(models):
            path = "/World/Arm_" + str(i)
            v, f = geom["v" + str(i)], geom["f" + str(i)]
            _mesh(
                stage,
                path + "/Visual",
                f,
                materials[robot_finish(name, color)],
                v,
                normals=None if name == "carrier" or name.startswith("cup_") else _vertex_normals(v, f),
            )
    surface = None
    for j in frame_ids:
        # The spoonful and the bed share one surface extracted from the live particles.
        v, f = ice_cream_surface(particles[j], rest, cfg, tools[j])
        n = _vertex_normals(v, f)
        if surface is None:
            surface = _mesh(stage, "/World/NativeMaterial", f, materials["vanilla"])
        _points(surface, v, n, j)
        surface.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), j)
        surface.GetFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(f, np.int32).ravel()), j
        )


def aim_camera(stage, cfg, stagepath, view):
    if view == "film" and "fr3" not in cfg:
        counter.film_view(stage, "/World/HardwareView")
        return
    camera = UsdGeom.Camera.Define(stage, "/World/HardwareView")
    if "fr3" in cfg:
        # The FR3 capture uses a rolled 16:9 camera over the shared pedestal.
        if view == "side":
            eye = Gf.Vec3d(0.54278814, -0.48028057, 0.46542878)
            target = Gf.Vec3d(0.354, 0.068, 0.144)
            up = Gf.Vec3d(0, 0, 1)
            lens = 59.0
        else:
            eye = Gf.Vec3d(0.89511186, -0.30019490, 0.69330203)
            target = eye - Gf.Vec3d(0.65688517, -0.33763398, 0.67416998)
            up = Gf.Vec3d(-0.60674808, 0.29410543, 0.73848410)
            lens = 30.96081
        pose = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
        vertical = 20.25
    elif view == "side":
        eye = Gf.Vec3d(0.857, -0.115, 0.362)
        target = Gf.Vec3d(0.48, 0.010, 0.085)
        pose = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
        lens, vertical = 43.0, 20.25
    else:
        T, lens, alignment = fit_camera(cfg)
        pose = Gf.Matrix4d(T.T.tolist())
        vertical = 36.0 * 480 / 755.0
        stagepath.with_suffix(".camera.json").write_text(json.dumps(alignment, indent=2))
    camera.AddTransformOp().Set(pose)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(vertical)
    camera.CreateFocalLengthAttr(lens)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 12.0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--capture", type=Path, help="Replay an existing verified episode")
    source.add_argument("--hardness", type=float, help="Simulate with relative hardness from 0.5 to 1.5")
    p.add_argument("--frame", type=int, help="Single frame index starting at zero")
    p.add_argument("--camera", choices=("hardware", "side", "film"), default="hardware")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--python", type=Path, help="Python interpreter for the isolated OVRTX worker")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    recording = a.capture
    if recording is None:
        recording = a.out / "capture"
        capture(a.config, recording, a.device, a.hardness)
    cfg = yaml.safe_load((recording / "config.yaml").read_text())
    width, height = (1920, 1080) if a.camera != "hardware" or "fr3" in cfg else (1812, 1152)
    path = a.out / "episode.usdc"
    fps, start, end = author(recording.resolve(), path.resolve(), a.camera, a.frame)
    env = a.out / "softboxes.usda"
    fr3 = "fr3" in cfg
    if fr3:
        pedestal_studio(env.resolve())
    else:
        studio(env.resolve())
        counter.keep_grain(env.resolve(), a.spp)
    render_usd(
        path.resolve(),
        (a.out / "render").resolve(),
        start=start,
        end=end,
        fps=fps,
        resolution=(a.width or width, a.height or height),
        samples=a.spp,
        python=a.python,
        device=a.device,
        denoise=True,
        camera_name="HardwareView",
        write_png=True,
        environment=env.resolve(),
        studio_lights=False,
        background_color=(0.42, 0.45, 0.47) if fr3 else None,
    )


if __name__ == "__main__":
    main()
