"""Build the render-only front yard of ``household/shovel_snow`` (``shovel_snow.usdc`` beside this file).

    python data/runtime/shovel_snow/set/build_set.py [--config configs/shovel_snow.yaml]

A paved walk in front of a clapboard house on a clear winter morning: the walk is cleared behind the
robot and still covered ahead of it, shovelled banks line both sides, steps lead up to the door, a picket
fence and trees stand beyond the lawn. Everything is laid out in the shovel's start frame (``u`` along the
push, ``v`` to the left, origin at the blade lip; ``motion.lip_start`` and ``motion.yaw_deg``). Nothing here
is simulated or touches the robot, the tool or the simulated snow. Deterministic.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from scipy.spatial.transform import Rotation
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE)]
from demos.household.shovel_snow.relief import relief_np  # noqa: E402
from litchisim.render.ovrtx.film import look_at, matrix, vec3, write_mesh  # noqa: E402
from litchisim.render.ovrtx.solids import unit  # noqa: E402
from litchisim.render.ovrtx.usd import set_mdl_surface  # noqa: E402
from parts import bare_tree, box, branches, conifer, grid, merged, shrub, smooth, tube  # noqa: E402
from site_house import build_house, neighbour  # noqa: E402
from site_snow import build_snow, scatter_clods  # noqa: E402
from sky import sky_image, write_hdr  # noqa: E402

E = "/Environment"
SITE = f"{E}/Site"


class Site:
    """The USD stage, its materials, and meshes given in the (u, v, z) frame."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetDefaultPrim(UsdGeom.Xform.Define(self.stage, E).GetPrim())
        UsdGeom.Scope.Define(self.stage, f"{E}/Looks")
        yaw = float(cfg["motion"]["yaw_deg"])
        self.lip = np.array([*cfg["motion"]["lip_start"], 0.0])
        self.turn = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        site = UsdGeom.Xform.Define(self.stage, SITE)
        site.AddTranslateOp().Set(Gf.Vec3d(*self.lip))
        site.AddRotateZOp().Set(yaw)
        self.materials = {}

    def material(self, name, kind, **params):
        """Define a material of ``looks.mdl``; returns its shader."""
        path = f"{E}/Looks/{name}"
        self.materials[name] = UsdShade.Material.Define(self.stage, path)
        set_mdl_surface(self.materials[name], f"{path}/Surface", "./looks.mdl", kind, params)
        return UsdShade.Shader.Get(self.stage, f"{path}/Surface")

    def mesh(self, name, meshes, material, root=SITE):
        """One object from a list of (points, faces, normals)."""
        return write_mesh(self.stage, f"{root}/{name}", *merged(meshes), material=self.materials[material])

    def snow_field(self, name, u_range, v_range, res, height, region=None):
        """Snow height field with the shared relief; cells without snow or outside ``region`` are left out."""
        axes = [np.linspace(lo, hi, max(2, int(round((hi - lo) / res)) + 1)) for lo, hi in (u_range, v_range)]
        U, V = np.meshgrid(*axes, indexing="ij")
        Z, rough, keep = height(U, V)
        p = np.stack((U, V, Z), -1)
        n = unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
        steep = smooth(0.30, 0.60, 1.0 - n[..., 2])
        broken = np.maximum(rough, steep)
        world = p.reshape(-1, 3) @ self.turn.T + self.lip
        p += relief_np(world, broken.ravel(), (steep * (rough < 1)).ravel()).reshape(U.shape)[..., None] * n
        if region is not None:
            keep = keep & region(U, V)
        mesh = self.mesh(name, [grid(*np.moveaxis(p, -1, 0), keep)], "snow")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("rough", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
            Vt.FloatArray.FromNumpy(grid(U, V, broken, keep)[0][:, 2].astype(np.float32)))

    def scatter(self, name, shapes, positions, rotations, scales, material):
        """Instances of ``shapes``, taken in turn."""
        inst = UsdGeom.PointInstancer.Define(self.stage, f"{SITE}/{name}")
        inst.CreatePrototypesRel().SetTargets([self.mesh(f"{name}/proto{k}", [shape], material).GetPath()
                                               for k, shape in enumerate(shapes)])
        inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy((np.arange(len(positions)) % len(shapes)).astype(np.int32)))
        inst.CreatePositionsAttr(vec3(positions))
        inst.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(w, x, y, z)
                                                   for x, y, z, w in Rotation.from_matrix(rotations).as_quat().tolist()]))
        inst.CreateScalesAttr(vec3(np.repeat(scales[:, None], 3, 1)))


def define_materials(site):
    s = site.cfg["set"]
    site.material("snow", "Snow", **site.cfg["render"]["look"]["materials"]["snow"]["params"])
    paving = site.material("paving", "Paving", **s["paving"])
    for name, file in (("diffuse", "diff"), ("rough", "rough"), ("normalmap", "nor_gl")):
        texture = paving.CreateInput(name, Sdf.ValueTypeNames.Asset)
        texture.Set(Sdf.AssetPath(f"./textures/concrete_pavers/concrete_pavers_{file}_2k.jpg"))
        texture.GetAttr().SetColorSpace("sRGB" if name == "diffuse" else "raw")
    boards = {     # tint, axis along and across the boards, pitch, variation, grain, roughness, dirt
        "siding": ([0.125, 0.160, 0.192], 1, 2, 0.115, 0.08, 0.10, 0.50, 0.30),
        "siding_side": ([0.125, 0.160, 0.192], 0, 2, 0.115, 0.08, 0.10, 0.50, 0.30),
        "trim": ([0.66, 0.66, 0.63], 2, 1, 0.31, 0.03, 0.05, 0.42, 0.30),
        "door": ([0.27, 0.115, 0.045], 2, 1, 0.13, 0.10, 0.45, 0.36, 0.15),
        "curtain": ([0.70, 0.64, 0.55], 2, 1, 10.0, 0.0, 0.06, 0.95, 0.0),
        "fence": ([0.40, 0.36, 0.31], 2, 0, 0.135, 0.18, 0.45, 0.75, 0.45),
        "bark": ([0.12, 0.095, 0.075], 2, 1, 10.0, 0.0, 0.60, 0.90, 0.40),
        "neighbour_a": ([0.38, 0.39, 0.38], 1, 2, 0.20, 0.10, 0.10, 0.60, 0.20),
        "neighbour_b": ([0.30, 0.10, 0.075], 1, 2, 0.20, 0.10, 0.10, 0.60, 0.20),
    }
    for name, (tint, along, across, pitch, variation, grain, roughness, dirt) in boards.items():
        shader = site.material(name, "Boards", tint=tint, pitch=pitch, variation=variation, grain=grain, roughness=roughness,
                               dirt=dirt, rime=0.9 if name == "bark" else 0.0)
        shader.CreateInput("along", Sdf.ValueTypeNames.Int).Set(along)
        shader.CreateInput("across", Sdf.ValueTypeNames.Int).Set(across)
    site.material("concrete", "Concrete")
    site.material("evergreen", "Foliage", tint=[0.050, 0.080, 0.028])
    site.material("needles", "Foliage", tint=[0.030, 0.052, 0.026])
    site.material("pane", "Pane")
    site.material("pane_dark", "Shell", tint=[0.02, 0.025, 0.03], roughness=0.12, wear=0.0, grime=0.0)
    site.material("room", "Glow", tint=[1.0, 0.56, 0.26], intensity=s["window_glow"])
    site.material("lamp", "Glow", tint=[1.0, 0.60, 0.28], intensity=s["lamp_glow"])
    site.material("status", "Glow", tint=[0.25, 0.75, 1.0], intensity=s["status_glow"])
    shells = {     # tint, roughness, metalness, wear, grime, scuff
        "iron": ([0.018, 0.018, 0.020], 0.45, 0.0, 0.2, 0.2, [0.2, 0.2, 0.2]),
        "metal": ([0.56, 0.55, 0.53], 0.32, 1.0, 0.4, 0.25, [0.6, 0.6, 0.6]),
        "rubber": ([0.022, 0.022, 0.023], 0.82, 0.0, 0.2, 0.5, [0.1, 0.1, 0.1]),
        "base_shell": ([0.070, 0.075, 0.080], 0.42, 0.0, 0.7, 0.5, [0.35, 0.36, 0.37]),
        "base_dark": ([0.016, 0.016, 0.017], 0.62, 0.0, 0.6, 0.5, [0.16, 0.16, 0.16]),
        "stop": ([0.55, 0.018, 0.012], 0.30, 0.0, 0.2, 0.1, [0.8, 0.4, 0.4]),
    }
    for name, (tint, roughness, metalness, wear, grime, scuff) in shells.items():
        site.material(name, "Shell", tint=tint, roughness=roughness, metalness=metalness, wear=wear, grime=grime, scuff=scuff,
                      dust=0.9 if name.startswith("base") else 0.0)


def build_fence(site):
    """Weathered pickets along the side of the lawn and across behind it, capped with snow."""
    rng = np.random.default_rng(21)
    wood, caps = [], []

    def run(start, length, line, along_u):
        def piece(s, offset, z, bevel):
            """A box given by its ranges along the run, beside its line, and in height."""
            a, b = np.add(start, s), np.add(line, offset)
            return box(*zip(*((a, b, z) if along_u else (b, a, z))), bevel)
        for s in np.arange(0, length, 2.3):
            wood.append(piece((s, s + 0.10), (-0.12, -0.02), (0.0, 1.22), 0.006))
            caps.append(piece((s - 0.01, s + 0.11), (-0.13, -0.01), (1.22, 1.22 + rng.uniform(0.05, 0.08)), 0.02))
        for z in (0.36, 0.92):
            wood.append(piece((0, length), (-0.02, 0.015), (z, z + 0.085), 0.003))
            caps.append(piece((0, length), (-0.020, 0.012), (z + 0.085, z + 0.107), 0.008))
        for s in np.arange(0.13, length, 0.135):
            h = 1.08 + rng.normal(0, 0.006)
            wood.append(piece((s, s + 0.072 + rng.normal(0, 0.001)), (0.016, 0.035), (0.10, h), 0.0025))
            if rng.random() < 0.85:
                caps.append(piece((s + 0.004, s + 0.068), (0.014, 0.037), (h, h + rng.uniform(0.010, 0.026)), 0.007))
    run(-13.0, 19.0, -4.9, True)
    run(-4.9, 3.9, -13.0, False)
    site.mesh("Fence", wood, "fence")
    site.mesh("FenceSnow", caps, "snow")


SHRUBS = [     # u, v, radius, height
    (-3.72, -1.22, 0.40, 0.62), (-3.66, -0.42, 0.44, 0.72), (-3.74, 0.42, 0.38, 0.58), (-3.70, 3.35, 0.42, 0.70),
    (-3.72, 4.20, 0.40, 0.60), (-3.66, 5.30, 0.46, 0.66), (-3.74, 6.40, 0.40, 0.74), (-3.70, 7.60, 0.44, 0.62)]
TREES = [      # u, v, model (0-2 bare, 3-4 spruce), scale
    (-10.5, -6.6, 3, 0.95), (-15.0, -7.2, 4, 1.25), (-17.5, -2.8, 3, 1.15), (-9.0, -8.8, 0, 1.1), (-13.5, -10.0, 1, 1.3),
    (-19.0, -11.0, 2, 1.4), (-22.0, -6.0, 0, 1.5), (-24.0, -3.0, 4, 1.5), (-7.0, -12.0, 4, 1.3), (-28.0, -12.0, 3, 1.7),
    (-16.0, -14.5, 0, 1.5), (-26.0, -18.0, 1, 1.6), (-10.0, -16.0, 1, 1.35), (-32.0, -7.5, 2, 1.7), (-20.0, -19.0, 4, 1.5),
    (-3.0, -11.5, 2, 1.15), (-34.0, -15.0, 4, 2.0), (-30.0, -22.0, 3, 2.0), (-5.0, -19.0, 0, 1.5), (-13.0, -22.0, 3, 1.8)]


def build_plants(site):
    rng = np.random.default_rng(22)
    for k, (u, v, r, h) in enumerate(SHRUBS):
        foliage, cap = shrub(rng, (u, v, 0.10 + 0.42 * h), (r, r * 1.08, h * 0.66))
        site.mesh(f"Shrub{k}", [foliage], "evergreen")
        site.mesh(f"ShrubSnow{k}", [cap], "snow")
    bark, snow = bare_tree(branches(rng, (-6.6, -3.7, 0.1), (0.03, -0.05, 1.0), 2.1, 0.11, 5))
    site.mesh("Maple", bark, "bark")
    site.mesh("MapleSnow", snow, "snow")
    # background trees: five models, referenced many times
    site.stage.CreateClassPrim(f"{E}/Trees")
    for k in range(5):
        if k < 3:
            wood, snow = bare_tree(branches(rng, (0, 0, 0), (0, 0, 1.0), rng.uniform(2.0, 2.6), 0.12, 4), 0.005)
        else:
            wood, snow = conifer(rng, 5.0, 1.45)
        site.mesh("Wood", wood, "bark" if k < 3 else "needles", root=f"{E}/Trees/T{k}")
        site.mesh("Snow", snow, "snow", root=f"{E}/Trees/T{k}")
    for k, (u, v, model, scale) in enumerate(TREES):
        tree = UsdGeom.Xform.Define(site.stage, f"{SITE}/Tree{k}")
        tree.AddTranslateOp().Set(Gf.Vec3d(u, v, 0.1))
        tree.AddRotateZOp().Set(float(rng.uniform(0, 360)))
        tree.AddScaleOp().Set(Gf.Vec3f(scale * float(rng.uniform(0.9, 1.1))))
        for part in ("Wood", "Snow"):
            site.stage.DefinePrim(f"{SITE}/Tree{k}/{part}", "Mesh").GetReferences().AddInternalReference(
                f"{E}/Trees/T{model}/{part}")


def build_base(site):
    """A low mobile platform under the carrier (``robot.source_mounts.base_link``)."""
    mount = site.cfg["robot"]["source_mounts"]["base_link"]
    root = f"{E}/MobileBase"
    platform = UsdGeom.Xform.Define(site.stage, root)
    platform.AddTranslateOp().Set(Gf.Vec3d(*mount["pos"][:2], 0.0))
    x, y, z, w = map(float, mount["quat_xyzw"])
    platform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    h = float(mount["pos"][2])
    metal = [box((-0.20, -0.25, h - 0.014), (0.20, 0.25, h - 0.001), 0.003)]                # mounting plate and its bolts
    metal += [tube([(a, b, h - 0.003), (a, b, h + 0.004)], 0.0085, 6) for a in (-0.17, 0.17) for b in (-0.22, 0.22)]
    dark = [box((-0.392, -0.312, 0.062), (0.392, 0.312, 0.104), 0.014),                     # bumper
            box((-0.34, -0.26, 0.045), (0.34, 0.26, 0.10), 0.006)]                          # belly pan
    for s in (-1, 1):                                                                       # access panel gaps
        y0, y1 = sorted((s * 0.3055, s * 0.3062))
        dark += [box((a, y0, 0.112), (a + 0.0035, y1, h - 0.030), 0.0002) for a in (-0.205, 0.2015)]
        dark.append(box((0.383, s * 0.13 - 0.085, 0.122), (0.3868, s * 0.13 + 0.085, 0.140), 0.001))
    dark.append(tube([(-0.31, 0.22, h - 0.016), (-0.31, 0.22, h + 0.001)], 0.027, 24))      # collar of the stop button
    cable = np.array([(-0.27, -0.10, h - 0.012), (-0.25, -0.10, h + 0.03), (-0.20, -0.08, h + 0.045), (-0.14, -0.05, h + 0.02)])
    t, knots = np.linspace(0, 1, 18), np.linspace(0, 1, len(cable))
    dark.append(tube(np.stack([np.interp(t, knots, cable[:, c]) for c in range(3)], -1), 0.0055, 10))
    tyres = []
    for a in (0.27, -0.27):
        for b, s in ((0.262, 1), (-0.262, -1)):
            tyres.append(tube([(a, b + d, 0.06) for d in (-0.03, -0.024, 0.024, 0.03)], [0.053, 0.060, 0.060, 0.053], 40))
            metal.append(tube([(a, b + s * 0.028, 0.06), (a, b + s * 0.034, 0.06)], 0.026, 20))
    site.mesh("Shell", [box((-0.385, -0.305, 0.100), (0.385, 0.305, h - 0.012), 0.022)], "base_shell", root)
    site.mesh("Dark", dark, "base_dark", root)
    site.mesh("Tyres", tyres, "rubber", root)
    site.mesh("Metal", metal, "metal", root)
    site.mesh("Stop", [tube([(-0.31, 0.22, h - 0.016), (-0.31, 0.22, h + 0.016)], 0.019, 24)], "stop", root)
    site.mesh("Light", [box((0.384, -0.035, 0.1285), (0.3872, 0.035, 0.1335), 0.0008)], "status", root)


def build_light(site):
    """A clear-sky dome and a low sun off the left shoulder of the house."""
    s = site.cfg["set"]
    azimuth, elevation = np.radians(s["sun_azimuth_deg"]), np.radians(s["sun_elevation_deg"])
    to_sun = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    write_hdr(HERE / "hdri" / s["hdri"], sky_image(site.turn @ to_sun))
    dome = UsdLux.DomeLight.Define(site.stage, f"{E}/Sky")
    dome.CreateTextureFileAttr(f"./hdri/{s['hdri']}")
    dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
    dome.CreateIntensityAttr(s["sky_intensity"])
    dome.CreateColorAttr(Gf.Vec3f(*s["sky_color"]))
    UsdGeom.Xformable(dome).AddRotateZOp().Set(s["sky_rotate_deg"])
    sun = UsdLux.DistantLight.Define(site.stage, f"{SITE}/Sun")
    sun.CreateIntensityAttr(s["sun_intensity"])
    sun.CreateAngleAttr(s["sun_angle_deg"])
    sun.CreateColorAttr(Gf.Vec3f(*s["sun_color"]))
    pose = look_at(to_sun, (0.0, 0.0, 0.0))
    pose[:3, 3] = 0.0                       # a distant light only has a direction
    UsdGeom.Xformable(sun).AddTransformOp().Set(matrix(pose))


def build(cfg, out: Path):
    site = Site(cfg)
    define_materials(site)
    U, V = np.meshgrid(np.linspace(-4.3, 4.5, 23), np.linspace(-1.35, 3.3, 13), indexing="ij")
    site.mesh("Paving", [grid(U, V, np.full_like(U, -0.001))], "paving")      # 1 mm below the MPM ground plane
    build_snow(site)
    scatter_clods(site)
    build_house(site)
    build_fence(site)
    build_plants(site)
    neighbour(site, "Neighbour0", -24.0, -13.5, 7.5, 9.0, 3.0, "neighbour_a")
    neighbour(site, "Neighbour1", -36.0, -4.5, 9.0, 8.0, 3.2, "neighbour_b")
    neighbour(site, "Neighbour2", -12.0, -27.0, 9.0, 8.0, 3.0, "neighbour_b")
    build_base(site)
    build_light(site)
    site.stage.GetRootLayer().Export(str(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/shovel_snow.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "shovel_snow.usdc")
    args = ap.parse_args()
    build(yaml.safe_load(args.config.read_text()), args.out)
    print("wrote", args.out)
