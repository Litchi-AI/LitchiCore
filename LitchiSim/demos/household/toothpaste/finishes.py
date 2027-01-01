"""Local material maps. Lengths used for the surface patterns are in mm."""

from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import map_coordinates

from litchisim.render.ovrtx.usd import set_mdl_surface


def coordinates(mesh, uv, interpolation="faceVarying"):
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))


def texture(sc, material, name, channel, pixels):
    """Store maps with their owning layer. Scalar inputs use the red channel."""
    path = Path(sc.s.GetRootLayer().realPath).with_name(f"{name}_{channel}.png")
    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(path, compress_level=2)
    root = material.GetPath()
    ty = Sdf.ValueTypeNames
    reader = UsdShade.Shader.Define(sc.s, root.AppendChild("uv"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", ty.Token).Set("st")
    reader.CreateOutput("result", ty.Float2)
    src = UsdShade.Shader.Define(sc.s, root.AppendChild(channel))
    src.CreateIdAttr("UsdUVTexture")
    src.CreateInput("file", ty.Asset).Set("./" + path.name)
    space = "sRGB" if channel == "diffuseColor" else "raw"
    src.CreateInput("sourceColorSpace", ty.Token).Set(space)
    for axis in "ST":
        src.CreateInput("wrap" + axis, ty.Token).Set("repeat")
    src.CreateInput("st", ty.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    if channel == "normal":
        src.CreateInput("scale", ty.Float4).Set(Gf.Vec4f(2))
        src.CreateInput("bias", ty.Float4).Set(Gf.Vec4f(-1))
    out = src.CreateOutput("r", ty.Float) if pixels.ndim == 2 else src.CreateOutput("rgb", ty.Float3)
    surface = UsdShade.Shader.Get(sc.s, root.AppendChild("surface"))
    if channel == "normal":
        surface.CreateInput("normal", ty.Normal3f)
    surface.GetInput(channel).ConnectToSource(out)


def normals(height):
    dy, dx = np.gradient(height)
    return 127.5 * (1 + np.stack([-dx, dy, np.ones_like(dy)], axis=-1))


def quartz(sc, stone):
    """Warm, honed limestone with small mineral clusters and patchy water rings."""
    n = 2048
    rng = np.random.default_rng(719)
    v, u = np.mgrid[:n, :n].astype("f") / n

    def grain(count):
        source = rng.standard_normal((count, count), dtype="f")
        return map_coordinates(source, [v * count, u * count], order=1, mode="grid-wrap")

    clouds = grain(6) + 0.46 * grain(17) + 0.23 * grain(51)
    grit = grain(238) + 0.73 * grain(574)
    fine = rng.standard_normal((n, n), dtype="f")
    chips = (grit - 1.14).clip(0, 1.7) - 0.6 * (-grit - 1.3).clip(0, 1.5)
    seam = np.exp(-np.abs(2 * clouds + .16 * grit) * 11)
    # Water spots affect the polish more than the colour of the stone.
    marks = np.zeros_like(u)
    for x, y, r in [(119, 144, 30), (115, 145, 30), (-150, 86, 34)]:
        distance = np.hypot((u - .5) * 555 - x, (.5 - v) * 555 - y)
        marks += np.exp(-((distance - r) / .83)**2) * (.6 + .4 * grit).clip(0, 1)
    tone = 12 * clouds + 6 * grit + 6 * fine - 39 * chips + 23 * seam + 9 * marks
    material = sc.coat(stone, "rubber")
    texture(sc, material, "quartz", "diffuseColor", tone[..., None] + [161, 152, 138])
    texture(sc, material, "quartz", "roughness", 81 + 12 * grit + 8 * clouds + 48 * marks)
    texture(sc, material, "quartz", "normal", normals(.032 * fine - .105 * chips))
    # Replay gives the worktop one face-corner UV set. Use the same physical
    # pitch on the top and edges of the stone.
    for prim in sc.s.GetPrimAtPath("/World").GetChildren():
        if prim.IsA(UsdGeom.Mesh) and prim.HasAttribute("primvars:st"):
            m = UsdGeom.Mesh(prim)
            f = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            corners = np.asarray(m.GetPointsAttr().Get())[f]
            side = np.ptp(corners, axis=1).argmin(axis=1)
            coords = np.stack([corners[i][:, [d for d in range(3) if d != axis]]
                               for i, axis in enumerate(side)])
            coordinates(m, coords / .555 + .5)


def pearl(sc, color):
    """A wet dielectric skin over a softly scattering mint paste."""
    mat = sc.coat(color, "gel")
    set_mdl_surface(mat, mat.GetPath().AppendChild("Pearl"), "OmniSurface.mdl",
                    "OmniSurface", dict(
                        diffuse_reflection_color=color,
                        diffuse_reflection_weight=.94,
                        specular_reflection_roughness=.21,
                        specular_reflection_ior=1.43,
                        enable_diffuse_transmission=True,
                        subsurface_weight=.32,
                        subsurface_transmission_color=(.29, .85, .79),
                        subsurface_scattering_color=(.37, .86, .77),
                        subsurface_scale=.00075,
                        coat_weight=.65, coat_roughness=.105, coat_ior=1.39,
                    ))


def plastics(sc, white, grip, accent, cup):
    """Distinguish rubber, moulded polymer and satin robot shells."""
    from demos.industrial.insole_trimming.replay import CARBON, CERAMIC, RUBBER, STEEL

    rng = np.random.default_rng(311)
    v, u = np.mgrid[-512:512, -512:512].astype("f") / 16
    pore = rng.standard_normal(u.shape, dtype="f")
    # A partial thumb print in the gloss, with faint handling scratches.
    radii = np.hypot(.9 * u, .69 * v + 1.4 * np.cos(.24 * u))
    wipe = np.exp(-.014 * (u*u + v*v)) * (.6 + .4 * np.cos(14 * radii))
    scuffs = np.zeros_like(pore)
    for _ in range(26):
        x, y = rng.uniform(-31, 31, 2)
        a = rng.uniform(0, np.pi)
        dx, dy = (u-x)*np.cos(a), (v-y)*np.sin(a)
        scuffs += np.exp(-((dx+dy)/.067)**2 - ((u-x)**2+(v-y)**2)/6)
    micro = normals(.029 * pore - .075 * scuffs)
    gloss = 6 * pore - 25 * wipe + 22 * scuffs
    textured = set()
    for color, kind, name, rough in (
        (CERAMIC, "", "shell", .36), (white, "", "moulding", .26),
        (RUBBER, "rubber", "sensor", .58), (cup, "", "cup", .21),
    ):
        mat = sc.coat(color, kind)
        textured.add(mat.GetPath())
        texture(sc, mat, name, "normal", micro)
        texture(sc, mat, name, "roughness", 255 * rough + gloss)
    for color, rough, metal in ((STEEL, .25, .84), (CARBON, .42, .15),
                                (grip, .46, 0), (accent, .54, 0)):
        mat = sc.coat(color, "")
        shader = UsdShade.Shader.Get(sc.s, mat.GetPath().AppendChild("surface"))
        shader.GetInput("metallic").Set(metal)
        shader.GetInput("roughness").Set(rough)
    sc.flush()
    for prim in sc.s.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        material = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        if material in textured:
            m = UsdGeom.Mesh(prim)
            f = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            vtx = np.asarray(m.GetPointsAttr().Get())[f]
            a, b, c = vtx.transpose(1, 0, 2)
            axis = abs(np.cross(b-a, c-a)).argmax(1)
            uv = np.take_along_axis(vtx, (axis[:, None, None] + [1, 2]) % 3, axis=-1)
            coordinates(m, uv / .064 + .45)
