"""Render-only packing aisle and object-local finishes for the measured meshes."""
from collections import defaultdict

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
import trimesh

from litchisim.render.ovrtx.film import area_light, new_stage, omni_surface, write_mesh


def surface(stage, name, colour, rough=.5, metal=0., **options):
    return omni_surface(stage, "/Aisle/Looks/" + name, diffuse_reflection_weight=1.,
                        diffuse_reflection_color=colour, specular_reflection_roughness=rough,
                        metalness=metal, **options)


def bind(stage, path, material, uv=None):
    prim = stage.OverridePrim(path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), np.float32)))


def project(source, path, cylinder=None):
    """Per-corner coordinates keep hard edges and the original topology intact."""
    mesh = UsdGeom.Mesh.Get(source, path)
    points = np.array(mesh.GetPointsAttr().Get())
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    p = points[faces]
    if cylinder:
        if cylinder == "handlebar":
            angle = np.arctan2(p[:, :, 1], p[:, :, 0]) / (2 * np.pi) + .5
            angle += (np.ptp(angle, axis=1, keepdims=True) > .5) & (angle < .5)
            return np.stack((angle, p[:, :, 2] / .246 + .5), axis=-1)
        uv = .24 * p[:, :, :2] / .08 + [.5, .25]
        tread = np.ptp(p[:, :, 2], axis=1) > .01
        v = p[tread]
        angle = np.arctan2(v[:, :, 1], v[:, :, 0]) / (2 * np.pi) + .5
        angle += (np.ptp(angle, axis=1, keepdims=True) > .5) & (angle < .5)
        uv[tread, :, 0] = angle
        uv[tread, :, 1] = .75 + v[:, :, 2] * (.22 / .019)
        return uv
    unit = (points - points.min(0)) / np.ptp(points, axis=0)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    axis = abs(normal).argmax(1)
    uv = unit[faces][:, :, [0, 1]]
    uv[axis == 0] = unit[faces[axis == 0]][:, :, [1, 2]]
    uv[axis == 1] = unit[faces[axis == 1]][:, :, [0, 2]]
    return .001 + uv * .998


def equipment(stage, source, items, out, root):
    from .finishes import concrete, grip, hub, industrial, kraft, paint, wheel

    shell = surface(stage, "Porcelain", (.576, .582, .563), coat_weight=.16, **industrial(out))
    boot = surface(stage, "Graphite", (.024, .031, .038), .39)
    pads = surface(stage, "Pad", (.038, .046, .05), .58)
    rubber = surface(stage, "Rubber", (.023, .022, .021), **grip(out))
    enamel = surface(stage, "Vermilion", (.65, .069, .012), metal=.17, coat_weight=.23, **paint(out))
    steel = surface(stage, "Nickel", (.52, .55, .56), metal=.88, **industrial(out, brushed=True))
    guard = surface(stage, "Guard", (.7, .304, .035), .39, .2)
    bed = surface(stage, "Bed", (.06, .079, .096), .42, .4)
    slab = surface(stage, "Concrete", (.29, .285, .27), **concrete(out))
    pressed = surface(stage, "Pressed", (.38, .395, .41), metal=.74, **hub(out))
    tire = surface(stage, "Sidewall", (.02, .02, .02), **wheel(out))
    wall = surface(stage, "Block", (.37, .405, .411), .8)
    for item in items:
        name = item["name"]
        path = "/World/" + item["prim_name"] + "/Geometry"
        uv = None
        if name.endswith(("_box", "_face", "_top")):
            mat = surface(stage, name, (.42, .24, .12), **kraft(out, root, name))
            uv = project(source, path)
        elif name == "floor":
            mat = slab
            uv = project(source, path)
        elif name in ("wall", "end_wall"):
            mat = wall
        elif name.endswith("_tire"):
            mat = tire
            uv = project(source, path, name)
        elif name == "handlebar":
            mat = rubber
            uv = project(source, path, name)
        elif name.endswith(("_rail", "_crossbar")) or name in ("toe", "toe_heel"):
            mat = enamel
            uv = project(source, path)
        elif name.endswith("_hub"):
            mat = pressed
            uv = project(source, path)
        elif "_track_rail" in name or name.endswith(("_coupler", "_bar")):
            mat = steel
            uv = project(source, path)
        elif "_track_guard" in name:
            mat = guard
        elif "_track_" in name or name in ("baseboard", "end_trim"):
            mat = bed
        elif name.endswith(("_distal_skin", "_sensor_frame_skin")):
            mat = pads
        elif "link0_" in name or "link7_" in name or name.endswith(("_mount_skin", "_abd_skin", "_spoke")):
            mat = boot
        else:
            mat = shell
            uv = project(source, path)
        bind(stage, path, mat, uv)


def warehouse(stage):
    """Pallet racking along the back wall, clear of both floor guides."""
    parts = defaultdict(list)

    def block(material, center, size):
        parts[material].append(trimesh.creation.box(extents=size).apply_translation(center))

    def brace(material, p0, p1, radius):
        parts[material].append(trimesh.creation.cylinder(radius=radius, segment=[p0, p1], sections=10))

    def ticket(cx, y, z, width, height):
        block(paper, (cx, y, z), (width, .001, height))
        for j in range(12):
            block(shadow, (cx + width * (j * .032 - .416), y - .0007, z),
                  ((.0014, .0028, .001, .004)[j % 4], .0004, height * .67))
        for j in range(3):
            block(shadow, (cx + width * .212, y - .0007, z + height * (.2 * j - .22)),
                  (width * (.29 + j * .053), .0004, .0027))

    shadow = surface(stage, "Slot", (.014, .018, .019), .6)
    tape = surface(stage, "Tape", (.236, .122, .061), .307)
    guard = surface(stage, "Boot", (.549, .242, .019), .461, .17)
    blue = surface(stage, "Upright", (.029, .084, .139), .37, .35)
    orange = surface(stage, "Beam", (.347, .088, .021), .43, .21)
    zinc = surface(stage, "Sheet", (.32, .36, .37), .52, .55)
    pine = surface(stage, "Wood", (.35, .225, .126), .69)
    paper = surface(stage, "Stock", (.59, .56, .477), .66)
    stock = [surface(stage, f"Carton{i}", c, .78) for i, c in enumerate(
        [(.257, .162, .091), (.203, .119, .063), (.346, .219, .145), (.079, .123, .147)])]
    rng = np.random.default_rng(29)
    for x in (-3.13, -1.62, -.11, 1.40, 2.91):
        for y in (1.23, 1.83):
            block(blue, (x, y, 1.29), (.066, .071, 2.58))
            block(zinc, (x, y, .008), (.129, .139, .016))
        for row in range(3):
            lo, hi = .2 + row * .65, .85 + row * .65
            brace(zinc, (x, 1.23, lo), (x, 1.83, hi), .013)
            brace(zinc, (x, 1.83, lo), (x, 1.23, hi), .013)
        block(guard, (x, 1.18, .157), (.097, .035, .31))
        block(guard, (x, 1.215, .019), (.143, .136, .037))
        for z in np.arange(.334, 2.45, .051):
            for dx in (-.016, .016):
                block(shadow, (x + dx, 1.194, z), (.01, .0015, .019))
        for z in (.2, .85, 1.5, 2.15):
            block(blue, (x, 1.53, z), (.05, .6, .046))
        if x > 2.9:
            break
        for z in (.145, .805, 1.465, 2.125):
            block(orange, (x + .755, 1.23, z), (1.452, .062, .087))
            block(pine, (x + .755, 1.53, z + .05), (1.438, .639, .019))
            for end in (.051, 1.459):
                block(orange, (x + end, 1.195, z), (.075, .012, .112))
                for dz in (-.035, .035):
                    brace(zinc, (x + end, 1.184, z + dz), (x + end, 1.193, z + dz), .009)
            block(orange, (x + .755, 1.194, z - .039), (1.45, .013, .007))
            ticket(x + .192, 1.198, z, .147, .047)
            count = rng.integers(3, 6)
            pitch = 1.36 / count
            for j in range(count):
                if rng.random() < .17:
                    continue
                width, height = pitch - .018, rng.uniform(.21, .45)
                cx, front = x + .073 + pitch * (j + .5), rng.uniform(1.23, 1.38)
                mid = z + .06 + height / 2
                carton = stock[rng.integers(4)]
                block(carton, (cx, front + .22, mid), (width, .44, height))
                top = mid + height / 2
                if carton == stock[3]:
                    for dz in (-.054, -.011):
                        block(carton, (cx, front + .22, top + dz), (width + .011, .461, .021))
                    block(shadow, (cx, front - .002, top - .093), (.1, .005, .023))
                else:
                    block(tape, (cx, front + .22, top + .0006), (.051, .44, .0012))
                    block(tape, (cx, front - .0006, top - .049), (.051, .0012, .098))
                    block(shadow, (cx, front + .22, top + .0014), (.002, .439, .0004))
                ticket(cx + width * (.182 if j % 2 else -.194), front - .0015, mid - .014, .099, .058)
    for z in np.arange(.14, 2.64, .108):
        block(zinc, (-3.24, -.06, z), (.039, 2.23, .104))
    for y in (-1.2, 1.08):
        block(blue, (-3.19, y, 1.31), (.102, .104, 2.62))
        brace(guard, (-2.96, y, .024), (-2.96, y, .697), .062)
        brace(shadow, (-2.96, y, .53), (-2.96, y, .592), .063)
        block(zinc, (-2.96, y, .014), (.2, .2, .028))
    block(shadow, (-3.203, -.06, .045), (.098, 2.24, .089))

    for material, meshes in parts.items():
        batch = trimesh.util.concatenate(meshes)
        write_mesh(stage, "/Aisle/Set/" + material.GetPrim().GetName(), batch.vertices,
                   batch.faces, material=material)


def lighting(stage):
    area_light(stage, "/Aisle/Window", (1.32, 1.69), (1.96, .435, 2.26), (0, 0, .12),
               8520, (1., .918, .792))
    area_light(stage, "/Aisle/Strip", (3.5, .29), (-.61, .84, 2.5), (-.4, -.1, .1),
               6400, (.745, .861, 1.))
    area_light(stage, "/Aisle/Dock", (1.75, 1.63), (2.9, .39, 1.74), (0, .15, .18),
               1550, (.83, .92, 1.))
    area_light(stage, "/Aisle/Bounce", (2.53, 1.53), (-.47, -2.29, 1.77), (0, 0, .3),
               2770, (.75, .87, 1.))
    area_light(stage, "/Aisle/Return", (.45, 1.63), (-2.46, -.84, 1.87), (-.41, 0, .48),
               2950, (.9, .948, 1.))
    sun = UsdLux.DistantLight.Define(stage, "/Aisle/Clerestory")
    sun.CreateIntensityAttr(402.)
    sun.CreateAngleAttr(8.)
    sun.CreateColorAttr(Gf.Vec3f(1., .949, .882))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-23., 19., 0.))
    UsdLux.DomeLight.Define(stage, "/Aisle/Skylight").CreateIntensityAttr(46.)


def dress(out, source, root, manifest):
    stage = new_stage(out / "aisle.usdc", fps=manifest["fps"])
    equipment(stage, source, manifest["objects"], out, root)
    warehouse(stage)
    lighting(stage)
    stage.GetRootLayer().Save()
