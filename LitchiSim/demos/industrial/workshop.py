"""Static workshop scenery outside the manipulation volume of the FR3 demos."""

from collections import defaultdict

import numpy as np
import trimesh


# Linear RGB, roughness, metallic.
_FINISHES = {
    "Concrete": ((.29, .30, .31), .83, .0),
    "Wall": ((.55, .57, .56), .74, .0),
    "Steel": ((.43, .49, .52), .32, .72),
    "Dark": ((.038, .051, .064), .38, .24),
    "Enamel": ((.048, .143, .209), .36, .18),
    "Ochre": ((.77, .30, .038), .47, .16),
    "Rubber": ((.023, .028, .03), .69, .0),
    "Timber": ((.53, .30, .15), .60, .0),
}


def add_workshop(stage, *, bench_size, bench_center, wall_side):
    """Build the distant tool wall and the visible support below the worktop.

    Group static geometry by finish. No body in the recording is moved or
    reparented. The support plane or worktop remains the physical boundary.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    groups = defaultdict(list)

    def box(name, position, size):
        part = trimesh.creation.box(extents=size)
        part.apply_translation(position)
        groups[name].append(part)

    def rod(name, a, b, radius, sections=16):
        groups[name].append(trimesh.creation.cylinder(
            radius, segment=np.array([a, b]), sections=sections,
        ))

    # Square-stock trestles and adjustable levelling feet.
    x, y, z = bench_center
    sx, sy, thick = bench_size
    floor = -.84
    low = z - thick / 2
    box("Concrete", (0, 0, floor - .044), (9., 9., .088))
    for sign in (-1, 1):
        u, v = x + sign * (sx / 2 - .065), y + sign * (sy / 2 - .065)
        box("Dark", (u, y, low - .04), (.056, sy - .08, .08))
        box("Dark", (x, v, low - .04), (sx - .08, .056, .08))
        box("Dark", (u, y, floor + .18), (.041, sy - .14, .044))
        for opposite in (-1, 1):
            py = y + opposite * (sy / 2 - .065)
            box("Dark", (u, py, (low + floor) / 2), (.062, .062, low - floor - .10))
            box("Steel", (u, py, floor + .043), (.046, .046, .050))
            box("Rubber", (u, py, floor + .012), (.071, .071, .024))
    for u in (-1.15, 1.15):
        box("Ochre", (u, 0, floor + .001), (.043, 4., .002))

    # A rear bank of drawer units, steel pulls and a slotted tool panel.
    box("Wall", (-2.055, 0, 1.03), (.10, 8., 4.))
    box("Wall", (0, wall_side * 2.21, 1.03), (6., .10, 4.))
    box("Timber", (-1.658, 0, .053), (.651, 3.89, .055))
    box("Enamel", (-1.963, 0, .675), (.054, 3.81, 1.15))
    for k in range(15):
        box("Dark", (-1.934, 0, .164 + .073 * k), (.005, 3.8, .007))
    for k in range(6):
        y0 = (k - 2.5) * .64
        box("Dark", (-1.67, y0, -.404), (.58, .635, .85))
        for j in range(5):
            z0 = -.702 + j * .158
            box("Enamel", (-1.371, y0, z0), (.018, .609, .142))
            box("Steel", (-1.349, y0, z0 + .047), (.028, .506, .014))
        for j in range(4):
            v = y0 + (j - 1.5) * .145
            h = .22 + .034 * j
            # Graduated open-ended spanners on hooks.
            rod("Steel", (-1.897, v, .83 - h), (-1.897, v, .83), .013 + j * .001)
            for end, sense in ((.83, 1.), (.83 - h, -1.)):
                for side in (-1., 1.):
                    rod("Steel", (-1.897, v, end), (-1.897, v + side * .023, end + sense * .025), .009)
                    rod("Steel", (-1.897, v + side * .023, end + sense * .025),
                        (-1.897, v + side * .023, end + sense * .055), .009)
            rod("Rubber", (-1.943, v, .861), (-1.866, v, .861), .009)
        for j in range(3):
            v = y0 + (j - 1) * .194
            colour = "Ochre" if (k + j) % 3 == 0 else "Dark"
            box(colour, (-1.667, v, .089), (.283, .177, .016))
            for side in (-1, 1):
                box(colour, (-1.667, v + side * .084, .152), (.283, .009, .114))
            box(colour, (-1.804, v, .152), (.009, .177, .114))
            box(colour, (-1.530, v, .116), (.009, .177, .054))
    # A glazed partition and overhead duct on the side wall.
    for j in range(6):
        u = -1.65 + .66 * j
        box("Steel", (u, wall_side * 2.1, .45), (.040, .073, 2.56))
        box("Enamel", (u + .33, wall_side * 2.128, -.337), (.623, .052, .978))
    for h in (.18, 1.52):
        box("Steel", (.28, wall_side * 2.095, h), (4.25, .082, .055))
    rod("Steel", (-1.93, wall_side * 1.92, 1.75), (2.4, wall_side * 1.92, 1.75), .08)

    for name, pieces in groups.items():
        surface, roughness, metal = _FINISHES[name]
        path = "/World/Workshop/" + name
        material = UsdShade.Material.Define(stage, path + "/Finish")
        shader = UsdShade.Shader.Define(stage, path + "/Finish/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*surface))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        geo = trimesh.util.concatenate(pieces)
        mesh = UsdGeom.Mesh.Define(stage, path + "/Parts")
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(geo.vertices, np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(geo.faces), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(geo.faces, np.int32).ravel()))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
