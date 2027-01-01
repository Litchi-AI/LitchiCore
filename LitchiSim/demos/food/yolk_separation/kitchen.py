"""Materials and kitchen dressing for the Cycles close-up. Units are mm."""

import bpy
import numpy as np
from mathutils import Matrix

from demos._bimanual import visual as v
from demos._bimanual.visual import box, col, cyl, lathe, light, link, mat, node, texture


def clear(name, tint, ior, roughness):
    """Straight-through transmission on the thin sheet, with a specular interface."""
    m = mat(name, tint)
    tree = m.node_tree
    tree.nodes.remove(tree.nodes["Principled BSDF"])
    tr = node(m, "BsdfTransparent")
    tr.inputs[0].default_value = col(tint)
    gloss = node(m, "BsdfAnisotropic")
    gloss.inputs["Roughness"].default_value = roughness
    # The rear of a thin wall has no change in ray angle. Use Schlick
    # reflectance on both faces to avoid false internal reflection there.
    weight = node(m, "LayerWeight")
    if name in {"PET", "lip", "pressed glass"}:
        edge_color = "70a3af" if name != "pressed glass" else "5c918c"
        path = _ramp(m, weight.outputs["Facing"], [
            (0.10, tint), (0.48, "eef9fb"), (0.89, edge_color),
        ])
        link(m, path, tr.inputs[0])
    if name == "PET":
        # Most compression is along local Y. Keep the fine marks attached in X/Z.
        _finish(m, gloss, _noise(m, (0.39, 0.0, 0.11)), 0.035, 0.045, 0.17)
    edge = node(m, "Math")
    edge.operation = "POWER"
    edge.inputs[1].default_value = 4.0
    link(m, weight.outputs["Facing"], edge.inputs[0])
    fr = node(m, "Math")
    fr.operation = "MULTIPLY_ADD"
    f0 = ((ior - 1) / (ior + 1)) ** 2
    fr.inputs[1].default_value = 0.86 - f0
    fr.inputs[2].default_value = f0
    link(m, edge.outputs[0], fr.inputs[0])
    mix = node(m, "MixShader")
    link(m, fr.outputs[0], mix.inputs[0])
    transmitted = tr.outputs[0]
    if name == "pressed glass":
        glass = node(m, "BsdfGlass")
        glass.inputs["IOR"].default_value = ior
        glass.inputs["Roughness"].default_value = 0.045
        wall = node(m, "MixShader")
        wall.inputs[0].default_value = 0.21
        link(m, tr.outputs[0], wall.inputs[1])
        link(m, glass.outputs[0], wall.inputs[2])
        transmitted = wall.outputs[0]
    link(m, transmitted, mix.inputs[1])
    link(m, gloss.outputs[0], mix.inputs[2])
    link(m, mix.outputs[0], tree.nodes["Material Output"].inputs[0])
    return m


def _room():
    grout = mat("gray grout", "797f75", 0.88)
    tile = texture(mat("celadon tile", "b7c4ba", 0.27), "95aea6", "bccbc0", (4, 2, 3), 0.2)
    box((0, -867, 755), (3600, 30, 1510), grout)
    for row in range(8):
        for x in range(-8, 9):
            box((205 * x + 102 * (row % 2), -847, 55 + 110 * row),
                (202, 10, 107), tile, 1.6)
    oak = texture(mat("shelf", "a06e43"), "845b3b", "bc915e", (3, 21, 6), 0.1)
    box((0, -756, 416), (2010, 172, 30), oak, 3)
    stone = mat("salt stoneware", "e8dfcb", 0.27, 0, 0.26)
    for x, h in [(-530, 175), (-375, 135), (-221, 151), (340, 118), (495, 187)]:
        cyl((x, -750, 431), (x, -750, 431 + h), 65, stone, 64, 6)
        cyl((x, -750, 431 + h), (x, -750, 451 + h), 64, oak, 64, 3)


def _noise(m, scale, detail=3.0):
    """Sample in local millimeters, so wrist and bottle finishes turn with the part."""
    coords = node(m, "TexCoord")
    mul = node(m, "VectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale
    link(m, coords.outputs["Object"], mul.inputs[0])
    n = node(m, "TexNoise")
    n.inputs["Scale"].default_value = 1
    n.inputs["Detail"].default_value = detail
    link(m, mul.outputs[0], n.inputs[0])
    return n.outputs[0]


def _ramp(m, source, stops):
    ramp = node(m, "ValToRGB")
    points = ramp.color_ramp.elements
    points.remove(points[1])
    for i, (position, color) in enumerate(stops):
        pt = points.new(position) if i else points[0]
        pt.position = position
        pt.color = col(color)
    link(m, source, ramp.inputs[0])
    return ramp.outputs[0]


def _finish(m, shader, grain, depth, low, high):
    bump = node(m, "Bump")
    bump.inputs["Distance"].default_value = depth
    link(m, grain, bump.inputs["Height"])
    link(m, bump.outputs[0], shader.inputs["Normal"])
    rough = node(m, "MapRange")
    rough.inputs["From Min"].default_value = 0.26
    rough.inputs["From Max"].default_value = 0.74
    rough.inputs["To Min"].default_value = low
    rough.inputs["To Max"].default_value = high
    link(m, grain, rough.inputs[0])
    link(m, rough.outputs[0], shader.inputs["Roughness"])


def glaze(exterior):
    m = mat("dipped stoneware" if exterior else "slip", "e9e2d0", 0.24, 0, 0.25)
    bs = m.node_tree.nodes["Principled BSDF"]
    dust = _noise(m, (1.35, 1.35, 1.35), 1.6)
    pale, dark = ("457379", "24464a") if exterior else ("eee5d6", "ddd4c1")
    freckles = _ramp(m, dust, [(0.28, pale), (0.69, dark), (0.766, "69483a")])
    link(m, freckles, bs.inputs["Base Color"])
    _finish(m, bs, _noise(m, (0.45, 0.45, 1.6)), 0.026, 0.17, 0.32)
    return m


def _counter():
    m = bpy.data.materials["counter"]
    bs = m.node_tree.nodes["Principled BSDF"]
    figure = _noise(m, (0.011, 0.15, 0.06), 4)
    pores = _noise(m, (0.074, 2.08, 0.3), 2)
    wood = _ramp(m, figure, [
        (0.19, "896044"), (0.38, "aa7852"), (0.42, "a06d48"),
        (0.49, "b18462"), (0.72, "c69e77"),
    ])
    fiber = _ramp(m, pores, [(0.24, "6e4a35"), (0.42, "dec7ab"), (0.65, "ffffff")])
    stain = node(m, "MixRGB")
    stain.blend_type = "MULTIPLY"
    stain.inputs[0].default_value = 0.52
    link(m, wood, stain.inputs[1])
    link(m, fiber, stain.inputs[2])
    link(m, stain.outputs[0], bs.inputs["Base Color"])
    # Short scores cross the longer fibers in the worn finish.
    rotate = node(m, "VectorRotate")
    rotate.inputs["Angle"].default_value = 0.87
    link(m, node(m, "TexCoord").outputs["Object"], rotate.inputs["Vector"])
    stretch = node(m, "VectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (0.027, 0.26, 0.03)
    link(m, rotate.outputs[0], stretch.inputs[0])
    cuts = node(m, "TexVoronoi")
    cuts.feature = "DISTANCE_TO_EDGE"
    cuts.inputs["Scale"].default_value = 1.0
    link(m, stretch.outputs[0], cuts.inputs["Vector"])
    relief = node(m, "MapRange")
    relief.inputs["From Max"].default_value = 0.024
    relief.inputs["To Min"].default_value = -0.3
    relief.inputs["To Max"].default_value = 0.0
    link(m, cuts.outputs["Distance"], relief.inputs[0])
    worn = node(m, "Math")
    worn.operation = "ADD"
    link(m, relief.outputs[0], worn.inputs[0])
    link(m, pores, worn.inputs[1])
    _finish(m, bs, worn.outputs[0], 0.094, 0.61, 0.31)


def _shell(x, y, brown, ivory, seed, tilt):
    # Two stationary broken halves from prep. The chipped lip is about 0.35 mm thick.
    n = 108
    rng = np.random.default_rng(seed)
    a = np.arange(n) * 2 * np.pi / n
    chips = np.interp(a, a[::4], rng.normal(0, 0.09, n // 4), period=2 * np.pi)
    rim = 0.1 * np.sin(3 * a + seed) + chips + rng.normal(0, 0.025, n)
    u = np.linspace(0, 1, 30)[:, None]
    phi = (u - 1) * (np.pi / 2 - 0.001) + u * rim
    pos = np.stack((21 * np.cos(phi) * np.cos(a), 21 * np.cos(phi) * np.sin(a),
                    27 * np.sin(phi)), -1)
    verts = np.concatenate((pos, pos[::-1] * 0.985))
    verts = verts.reshape(-1, 3) @ np.array(Matrix.Rotation(tilt, 3, "X")).T
    ob = v.mesh(verts, v.quads(len(phi) * 2, n), brown, name="eggshell")
    ob.data.materials.append(ivory)
    for face in list(ob.data.polygons)[(len(u) - 1) * n:]:
        face.material_index = 1
    ob.location = (x, y, -verts[:, 2].min())


def _linen():
    m = mat("cotton", "ede6d5", 0.79)
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Sheen Weight"].default_value = 0.25
    xyz = node(m, "SeparateXYZ")
    link(m, node(m, "TexCoord").outputs["Generated"], xyz.inputs[0])
    ink, natural = "375563", "f1e5ca"
    border = node(m, "Math")
    border.operation = "SUBTRACT"
    border.inputs[0].default_value = 1
    link(m, xyz.outputs[0], border.inputs[1])
    stripe = _ramp(m, border.outputs[0], [
        (0.048, natural), (0.05, ink), (0.06, ink), (0.062, natural),
        (0.076, natural), (0.078, ink), (0.116, ink), (0.118, natural),
        (0.133, natural), (0.135, ink), (0.145, ink), (0.147, natural),
    ])
    link(m, stripe, bs.inputs["Base Color"])
    _finish(m, bs, _noise(m, (2.7, 3.8, 4)), 0.13, 0.72, 0.89)
    # A folded section with a rolled, gently wrinkled front edge.
    n = 98
    x = np.linspace(-108, 108, n)
    for layer in range(3):
        y, z = np.array([(-47, 0), (46, 0), (47, 0.3), (48, 1.5), (47, 2.7),
                         (46, 3), (37, 3), (10, 3), (-46, 3), (-48, 1.4), (-47, 0)]).T
        depth = y[:, None] + 1.5 * np.sin(x / 15 + layer) + 0.3 * np.sin(x / 4)
        height = (z[:, None] + 3 * layer) * (1 + 0.10 * np.sin(0.19 * x + 0.02 * depth))
        verts = np.stack((x + 0.01 * depth, depth, height), -1)
        ob = v.mesh(verts.reshape(-1, 3), v.quads(len(y), n, False), m, name="towel")
        ob.location = (-190 + layer, -162 - layer * 2, 0)
        ob.rotation_euler.z = 0.16


def _prep():
    _linen()
    egg = texture(mat("shell brown", "b06937", 0.65), "b06538", "dfa875", (74, 74, 80), 0.07)
    ivory = mat("shell inside", "fff6e8", 0.68)
    _shell(132, -129, egg, ivory, 11, 0.33)
    _shell(186, -95, egg, ivory, 7, 1.1)
    a = np.linspace(-np.pi / 2, np.pi / 2, 48)
    profile = zip(21 * np.cos(a) * (1 - 0.1 * np.sin(a)), 30 * np.sin(a))
    lathe((167, -185, 21.1), list(profile), egg, 64, (0.91, -0.41, 0))


def setup():
    sc = v.sc
    if not v.wide_view:
        sc.render.resolution_y = round(sc.render.resolution_x * 9 / 16)
    for ob in sc.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    sc.cycles.sample_clamp_indirect = 4.0
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_use_gpu = True
    sc.view_settings.exposure = 0.76
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = col("b7c7d9")
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.38
    light((440, -305, 556), (0, 0, 50), 246, 16, "fff5e9", 1.84)
    light((565, -126, 556), (0, 0, 50), 144, 5.6, "edf7ff", 2.8)
    light((-320, 65, 365), (0, 0, 75), 88, 3.8, "e1f3ff", 3.6)
    light((-85, 530, 480), (0, 0, 30), 520, 3.6, "fff6ee", 0.7)
    light((42, 420, 176), (0, 0, 95), 225, 1.0, "f3faff", 0.49)
    light((385, 125, 172), (0, 0, 70), 54, 1.6, "fffcf0", 6.1)
    for name, depth, lo, hi in [
        ("graphite", 0.021, 0.29, 0.46), ("pad", 0.052, 0.46, 0.69),
        ("ceramic shell", 0.014, 0.22, 0.4), ("aluminium", 0.016, 0.18, 0.37),
    ]:
        material = bpy.data.materials[name]
        shader = material.node_tree.nodes["Principled BSDF"]
        _finish(material, shader, _noise(material, (2.4, 2.4, 2.4)), depth, lo, hi)
    _counter()
    _room()
    _prep()


def focus(target):
    if v.wide_view:
        return
    cam = v.sc.camera
    delta = np.array(cam.location) - target
    if abs(delta[0]) < 0.001:
        # Hold the X-axis through the vertical shot, including past the pole.
        _, y, z = delta / np.linalg.norm(delta)
        cam.rotation_euler = Matrix(((-1, 0, 0), (0, -z, y), (0, y, z))).to_euler()
    dof = cam.data.dof
    dof.use_dof = True
    dof.focus_distance = np.linalg.norm(np.array(cam.location) - target)
    # Cycles converts lens mm to scene units as if one unit were a meter.
    dof.aperture_fstop = 0.013
