"""Print and surface finishes for the existing folded carton meshes."""

import bpy
import numpy as np

from demos._bimanual.visual import link, mat, node


def mapped(ob, uv):
    """Attach rest coordinates to the corners, including the deforming panels."""
    data = ob.data
    layer = data.uv_layers.new()
    indices = np.empty(len(data.loops), dtype=np.int32)
    data.loops.foreach_get("vertex_index", indices)
    layer.data.foreach_set("uv", np.asarray(uv, np.float32)[indices].ravel())


def finish(m, scale, rough, depth, *, uv=False):
    """Fine grain in local millimetres, or in the unstrained printed sheet."""
    b = m.node_tree.nodes["Principled BSDF"]
    noise = node(m, "TexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3
    noise.inputs["Roughness"].default_value = 0.62
    coord = node(m, "TexCoord")
    link(m, coord.outputs["UV" if uv else "Object"], noise.inputs["Vector"])
    ramp = node(m, "MapRange")
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = rough
    link(m, noise.outputs["Fac"], ramp.inputs["Value"])
    link(m, ramp.outputs[0], b.inputs["Roughness"])
    bump = node(m, "Bump")
    bump.inputs["Strength"].default_value = 0.44
    bump.inputs["Distance"].default_value = depth
    link(m, noise.outputs["Fac"], bump.inputs["Height"])
    link(m, bump.outputs["Normal"], b.inputs["Normal"])
    return bump


def stock(name, color, relief, grain):
    # The RGB print and the score height share a single in-memory plate.
    h, w = color.shape[:2]
    plate = bpy.data.images.new(name, w, h, alpha=True)
    plate.alpha_mode = "CHANNEL_PACKED"
    pixels = np.empty((h, w, 4), np.float32)
    pixels[:, :, :3] = color / np.float32(255)
    pixels[:, :, 3] = relief
    plate.pixels.foreach_set(pixels.ravel())
    plate.update()
    m = mat(name, "ffffee", 0.4, 0, 0.15)
    b = m.node_tree.nodes["Principled BSDF"]
    ink = node(m, "TexImage")
    ink.image = plate
    ink.extension = "EXTEND"
    link(m, ink.outputs["Color"], b.inputs["Base Color"])
    grain = finish(m, grain, (0.24, 0.58), 0.024, uv=True)
    crease = node(m, "Bump")
    crease.inputs["Distance"].default_value = 0.59
    link(m, ink.outputs["Alpha"], crease.inputs["Height"])
    link(m, crease.outputs["Normal"], grain.inputs["Normal"])
    return m


def _leaf(ink, x, y, center, angle, size, tint):
    u = x - center[0]
    v = y - center[1]
    c, s = np.cos(angle), np.sin(angle)
    along = (c * u + s * v) / size
    across = (-s * u + c * v) / size + 0.09 * (1 - along**2)
    blade = abs(across) < 0.39 * (1 - along**2)
    ink[blade] = tint
    ink[blade & (abs(across) < 0.023)] = (249, 213, 125)


def _score(distance):
    return 0.52 - 0.40 * np.exp(-(distance / 0.31) ** 2) + 0.15 * np.exp(
        -((distance - 0.52) / 0.42) ** 2
    )


def _laminate(m):
    # The two original skins share a coplanar 0.8 mm strip at the top of the
    # carton. Skip duplicate shadow hits there, leaving camera visibility intact.
    split = node(m, "SeparateXYZ")
    link(m, node(m, "TexCoord").outputs["Object"], split.inputs[0])
    seam = node(m, "Math")
    seam.operation = "COMPARE"
    seam.inputs[1].default_value = 113.6
    seam.inputs[2].default_value = 0.401
    link(m, split.outputs["Z"], seam.inputs[0])
    shadow = node(m, "Math")
    shadow.operation = "MULTIPLY"
    link(m, seam.outputs[0], shadow.inputs[0])
    link(m, node(m, "LightPath").outputs["Is Shadow Ray"], shadow.inputs[1])
    mix = node(m, "MixShader")
    nodes = m.node_tree.nodes
    link(m, shadow.outputs[0], mix.inputs[0])
    link(m, nodes["Principled BSDF"].outputs[0], mix.inputs[1])
    link(m, node(m, "BsdfTransparent").outputs[0], mix.inputs[2])
    link(m, mix.outputs[0], nodes["Material Output"].inputs[0])
    return m


def lid():
    x = np.linspace(-34, 34, 4096, dtype=np.float32)[None, :]
    y = np.linspace(-19, 19, 2304, dtype=np.float32)[:, None]
    ink = np.full((len(y), x.size, 3), (13, 92, 77), np.uint8)
    r = np.hypot(x, y)
    fold = abs(x) - 15 - abs(y)
    ink[fold > 0] = (11, 79, 68)
    ink[abs(fold) < 0.22] = (28, 103, 80)
    relief = _score(fold)
    for side in (-1, 1):
        _leaf(ink, x, y, (side * 24, -8), side * 0.76, 9, (51, 136, 93))
        _leaf(ink, x, y, (side * 28, -11), side * 0.15, 7, (123, 167, 93))
        _leaf(ink, x, y, (side * 21, 10), side * -0.62, 6, (48, 127, 94))
    border = np.minimum(34 - abs(x), 19 - abs(y))
    ink[border < 0.25] = (13, 92, 77)
    ink[(border > 1.05) & (border < 1.32)] = (220, 178, 82)
    ink[abs(r - 9.78) < 0.21] = (255, 233, 174)
    ink[(abs(r - 10.61) < 0.12) & (np.sin(36 * np.arctan2(y, x)) > 0)] = (216, 168, 75)
    for z in (12.15, 13.7):
        ink[(abs(x) < 2) & (abs(y + z + 0.68 * abs(x)) < 0.4)] = (255, 220, 109)
    relief += _score(border - 0.67) - 0.52
    relief += (_score(y) - 0.52) * (fold > 0)
    return _laminate(stock("folded cap", ink, relief, 394))


def panel():
    x = np.linspace(-33, 33, 1184, dtype=np.float32)[None, :]
    y = np.linspace(0, 114, 2048, dtype=np.float32)[:, None]
    ink = np.full((len(y), x.size, 3), (255, 243, 211), np.uint8)
    arc = y - 94 - 0.009 * x**2
    ink[arc > 0] = (13, 92, 77)
    ink[(arc < -0.6) & (arc > -1.2)] = (220, 136, 48)
    ink[y < 10 + 0.006 * x**2] = (244, 143, 22)
    ink[y < 7 + 0.006 * x**2] = (15, 93, 77)
    for side in (-1, 1):
        for dx, dy, a, w, tint in [
            (17, 104, 0.48, 12, (47, 136, 98)),
            (22, 107, -0.45, 9, (103, 161, 90)),
            (21, 58, 0.26, 10, (35, 109, 70)),
            (18, 62, 1.27, 7, (117, 159, 55)),
            (23, 28, 1.14, 9, (115, 162, 74)),
            (18, 23, -0.21, 9, (18, 98, 78)),
        ]:
            _leaf(ink, x, y, (side * dx, dy), a * side, w, tint)
    fold = np.minimum(np.minimum(y, 114 - y) - 2, 32 - abs(x))
    return _laminate(stock("orange grove", ink, _score(fold), 515))


def press(m, counts, depth):
    """Heat-seal teeth on a flat seam or on a cylindrical die."""
    grain = finish(m, 4.7, (0.20, 0.50), 0.065)
    tex = node(m, "TexCoord")
    wave = node(m, "TexWave")
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = counts * np.pi / 10
    wave.inputs["Distortion"].default_value = 0.62
    link(m, tex.outputs["UV"], wave.inputs["Vector"])
    teeth = node(m, "Bump")
    teeth.inputs["Distance"].default_value = depth
    link(m, wave.outputs["Fac"], teeth.inputs["Height"])
    link(m, teeth.outputs["Normal"], grain.inputs["Normal"])


def radial(edge, segments):
    # Unwrap per face corner so the angular seam has no interpolation across it.
    data = edge.data
    uv = data.uv_layers.new()
    for poly in data.polygons:
        for k, loop in enumerate(poly.loop_indices):
            u = (poly.index % segments + int(k in (1, 2))) / segments
            uv.data[loop].uv = u, poly.index // segments / 12


def side():
    x = np.linspace(-18.95, 18.95, 512, dtype=np.float32)[None, :]
    y = np.linspace(0, 113.5, 1536, dtype=np.float32)[:, None]
    ink = np.full((len(y), x.size, 3), (255, 241, 206), np.uint8)
    ink[(y + 0.09 * x > 102) | (y + 0.09 * x < 13)] = (14, 89, 71)
    ink[abs(y + 0.09 * x - 14) < 0.84] = (244, 141, 24)
    fold = np.minimum(18.2 - abs(x), 110 - y)
    relief = _score(fold) + 0.5 * (_score(abs(x) + y - 110) - 0.52)
    dark = (27, 71, 55)
    # Ink rules and code bars on the narrow return.
    ink[(abs(x) < 13) & (abs(y - 86) < 2.7)] = dark
    ink[(abs(x) < 13) & (abs(y - 67) < 15) & (y % 5 < 0.35)] = dark
    ink[(abs(x) < 13) & (abs(y - 48) < 0.65)] = dark
    for j in range(6):
        mask = ((abs(x + 6) < 5 - j % 3) | (abs(x - 9) < 2)) & (abs(y - 54 - 5 * j) < 0.55)
        ink[mask] = (97, 102, 68)
    bars = np.random.default_rng(23).integers(0, 2, 90)
    code = bars[np.clip((x * 3 + 45).astype(int), 0, 89)]
    ink[(abs(x) < 14.8) & (abs(y - 30) < 7.8) & (code == 1)] = (33, 43, 36)
    return stock("carton return", ink, relief, 340)
