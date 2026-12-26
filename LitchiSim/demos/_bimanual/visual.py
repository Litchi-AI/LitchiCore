"""Cycles studio recorder. All dimensions are in mm. No keyframed outcome motion."""

import os
from math import cos, pi, sin

import bpy
import numpy as np
from mathutils import Vector


def col(h):
    if not isinstance(h, str):
        return h
    c = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(
        ((a + 0.055) / 1.055) ** 2.4 if a > 0.04045 else a / 12.92 for a in c
    ) + (1.0,)


def mix(a, b, x):
    return a + (b - a) * x


def sm(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return float(x * x * (3 - 2 * x))


def unit(d):
    return np.asarray(d, dtype=float) / max(1e-9, np.linalg.norm(d))


def node(m, kind):
    return m.node_tree.nodes.new("ShaderNode" + kind)


def link(m, a, b):
    m.node_tree.links.new(a, b)


def mat(name, c, r=0.4, metal=0, coat=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = col(c)
    b.inputs["Roughness"].default_value = r
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    return m


def transparent(name, tint="eff9ff", weight=0.06, rough=0.14):
    m = mat(name, tint, rough, 0.16, 0.28)
    b = m.node_tree.nodes.get("Principled BSDF")
    o = m.node_tree.nodes.get("Material Output")
    tr = node(m, "BsdfTransparent")
    tr.inputs[0].default_value = col(tint)
    fr = node(m, "Fresnel")
    fr.inputs[0].default_value = 1.34
    ma = node(m, "Math")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = 0.83
    ma.inputs[2].default_value = weight
    mix = node(m, "MixShader")
    link(m, fr.outputs[0], ma.inputs[0])
    link(m, ma.outputs[0], mix.inputs[0])
    link(m, tr.outputs[0], mix.inputs[1])
    link(m, b.outputs[0], mix.inputs[2])
    link(m, mix.outputs[0], o.inputs[0])
    return m


def texture(m, c1, c2, size=(4, 4, 4), bump=0.0, detail=3, attr=None):
    b = m.node_tree.nodes.get("Principled BSDF")
    tex = node(m, "TexCoord")
    scale = node(m, "VectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = size
    if attr:
        tex = node(m, "Attribute")
        tex.attribute_name = attr
        link(m, tex.outputs["Vector"], scale.inputs[0])
    else:
        link(m, tex.outputs["Generated"], scale.inputs[0])
    n = node(m, "TexNoise")
    n.inputs["Scale"].default_value = 1
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = 0.64
    link(m, scale.outputs[0], n.inputs[0])
    ramp = node(m, "ValToRGB")
    a, e = ramp.color_ramp.elements
    a.position = 0.23
    e.position = 0.76
    a.color = col(c1)
    e.color = col(c2)
    link(m, n.outputs[0], ramp.inputs[0])
    link(m, ramp.outputs[0], b.inputs["Base Color"])
    if bump:
        bn = node(m, "Bump")
        bn.inputs["Strength"].default_value = 0.45
        bn.inputs["Distance"].default_value = bump
        link(m, n.outputs[0], bn.inputs["Height"])
        link(m, bn.outputs[0], b.inputs["Normal"])
    return m


def obj(name, data, material=None):
    o = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(o)
    if material is not None:
        data.materials.append(material)
    return o


def mesh(v, f, m, smooth=True, bevel=0, name="part"):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.update()
    ob = obj(name, me, m)
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if bevel > 0:
        mod = ob.modifiers.new("machined edge", "BEVEL")
        mod.width = bevel
        mod.segments = 4
        mod.harden_normals = True
        mod = ob.modifiers.new("normals", "WEIGHTED_NORMAL")
        mod.keep_sharp = True
    return ob


def box(p, d, m, b=0, rot=None):
    x, y, z = np.array(d) * 0.5
    v = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    f = [
        (3, 2, 1, 0),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    ob = mesh(v, f, m, False, b)
    ob.location = p
    if rot is not None:
        ob.rotation_euler = rot
    return ob


def quads(k, n, wrap=True):
    return [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(k - 1)
        for j in range(n if wrap else n - 1)
    ]


def lathe(p, rz, m, n=64, axis=(0, 0, 1), squish=None, cap=False, smooth=True):
    a = np.arange(n) * 2 * pi / n
    c, s = np.cos(a), np.sin(a)
    q = np.asarray(rz)
    r = q[:, 0, None]
    z = q[:, 1, None]
    xx = r * c
    yy = r * s
    if squish is not None:
        xx, yy = squish(xx, yy, z)
    v = np.stack((xx, yy, z + 0 * xx), axis=-1).reshape(-1, 3)
    f = quads(len(q), n)
    if cap:
        f += [tuple(reversed(range(n))), tuple(range(len(v) - n, len(v)))]
    ob = mesh(v, f, m, smooth)
    ob.location = p
    if tuple(axis) != (0, 0, 1):
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Vector(axis).to_track_quat("Z", "Y")
    return ob


def cyl(a, b, r, m, n=40, bevel=0):
    a = np.array(a)
    u = np.array(b) - a
    l = np.linalg.norm(u)
    if l < 1.0e-6:
        return
    d = min(bevel, l * 0.46, r * 0.72)
    rz = (
        [
            (r - d, 0),
            (r - d * 0.25, 0.25 * d),
            (r, d),
            (r, l - d),
            (r - 0.25 * d, l - 0.25 * d),
            (r - d, l),
        ]
        if d
        else [(r, 0), (r, l)]
    )
    ob = lathe(a, rz, m, n, u, cap=True)
    for j in [-1, -2]:
        ob.data.polygons[j].use_smooth = False
    return ob


def ring(p, R, r, m, axis=(0, 0, 1), n=64):
    return lathe(
        p,
        [(R + r * cos(t), r * sin(t)) for t in np.linspace(0, 2 * pi, 13)],
        m,
        n,
        axis,
    )


def ball(p, r, m, n=36, axis=(0, 0, 1)):
    h = r if np.isscalar(r) else r[1]
    w = r if np.isscalar(r) else r[0]
    return lathe(
        p,
        [
            (max(0.001, w * cos(t)), h * sin(t))
            for t in np.linspace(-pi / 2, pi / 2, n // 2 + 1)
        ],
        m,
        n,
        axis,
    )


def tube(points, r, m, steps=5, cyclic=False):
    pts = np.array(points)
    data = bpy.data.curves.new("path", "CURVE")
    data.dimensions = "3D"
    data.resolution_u = 2
    data.bevel_depth = r
    data.bevel_resolution = steps
    data.use_fill_caps = True
    sp = data.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    sp.points.foreach_set("co", np.c_[pts, np.ones(len(pts))].ravel())
    sp.use_cyclic_u = cyclic
    return obj("path", data, m)


def lettering(txt, p, size, m, rot=(pi / 2, 0, 0), align="CENTER"):
    data = bpy.data.curves.new("ink", "FONT")
    data.body = txt
    data.size = size
    data.align_x = align
    data.align_y = "CENTER"
    data.extrude = 0.013
    data.resolution_u = 6
    if bold:
        data.font = bold
    ob = obj("ink", data, m)
    ob.location = p
    ob.rotation_euler = rot
    return ob


def camera(pos, target, span, ortho=True):
    data = bpy.data.cameras.new("camera")
    ob = obj("camera", data)
    sc.camera = ob
    ob.location = pos
    ob.rotation_euler = (
        (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    )
    data.clip_end = 5000
    data.clip_start = 0.08
    if ortho:
        data.type = "ORTHO"
        data.ortho_scale = span
    else:
        data.lens = 36 * np.linalg.norm(np.array(target) - pos) / span
    return ob


def light(p, at, size, watts, h="ffffff", aspect=1.0):
    l = bpy.data.lights.new("softbox", "AREA")
    l.energy = watts * 1.95e5
    l.color = col(h)[:3]
    l.shape = "RECTANGLE"
    l.size = size
    l.size_y = size * aspect
    ob = obj("light", l)
    ob.location = p
    ob.rotation_euler = (Vector(at) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


def stage(lift=0, wood=False):
    if wood:
        m = texture(
            mat("maple", "ddad79", 0.43), "a87246", "e7c69e", (7, 190, 12), 0.14, 5
        )
        for j in range(-6, 7):
            box((0, j * 122, lift - 9), (1700, 121.9, 18), m, 0.34)
    else:
        m = texture(
            mat("counter", "cfcdc7", 0.5), "bab7b1", "ece9de", (178, 178, 6), 0.085, 4
        )
        box((0, 0, lift - 10), (4200, 4200, 20), m, 1)


def init(w, h, spp):
    global sc, metal, rubber, shell, orange, dark, white, bold
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "OPTIX"
    p.get_devices()
    if not any(d.type == "OPTIX" for d in p.devices):
        raise RuntimeError("An OptiX-capable GPU is required for Cycles.")
    for d in p.devices:
        d.use = d.type == "OPTIX"
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU"
    sc.cycles.samples = spp
    sc.cycles.max_bounces = 5
    sc.cycles.transparent_max_bounces = 20
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX"
    sc.cycles.seed = 17
    sc.cycles.use_adaptive_sampling = False
    sc.render.use_persistent_data = True
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 16
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("studio")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.62, 0.69, 0.81, 1)
    bg.inputs[1].default_value = 0.56
    light((-200, -190, 350), (0, 0, 35), 240, 2.9, "fff0dc", 1.35)
    light((185, 170, 300), (0, 0, 60), 180, 3.6, "e4f0ff", 0.48)
    light((250, -150, 135), (0, 0, 65), 100, 1.0, "fff7ea", 2.0)
    sc.view_settings.exposure = 0
    metal = mat("aluminium", "a4b0b5", 0.26, 0.85)
    rubber = mat("vulcanized", "242931", 0.57)
    shell = mat("ceramic", "e3e5e3", 0.36, 0.1)
    orange = mat("index", "f0762b", 0.3, 0.12)
    dark = mat("ink", "173339", 0.39)
    white = mat("white", "faf9ef", 0.32)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    bold = bpy.data.fonts.load(font) if os.path.isfile(font) else None


def clean(before):
    for ob in set(bpy.data.objects) - before:
        d = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if d.users == 0:
            if isinstance(d, bpy.types.Mesh):
                bpy.data.meshes.remove(d)
            elif isinstance(d, bpy.types.Curve):
                bpy.data.curves.remove(d)
            elif isinstance(d, bpy.types.Camera):
                bpy.data.cameras.remove(d)
