"""Reusable Principled-BSDF material library.

Each function returns a fresh bpy.types.Material. Recipes refer to materials
by string tag (see `resolve()`); only this module imports bpy.
"""
from __future__ import annotations

from pathlib import Path


# Tags referenced in render_recipe.py files.
DOUGH_SSS = "dough_sss"
MAPLE_WOOD = "maple_wood"
BRASS_BRUSHED = "brass_brushed"
STEEL_DARK = "steel_dark"
JUTE = "jute"
JUTE_TARGET = "jute_target"
GRIPPER_STEEL = "gripper_steel"
FLUID_GLASS_TINT = "fluid_glass_tint"
WATER_GREEN = "water_green"
SHAKER_STEEL = "shaker_steel"
SHARPA_HOUSING = "sharpa_housing"
TACTILE_ELASTOMER = "tactile_elastomer"
NEUTRAL = "neutral"


def resolve(tag: str):
    fn = _RESOLVERS.get(tag)
    if fn is None:
        raise ValueError(f"unknown material tag: {tag!r}")
    return fn()


# ---------------- principled helpers ----------------

def _new(name: str):
    import bpy
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    return m, nt, out, bsdf


def _set_in(node, key: str, value) -> None:
    if key in node.inputs:
        node.inputs[key].default_value = value


def _bump_from(nt, source_socket, bsdf, strength: float, distance: float):
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = float(strength)
    bump.inputs["Distance"].default_value = float(distance)
    nt.links.new(source_socket, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


# ---------------- materials ----------------

def dough_sss():
    m, nt, out, bsdf = _new("Dough")
    bsdf.inputs["Base Color"].default_value = (0.85, 0.65, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.05
    elif "Subsurface" in bsdf.inputs:
        bsdf.inputs["Subsurface"].default_value = 0.05
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (0.003, 0.003, 0.003)
    noise_h = nt.nodes.new("ShaderNodeTexNoise")
    noise_h.inputs["Scale"].default_value = 80.0
    noise_h.inputs["Detail"].default_value = 6.0
    noise_h.inputs["Roughness"].default_value = 0.6
    noise_l = nt.nodes.new("ShaderNodeTexNoise")
    noise_l.inputs["Scale"].default_value = 14.0
    noise_l.inputs["Detail"].default_value = 4.0
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = 1.0
    nt.links.new(noise_h.outputs["Fac"], mix.inputs["Color1"])
    nt.links.new(noise_l.outputs["Fac"], mix.inputs["Color2"])
    _bump_from(nt, mix.outputs["Color"], bsdf, 0.4, 0.001)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def maple_wood():
    """Dark walnut pin from render_dough.py."""
    m, nt, out, bsdf = _new("Wood")
    bsdf.inputs["Base Color"].default_value = (0.30, 0.16, 0.07, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.50
    _set_in(bsdf, "Coat Weight", 0.10)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 120.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    _bump_from(nt, noise.outputs["Fac"], bsdf, 0.08, 0.0005)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def maple_wood_floor():
    """Pale beech kitchen counter from render_dough.py."""
    m, nt, out, bsdf = _new("GroundMat")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.66, 0.50, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 12.0
    wave.inputs["Distortion"].default_value = 1.5
    wave.inputs["Detail"].default_value = 4.0
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MIX"
    mix.inputs["Fac"].default_value = 0.18
    mix.inputs["Color1"].default_value = (0.78, 0.66, 0.50, 1.0)
    mix.inputs["Color2"].default_value = (0.55, 0.42, 0.30, 1.0)
    nt.links.new(wave.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def warm_wood_floor():
    """Diffuse warm-wood tabletop from render_shaker.py / render_der.py."""
    m, nt, out, bsdf = _new("GroundMat")
    bsdf.inputs["Base Color"].default_value = (0.42, 0.30, 0.22, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.7
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def dark_plate():
    """Dark anodized aluminium plate from render_screw_nut.py."""
    m, nt, out, bsdf = _new("PlateMat")
    bsdf.inputs["Base Color"].default_value = (0.10, 0.11, 0.13, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    bsdf.inputs["Metallic"].default_value = 0.85
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 80.0, 1.0)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    _bump_from(nt, noise.outputs["Fac"], bsdf, 0.06, 0.0008)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def brass_brushed():
    m, nt, out, bsdf = _new("Brass")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.65, 0.30, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.18
    _set_in(bsdf, "Coat Weight", 0.05)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 250.0
    noise.inputs["Detail"].default_value = 3.0
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    _bump_from(nt, noise.outputs["Fac"], bsdf, 0.04, 0.0003)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def steel_dark():
    m, nt, out, bsdf = _new("Steel")
    bsdf.inputs["Base Color"].default_value = (0.16, 0.17, 0.19, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.35
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    _bump_from(nt, noise.outputs["Fac"], bsdf, 0.06, 0.0005)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def jute():
    """Tan jute rope with twist bands and fibre bump (from render_der.py)."""
    m, nt, out, bsdf = _new("RopeOther")
    bsdf.inputs["Roughness"].default_value = 0.95
    _set_in(bsdf, "Specular IOR Level", 0.2)
    _add_jute_detail(nt, bsdf,
                     dark=(0.30, 0.20, 0.11, 1.0),
                     light=(0.78, 0.62, 0.40, 1.0))
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def jute_target():
    """Same as jute but red-tinted with an emission boost so the target rope
    pops in the pile (from render_der.py)."""
    m, nt, out, bsdf = _new("RopeTarget")
    bsdf.inputs["Roughness"].default_value = 0.9
    _add_jute_detail(nt, bsdf,
                     dark=(0.45, 0.10, 0.08, 1.0),
                     light=(0.95, 0.30, 0.20, 1.0))
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.30, 0.15, 1.0)
    emit.inputs["Strength"].default_value = 1.5
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.25
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def _add_jute_detail(nt, bsdf, dark, light):
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    bands = nt.nodes.new("ShaderNodeTexNoise")
    bands.inputs["Scale"].default_value = 200.0
    bands.inputs["Detail"].default_value = 1.0
    bands.inputs["Roughness"].default_value = 0.5
    fibers = nt.nodes.new("ShaderNodeTexVoronoi")
    fibers.feature = "F1"
    fibers.inputs["Scale"].default_value = 800.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = dark
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = light
    nt.links.new(geom.outputs["Position"], bands.inputs["Vector"])
    nt.links.new(bands.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    nt.links.new(fibers.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def gripper_steel():
    m, nt, out, bsdf = _new("Gripper")
    bsdf.inputs["Base Color"].default_value = (0.25, 0.25, 0.30, 1.0)
    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = 0.30
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def sharpa_housing():
    """Sharpa Wave's official pale blue polymer housing color."""
    m, nt, out, bsdf = _new("SharpaHousing")
    bsdf.inputs["Base Color"].default_value = (0.79216, 0.81961, 0.93333, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.34
    _set_in(bsdf, "Coat Weight", 0.12)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def tactile_elastomer():
    """Wave DTA fingertip elastomer using the official bright-green color."""
    m, nt, out, bsdf = _new("SharpaTactileElastomer")
    bsdf.inputs["Base Color"].default_value = (0.20, 1.0, 0.20, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.58
    _set_in(bsdf, "Coat Weight", 0.04)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def fluid_glass_tint():
    """Amber/green transparent glass-like water (render_shaker.py)."""
    m, nt, out, bsdf = _new("Water")
    bsdf.inputs["Base Color"].default_value = (0.25, 0.75, 0.35, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.02
    for key in ("Transmission Weight", "Transmission"):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = 1.0
            break
    _set_in(bsdf, "IOR", 1.33)
    _set_in(bsdf, "Alpha", 1.0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def water_green():
    """Heavy diffuse + glass mix (render_sim.py) — visible at thin geometry."""
    import bpy
    m = bpy.data.materials.new("Water")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glass = nt.nodes.new("ShaderNodeBsdfPrincipled")
    glass.inputs["Base Color"].default_value = (0.25, 0.85, 0.35, 1.0)
    glass.inputs["Roughness"].default_value = 0.05
    for key in ("Transmission Weight", "Transmission"):
        if key in glass.inputs:
            glass.inputs[key].default_value = 1.0
            break
    _set_in(glass, "IOR", 1.33)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (0.15, 0.75, 0.25, 1.0)
    diff.inputs["Roughness"].default_value = 0.2
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.7
    nt.links.new(glass.outputs["BSDF"], mix.inputs[1])
    nt.links.new(diff.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def shaker_steel():
    """Hand-built Principled BSDF using FBX shaker PBR maps. The texture dir
    is fixed: data/runtime/cocktail-shaker-open/textures."""
    from . import _project_root
    tex_dir = _project_root() / "data/runtime/cocktail-shaker-open/textures"
    m, nt, out, bsdf = _new("ShakerSteel")
    uv = nt.nodes.new("ShaderNodeUVMap")
    paths = {
        "albedo": tex_dir / "CocktailShakerOpenAlbedo.png",
        "metal":  tex_dir / "CocktailShakerOpenMetal.png",
        "rough":  tex_dir / "CocktailShakerOpenRough.png",
        "normal": tex_dir / "Cocktail_Shaker_Open_BaseNormal.png",
    }
    if paths["albedo"].exists():
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _load_image(paths["albedo"], "sRGB")
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        nt.links.new(n.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.85, 0.87, 0.90, 1.0)
    if paths["metal"].exists():
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _load_image(paths["metal"], "Non-Color")
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        nt.links.new(n.outputs["Color"], bsdf.inputs["Metallic"])
    else:
        bsdf.inputs["Metallic"].default_value = 1.0
    if paths["rough"].exists():
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _load_image(paths["rough"], "Non-Color")
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        nt.links.new(n.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.12
    if paths["normal"].exists():
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = _load_image(paths["normal"], "Non-Color")
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def neutral():
    m, nt, out, bsdf = _new("Neutral")
    bsdf.inputs["Base Color"].default_value = (0.80, 0.80, 0.85, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def _load_image(path: Path, colorspace: str = "sRGB"):
    import bpy
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


_RESOLVERS = {
    DOUGH_SSS: dough_sss,
    MAPLE_WOOD: maple_wood,
    BRASS_BRUSHED: brass_brushed,
    STEEL_DARK: steel_dark,
    JUTE: jute,
    JUTE_TARGET: jute_target,
    GRIPPER_STEEL: gripper_steel,
    FLUID_GLASS_TINT: fluid_glass_tint,
    WATER_GREEN: water_green,
    SHAKER_STEEL: shaker_steel,
    SHARPA_HOUSING: sharpa_housing,
    TACTILE_ELASTOMER: tactile_elastomer,
    NEUTRAL: neutral,
}
