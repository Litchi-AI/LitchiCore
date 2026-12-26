"""Export the render-only MJCF geometry, materials and three cameras to USD.

Meshes are attached to body transforms ordered by MuJoCo body ID. The
manifest records these IDs and the calibration used for live pose replay.
No Isaac Sim or USD bindings are required for export.
"""

from __future__ import annotations

import fnmatch
import hashlib
import itertools
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import yaml
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

from litchisim.engine.backend import host_mjcf as mjcf
from .mesh_normals import (
    choose_crease_angle_deg,
    compute_crease_split_normals,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_sharpa_distal_geom(gname: str) -> bool:
    """Return True for all 10 SHARPA distal phalanx visual shells (`vis_{left,right}_*_DP`)."""
    return gname.startswith(("vis_left_", "vis_right_")) and gname.endswith("_DP")


def _srgb_to_linear(rgb) -> tuple[float, float, float]:
    out = []
    for c in rgb[:3]:
        v = float(np.clip(c, 0.0, 1.0))
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def _usd_safe(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not s or s[0].isdigit():
        s = "p_" + s
    return s


def _fmt_vec3(v) -> str:
    return f"({float(v[0]):.6g}, {float(v[1]):.6g}, {float(v[2]):.6g})"


def _fmt_vec2(v) -> str:
    return f"({float(v[0]):.6g}, {float(v[1]):.6g})"


def _fmt_vec3_list(arr: np.ndarray) -> str:
    return (
        "["
        + ", ".join(f"({x:.6g}, {y:.6g}, {z:.6g})" for x, y, z in arr.tolist())
        + "]"
    )


def _fmt_vec2_list(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"({u:.6g}, {v:.6g})" for u, v in arr.tolist()) + "]"


def _fmt_int_list(arr: np.ndarray) -> str:
    return "[" + ", ".join(map(str, arr.tolist())) + "]"


def _usd_bool(val: Any) -> str:
    return "1" if bool(val) else "0"


def _resolve_asset_path(raw: str | Path, base_dir: Path | None, out_dir: Path) -> str:
    """Resolve a declared texture from its owning preset, then rebase it for USD."""
    path = Path(raw)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing texture: {path}")
    try:
        return Path(os.path.relpath(path.resolve(), out_dir)).as_posix()
    except ValueError:  # Windows drives can differ.
        return path.resolve().as_posix()


def _image_aspect_ratio(path_str: str, out_dir: Path) -> float:
    p = Path(path_str)
    if not p.is_absolute():
        p = (out_dir / p).resolve()
    if p.is_file():
        with Image.open(p) as im:
            return float(im.width) / max(float(im.height), 1.0)
    return 1.0


def _make_box_mesh(hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return v, f


def _make_beveled_box_mesh(
    dimensions: tuple[float, float, float], bevel: float = 0.003
) -> tuple[np.ndarray, np.ndarray]:
    """HandsOn chamfered box generator: micro-bevels catch specular highlights without touching physics."""
    dims = np.asarray(dimensions, dtype=np.float64)
    if bevel <= 1e-6:
        return _make_box_mesh(
            float(dims[0] * 0.5), float(dims[1] * 0.5), float(dims[2] * 0.5)
        )
    b = min(float(bevel), float(dims.min()) * 0.2)
    vertices = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1.0, 1.0):
            for signs in itertools.product((-1.0, 1.0), repeat=2):
                pt = np.zeros(3, dtype=np.float64)
                pt[axis] = sign * dims[axis] * 0.5
                for i, side in zip(other, signs):
                    pt[i] = side * (dims[i] * 0.5 - b)
                vertices.append(pt)
    verts = np.asarray(vertices, dtype=np.float64)
    hull = ConvexHull(verts)
    faces = hull.simplices.copy()
    for i, face in enumerate(faces):
        cross = np.cross(
            verts[face[1]] - verts[face[0]], verts[face[2]] - verts[face[0]]
        )
        if np.dot(cross, hull.equations[i, :3]) < 0.0:
            faces[i] = face[::-1]
    return verts.astype(np.float32), faces.astype(np.int32)


def _make_cylinder_mesh(
    radius: float, half_len: float, segs: int = 48
) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    cx, cy = radius * np.cos(ang), radius * np.sin(ang)
    bot = np.stack([cx, cy, np.full(segs, -half_len)], axis=1)
    top = np.stack([cx, cy, np.full(segs, +half_len)], axis=1)
    centers = np.array([[0.0, 0.0, -half_len], [0.0, 0.0, +half_len]])
    v = np.vstack([bot, top, centers]).astype(np.float32)
    c_bot, c_top = 2 * segs, 2 * segs + 1
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        faces.append([i, j, segs + j])
        faces.append([i, segs + j, segs + i])
        faces.append([c_bot, j, i])
        faces.append([c_top, segs + i, segs + j])
    return v, np.asarray(faces, dtype=np.int32)


def _make_plane_mesh(sx: float, sy: float) -> tuple[np.ndarray, np.ndarray]:
    hx = sx if sx > 1e-4 else 4.0
    hy = sy if sy > 1e-4 else 4.0
    v = np.array(
        [[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]],
        dtype=np.float32,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return v, f


def _parse_xml_texture_files(xml_path: Path) -> dict[str, Path]:
    root = ET.parse(xml_path).getroot()
    out: dict[str, Path] = {}
    compiler = root.find("compiler")
    folder = (
        ""
        if compiler is None
        else compiler.get("texturedir", compiler.get("assetdir", ""))
    )
    for t_el in root.iter("texture"):
        nm = t_el.get("name")
        f = t_el.get("file")
        if nm and f:
            out[nm] = (xml_path.parent / folder / f).resolve()
    return out


def _semantic_unmaterialed_name(gname: str) -> str:
    if "blue_platform" in gname:
        return "mat_blue_platform"
    if "blue_foot" in gname:
        return "mat_blue_foot"
    if "fixture_plate" in gname:
        return "mat_ceramic_plate"
    if "tomato_box" in gname:
        return "mat_ceramic_boxes"
    if "gold_rack" in gname:
        return "mat_gold_rack"
    if any(
        k in gname
        for k in (
            "room_back_wall",
            "room_front_wall",
            "room_left_wall",
            "room_right_wall",
        )
    ):
        return "mat_room_wall"
    if "cabinet" in gname:
        return "mat_cabinet"
    if "floor" in gname:
        return "mat_room_floor"
    return _usd_safe(f"mat_geom_{gname or 'default'}")


def _apply_mj_visual_preset(model: mj.MjModel, preset: dict[str, Any]) -> None:
    """Apply MuJoCo-side RGBA/material overrides from a legacy visual preset YAML if provided."""
    for mname, mcfg in (preset.get("materials") or {}).items():
        mid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MATERIAL, mname)
        if mid < 0:
            continue
        if "rgba" in mcfg:
            model.mat_rgba[mid] = mcfg["rgba"]
        for attr in ("emission", "specular", "shininess", "metallic", "roughness"):
            if attr in mcfg:
                getattr(model, f"mat_{attr}")[mid] = float(mcfg[attr])
    gr = preset.get("geom_rgba_groups") or {}
    for gid in range(model.ngeom):
        gname = model.geom(gid).name or ""
        if "plate" in gr and "vis_fixture_plate" in gname:
            model.geom_rgba[gid] = gr["plate"]
        elif "boxes" in gr and "vis_fixture_tomato_box" in gname:
            model.geom_rgba[gid] = gr["boxes"]
        elif "gold_rack" in gr and "vis_fixture_gold_rack" in gname:
            model.geom_rgba[gid] = gr["gold_rack"]
        elif "blue_platform" in gr and "room_blue_" in gname:
            model.geom_rgba[gid] = gr["blue_platform"]


# ---------------------------------------------------------------------------
# MDL Material Normalization & Authoring
# ---------------------------------------------------------------------------


def _default_handson_material(
    prim: str,
    mname: str,
    rgba: np.ndarray,
    metal_mj: float,
    rough_mj: float,
    shin: float,
    spec: float,
    has_xml_tex: bool,
) -> dict[str, Any]:
    """Physically grounded OmniPBR / OmniPBR_ClearCoat defaults before YAML spec overrides."""
    diff_lin = list(_srgb_to_linear(rgba))
    metal = float(metal_mj) if metal_mj >= 0.0 else 0.0
    rough = (
        float(rough_mj)
        if rough_mj >= 0.0
        else float(np.clip(1.0 - 0.75 * shin - 0.2 * spec, 0.16, 0.85))
    )
    props: dict[str, Any] = {
        "shader": "OmniPBR",
        "diffuse_color_constant": diff_lin,
        "diffuse_tint": [1.0, 1.0, 1.0],
        "albedo_brightness": 1.0,
        "albedo_desaturation": 0.0,
        "albedo_add": 0.0,
        "reflection_roughness_constant": rough,
        "reflection_roughness_texture_influence": 0.0,
        "metallic_constant": metal,
        "metallic_texture_influence": 0.0,
        "specular_level": 0.5,
        "ao_to_diffuse": 0.0,
        "bump_factor": 0.25,
        "flip_tangent_u": False,
        "flip_tangent_v": False,  # OpenGL NormalGL convention (HandsOn standard)
        "project_uvw": False,
        "world_or_object": True,
        "texture_scale": [1.0, 1.0],
        "texture_rotate": 0.0,
        "texture_translate": [0.0, 0.0],
        "enable_emission": False,
        "emissive_color": [0.0, 0.0, 0.0],
        "emissive_intensity": 0.0,
        "round_edges_radius": 0.0,
        "round_edges_roundness": 1.0,
        # ClearCoat defaults (used when shader == "OmniPBR_ClearCoat")
        "enable_clearcoat": False,
        "clearcoat_weight": 0.0,
        "clearcoat_tint": [1.0, 1.0, 1.0],
        "clearcoat_transparency": 1.0,
        "clearcoat_reflection_roughness": 0.12,
        "clearcoat_ior": 1.50,
        "clearcoat_flatten": 1.0,
    }

    if prim == "mat_sharpa_distal_shell":
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[0.84, 0.85, 0.86],
            metallic_constant=0.0,
            reflection_roughness_constant=0.48,
            specular_level=0.45,
            enable_clearcoat=True,
            clearcoat_weight=0.06,
            clearcoat_reflection_roughness=0.28,
            clearcoat_ior=1.46,
            round_edges_radius=0.0005,
        )
    elif prim in ("mat_sharpa_shell", "mat_sharpa_left_shell"):
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[0.71, 0.73, 0.75]
            if prim == "mat_sharpa_shell"
            else [0.64, 0.66, 0.69],
            metallic_constant=0.45,
            reflection_roughness_constant=0.38,
            specular_level=0.55,
            enable_clearcoat=True,
            clearcoat_weight=0.05,
            clearcoat_reflection_roughness=0.25,
            round_edges_radius=0.0005,
        )
    elif prim == "mat_sharpa_gel":
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[0.90, 0.68, 0.32],
            metallic_constant=0.0,
            reflection_roughness_constant=0.36,
            specular_level=0.5,
            enable_clearcoat=True,
            clearcoat_weight=0.18,
            clearcoat_reflection_roughness=0.22,
            clearcoat_ior=1.44,
        )
    elif prim == "mat_sharpa_joint":
        props.update(
            diffuse_color_constant=[0.12, 0.125, 0.13],
            metallic_constant=0.45,
            reflection_roughness_constant=0.42,
        )
    elif prim == "mat_sharpa_mount":
        props.update(
            diffuse_color_constant=[0.06, 0.065, 0.07],
            metallic_constant=0.35,
            reflection_roughness_constant=0.46,
        )
    elif prim == "mat_skin":
        # Glossy waxy cherry-tomato cuticle; UV-mapped (never triplanar!)
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[1.0, 1.0, 1.0],
            diffuse_tint=[1.0, 1.0, 1.0],
            metallic_constant=0.0,
            reflection_roughness_constant=0.22,
            specular_level=0.55,
            project_uvw=False,
            enable_clearcoat=True,
            clearcoat_weight=0.80,
            clearcoat_reflection_roughness=0.08,
            clearcoat_ior=1.48,
        )
    elif prim == "mat_vine":
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[1.0, 1.0, 1.0],
            diffuse_tint=[1.0, 1.0, 1.0],
            metallic_constant=0.0,
            reflection_roughness_constant=0.56,
            project_uvw=False,
            enable_clearcoat=True,
            clearcoat_weight=0.10,
            clearcoat_reflection_roughness=0.32,
        )
    elif prim == "mat_room_workbench_v3_mat":
        props.update(
            metallic_constant=0.55,
            reflection_roughness_constant=0.42,
            project_uvw=not has_xml_tex,
            world_or_object=True,
        )
    elif prim in (
        "mat_room_back_wall_photo",
        "mat_room_right_wall_photo",
        "mat_candidate_blind_mat",
    ):
        props.update(
            metallic_constant=0.0, reflection_roughness_constant=0.86, project_uvw=False
        )
    elif prim in ("mat_room_wall", "mat_room_floor", "mat_cabinet"):
        props.update(
            metallic_constant=0.0,
            reflection_roughness_constant=0.82,
            project_uvw=True,
            world_or_object=True,
        )
    elif prim in ("mat_blue_platform", "mat_blue_foot"):
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[0.04, 0.18, 0.36]
            if prim == "mat_blue_platform"
            else [0.03, 0.14, 0.30],
            metallic_constant=0.02,
            reflection_roughness_constant=0.44,
            project_uvw=True,
            world_or_object=True,
            enable_clearcoat=True,
            clearcoat_weight=0.18,
            clearcoat_reflection_roughness=0.18,
            clearcoat_ior=1.49,
            round_edges_radius=0.001,
        )
    elif prim in ("mat_ceramic_plate", "mat_ceramic_boxes"):
        props.update(
            shader="OmniPBR_ClearCoat",
            diffuse_color_constant=[0.78, 0.76, 0.72]
            if prim == "mat_ceramic_plate"
            else [0.84, 0.82, 0.78],
            metallic_constant=0.0,
            reflection_roughness_constant=0.22,
            project_uvw=True,
            world_or_object=True,
            enable_clearcoat=True,
            clearcoat_weight=0.65,
            clearcoat_reflection_roughness=0.10,
            clearcoat_ior=1.52,
        )
    elif prim == "mat_gold_rack":
        props.update(
            diffuse_color_constant=[0.78, 0.56, 0.16],
            metallic_constant=0.85,
            reflection_roughness_constant=0.24,
        )
    elif mname.startswith("fr3vis_"):
        lum = float(np.mean(rgba[:3]))
        if lum > 0.75:
            props.update(
                shader="OmniPBR_ClearCoat",
                metallic_constant=0.04,
                reflection_roughness_constant=0.28,
                enable_clearcoat=True,
                clearcoat_weight=0.35,
                clearcoat_reflection_roughness=0.14,
                clearcoat_ior=1.50,
            )
        elif lum > 0.35:
            props.update(metallic_constant=0.42, reflection_roughness_constant=0.36)
        else:
            props.update(metallic_constant=0.15, reflection_roughness_constant=0.52)

    return props


def _normalize_material_overrides(
    props: dict[str, Any],
    ov: dict[str, Any],
    *,
    spec_base_dir: Path | None,
    out_dir: Path,
) -> None:
    """Merge HandsOn-native or legacy ovrtx_pbr material overrides into OmniPBR/ClearCoat props."""
    if not isinstance(ov, dict):
        return

    # Alias mapping (legacy ovrtx_pbr -> OmniPBR / OmniPBR_ClearCoat)
    alias_map = {
        "diffuse_linear": "diffuse_color_constant",
        "color": "diffuse_color_constant",
        "roughness": "reflection_roughness_constant",
        "roughness_influence": "reflection_roughness_texture_influence",
        "metallic": "metallic_constant",
        "metalness": "metallic_constant",
        "normal_strength": "bump_factor",
        "clearcoat": "clearcoat_weight",
        "clearcoat_roughness": "clearcoat_reflection_roughness",
        "ior": "clearcoat_ior",
        "emissive_linear": "emissive_color",
        "rotate": "texture_rotate",
        "offset": "texture_translate",
        "desaturate": "albedo_desaturation",
    }

    merged = dict(ov)
    for src, dst in alias_map.items():
        if src in merged and dst not in merged:
            merged[dst] = merged[src]

    # Legacy tex_scale -> diffuse_tint if diffuse_tint not explicitly given
    if "tex_scale" in merged and "diffuse_tint" not in merged:
        ts = merged["tex_scale"]
        merged["diffuse_tint"] = [float(ts[0]), float(ts[1]), float(ts[2])]
    if "tex_bias" in merged and "albedo_add" not in merged:
        tb = merged["tex_bias"]
        merged["albedo_add"] = float(np.mean(tb[:3]))

    # Texture paths
    tex_keys = (
        "diffuse_texture",
        "normalmap_texture",
        "reflectionroughness_texture",
        "metallic_texture",
        "ao_texture",
        "ORM_texture",
        "emissive_color_texture",
    )
    for tk in tex_keys:
        if tk in merged:
            val = merged[tk]
            if val in (None, ""):
                props.pop(tk, None)
            else:
                props[tk] = _resolve_asset_path(val, spec_base_dir, out_dir)

    # Direct scalar / vector / bool fields
    direct_keys = (
        "shader",
        "diffuse_color_constant",
        "diffuse_tint",
        "albedo_brightness",
        "albedo_desaturation",
        "albedo_add",
        "reflection_roughness_constant",
        "reflection_roughness_texture_influence",
        "metallic_constant",
        "metallic_texture_influence",
        "specular_level",
        "ao_to_diffuse",
        "bump_factor",
        "flip_tangent_u",
        "flip_tangent_v",
        "project_uvw",
        "world_or_object",
        "texture_scale",
        "texture_rotate",
        "texture_translate",
        "enable_emission",
        "emissive_color",
        "emissive_intensity",
        "round_edges_radius",
        "round_edges_roundness",
        "enable_clearcoat",
        "clearcoat_weight",
        "clearcoat_tint",
        "clearcoat_transparency",
        "clearcoat_reflection_roughness",
        "clearcoat_ior",
        "clearcoat_flatten",
    )
    for k in direct_keys:
        if k in merged:
            props[k] = merged[k]

    # Auto-compute texture_scale from tile_m + image aspect ratio (HandsOn room_appearance.py formula)
    if "tile_m" in merged and "texture_scale" not in merged:
        tile_m = float(merged["tile_m"])
        ratio = 1.0
        if props.get("diffuse_texture"):
            ratio = _image_aspect_ratio(props["diffuse_texture"], out_dir)
        props["texture_scale"] = [1.0 / tile_m, ratio / tile_m]
        if "project_uvw" not in merged:
            props["project_uvw"] = True
        if "world_or_object" not in merged:
            props["world_or_object"] = True

    # Auto-enable reflection_roughness_texture_influence when a roughness map is provided
    if (
        props.get("reflectionroughness_texture")
        and "reflection_roughness_texture_influence" not in merged
        and float(props.get("reflection_roughness_texture_influence", 0)) <= 0
    ):
        props["reflection_roughness_texture_influence"] = 0.55

    # Auto-enable emission if emissive_intensity > 0
    if (
        float(props.get("emissive_intensity", 0.0)) > 0.0
        and "enable_emission" not in merged
    ):
        props["enable_emission"] = True

    # Auto-promote to OmniPBR_ClearCoat when clearcoat is enabled or positive
    cc_w = float(props.get("clearcoat_weight", 0.0))
    if props.get("enable_clearcoat") or cc_w > 1e-4:
        props["shader"] = "OmniPBR_ClearCoat"
        if "enable_clearcoat" not in merged and cc_w > 1e-4:
            props["enable_clearcoat"] = True


def _emit_mdl_material_lines(
    prim: str, scope_path: str, props: dict[str, Any]
) -> list[str]:
    """Emit pure-USD ASCII for an OmniPBR or OmniPBR_ClearCoat material (exact pxr syntax)."""
    shader_id = str(props.get("shader", "OmniPBR"))
    if shader_id not in ("OmniPBR", "OmniPBR_ClearCoat"):
        raise ValueError(f"Unsupported MDL shader {shader_id!r} for material {prim!r}")
    mdl_file = f"{shader_id}.mdl"
    shader_path = f"{scope_path}/{prim}/Shader"

    lines = [
        f'  def Material "{prim}" {{',
        f"    token outputs:mdl:surface.connect = <{shader_path}.outputs:out>",
        '    def Shader "Shader" {',
        '      uniform token info:implementationSource = "sourceAsset"',
        f"      uniform asset info:mdl:sourceAsset = @{mdl_file}@",
        f'      uniform token info:mdl:sourceAsset:subIdentifier = "{shader_id}"',
    ]

    # Albedo
    lines.append(
        f"      color3f inputs:diffuse_color_constant = {_fmt_vec3(props['diffuse_color_constant'])}"
    )
    lines.append(
        f"      color3f inputs:diffuse_tint = {_fmt_vec3(props['diffuse_tint'])}"
    )
    if props.get("diffuse_texture"):
        lines.append(
            f"      asset inputs:diffuse_texture = @{props['diffuse_texture']}@"
        )
    lines.append(
        f"      float inputs:albedo_brightness = {float(props.get('albedo_brightness', 1.0)):.6g}"
    )
    lines.append(
        f"      float inputs:albedo_desaturation = {float(props.get('albedo_desaturation', 0.0)):.6g}"
    )
    lines.append(
        f"      float inputs:albedo_add = {float(props.get('albedo_add', 0.0)):.6g}"
    )

    # Reflectivity
    lines.append(
        f"      float inputs:reflection_roughness_constant = {float(props.get('reflection_roughness_constant', 0.5)):.6g}"
    )
    lines.append(
        f"      float inputs:reflection_roughness_texture_influence = {float(props.get('reflection_roughness_texture_influence', 0.0)):.6g}"
    )
    if props.get("reflectionroughness_texture"):
        lines.append(
            f"      asset inputs:reflectionroughness_texture = @{props['reflectionroughness_texture']}@"
        )
    lines.append(
        f"      float inputs:metallic_constant = {float(props.get('metallic_constant', 0.0)):.6g}"
    )
    lines.append(
        f"      float inputs:metallic_texture_influence = {float(props.get('metallic_texture_influence', 0.0)):.6g}"
    )
    if props.get("metallic_texture"):
        lines.append(
            f"      asset inputs:metallic_texture = @{props['metallic_texture']}@"
        )
    lines.append(
        f"      float inputs:specular_level = {float(props.get('specular_level', 0.5)):.6g}"
    )

    # AO
    if props.get("ao_texture") or float(props.get("ao_to_diffuse", 0.0)) > 0.0:
        lines.append(
            f"      float inputs:ao_to_diffuse = {float(props.get('ao_to_diffuse', 0.0)):.6g}"
        )
        if props.get("ao_texture"):
            lines.append(f"      asset inputs:ao_texture = @{props['ao_texture']}@")

    # Normal & Geometry
    if props.get("normalmap_texture"):
        lines.append(
            f"      asset inputs:normalmap_texture = @{props['normalmap_texture']}@"
        )
        lines.append(
            f"      float inputs:bump_factor = {float(props.get('bump_factor', 0.25)):.6g}"
        )
        lines.append(
            f"      bool inputs:flip_tangent_u = {_usd_bool(props.get('flip_tangent_u', False))}"
        )
        lines.append(
            f"      bool inputs:flip_tangent_v = {_usd_bool(props.get('flip_tangent_v', False))}"
        )
    if float(props.get("round_edges_radius", 0.0)) > 0.0:
        lines.append(
            f"      float inputs:round_edges_radius = {float(props['round_edges_radius']):.6g}"
        )
        lines.append(
            f"      float inputs:round_edges_roundness = {float(props.get('round_edges_roundness', 1.0)):.6g}"
        )

    # UV / Triplanar
    lines.append(
        f"      bool inputs:project_uvw = {_usd_bool(props.get('project_uvw', False))}"
    )
    lines.append(
        f"      bool inputs:world_or_object = {_usd_bool(props.get('world_or_object', True))}"
    )
    lines.append(
        f"      float2 inputs:texture_scale = {_fmt_vec2(props.get('texture_scale', [1.0, 1.0]))}"
    )
    lines.append(
        f"      float inputs:texture_rotate = {float(props.get('texture_rotate', 0.0)):.6g}"
    )
    lines.append(
        f"      float2 inputs:texture_translate = {_fmt_vec2(props.get('texture_translate', [0.0, 0.0]))}"
    )

    # Emission
    lines.append(
        f"      bool inputs:enable_emission = {_usd_bool(props.get('enable_emission', False))}"
    )
    lines.append(
        f"      color3f inputs:emissive_color = {_fmt_vec3(props.get('emissive_color', [0.0, 0.0, 0.0]))}"
    )
    lines.append(
        f"      float inputs:emissive_intensity = {float(props.get('emissive_intensity', 0.0)):.6g}"
    )

    # ClearCoat (OmniPBR_ClearCoat only)
    if shader_id == "OmniPBR_ClearCoat":
        lines.append(
            f"      bool inputs:enable_clearcoat = {_usd_bool(props.get('enable_clearcoat', False))}"
        )
        lines.append(
            f"      float inputs:clearcoat_weight = {float(props.get('clearcoat_weight', 0.0)):.6g}"
        )
        lines.append(
            f"      color3f inputs:clearcoat_tint = {_fmt_vec3(props.get('clearcoat_tint', [1.0, 1.0, 1.0]))}"
        )
        lines.append(
            f"      float inputs:clearcoat_transparency = {float(props.get('clearcoat_transparency', 1.0)):.6g}"
        )
        lines.append(
            f"      float inputs:clearcoat_reflection_roughness = {float(props.get('clearcoat_reflection_roughness', 0.12)):.6g}"
        )
        lines.append(
            f"      float inputs:clearcoat_ior = {float(props.get('clearcoat_ior', 1.50)):.6g}"
        )
        lines.append(
            f"      float inputs:clearcoat_flatten = {float(props.get('clearcoat_flatten', 1.0)):.6g}"
        )

    lines.append("      token outputs:out")
    lines.append("    }")
    lines.append("  }")
    return lines


# ---------------------------------------------------------------------------
# Lights & Room Geometry Builders
# ---------------------------------------------------------------------------


def _orient_neg_z_to_direction(
    direction: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return quaternion (w, x, y, z) rotating local -Z to align with unit `direction`."""
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    d = d / n
    z_neg = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z_neg, d), -1.0, 1.0))
    if dot > 0.999999:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    rot, _ = R.align_vectors([d], [z_neg])
    q = rot.as_quat()  # xyzw
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def _resolve_orient_wxyz(entry: dict[str, Any]) -> tuple[float, float, float, float]:
    if "quat_wxyz" in entry:
        q = entry["quat_wxyz"]
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    if "rotation_euler_deg" in entry:
        rx, ry, rz = entry["rotation_euler_deg"]
        q = R.from_euler(
            "xyz", [float(rx), float(ry), float(rz)], degrees=True
        ).as_quat()
        return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
    if "target" in entry and "position" in entry:
        direction = np.asarray(entry["target"], dtype=np.float64) - np.asarray(
            entry["position"], dtype=np.float64
        )
        return _orient_neg_z_to_direction(direction)
    if "direction" in entry:
        return _orient_neg_z_to_direction(
            np.asarray(entry["direction"], dtype=np.float64)
        )
    return (1.0, 0.0, 0.0, 0.0)


def _emit_light_lines(
    lname: str, lcfg: dict[str, Any], *, spec_base_dir: Path | None, out_dir: Path
) -> tuple[list[str], str]:
    """Emit a USD Lux light prim (`RectLight`, `DomeLight`, `DiskLight`, `DistantLight`, `SphereLight`)."""
    ltype = str(lcfg.get("type", "RectLight"))
    valid_types = ("RectLight", "DomeLight", "DiskLight", "DistantLight", "SphereLight")
    if ltype not in valid_types:
        raise ValueError(
            f"Unsupported light type {ltype!r} for light {lname!r} (expected one of {valid_types})"
        )

    lines = [f'  def {ltype} "{lname}" {{']
    lines.append(
        f"    float inputs:intensity = {float(lcfg.get('intensity', 1000.0)):.6g}"
    )
    if "exposure" in lcfg:
        lines.append(f"    float inputs:exposure = {float(lcfg['exposure']):.6g}")
    if "color" in lcfg:
        lines.append(f"    color3f inputs:color = {_fmt_vec3(lcfg['color'])}")
    if "colorTemperature" in lcfg or "kelvin" in lcfg:
        kelvin = float(lcfg.get("colorTemperature", lcfg.get("kelvin", 5600.0)))
        en_ct = lcfg.get("enableColorTemperature", True)
        lines.append(f"    bool inputs:enableColorTemperature = {_usd_bool(en_ct)}")
        lines.append(f"    float inputs:colorTemperature = {kelvin:.6g}")
    if "normalize" in lcfg:
        lines.append(f"    bool inputs:normalize = {_usd_bool(lcfg['normalize'])}")
    elif ltype in ("RectLight", "DiskLight", "SphereLight"):
        lines.append("    bool inputs:normalize = 0")

    if ltype == "RectLight":
        size = lcfg.get("size")
        w = float(lcfg.get("width", size[0] if size else 1.0))
        h = float(lcfg.get("height", size[1] if size else 1.0))
        lines.append(f"    float inputs:width = {w:.6g}")
        lines.append(f"    float inputs:height = {h:.6g}")
    elif ltype in ("DiskLight", "SphereLight"):
        lines.append(f"    float inputs:radius = {float(lcfg.get('radius', 0.3)):.6g}")
    elif ltype == "DistantLight":
        lines.append(f"    float inputs:angle = {float(lcfg.get('angle', 10.0)):.6g}")
    elif ltype == "DomeLight" and lcfg.get("texture_file"):
        tf = _resolve_asset_path(lcfg["texture_file"], spec_base_dir, out_dir)
        lines.append(f"    asset inputs:texture:file = @{tf}@")
        lines.append('    token inputs:texture:format = "latlong"')

    if "visibleInPrimaryRay" in lcfg:
        lines.append(
            f"    bool visibleInPrimaryRay = {_usd_bool(lcfg['visibleInPrimaryRay'])}"
        )
    elif ltype == "DomeLight":
        lines.append("    bool visibleInPrimaryRay = 0")

    xform_ops = []
    if "position" in lcfg:
        pos = lcfg["position"]
        lines.append(
            f"    double3 xformOp:translate = ({float(pos[0]):.8g}, {float(pos[1]):.8g}, {float(pos[2]):.8g})"
        )
        xform_ops.append('"xformOp:translate"')
    if any(
        k in lcfg
        for k in (
            "quat_wxyz",
            "rotation_euler_deg",
            "target",
            "direction",
            "rotate_z_deg",
        )
    ):
        if "rotate_z_deg" in lcfg and not any(
            k in lcfg
            for k in ("quat_wxyz", "rotation_euler_deg", "target", "direction")
        ):
            q = R.from_euler("z", float(lcfg["rotate_z_deg"]), degrees=True).as_quat()
            qwxyz = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
        else:
            qwxyz = _resolve_orient_wxyz(lcfg)
        lines.append(
            f"    quatf xformOp:orient = ({qwxyz[0]:.8g}, {qwxyz[1]:.8g}, {qwxyz[2]:.8g}, {qwxyz[3]:.8g})"
        )
        xform_ops.append('"xformOp:orient"')
    elif ltype in ("RectLight", "DiskLight", "DistantLight"):
        lines.append("    quatf xformOp:orient = (1, 0, 0, 0)")
        xform_ops.append('"xformOp:orient"')

    if xform_ops:
        lines.append(f"    uniform token[] xformOpOrder = [{', '.join(xform_ops)}]")
    lines.append("  }")
    return lines, ltype


def _load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Minimal pure-Python Wavefront .obj triangle loader (verts, faces, optional faceVarying UVs)."""
    verts, uvs, faces, f_uvs = [], [], [], []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "vt" and len(parts) >= 3:
            uvs.append([float(parts[1]), float(parts[2])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = []
            tidxs = []
            for tok in parts[1:]:
                sp = tok.split("/")
                vi = int(sp[0])
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
                if len(sp) >= 2 and sp[1]:
                    ti = int(sp[1])
                    tidxs.append(ti - 1 if ti > 0 else len(uvs) + ti)
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
                if len(tidxs) == len(idxs):
                    f_uvs.append([tidxs[0], tidxs[k], tidxs[k + 1]])
    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = None
    if uvs and len(f_uvs) == len(faces):
        uv_table = np.asarray(uvs, dtype=np.float32)
        uv_arr = uv_table[np.asarray(f_uvs, dtype=np.int32).reshape(-1)]
    return v_arr, f_arr, uv_arr


# ---------------------------------------------------------------------------
# Main Builder
# ---------------------------------------------------------------------------


def _default_handson_lights() -> dict[str, dict[str, Any]]:
    """Default physical HandsOn lab studio lighting rig (used if no lights specified in YAML)."""
    return {
        "AmbientDome": {
            "type": "DomeLight",
            "intensity": 160.0,
            "color": [0.90, 0.94, 1.0],
            "visibleInPrimaryRay": False,
        },
        "WindowKey": {
            "type": "RectLight",
            "position": [0.35, 1.35, 2.35],
            "target": [0.55, 0.05, 0.15],
            "width": 1.30,
            "height": 0.90,
            "intensity": 2800.0,
            "colorTemperature": 5600.0,
            "normalize": False,
        },
        "SoftFill": {
            "type": "RectLight",
            "position": [-0.55, -1.05, 2.15],
            "target": [0.50, 0.0, 0.15],
            "width": 1.20,
            "height": 0.90,
            "intensity": 1200.0,
            "colorTemperature": 6200.0,
            "normalize": False,
        },
        "OverheadPanelLeft": {
            "type": "RectLight",
            "position": [0.20, 0.55, 2.65],
            "target": [0.20, 0.55, 0.0],
            "width": 0.62,
            "height": 1.05,
            "intensity": 950.0,
            "colorTemperature": 5500.0,
            "normalize": False,
        },
        "OverheadPanelRight": {
            "type": "RectLight",
            "position": [0.95, -0.45, 2.65],
            "target": [0.95, -0.45, 0.0],
            "width": 0.62,
            "height": 1.05,
            "intensity": 950.0,
            "colorTemperature": 5500.0,
            "normalize": False,
        },
        "BenchRim": {
            "type": "RectLight",
            "position": [1.55, -0.15, 1.95],
            "target": [0.55, 0.0, 0.15],
            "width": 1.40,
            "height": 0.35,
            "intensity": 900.0,
            "colorTemperature": 5700.0,
            "normalize": False,
        },
    }


def _default_enclosed_room_geometry() -> dict[str, Any]:
    """Minimal enclosed visual-only ceiling & LED diffusers that seamlessly cap the lab room."""
    return {
        "hide_mjcf_geoms": [],
        "boxes": [
            # Enclosed ceiling at z=2.85 m so overhead/wrist cameras never see void sky
            {
                "name": "Ceiling",
                "position": [0.30, -0.125, 2.905],
                "dimensions": [4.40, 3.85, 0.11],
                "material": "RoomCeiling",
                "bevel": 0.002,
            },
            # Two physical ceiling LED fixtures with emissive diffusers
            {
                "name": "CeilingLampFrame_0",
                "position": [0.20, 0.55, 2.81],
                "dimensions": [0.68, 1.12, 0.08],
                "material": "RoomTrimWhite",
                "bevel": 0.003,
            },
            {
                "name": "CeilingLampDiffuser_0",
                "position": [0.20, 0.55, 2.765],
                "dimensions": [0.62, 1.05, 0.012],
                "material": "RoomCeilingDiffuser",
                "bevel": 0.001,
            },
            {
                "name": "CeilingLampFrame_1",
                "position": [0.95, -0.45, 2.81],
                "dimensions": [0.68, 1.12, 0.08],
                "material": "RoomTrimWhite",
                "bevel": 0.003,
            },
            {
                "name": "CeilingLampDiffuser_1",
                "position": [0.95, -0.45, 2.765],
                "dimensions": [0.62, 1.05, 0.012],
                "material": "RoomCeilingDiffuser",
                "bevel": 0.001,
            },
        ],
    }


def _default_room_materials() -> dict[str, dict[str, Any]]:
    return {
        "RoomCeiling": {
            "shader": "OmniPBR",
            "diffuse_color_constant": [0.92, 0.92, 0.90],
            "reflection_roughness_constant": 0.88,
            "metallic_constant": 0.0,
            "project_uvw": True,
            "world_or_object": True,
        },
        "RoomTrimWhite": {
            "shader": "OmniPBR",
            "diffuse_color_constant": [0.76, 0.78, 0.78],
            "reflection_roughness_constant": 0.35,
            "metallic_constant": 0.08,
        },
        "RoomCeilingDiffuser": {
            "shader": "OmniPBR",
            "diffuse_color_constant": [0.90, 0.92, 0.92],
            "reflection_roughness_constant": 0.50,
            "metallic_constant": 0.0,
            "enable_emission": True,
            "emissive_color": [0.94, 0.96, 1.0],
            "emissive_intensity": 12.0,
        },
    }


def build_handson_usd(
    xml_path: str | Path,
    out_dir: str | Path,
    *,
    scene_spec_path: str | Path | None = None,
    scene_spec: dict[str, Any] | None = None,
    visual_preset_path: str | Path | None = None,
    initial_q: dict[str, float] | None = None,
    include_default_ceiling: bool = True,
) -> dict[str, Any]:
    """Build a render-only MDL PBR USD stage (`scene.usda` + `usd_manifest.json`).

    Parameters
    ----------
    xml_path : Path
        MJCF with visual groups 1 and 2 and cam0, cam1, cam2 at 90 degrees vertical FOV.
    out_dir : Path
        Output directory where `scene.usda` and `usd_manifest.json` are written.
    scene_spec_path : Path | None
        Optional YAML file containing `materials`, `room_materials`, `room_geometry`,
        `lights`, `exposure`, `tonemap`, and `pathtracing` specs.
    scene_spec : dict | None
        Optional in-memory dict (merged on top of `scene_spec_path` if both are given).
    visual_preset_path : Path | None
        Optional legacy visual preset YAML (e.g. `ovrtx_real2sim_v2.yaml`) whose `ovrtx_pbr`
        material defaults are imported before `scene_spec` overrides.
    initial_q : dict[str, float] | None
        Optional initial joint angles for default pose in USD.
    include_default_ceiling : bool
        If True and `scene_spec` does not provide `room_geometry`, adds minimal visual-only
        enclosed ceiling + emissive LED diffusers.
    """
    xml_path = Path(xml_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load specs
    spec_base_dir: Path | None = None
    merged_spec: dict[str, Any] = {}
    if scene_spec_path is not None:
        sp = Path(scene_spec_path).resolve()
        spec_base_dir = sp.parent
        merged_spec = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}
    if scene_spec is not None:
        for k, v in scene_spec.items():
            if isinstance(v, dict) and isinstance(merged_spec.get(k), dict):
                merged_spec[k] = {**merged_spec[k], **v}
            else:
                merged_spec[k] = v

    legacy_preset: dict[str, Any] = {}
    if visual_preset_path is not None:
        legacy_preset = (
            yaml.safe_load(Path(visual_preset_path).read_text(encoding="utf-8")) or {}
        )
    legacy_ovrtx_mats = (legacy_preset.get("ovrtx_pbr") or {}).get("materials") or {}

    # Compile MuJoCo model (read-only)
    m = mj.MjModel.from_xml_path(str(xml_path))
    if legacy_preset:
        _apply_mj_visual_preset(m, legacy_preset)
    d = mj.MjData(m)
    if initial_q:
        for n, v in initial_q.items():
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
            if jid < 0 or m.jnt_type[jid] not in (
                mj.mjtJoint.mjJNT_HINGE,
                mj.mjtJoint.mjJNT_SLIDE,
            ):
                raise ValueError(f"Expected a hinge or slide joint for initial_q: {n}")
            d.qpos[m.jnt_qposadr[jid]] = float(v)
    mjcf.kinematics(m, d)

    tex_files = _parse_xml_texture_files(xml_path)
    tex_id_to_name = {i: (m.texture(i).name or f"tex_{i}") for i in range(m.ntex)}

    # Mirror the visible, non-colliding geoms in MuJoCo body order.
    body_geoms: dict[int, list[int]] = {}
    for gid in range(m.ngeom):
        if m.geom_contype[gid] != 0 or m.geom_conaffinity[gid] != 0:
            continue
        if int(m.geom_group[gid]) not in (1, 2):
            continue
        bid = int(m.geom_bodyid[gid])
        body_geoms.setdefault(bid, []).append(gid)

    # Room geometry spec & hidden MJCF geoms
    room_geo_spec = merged_spec.get("room_geometry")
    if room_geo_spec is None and include_default_ceiling:
        room_geo_spec = _default_enclosed_room_geometry()
    hide_patterns = list((room_geo_spec or {}).get("hide_mjcf_geoms") or [])

    def _is_hidden_geom(gname: str) -> bool:
        if not gname or not hide_patterns:
            return False
        return any(fnmatch.fnmatchcase(gname, pat) for pat in hide_patterns)

    spec_mats = merged_spec.get("materials") or {}

    # 1. Build Scene Materials Scope (`/World/Materials`) with OmniPBR / OmniPBR_ClearCoat
    mat_lines = ['def Scope "Materials" {']
    used_mat_prims: dict[str, dict[str, Any]] = {}
    distal_geoms_bound: list[str] = []

    def _resolve_overrides(prim: str, mname: str, props: dict[str, Any]) -> None:
        keys = [prim, mname]
        if mname.startswith("fr3vis_"):
            lum = float(np.mean(props["diffuse_color_constant"]))
            keys.append(
                "fr3_white"
                if lum > 0.45
                else ("fr3_grey" if lum > 0.12 else "fr3_black")
            )
        # First apply legacy ovrtx_pbr preset if supplied
        for k in keys:
            if k in legacy_ovrtx_mats:
                _normalize_material_overrides(
                    props,
                    legacy_ovrtx_mats[k],
                    spec_base_dir=Path(visual_preset_path).resolve().parent,
                    out_dir=out_dir,
                )
        # Then apply HandsOn scene_spec materials (highest priority)
        for k in keys:
            if k in spec_mats:
                _normalize_material_overrides(
                    props, spec_mats[k], spec_base_dir=spec_base_dir, out_dir=out_dir
                )

    def _register_and_emit(
        prim: str, mname: str, props: dict[str, Any], tex_rel: str | None
    ) -> None:
        if tex_rel is not None and "diffuse_texture" not in props:
            props["diffuse_texture"] = tex_rel
        _resolve_overrides(prim, mname, props)
        mat_lines.extend(_emit_mdl_material_lines(prim, "/World/Materials", props))
        used_mat_prims[prim] = {
            "prim_path": f"/World/Materials/{prim}",
            "shader_path": f"/World/Materials/{prim}/Shader",
            "shader": props["shader"],
            "has_texture": bool(props.get("diffuse_texture")),
            "project_uvw": bool(props.get("project_uvw", False)),
            "mj_name": mname,
        }

    def _ensure_material(gid: int) -> str:
        gname_raw = m.geom(gid).name or ""
        if is_sharpa_distal_geom(gname_raw):
            distal_geoms_bound.append(gname_raw)
            prim = "mat_sharpa_distal_shell"
            if prim in used_mat_prims:
                return prim
            rgba = np.array([0.94, 0.945, 0.95, 1.0], dtype=np.float64)
            props = _default_handson_material(
                prim, "sharpa_distal_shell", rgba, 0.0, 0.48, 0.25, 0.15, False
            )
            _register_and_emit(prim, "sharpa_distal_shell", props, None)
            return prim

        mid = int(m.geom_matid[gid])
        if mid >= 0:
            mname = m.material(mid).name or f"mat_{mid}"
            prim = _usd_safe(f"mat_{mname}")
            if prim in used_mat_prims:
                return prim
            rgba = m.mat_rgba[mid]
            texid = int(m.mat_texid[mid, mj.mjtTextureRole.mjTEXROLE_RGB])
            if texid < 0:
                texid = int(m.mat_texid[mid, mj.mjtTextureRole.mjTEXROLE_RGBA])
            tex_rel = None
            if texid >= 0:
                tname = tex_id_to_name.get(texid, "")
                if tname in tex_files and tex_files[tname].is_file():
                    tex_rel = os.path.relpath(tex_files[tname], out_dir).replace(
                        "\\", "/"
                    )
            props = _default_handson_material(
                prim,
                mname,
                rgba,
                float(m.mat_metallic[mid]),
                float(m.mat_roughness[mid]),
                float(m.mat_shininess[mid]),
                float(m.mat_specular[mid]),
                tex_rel is not None,
            )
            if prim in ("mat_skin", "mat_vine") and tex_rel is None:
                props["diffuse_color_constant"] = _srgb_to_linear(rgba)
            _register_and_emit(prim, mname, props, tex_rel)
            return prim

        gname = m.geom(gid).name or ""
        prim = _semantic_unmaterialed_name(gname)
        if prim in used_mat_prims:
            return prim
        rgba = m.geom_rgba[gid]
        props = _default_handson_material(
            prim, gname, rgba, -1.0, -1.0, 0.5, 0.3, False
        )
        _register_and_emit(prim, gname, props, None)
        return prim

    # 2. Build USD Bodies hierarchy (exact 73 bodies matching Newton/keyframes!)
    body_lines = ['def Xform "Bodies" {']
    body_manifest: list[dict[str, Any]] = []
    hidden_geoms_applied: list[str] = []
    mesh_normal_cache: dict[
        tuple[int, float], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = {}

    for bid in sorted(body_geoms):
        bname = m.body(bid).name or f"body_{bid}"
        bprim = _usd_safe(bname)
        if any(row["prim_path"] == f"/World/Bodies/{bprim}" for row in body_manifest):
            raise ValueError(f"Duplicate USD body name after sanitizing {bname!r}")
        bpos = d.xpos[bid]
        bquat = d.xquat[bid]  # wxyz
        body_manifest.append(
            {"mj_body_id": bid, "name": bname, "prim_path": f"/World/Bodies/{bprim}"}
        )
        body_lines.append(f'  def Xform "{bprim}" {{')
        body_lines.append(
            f"    double3 xformOp:translate = ({bpos[0]:.8g}, {bpos[1]:.8g}, {bpos[2]:.8g})"
        )
        body_lines.append(
            f"    quatf xformOp:orient = ({bquat[0]:.8g}, {bquat[1]:.8g}, {bquat[2]:.8g}, {bquat[3]:.8g})"
        )
        body_lines.append(
            '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]'
        )

        for local_idx, gid in enumerate(body_geoms[bid]):
            gname = m.geom(gid).name or f"geom_{gid}"
            if _is_hidden_geom(gname):
                hidden_geoms_applied.append(gname)
                continue
            gprim = _usd_safe(f"g{local_idx}_{gname}")
            gtype = int(m.geom_type[gid])
            gpos = m.geom_pos[gid]
            gquat = m.geom_quat[gid]  # wxyz
            grot = R.from_quat([gquat[1], gquat[2], gquat[3], gquat[0]])
            mat_prim = _ensure_material(gid)

            uv_facevarying = None
            if gtype == int(mj.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                v_adr, v_num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
                f_adr, f_num = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
                verts = m.mesh_vert[v_adr : v_adr + v_num].astype(np.float32)
                faces = m.mesh_face[f_adr : f_adr + f_num].astype(np.int32)
                t_adr, t_num = (
                    int(m.mesh_texcoordadr[mid]),
                    int(m.mesh_texcoordnum[mid]),
                )
                if t_num > 0:
                    tcs = m.mesh_texcoord[t_adr : t_adr + t_num].astype(np.float32)
                    ftc = (
                        m.mesh_facetexcoord[f_adr : f_adr + f_num]
                        .astype(np.int32)
                        .reshape(-1)
                    )
                    if np.all(ftc >= 0) and np.all(ftc < t_num):
                        uv = tcs[ftc].copy()
                        uv[:, 1] = 1.0 - uv[:, 1]
                        mat_id = int(m.geom_matid[gid])
                        if mat_id >= 0:
                            rep_xy = m.mat_texrepeat[mat_id]
                            uv[:, 0] *= float(rep_xy[0])
                            uv[:, 1] *= float(rep_xy[1])
                        uv_facevarying = uv
            elif gtype == int(mj.mjtGeom.mjGEOM_BOX):
                verts, faces = _make_box_mesh(*m.geom_size[gid])
            elif gtype == int(mj.mjtGeom.mjGEOM_CYLINDER):
                verts, faces = _make_cylinder_mesh(
                    float(m.geom_size[gid, 0]), float(m.geom_size[gid, 1])
                )
            elif gtype == int(mj.mjtGeom.mjGEOM_PLANE):
                verts, faces = _make_plane_mesh(
                    float(m.geom_size[gid, 0]), float(m.geom_size[gid, 1])
                )
            elif gtype in (
                mj.mjtGeom.mjGEOM_SPHERE,
                mj.mjtGeom.mjGEOM_ELLIPSOID,
                mj.mjtGeom.mjGEOM_CAPSULE,
            ):
                from trimesh import creation

                size = m.geom_size[gid]
                if gtype == mj.mjtGeom.mjGEOM_CAPSULE:
                    mesh = creation.capsule(radius=size[0], height=2 * size[1])
                else:
                    mesh = creation.icosphere(subdivisions=3)
                    mesh.apply_scale(
                        size[0] if gtype == mj.mjtGeom.mjGEOM_SPHERE else size
                    )
                verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
            else:
                raise ValueError(f"Unsupported visual geom {gname!r} of type {gtype}")

            mat_mj_name = used_mat_prims[mat_prim]["mj_name"]
            crease_deg = choose_crease_angle_deg(gname, mat_mj_name, gtype)
            normals_body = None
            if crease_deg > 0.0:
                if gtype == int(mj.mjtGeom.mjGEOM_MESH):
                    cache_key = (mid, crease_deg)
                    cached = mesh_normal_cache.get(cache_key)
                    if cached is None:
                        cached = compute_crease_split_normals(
                            verts, faces, crease_angle_deg=crease_deg
                        )
                        mesh_normal_cache[cache_key] = cached
                    verts, faces, normals_local = cached
                else:
                    verts, faces, normals_local = compute_crease_split_normals(
                        verts, faces, crease_angle_deg=crease_deg
                    )
                normals_body = grot.apply(normals_local).astype(np.float32)

            verts_body = grot.apply(verts).astype(np.float32) + gpos.astype(np.float32)
            fvc = np.full(len(faces), 3, dtype=np.int32)
            fvi = faces.reshape(-1)

            body_lines.append(
                f'    def Mesh "{gprim}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{'
            )
            body_lines.append(
                f"      rel material:binding = </World/Materials/{mat_prim}>"
            )
            body_lines.append('      uniform token subdivisionScheme = "none"')
            body_lines.append("      bool doubleSided = 0")
            body_lines.append(f"      int[] faceVertexCounts = {_fmt_int_list(fvc)}")
            body_lines.append(f"      int[] faceVertexIndices = {_fmt_int_list(fvi)}")
            body_lines.append(f"      point3f[] points = {_fmt_vec3_list(verts_body)}")
            if normals_body is not None:
                body_lines.append(
                    f"      normal3f[] normals = {_fmt_vec3_list(normals_body)} (\n"
                    '        interpolation = "vertex"\n'
                    "      )"
                )
            if uv_facevarying is not None:
                body_lines.append(
                    f"      texCoord2f[] primvars:st = {_fmt_vec2_list(uv_facevarying)} (\n"
                    '        interpolation = "faceVarying"\n'
                    "      )"
                )
            body_lines.append("    }")
        body_lines.append("  }")
    body_lines.append("}")

    # 3. Extra Room Materials (for external room_geometry)
    room_mat_defs = dict(_default_room_materials())
    for rk, rv in (merged_spec.get("room_materials") or {}).items():
        room_mat_defs[rk] = rv
    # Also allow referencing any material defined in `materials` that wasn't used by MJCF
    for mk, mv in spec_mats.items():
        if mk not in used_mat_prims and mk not in (
            "fr3_white",
            "fr3_grey",
            "fr3_black",
        ):
            room_mat_defs.setdefault(mk, mv)

    for rname, rcfg in room_mat_defs.items():
        prim = _usd_safe(rname)
        if prim in used_mat_prims:
            continue
        props = _default_handson_material(
            prim, rname, np.array([0.8, 0.8, 0.8, 1.0]), 0.0, 0.6, 0.2, 0.2, False
        )
        _normalize_material_overrides(
            props, rcfg, spec_base_dir=spec_base_dir, out_dir=out_dir
        )
        mat_lines.extend(_emit_mdl_material_lines(prim, "/World/Materials", props))
        used_mat_prims[prim] = {
            "prim_path": f"/World/Materials/{prim}",
            "shader_path": f"/World/Materials/{prim}/Shader",
            "shader": props["shader"],
            "has_texture": bool(props.get("diffuse_texture")),
            "project_uvw": bool(props.get("project_uvw", False)),
            "mj_name": rname,
        }
    mat_lines.append("}")

    # 4. External Visual-Only PBR Room Geometry (`/World/HandsOnRoom/Environment`)
    room_lines = ['def Xform "HandsOnRoom" {', '  def Xform "Environment" {']
    room_prims_authored: list[str] = []

    def _resolve_mat_binding(mat_key: str) -> str:
        safe = _usd_safe(mat_key)
        if safe in used_mat_prims:
            return used_mat_prims[safe]["prim_path"]
        alt = _usd_safe(f"mat_{mat_key}")
        if alt in used_mat_prims:
            return used_mat_prims[alt]["prim_path"]
        raise KeyError(
            f"Room geometry references unknown material {mat_key!r} (available: {sorted(used_mat_prims)[:15]}...)"
        )

    if isinstance(room_geo_spec, dict):
        for bspec in room_geo_spec.get("boxes") or []:
            nm = _usd_safe(str(bspec["name"]))
            dims = tuple(float(x) for x in bspec["dimensions"])
            bevel = float(bspec.get("bevel", 0.003))
            pos = bspec["position"]
            mat_path = _resolve_mat_binding(str(bspec["material"]))
            verts, faces = _make_beveled_box_mesh(dims, bevel=bevel)
            fvc = np.full(len(faces), 3, dtype=np.int32)
            fvi = faces.reshape(-1)
            qwxyz = _resolve_orient_wxyz(bspec)
            room_lines.append(
                f'    def Mesh "{nm}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{'
            )
            room_lines.append(f"      rel material:binding = <{mat_path}>")
            room_lines.append('      uniform token subdivisionScheme = "none"')
            room_lines.append(
                f"      bool doubleSided = {_usd_bool(bspec.get('double_sided', False))}"
            )
            room_lines.append(f"      int[] faceVertexCounts = {_fmt_int_list(fvc)}")
            room_lines.append(f"      int[] faceVertexIndices = {_fmt_int_list(fvi)}")
            room_lines.append(f"      point3f[] points = {_fmt_vec3_list(verts)}")
            room_lines.append(
                f"      double3 xformOp:translate = ({float(pos[0]):.8g}, {float(pos[1]):.8g}, {float(pos[2]):.8g})"
            )
            room_lines.append(
                f"      quatf xformOp:orient = ({qwxyz[0]:.8g}, {qwxyz[1]:.8g}, {qwxyz[2]:.8g}, {qwxyz[3]:.8g})"
            )
            room_lines.append(
                '      uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]'
            )
            room_lines.append("    }")
            room_prims_authored.append(f"/World/HandsOnRoom/Environment/{nm}")

        for cspec in room_geo_spec.get("cylinders") or []:
            nm = _usd_safe(str(cspec["name"]))
            radius = float(cspec["radius"])
            half_len = float(cspec["length"]) * 0.5
            segs = int(cspec.get("segments", 48))
            pos = cspec["position"]
            mat_path = _resolve_mat_binding(str(cspec["material"]))
            verts, faces = _make_cylinder_mesh(radius, half_len, segs=segs)
            verts, faces, cyl_normals = compute_crease_split_normals(
                verts, faces, crease_angle_deg=40.0
            )
            fvc = np.full(len(faces), 3, dtype=np.int32)
            fvi = faces.reshape(-1)
            qwxyz = _resolve_orient_wxyz(cspec)
            room_lines.append(
                f'    def Mesh "{nm}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{'
            )
            room_lines.append(f"      rel material:binding = <{mat_path}>")
            room_lines.append('      uniform token subdivisionScheme = "none"')
            room_lines.append("      bool doubleSided = 0")
            room_lines.append(f"      int[] faceVertexCounts = {_fmt_int_list(fvc)}")
            room_lines.append(f"      int[] faceVertexIndices = {_fmt_int_list(fvi)}")
            room_lines.append(f"      point3f[] points = {_fmt_vec3_list(verts)}")
            room_lines.append(
                f"      normal3f[] normals = {_fmt_vec3_list(cyl_normals)} (\n"
                '        interpolation = "vertex"\n'
                "      )"
            )
            room_lines.append(
                f"      double3 xformOp:translate = ({float(pos[0]):.8g}, {float(pos[1]):.8g}, {float(pos[2]):.8g})"
            )
            room_lines.append(
                f"      quatf xformOp:orient = ({qwxyz[0]:.8g}, {qwxyz[1]:.8g}, {qwxyz[2]:.8g}, {qwxyz[3]:.8g})"
            )
            room_lines.append(
                '      uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]'
            )
            room_lines.append("    }")
            room_prims_authored.append(f"/World/HandsOnRoom/Environment/{nm}")

        for mspec in room_geo_spec.get("meshes") or []:
            nm = _usd_safe(str(mspec["name"]))
            mfile = Path(mspec["file"])
            if not mfile.is_absolute() and spec_base_dir is not None:
                mfile = (spec_base_dir / mfile).resolve()
            verts, faces, uv_fv = _load_obj_mesh(mfile)
            scale = mspec.get("scale", 1.0)
            if isinstance(scale, (int, float)):
                verts = verts * float(scale)
            else:
                verts = verts * np.asarray(scale, dtype=np.float32)
            pos = mspec.get("position", [0.0, 0.0, 0.0])
            qwxyz = _resolve_orient_wxyz(mspec)
            mat_path = _resolve_mat_binding(str(mspec["material"]))
            fvc = np.full(len(faces), 3, dtype=np.int32)
            fvi = faces.reshape(-1)
            room_lines.append(
                f'    def Mesh "{nm}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{'
            )
            room_lines.append(f"      rel material:binding = <{mat_path}>")
            room_lines.append('      uniform token subdivisionScheme = "none"')
            room_lines.append(
                f"      bool doubleSided = {_usd_bool(mspec.get('double_sided', False))}"
            )
            room_lines.append(f"      int[] faceVertexCounts = {_fmt_int_list(fvc)}")
            room_lines.append(f"      int[] faceVertexIndices = {_fmt_int_list(fvi)}")
            room_lines.append(f"      point3f[] points = {_fmt_vec3_list(verts)}")
            if uv_fv is not None:
                room_lines.append(
                    f"      texCoord2f[] primvars:st = {_fmt_vec2_list(uv_fv)} (\n"
                    '        interpolation = "faceVarying"\n'
                    "      )"
                )
            room_lines.append(
                f"      double3 xformOp:translate = ({float(pos[0]):.8g}, {float(pos[1]):.8g}, {float(pos[2]):.8g})"
            )
            room_lines.append(
                f"      quatf xformOp:orient = ({qwxyz[0]:.8g}, {qwxyz[1]:.8g}, {qwxyz[2]:.8g}, {qwxyz[3]:.8g})"
            )
            room_lines.append(
                '      uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]'
            )
            room_lines.append("    }")
            room_prims_authored.append(f"/World/HandsOnRoom/Environment/{nm}")

    room_lines.append("  }")
    room_lines.append("}")

    # 5. Physical Lab Lighting (`/World/Lights`)
    light_lines = ['def Scope "Lights" {']
    light_manifest: dict[str, str] = {}
    light_details: dict[str, dict[str, Any]] = {}

    lights_spec = merged_spec.get("lights")
    if not lights_spec:
        lights_spec = _default_handson_lights()

    if isinstance(lights_spec, list):
        lights_dict = {str(item["name"]): item for item in lights_spec}
    else:
        lights_dict = dict(lights_spec)

    for raw_name, lcfg in lights_dict.items():
        lname = _usd_safe(raw_name)
        llines, ltype = _emit_light_lines(
            lname, lcfg, spec_base_dir=spec_base_dir, out_dir=out_dir
        )
        light_lines.extend(llines)
        lpath = f"/World/Lights/{lname}"
        light_manifest[lname] = lpath
        light_details[lname] = {"prim_path": lpath, "type": ltype}

    light_lines.append("}")

    # 6. Calibrated 3 Cameras (EXACT fovy=90 deg wide pinhole for K_C391/D_C391 remap)
    focal_mm = 18.0
    vap_mm = (
        2.0 * focal_mm
    )  # 36.0 mm -> vertical FOV = 2 * atan(36 / (2*18)) = 90.0 deg EXACT
    hap_mm = vap_mm * (16.0 / 9.0)  # 64.0 mm for 16:9 (1280x720)
    clip_near, clip_far = 0.0216, 15.0

    cam_lines = ['def Scope "Cameras" {']
    cam_manifest: dict[str, str] = {}
    cam_invariance_rows: list[dict[str, Any]] = []

    for cname in ("cam0", "cam1", "cam2"):
        cid = m.camera(cname).id
        cpos = d.cam_xpos[cid]
        cmat = d.cam_xmat[cid].reshape(3, 3)
        cq = R.from_matrix(cmat).as_quat()
        cqwxyz = (float(cq[3]), float(cq[0]), float(cq[1]), float(cq[2]))
        fovy_mj = float(m.cam_fovy[cid])
        fovy_usd = math.degrees(2.0 * math.atan(vap_mm / (2.0 * focal_mm)))
        if abs(fovy_mj - fovy_usd) > 1e-6:
            raise ValueError(
                f"Camera {cname} fovy mismatch: MJCF={fovy_mj} vs USD={fovy_usd}"
            )

        cam_manifest[cname] = f"/World/Cameras/{cname}"
        cam_lines.append(f'  def Camera "{cname}" {{')
        cam_lines.append(f"    float focalLength = {focal_mm:.4g}")
        cam_lines.append(f"    float horizontalAperture = {hap_mm:.6g}")
        cam_lines.append(f"    float verticalAperture = {vap_mm:.6g}")
        cam_lines.append(f"    float2 clippingRange = ({clip_near}, {clip_far})")
        cam_lines.append(
            f"    double3 xformOp:translate = ({cpos[0]:.8g}, {cpos[1]:.8g}, {cpos[2]:.8g})"
        )
        cam_lines.append(
            f"    quatf xformOp:orient = ({cqwxyz[0]:.8g}, {cqwxyz[1]:.8g}, {cqwxyz[2]:.8g}, {cqwxyz[3]:.8g})"
        )
        cam_lines.append(
            '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]'
        )
        cam_lines.append("  }")

        cam_invariance_rows.append(
            {
                "name": cname,
                "prim_path": cam_manifest[cname],
                "fovy_mj_deg": fovy_mj,
                "fovy_usd_deg": fovy_usd,
                "focalLength_mm": focal_mm,
                "horizontalAperture_mm": hap_mm,
                "verticalAperture_mm": vap_mm,
                "clippingRange": [clip_near, clip_far],
                "pos_world": [round(float(x), 8) for x in cpos],
                "quat_wxyz": [round(float(x), 8) for x in cqwxyz],
            }
        )
    cam_lines.append("}")

    header = [
        "#usda 1.0",
        "(",
        '  defaultPrim = "World"',
        "  metersPerUnit = 1",
        '  upAxis = "Z"',
        ")",
        "",
        'def Xform "World" {',
    ]
    full_usda = (
        "\n".join(
            header
            + ["  " + ln for ln in mat_lines]
            + ["  " + ln for ln in light_lines]
            + ["  " + ln for ln in cam_lines]
            + ["  " + ln for ln in body_lines]
            + ["  " + ln for ln in room_lines]
            + ["}"]
        )
        + "\n"
    )

    usda_path = out_dir / "scene.usda"
    usda_path.write_text(full_usda, encoding="utf-8")

    # Compute physics / camera invariance receipts
    cam_sig = hashlib.sha256(
        json.dumps(cam_invariance_rows, sort_keys=True).encode()
    ).hexdigest()
    body_sig = hashlib.sha256(
        json.dumps(body_manifest, sort_keys=True).encode()
    ).hexdigest()
    xml_sig = hashlib.sha256(xml_path.read_bytes()).hexdigest()

    invariance_receipt = {
        "source_xml_sha256": xml_sig,
        "camera_signature_sha256": cam_sig,
        "body_hierarchy_signature_sha256": body_sig,
        "num_bodies": len(body_manifest),
        "cameras_verified": cam_invariance_rows,
        "max_camera_fov_err_deg": max(
            abs(r["fovy_mj_deg"] - r["fovy_usd_deg"]) for r in cam_invariance_rows
        ),
        "physics_apis_authored": 0,
        "visual_only_room_prims": len(room_prims_authored),
        "hidden_mjcf_geoms": sorted(hidden_geoms_applied),
    }

    # Propagate optional render defaults (exposure/tonemap/pathtracing) from scene_spec
    render_defaults = {
        "exposure": merged_spec.get("exposure")
        or {
            "camera_shutter": 62.5,
            "f_number": 5.0,
            "cm2_factor": 1.0,
            "film_iso": {"cam0": 260.0, "cam1": 690.0, "cam2": 590.0},
            "white_balance": [1.0, 1.0, 1.0],
        },
        "tonemap": merged_spec.get("tonemap")
        or {
            "op": "Aces",
        },
        "pathtracing": merged_spec.get("pathtracing")
        or {
            "spp": 32,
            "max_bounces": 8,
            "max_specular_bounces": 8,
            "denoise": True,
            "temporal_denoise": False,
        },
    }

    manifest = {
        "usda_path": usda_path.name,
        "source_xml": str(xml_path),
        "initial_q": initial_q or {},
        "scene_spec": str(Path(scene_spec_path).resolve()) if scene_spec_path else None,
        "visual_preset": Path(visual_preset_path).stem
        if visual_preset_path
        else "handson_mdl_default",
        "exporter_version": "handson_mdl_pt_v1",
        "mdl_shaders_used": sorted({v["shader"] for v in used_mat_prims.values()}),
        "distal_geoms_bound": sorted(distal_geoms_bound),
        "num_bodies": len(body_manifest),
        "bodies": body_manifest,
        "cameras": cam_manifest,
        "materials": used_mat_prims,
        "lights": light_manifest,
        "light_details": light_details,
        "room_prims": room_prims_authored,
        "render_defaults": render_defaults,
        "invariance_receipt": invariance_receipt,
    }
    (out_dir / "usd_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def verify_camera_and_body_invariance(
    manifest: dict[str, Any],
    xml_path: str | Path,
    keyframes_npz_path: str | Path | None = None,
) -> dict[str, Any]:
    """Independently verify that built manifest matches frozen XML cameras & keyframe body IDs."""
    m = mj.MjModel.from_xml_path(str(xml_path))
    d = mj.MjData(m)
    for name, value in manifest.get("initial_q", {}).items():
        d.joint(name).qpos[0] = float(value)
    mjcf.kinematics(m, d)

    if (
        hashlib.sha256(Path(xml_path).read_bytes()).hexdigest()
        != manifest["invariance_receipt"]["source_xml_sha256"]
    ):
        raise ValueError("The MJCF file has changed since export")
    # Check body IDs match keyframes if provided
    built_bids = [int(b["mj_body_id"]) for b in manifest["bodies"]]
    kf_match = None
    if keyframes_npz_path is not None:
        with np.load(keyframes_npz_path, allow_pickle=False) as kf:
            kf_bids = kf["body_ids"].tolist()
        kf_match = built_bids == kf_bids
        if not kf_match:
            raise AssertionError(
                f"Body IDs mismatch: built={len(built_bids)} vs keyframes={len(kf_bids)}"
            )

    # Verify camera poses and fovy
    rec = manifest["invariance_receipt"]
    max_pos_err = 0.0
    max_fov_err = 0.0
    max_rotation_err = 0.0
    for row in rec["cameras_verified"]:
        cid = m.camera(row["name"]).id
        pos_err = float(np.linalg.norm(d.cam_xpos[cid] - np.asarray(row["pos_world"])))
        fov_err = abs(float(m.cam_fovy[cid]) - float(row["fovy_usd_deg"]))
        recorded = R.from_quat(np.roll(row["quat_wxyz"], -1))
        source = R.from_matrix(d.cam_xmat[cid].reshape(3, 3))
        max_rotation_err = max(max_rotation_err, (source * recorded.inv()).magnitude())
        max_pos_err = max(max_pos_err, pos_err)
        max_fov_err = max(max_fov_err, fov_err)
    if max(max_pos_err, max_rotation_err, max_fov_err) >= 1e-6:
        raise ValueError("Camera pose or field of view differs from MJCF")

    return {
        "num_bodies": len(built_bids),
        "keyframes_body_ids_exact_match": kf_match,
        "max_camera_pos_err_m": max_pos_err,
        "max_camera_rotation_err_rad": max_rotation_err,
        "max_camera_fov_err_deg": max_fov_err,
        "physics_apis_authored": rec["physics_apis_authored"],
        "camera_signature_sha256": rec["camera_signature_sha256"],
        "body_hierarchy_signature_sha256": rec["body_hierarchy_signature_sha256"],
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Build HandsOn MDL PBR USD stage from cherry_tomato_100.xml"
    )
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scene-spec", type=Path, default=None)
    ap.add_argument("--visual-preset", type=Path, default=None)
    ap.add_argument("--no-default-ceiling", action="store_true")
    args = ap.parse_args()

    res = build_handson_usd(
        args.xml,
        args.out_dir,
        scene_spec_path=args.scene_spec,
        visual_preset_path=args.visual_preset,
        include_default_ceiling=not args.no_default_ceiling,
    )
    print(
        json.dumps(
            {
                "usda": str(args.out_dir / res["usda_path"]),
                "num_bodies": res["num_bodies"],
                "num_materials": len(res["materials"]),
                "mdl_shaders_used": res["mdl_shaders_used"],
                "num_lights": len(res["lights"]),
                "room_prims": len(res["room_prims"]),
                "invariance_receipt": res["invariance_receipt"],
            },
            indent=2,
        )
    )
