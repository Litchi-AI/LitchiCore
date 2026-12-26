"""Persistent headless Isaac Sim 5.1 HandsOn-grade PathTracing render worker.

Runs strictly as a render-only mirror (zero physics stepping in Isaac Sim):
  - Opens a HandsOn MDL PBR USD stage (`scene.usda` built by `handson_usd.py`).
  - Configures RTX `PathTracing` (configurable `spp`, `maxBounces=8`, OptiX denoiser
    with `temporalMode/enabled=False`) and locked physical exposure (`histogram=False`,
    `autoExposure=False`, `cameraShutter`, `fNumber`, `cm2Factor`, tonemapper op, and
    independent per-camera `filmIso` + `whitepoint` for `cam0`, `cam1`, `cam2`).
  - Listens on localhost TCP for binary commands:
      * cmd=1: live body poses `(N_bodies, 7)` + 3 camera poses `(3, 7)` [x,y,z,qw,qx,qy,qz],
        updates USD Xforms in-place, steps PathTracing with per-camera locked `filmIso`,
        and returns raw 3-camera uint8 RGB (+ optional float32 Depth).
      * cmd=2: live in-memory JSON hot-reload for ALL `OmniPBR` / `OmniPBR_ClearCoat`
        shader parameters, lights (intensity/kelvin/color/size/position/target),
        exposure/tonemap (`filmIso` per cam, `cameraShutter`, `fNumber`, `cm2Factor`,
        `whiteBalance`, `tonemap_op`), and `pathtracing` (`spp`, `maxBounces`, `denoise`)
        without restarting Isaac Sim.
      * cmd=3: return JSON telemetry of active renderer / exposure / tonemap / spp settings.
      * cmd=0: clean shutdown.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

TONEMAP_OPS: dict[str, int] = {
    "clamp": 0,
    "linear": 1,
    "reinhard": 2,
    "modifiedreinhard": 3,
    "modified_reinhard": 3,
    "hejlhablealu": 4,
    "hejl": 4,
    "hableuc2": 5,
    "filmic": 5,
    "aces": 6,
    "iray": 7,
}

CAMERA_ORDER = ("cam0", "cam1", "cam2")


def resolve_tonemap_op(val: int | str) -> int:
    if isinstance(val, int):
        if 0 <= val <= 7:
            return int(val)
        raise ValueError(f"tonemap op int out of range [0..7]: {val}")
    key = str(val).strip().lower().replace(" ", "").replace("-", "_")
    if key.isdecimal():
        return resolve_tonemap_op(int(key))
    if key in TONEMAP_OPS:
        return TONEMAP_OPS[key]
    raise ValueError(f"Unknown tonemap op {val!r}; valid names: {sorted(TONEMAP_OPS)}")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _orient_neg_z_to_direction(
    direction: np.ndarray,
) -> tuple[float, float, float, float]:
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
    q = rot.as_quat()
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Isaac Sim 5.1 HandsOn PathTracing render worker"
    )
    ap.add_argument("--usda", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument(
        "--renderer",
        choices=("PathTracing", "RayTracedLighting"),
        default="PathTracing",
    )
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--max-bounces", type=int, default=8)
    ap.add_argument("--max-specular-bounces", type=int, default=8)
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--tonemap-op", type=str, default="Aces")
    ap.add_argument("--camera-shutter", type=float, default=62.5)
    ap.add_argument("--f-number", type=float, default=5.0)
    ap.add_argument("--cm2-factor", type=float, default=1.0)
    ap.add_argument("--film-iso-cam0", type=float, default=260.0)
    ap.add_argument("--film-iso-cam1", type=float, default=690.0)
    ap.add_argument("--film-iso-cam2", type=float, default=590.0)
    ap.add_argument("--rt-subframes", type=int, default=1)
    ap.add_argument("--enable-depth", action="store_true")
    args = ap.parse_args()

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "renderer": args.renderer,
            "width": args.width,
            "height": args.height,
        }
    )

    import carb.settings
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdGeom

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    usda_dir = args.usda.resolve().parent
    ok = omni.usd.get_context().open_stage(str(args.usda.resolve()))
    if not ok:
        raise RuntimeError(f"Isaac Sim failed to open stage: {args.usda}")
    for _ in range(4):
        app.update()

    stage = omni.usd.get_context().get_stage()
    settings = carb.settings.get_settings()

    # Verify visual-only room namespace has zero physics schemas
    room_root = stage.GetPrimAtPath("/World/HandsOnRoom")
    if room_root.IsValid():
        for p in Usd.PrimRange(room_root):
            for api in p.GetAppliedSchemas():
                if "Physics" in api or "Physx" in api:
                    raise RuntimeError(
                        f"Visual-only room prim has physics schema: {p.GetPath()} ({api})"
                    )

    # Live state tracked for exposure, tonemapping, and pathtracing
    state: dict[str, Any] = {
        "renderer": str(args.renderer),
        "spp": int(args.spp),
        "max_bounces": int(args.max_bounces),
        "max_specular_bounces": int(args.max_specular_bounces),
        "denoise": not bool(args.no_denoise),
        "denoise_blend": 0.0,
        "tonemap_op": resolve_tonemap_op(args.tonemap_op),
        "camera_shutter": float(args.camera_shutter),
        "f_number": float(args.f_number),
        "cm2_factor": float(args.cm2_factor),
        "film_iso": {
            "cam0": float(args.film_iso_cam0),
            "cam1": float(args.film_iso_cam1),
            "cam2": float(args.film_iso_cam2),
        },
        "whitepoint": {
            "cam0": [1.0, 1.0, 1.0],
            "cam1": [1.0, 1.0, 1.0],
            "cam2": [1.0, 1.0, 1.0],
        },
    }

    def _set_whitepoint(wb: list[float]) -> None:
        vec = [float(wb[0]), float(wb[1]), float(wb[2])]
        if hasattr(settings, "set_float_array"):
            settings.set_float_array("/rtx/post/tonemap/whitepoint", vec)
        else:
            settings.set("/rtx/post/tonemap/whitepoint", tuple(vec))

    def _apply_render_settings() -> None:
        settings.set("/rtx/rendermode", state["renderer"])
        spp = int(state["spp"])
        for k in ("spp", "totalSpp", "clampSpp"):
            settings.set(f"/rtx/pathtracing/{k}", spp)
        settings.set("/rtx/pathtracing/maxBounces", int(state["max_bounces"]))
        settings.set(
            "/rtx/pathtracing/maxSpecularAndTransmissionBounces",
            int(state["max_specular_bounces"]),
        )
        settings.set_bool(
            "/rtx/pathtracing/optixDenoiser/enabled", bool(state["denoise"])
        )
        settings.set_float(
            "/rtx/pathtracing/optixDenoiser/blendFactor", float(state["denoise_blend"])
        )
        # HandsOn contract: disable temporal denoiser & auto-exposure/histogram to prevent drift
        settings.set_bool("/rtx/pathtracing/optixDenoiser/temporalMode/enabled", False)
        settings.set_bool("/rtx/post/histogram/enabled", False)
        settings.set_bool("/rtx/post/tonemap/autoExposure/enabled", False)
        settings.set_int("/rtx/post/tonemap/op", int(state["tonemap_op"]))
        shutter = max(1e-4, float(state["camera_shutter"]))
        settings.set_float("/rtx/post/tonemap/cameraShutter", shutter)
        settings.set_float("/rtx/post/tonemap/exposureTime", 1.0 / shutter)
        settings.set_float("/rtx/post/tonemap/fNumber", float(state["f_number"]))
        settings.set_float("/rtx/post/tonemap/cm2Factor", float(state["cm2_factor"]))
        settings.set_float(
            "/rtx/post/tonemap/filmIso", float(state["film_iso"]["cam0"])
        )
        _set_whitepoint(state["whitepoint"]["cam0"])

    _apply_render_settings()

    # Cache body & camera Xform attributes
    body_ops = []
    for entry in manifest["bodies"]:
        prim = stage.GetPrimAtPath(entry["prim_path"])
        if not prim.IsValid():
            raise RuntimeError(f"Missing body prim: {entry['prim_path']}")
        body_ops.append(
            (
                prim.GetAttribute("xformOp:translate"),
                prim.GetAttribute("xformOp:orient"),
            )
        )

    cam_ops = []
    for cname in CAMERA_ORDER:
        cpath = manifest["cameras"][cname]
        cprim = stage.GetPrimAtPath(cpath)
        if not cprim.IsValid():
            raise RuntimeError(f"Missing camera prim: {cpath}")
        cam_ops.append(
            (
                cprim.GetAttribute("xformOp:translate"),
                cprim.GetAttribute("xformOp:orient"),
            )
        )

    mat_meta = manifest.get("materials", {})
    light_meta = manifest.get("lights", {})

    # Cache static FR3 group membership (fr3_white / fr3_grey / fr3_black)
    fr3_groups: dict[str, list[str]] = {
        "fr3_white": [],
        "fr3_grey": [],
        "fr3_black": [],
    }
    for pk, meta in mat_meta.items():
        if str(meta.get("mj_name", "")).startswith("fr3vis_"):
            spath = meta.get("shader_path") or f"{meta['prim_path']}/Shader"
            s_prim = stage.GetPrimAtPath(spath)
            dc = (
                s_prim.GetAttribute("inputs:diffuse_color_constant").Get()
                if s_prim.IsValid()
                else None
            )
            lum = (
                (float(dc[0]) + float(dc[1]) + float(dc[2])) / 3.0
                if dc is not None
                else 0.5
            )
            grp = (
                "fr3_white"
                if lum > 0.45
                else ("fr3_grey" if lum > 0.12 else "fr3_black")
            )
            fr3_groups[grp].append(pk)

    # MDL shader attribute type table for live cmd=2 creation & updates
    _MDL_TYPES = {
        "diffuse_color_constant": ("color3f", Sdf.ValueTypeNames.Color3f),
        "diffuse_tint": ("color3f", Sdf.ValueTypeNames.Color3f),
        "diffuse_texture": ("asset", Sdf.ValueTypeNames.Asset),
        "albedo_brightness": ("float", Sdf.ValueTypeNames.Float),
        "albedo_desaturation": ("float", Sdf.ValueTypeNames.Float),
        "albedo_add": ("float", Sdf.ValueTypeNames.Float),
        "reflection_roughness_constant": ("float", Sdf.ValueTypeNames.Float),
        "reflection_roughness_texture_influence": ("float", Sdf.ValueTypeNames.Float),
        "reflectionroughness_texture": ("asset", Sdf.ValueTypeNames.Asset),
        "metallic_constant": ("float", Sdf.ValueTypeNames.Float),
        "metallic_texture_influence": ("float", Sdf.ValueTypeNames.Float),
        "metallic_texture": ("asset", Sdf.ValueTypeNames.Asset),
        "specular_level": ("float", Sdf.ValueTypeNames.Float),
        "ao_to_diffuse": ("float", Sdf.ValueTypeNames.Float),
        "ao_texture": ("asset", Sdf.ValueTypeNames.Asset),
        "normalmap_texture": ("asset", Sdf.ValueTypeNames.Asset),
        "bump_factor": ("float", Sdf.ValueTypeNames.Float),
        "flip_tangent_u": ("bool", Sdf.ValueTypeNames.Bool),
        "flip_tangent_v": ("bool", Sdf.ValueTypeNames.Bool),
        "project_uvw": ("bool", Sdf.ValueTypeNames.Bool),
        "world_or_object": ("bool", Sdf.ValueTypeNames.Bool),
        "texture_scale": ("float2", Sdf.ValueTypeNames.Float2),
        "texture_rotate": ("float", Sdf.ValueTypeNames.Float),
        "texture_translate": ("float2", Sdf.ValueTypeNames.Float2),
        "enable_emission": ("bool", Sdf.ValueTypeNames.Bool),
        "emissive_color": ("color3f", Sdf.ValueTypeNames.Color3f),
        "emissive_intensity": ("float", Sdf.ValueTypeNames.Float),
        "round_edges_radius": ("float", Sdf.ValueTypeNames.Float),
        "round_edges_roundness": ("float", Sdf.ValueTypeNames.Float),
        # OmniPBR_ClearCoat extras
        "enable_clearcoat": ("bool", Sdf.ValueTypeNames.Bool),
        "clearcoat_weight": ("float", Sdf.ValueTypeNames.Float),
        "clearcoat_tint": ("color3f", Sdf.ValueTypeNames.Color3f),
        "clearcoat_transparency": ("float", Sdf.ValueTypeNames.Float),
        "clearcoat_reflection_roughness": ("float", Sdf.ValueTypeNames.Float),
        "clearcoat_ior": ("float", Sdf.ValueTypeNames.Float),
        "clearcoat_flatten": ("float", Sdf.ValueTypeNames.Float),
    }

    _MAT_ALIASES = {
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

    def _set_typed_attr(prim, attr_name: str, kind: str, sdf_type, val: Any) -> None:
        attr = prim.GetAttribute(attr_name)
        if not attr.IsValid():
            attr = prim.CreateAttribute(attr_name, sdf_type)
        if kind == "float":
            attr.Set(float(val))
        elif kind == "bool":
            attr.Set(bool(val))
        elif kind == "color3f":
            attr.Set(Gf.Vec3f(float(val[0]), float(val[1]), float(val[2])))
        elif kind == "float2":
            attr.Set(Gf.Vec2f(float(val[0]), float(val[1])))
        elif kind == "asset":
            p = Path(str(val))
            if not p.is_absolute() and (usda_dir / p).exists():
                p = (usda_dir / p).resolve()
            attr.Set(Sdf.AssetPath(str(p)))

    def _apply_scene_params(params: dict[str, Any]) -> None:
        # 1. Materials (OmniPBR / OmniPBR_ClearCoat)
        for mkey, raw_ov in (params.get("materials") or {}).items():
            if not isinstance(raw_ov, dict):
                continue
            ov = dict(raw_ov)
            for src, dst in _MAT_ALIASES.items():
                if src in ov and dst not in ov:
                    ov[dst] = ov[src]
            if "tex_scale" in ov and "diffuse_tint" not in ov:
                ts = ov["tex_scale"]
                ov["diffuse_tint"] = [float(ts[0]), float(ts[1]), float(ts[2])]
            if "tex_bias" in ov and "albedo_add" not in ov:
                tb = ov["tex_bias"]
                ov["albedo_add"] = float(np.mean(tb[:3]))

            targets: list[str] = []
            if mkey in mat_meta:
                targets.append(mkey)
            elif mkey in fr3_groups:
                targets.extend(fr3_groups[mkey])
            elif f"mat_{mkey}" in mat_meta:
                targets.append(f"mat_{mkey}")

            for pk in targets:
                meta = mat_meta[pk]
                spath = meta.get("shader_path") or f"{meta['prim_path']}/Shader"
                sh_prim = stage.GetPrimAtPath(spath)
                if not sh_prim.IsValid():
                    continue
                is_cc = meta.get("shader") == "OmniPBR_ClearCoat"
                for k, v in ov.items():
                    if k not in _MDL_TYPES:
                        continue
                    if k.startswith(("enable_clearcoat", "clearcoat_")) and not is_cc:
                        continue
                    kind, sdf_type = _MDL_TYPES[k]
                    _set_typed_attr(sh_prim, f"inputs:{k}", kind, sdf_type, v)

        # 2. Lights (intensity, kelvin/colorTemperature, color, size, position, target, orient)
        for lkey, ov in (params.get("lights") or {}).items():
            if not isinstance(ov, dict):
                continue
            lpath = light_meta.get(lkey)
            if not lpath:
                continue
            lprim = stage.GetPrimAtPath(lpath)
            if not lprim.IsValid():
                continue
            for fname, attr_name in (
                ("intensity", "inputs:intensity"),
                ("exposure", "inputs:exposure"),
                ("width", "inputs:width"),
                ("height", "inputs:height"),
                ("radius", "inputs:radius"),
                ("angle", "inputs:angle"),
            ):
                if fname in ov:
                    _set_typed_attr(
                        lprim, attr_name, "float", Sdf.ValueTypeNames.Float, ov[fname]
                    )
            if "size" in ov:
                sz = ov["size"]
                _set_typed_attr(
                    lprim, "inputs:width", "float", Sdf.ValueTypeNames.Float, sz[0]
                )
                _set_typed_attr(
                    lprim, "inputs:height", "float", Sdf.ValueTypeNames.Float, sz[1]
                )
            if "color" in ov:
                _set_typed_attr(
                    lprim,
                    "inputs:color",
                    "color3f",
                    Sdf.ValueTypeNames.Color3f,
                    ov["color"],
                )
            if "colorTemperature" in ov or "kelvin" in ov:
                kelvin = float(ov.get("colorTemperature", ov.get("kelvin")))
                _set_typed_attr(
                    lprim,
                    "inputs:enableColorTemperature",
                    "bool",
                    Sdf.ValueTypeNames.Bool,
                    ov.get("enableColorTemperature", True),
                )
                _set_typed_attr(
                    lprim,
                    "inputs:colorTemperature",
                    "float",
                    Sdf.ValueTypeNames.Float,
                    kelvin,
                )
            elif "enableColorTemperature" in ov:
                _set_typed_attr(
                    lprim,
                    "inputs:enableColorTemperature",
                    "bool",
                    Sdf.ValueTypeNames.Bool,
                    ov["enableColorTemperature"],
                )
            if "normalize" in ov:
                _set_typed_attr(
                    lprim,
                    "inputs:normalize",
                    "bool",
                    Sdf.ValueTypeNames.Bool,
                    ov["normalize"],
                )
            if "visibleInPrimaryRay" in ov:
                _set_typed_attr(
                    lprim,
                    "visibleInPrimaryRay",
                    "bool",
                    Sdf.ValueTypeNames.Bool,
                    ov["visibleInPrimaryRay"],
                )

            cur_pos = None
            t_attr = lprim.GetAttribute("xformOp:translate")
            if "position" in ov:
                pos = [float(x) for x in ov["position"]]
                if not t_attr.IsValid():
                    t_attr = UsdGeom.Xformable(lprim).AddTranslateOp()
                t_attr.Set(Gf.Vec3d(*pos))
                cur_pos = np.asarray(pos, dtype=np.float64)
            elif t_attr.IsValid() and t_attr.Get() is not None:
                v = t_attr.Get()
                cur_pos = np.array(
                    [float(v[0]), float(v[1]), float(v[2])], dtype=np.float64
                )

            new_q = None
            if "quat_wxyz" in ov or "orient_wxyz" in ov:
                q = ov.get("quat_wxyz", ov.get("orient_wxyz"))
                new_q = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            elif "target" in ov and cur_pos is not None:
                new_q = _orient_neg_z_to_direction(
                    np.asarray(ov["target"], dtype=np.float64) - cur_pos
                )
            elif "direction" in ov:
                new_q = _orient_neg_z_to_direction(
                    np.asarray(ov["direction"], dtype=np.float64)
                )
            elif "rotation_euler_deg" in ov:
                rx, ry, rz = ov["rotation_euler_deg"]
                q = R.from_euler(
                    "xyz", [float(rx), float(ry), float(rz)], degrees=True
                ).as_quat()
                new_q = (float(q[3]), float(q[0]), float(q[1]), float(q[2]))
            if new_q is not None:
                q_attr = lprim.GetAttribute("xformOp:orient")
                if not q_attr.IsValid():
                    q_attr = UsdGeom.Xformable(lprim).AddOrientOp()
                if q_attr.GetTypeName() == Sdf.ValueTypeNames.Quatd:
                    q_attr.Set(
                        Gf.Quatd(new_q[0], Gf.Vec3d(new_q[1], new_q[2], new_q[3]))
                    )
                else:
                    q_attr.Set(
                        Gf.Quatf(new_q[0], Gf.Vec3f(new_q[1], new_q[2], new_q[3]))
                    )

        # 3. Exposure & Tonemapper
        exp_ov = {}
        if isinstance(params.get("exposure"), dict):
            exp_ov.update(params["exposure"])
        if isinstance(params.get("tonemap"), dict):
            exp_ov.update(params["tonemap"])

        if "film_iso" in exp_ov or "filmIso" in exp_ov:
            fi = exp_ov.get("film_iso", exp_ov.get("filmIso"))
            if isinstance(fi, dict):
                for cn in CAMERA_ORDER:
                    if cn in fi:
                        state["film_iso"][cn] = float(fi[cn])
            else:
                for cn in CAMERA_ORDER:
                    state["film_iso"][cn] = float(fi)

        if "camera_shutter" in exp_ov or "cameraShutter" in exp_ov:
            state["camera_shutter"] = float(
                exp_ov.get("camera_shutter", exp_ov.get("cameraShutter"))
            )
        if "f_number" in exp_ov or "fNumber" in exp_ov:
            state["f_number"] = float(exp_ov.get("f_number", exp_ov.get("fNumber")))
        if "cm2_factor" in exp_ov or "cm2Factor" in exp_ov:
            state["cm2_factor"] = float(
                exp_ov.get("cm2_factor", exp_ov.get("cm2Factor"))
            )
        if "op" in exp_ov or "tonemap_op" in exp_ov:
            state["tonemap_op"] = resolve_tonemap_op(
                exp_ov.get("op", exp_ov.get("tonemap_op"))
            )

        wb_raw = exp_ov.get(
            "white_balance", exp_ov.get("whiteBalance", exp_ov.get("whitepoint"))
        )
        if wb_raw is not None:
            if isinstance(wb_raw, dict):
                for cn in CAMERA_ORDER:
                    if cn in wb_raw:
                        state["whitepoint"][cn] = [float(x) for x in wb_raw[cn][:3]]
            else:
                wb_vec = [float(x) for x in wb_raw[:3]]
                for cn in CAMERA_ORDER:
                    state["whitepoint"][cn] = list(wb_vec)

        iray = exp_ov.get("iray")
        if isinstance(iray, dict):
            for ik in ("crushBlacks", "burnHighlights", "saturation"):
                if ik in iray:
                    settings.set_float(
                        f"/rtx/post/tonemap/irayReinhard/{ik}", float(iray[ik])
                    )

        # 4. PathTracing controls (spp, max_bounces, denoise, renderer)
        pt_ov = (
            params.get("pathtracing")
            if isinstance(params.get("pathtracing"), dict)
            else {}
        )
        if "spp" in params and "spp" not in pt_ov:
            pt_ov = {**pt_ov, "spp": params["spp"]}
        if "renderer" in pt_ov:
            state["renderer"] = str(pt_ov["renderer"])
        if "spp" in pt_ov:
            state["spp"] = int(pt_ov["spp"])
        if "max_bounces" in pt_ov or "maxBounces" in pt_ov:
            state["max_bounces"] = int(
                pt_ov.get("max_bounces", pt_ov.get("maxBounces"))
            )
        if (
            "max_specular_bounces" in pt_ov
            or "maxSpecularAndTransmissionBounces" in pt_ov
        ):
            state["max_specular_bounces"] = int(
                pt_ov.get(
                    "max_specular_bounces",
                    pt_ov.get("maxSpecularAndTransmissionBounces"),
                )
            )
        if "denoise" in pt_ov:
            state["denoise"] = bool(pt_ov["denoise"])
        if "denoise_blend" in pt_ov:
            state["denoise_blend"] = float(pt_ov["denoise_blend"])
        if "firefly_max" in pt_ov:
            fv = float(pt_ov["firefly_max"])
            settings.set_float(
                "/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSample", fv
            )
            settings.set_float(
                "/rtx/pathtracing/fireflyFilter/maxUnexposedIntensityPerSampleDiffuse",
                fv,
            )
        if "roughness_clamp" in pt_ov:
            settings.set_float(
                "/rtx/pathtracing/roughnessClamp", float(pt_ov["roughness_clamp"])
            )

        _apply_render_settings()

    # Create 3 Replicator render products + annotators
    rps = [
        rep.create.render_product(manifest["cameras"][c], (args.width, args.height))
        for c in CAMERA_ORDER
    ]
    rgb_annots = []
    depth_annots = []
    for rp in rps:
        ra = rep.AnnotatorRegistry.get_annotator("rgb")
        ra.attach([rp])
        rgb_annots.append(ra)
        if args.enable_depth:
            da = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            da.attach([rp])
            depth_annots.append(da)

    # Warmup RTX PathTracing pipeline (compile MDL shaders & OptiX denoiser once)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=1)

    n_bodies = len(body_ops)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(
        f"HANDSON_PT_READY port={srv.getsockname()[1]} bodies={n_bodies} renderer={state['renderer']} "
        f"spp={state['spp']} bounces={state['max_bounces']} iso={state['film_iso']}",
        flush=True,
    )

    def _same_camera_exposure() -> bool:
        isos = [state["film_iso"][c] for c in CAMERA_ORDER]
        wbs = [state["whitepoint"][c] for c in CAMERA_ORDER]
        iso_eq = max(abs(isos[0] - x) for x in isos[1:]) < 1e-4
        wb_eq = all(
            max(abs(wbs[0][k] - w[k]) for k in range(3)) < 1e-4 for w in wbs[1:]
        )
        return iso_eq and wb_eq

    try:
        conn, _ = srv.accept()
        with conn:
            while True:
                hdr = _recv_exact(conn, 8)
                cmd, flags = struct.unpack("<II", hdr)
                if cmd == 0:
                    break
                if cmd == 2:
                    nbytes = int(flags)
                    raw_json = _recv_exact(conn, nbytes)
                    _apply_scene_params(json.loads(raw_json.decode("utf-8")))
                    for rp in rps:
                        rp.hydra_texture.set_updates_enabled(False)
                    app.update()
                    app.update()
                    conn.sendall(struct.pack("<I", 0))
                    continue
                if cmd == 3:
                    status = {
                        **state,
                        "live_rendermode": settings.get("/rtx/rendermode"),
                        "live_spp": settings.get("/rtx/pathtracing/spp"),
                        "live_totalSpp": settings.get("/rtx/pathtracing/totalSpp"),
                        "live_maxBounces": settings.get("/rtx/pathtracing/maxBounces"),
                        "live_histogram_enabled": settings.get(
                            "/rtx/post/histogram/enabled"
                        ),
                        "live_autoExposure_enabled": settings.get(
                            "/rtx/post/tonemap/autoExposure/enabled"
                        ),
                        "live_temporal_denoise": settings.get(
                            "/rtx/pathtracing/optixDenoiser/temporalMode/enabled"
                        ),
                        "live_tonemap_op": settings.get("/rtx/post/tonemap/op"),
                        "live_cameraShutter": settings.get(
                            "/rtx/post/tonemap/cameraShutter"
                        ),
                        "live_fNumber": settings.get("/rtx/post/tonemap/fNumber"),
                        "live_cm2Factor": settings.get("/rtx/post/tonemap/cm2Factor"),
                    }
                    blob = json.dumps(status).encode("utf-8")
                    conn.sendall(struct.pack("<I", len(blob)) + blob)
                    continue
                if cmd != 1:
                    raise ValueError(f"Unknown worker cmd: {cmd}")

                want_depth = bool(flags & 1)
                subframes = ((flags >> 8) & 0xFF) or args.rt_subframes

                payload = _recv_exact(conn, (n_bodies + 3) * 7 * 4)
                poses = np.frombuffer(payload, dtype=np.float32).reshape(
                    n_bodies + 3, 7
                )

                # Mirror supplied body poses + 3 camera poses directly into USD
                for i, (t_attr, q_attr) in enumerate(body_ops):
                    p = poses[i]
                    t_attr.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                    q_attr.Set(
                        Gf.Quatf(
                            float(p[3]), Gf.Vec3f(float(p[4]), float(p[5]), float(p[6]))
                        )
                    )
                for ci, (t_attr, q_attr) in enumerate(cam_ops):
                    p = poses[n_bodies + ci]
                    t_attr.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                    q_attr.Set(
                        Gf.Quatf(
                            float(p[3]), Gf.Vec3f(float(p[4]), float(p[5]), float(p[6]))
                        )
                    )

                # Re-assert locked exposure flags before tracing
                settings.set_bool("/rtx/post/histogram/enabled", False)
                settings.set_bool("/rtx/post/tonemap/autoExposure/enabled", False)

                # Flush USD Xform edits into Fabric/Hydra with zero raytracing before tracing cam0
                for rp in rps:
                    rp.hydra_texture.set_updates_enabled(False)
                app.update()

                out_chunks: list[bytes] = []
                if _same_camera_exposure():
                    for rp in rps:
                        rp.hydra_texture.set_updates_enabled(True)
                    settings.set_float(
                        "/rtx/post/tonemap/filmIso", float(state["film_iso"]["cam0"])
                    )
                    _set_whitepoint(state["whitepoint"]["cam0"])
                    rep.orchestrator.step(rt_subframes=subframes)
                    for ci in range(3):
                        rgba = np.asarray(rgb_annots[ci].get_data())
                        rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                        out_chunks.append(rgb.tobytes())
                        if want_depth:
                            if not depth_annots:
                                raise RuntimeError(
                                    "Worker started without --enable-depth"
                                )
                            dep_raw = np.asarray(
                                depth_annots[ci].get_data(), dtype=np.float32
                            )
                            dep = np.nan_to_num(
                                dep_raw.reshape(args.height, args.width),
                                nan=0.0,
                                posinf=0.0,
                                neginf=0.0,
                            )
                            out_chunks.append(
                                np.ascontiguousarray(dep, dtype=np.float32).tobytes()
                            )
                else:
                    # Independent per-camera locked filmIso & whitepoint via selective hydra_texture updates
                    for ci, cname in enumerate(CAMERA_ORDER):
                        for j, rp in enumerate(rps):
                            rp.hydra_texture.set_updates_enabled(j == ci)
                        settings.set_float(
                            "/rtx/post/tonemap/filmIso", float(state["film_iso"][cname])
                        )
                        _set_whitepoint(state["whitepoint"][cname])
                        rep.orchestrator.step(rt_subframes=subframes)
                        rgba = np.asarray(rgb_annots[ci].get_data())
                        rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                        out_chunks.append(rgb.tobytes())
                        if want_depth:
                            if not depth_annots:
                                raise RuntimeError(
                                    "Worker started without --enable-depth"
                                )
                            dep_raw = np.asarray(
                                depth_annots[ci].get_data(), dtype=np.float32
                            )
                            dep = np.nan_to_num(
                                dep_raw.reshape(args.height, args.width),
                                nan=0.0,
                                posinf=0.0,
                                neginf=0.0,
                            )
                            out_chunks.append(
                                np.ascontiguousarray(dep, dtype=np.float32).tobytes()
                            )

                total_bytes = sum(len(c) for c in out_chunks)
                conn.sendall(struct.pack("<Q", total_bytes))
                for c in out_chunks:
                    conn.sendall(c)
    except EOFError:
        pass
    finally:
        srv.close()
        sys.stdout.flush()
        sys.stderr.flush()
        app.close()


if __name__ == "__main__":
    main()
