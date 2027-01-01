"""Filming the moving material, Wuji links and loose knife from recorded poses."""

from functools import partial
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, Vt

from demos.food.lime_slicing import surfaces as field
from demos.food.lime_slicing import visual
from demos.food.lime_slicing.arms import FPS
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.film import area_light, film_camera
from litchisim.render.ovrtx.stage import render_usd

from . import motion
from .counter import PrepCounter


def camera(stage, view, aspect, indices):
    if view == "ego":
        return ego_camera(stage, __file__, aspect, indices)
    if view == "wide":
        return visual.camera(stage, view, aspect, indices)
    if view == "hands":
        poses = []
        for k in indices:
            if k < 68:
                eye, aim, mm = (-0.297, -0.474, 0.234), (-0.059, 0.005, 0.048), 40
            elif k < 139:
                eye, aim, mm = (-0.164, -0.248, 0.187), (-0.034, 0.009, 0.027), 51
            elif k < 276:
                eye, aim, mm = (-0.031, -0.265, 0.183), (-0.015, 0.005, 0.026), 48
            elif k < 410:
                eye, aim, mm = (-0.121, -0.248, 0.124), (-0.006, 0.005, 0.024), 49
            else:
                eye, aim, mm = (-0.095, -0.231, 0.281), (-0.026, 0.008, 0.023), 44
            focus = (-0.028, 0.018, 0.028) if k < 68 else aim
            poses.append((eye, aim, focus, mm))
        eyes, targets, focus, lenses = zip(*poses)
        cam = film_camera(
            stage, "/World/ReleaseCamera", eyes, targets, focus, lenses, 11
        )
        cam.GetHorizontalApertureAttr().Set(20.25 * aspect)
        return
    lens = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    lens.CreateClippingRangeAttr(Gf.Vec2f(0.002, 50.0))
    lens.CreateHorizontalApertureAttr(24.0 * aspect)
    lens.CreateVerticalApertureAttr(24.0)
    lens.CreateFocalLengthAttr(12.0 / np.tan(np.radians(31.0) / 2.0))
    op = lens.AddTransformOp()
    target = (-0.033, 0.0, 0.028)
    eye = (-0.010, -0.241, 0.228)
    if view == "board":
        eye = (0.017, -0.17, 0.453)
    if view == "detail":
        eye = (0.012, -0.219, 0.131)
        target = (-0.021, 0.0, 0.026)
    op.Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
        .GetInverse()
    )


def coordinates(v, section):
    # Use the polar axis for the skin map. Map depth through the spongy
    # albedo into the pale annulus of the citrus texture. Deep cuts show pulp.
    rest = (v / motion.R)[:, [2, 0, 1]]
    if section:
        radius = np.linalg.norm(rest[:, 1:], axis=1)
        # Use the rind's local radius at each height so the cut retains its
        # green perimeter. The pith and juice stay in material coordinates.
        radial = radius / np.sqrt(np.maximum(1.0 - rest[:, 0] ** 2, 1e-6))
        r = np.where(radial < 0.75, 1.048 * radial, 0.786 + 0.686 * (radial - 0.75))
        r += 0.009 * np.sin(rest[:, 0] * 27 + rest[:, 1] * 17 + rest[:, 2] * 10)
        rest[:, 1:] *= (r / np.maximum(radius, 1e-8))[:, None]
    return rest


def section_uv(v, f):
    """Use planar coordinates on the poles and unwrap the cut wall by azimuth.

    Pick the tissue layer per triangle in the undeformed stock. Face-varying
    UVs keep atlas and azimuth seams from cutting across individual faces.
    """
    rest = v / motion.R
    depth = (1 - np.linalg.norm(rest, axis=1))[f] * motion.R[0]
    edge = depth.min(axis=1) < 0.00175
    layer = np.clip(np.floor(depth.mean(axis=1) / 0.00075), 1, 11)[:, None]
    layer[edge] = 0
    u = (np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi) + 0.5)[f]
    u += (np.ptp(u, axis=1, keepdims=True) > 0.5) & (u < 0.5)
    z = v[f, 2]
    a = (layer % 2 + 0.016 + 0.968 * u) * 0.5
    b = 0.75 - (layer // 2 + 0.5 - 0.48 * z / motion.HALF) * 0.125
    b[edge] = 0.75 - (8 + 496 * np.clip(depth[edge] / 0.0036, 0, 1)) / 4096
    uv = np.stack([a, b], axis=-1)
    pole = np.min(np.abs(z), axis=1) > motion.HALF - 0.00045
    xy = rest[f[pole], :2] / np.sqrt(1 - rest[f[pole], 2:3] ** 2)
    uv[pole] = xy * (0.979 / 2.08 / 4) + [0.125, 0.875]
    return Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f"))


def build(dt, *, dex):
    if not dex:
        raise ValueError("Peeling requires the dexterous hands")
    return motion.build(dt)


def export(file, r, indices, view, aspect):
    charts = []

    def mapped_pieces(pieces, section):
        x, faces, v = field.material_mesh(pieces, section, project=lambda p, _: p)
        if section:
            charts.append(section_uv(v, faces))
        return x, faces, coordinates(v, False)

    visual.export(
        file,
        r,
        indices,
        view,
        aspect,
        optics=camera,
        counter=PrepCounter,
        hardware=build,
        fields=partial(field.surfaces, radii=motion.R, bottom=None),
        mesh_for=mapped_pieces,
    )
    stage = Usd.Stage.Open(str(file))
    st = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/Pulp")).GetPrimvar("st")
    st.SetInterpolation(UsdGeom.Tokens.faceVarying)
    st.Set(charts[0])
    for i, uv in enumerate(charts):
        st.Set(uv, i)
    stage.GetRootLayer().Save()


def illuminate(layer):
    # Use the same 25 Hz time base in both layers.
    rig = Usd.Stage.CreateNew(str(layer))
    rig.SetTimeCodesPerSecond(FPS)
    rig.SetFramesPerSecond(FPS)
    area_light(
        rig,
        "/Light/Window",
        (0.295, 0.386),
        (-0.395, 0.098, 0.358),
        (-0.043, 0.014, 0),
        7600,
        (0.935, 0.973, 1),
    )
    area_light(
        rig,
        "/Light/Fill",
        (0.40, 0.29),
        (0.26, -0.32, 0.29),
        (0, 0, 0),
        1320,
        (1, 0.97, 0.93),
    )
    area_light(
        rig,
        "/Light/Splash",
        (0.48, 0.11),
        (0.10, 0.23, 0.27),
        (-0.08, 0.04, 0),
        3250,
        (1, 0.985, 0.92),
    )
    area_light(
        rig, "/Light/Front", (0.125, 0.21), (-0.125, -0.42, 0.103),
        (0, 0, 0.035), 2440, (0.95, 0.98, 1),
    )
    area_light(
        rig, "/Light/Strip", (0.062, 0.268), (-0.28, -0.21, 0.137),
        (0, 0, 0.024), 6800, (1, 0.95, 0.85),
    )
    area_light(
        rig, "/Light/Shelf", (1.34, 0.035), (0.04, 0.94, 0.488),
        (0, 1.05, 0.087), 940, (1, 0.87, 0.71),
    )
    UsdLux.DomeLight.Define(rig, "/Light/Dome").CreateIntensityAttr(95)
    rig.GetRootLayer().Save()


def shoot(
    r,
    output,
    *,
    python,
    view="hands",
    frames=None,
    spp=12,
    width=1152,
    height=768,
    device="cuda:0",
    segment=None,
):
    """Render the selected samples or an inclusive range of one cached take.

    For segmented output, keep the recording, frame list, aspect and view
    fixed in a fresh output directory. The first range prepares both layers.
    """
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(r["q"]))) if frames is None else frames
    file = output / f"{view}.usdc"
    layer = output / f"{view}_lights.usda"
    if segment is None or not layer.exists():
        export(file, r, indices, view, width / height)
        illuminate(layer)
    start, end = segment if segment is not None else (0, len(indices) - 1)
    take = view if segment is None else f"{view}_{start}_{end}"
    return render_usd(
        file,
        output / take,
        start=start,
        end=end,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
        path_tracing_caches=False,
        texture_streaming=False,
        environment=layer,
        studio_lights=False,
    )
