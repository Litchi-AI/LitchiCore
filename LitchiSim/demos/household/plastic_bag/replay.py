"""Author the photographic USD replay of a solved carry: film, load, grippers, camera and the shop around them."""

import json
from pathlib import Path

import numpy as np
from demos.laboratory.trash_bag.mesh import edges, incidence, subdivided, vertex_normals
from litchisim.render.ovrtx.film import film_camera, new_stage, omni_surface, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased
from pxr import Gf, Sdf, UsdGeom, UsdShade
from scipy import sparse

from . import finish
from .checks import Intersections
from .hardware import jaw
from .market import lighting, market
from .pattern import FPS

FILM_LEVELS, FRUIT_LEVELS = 2, 2
# Peel colours in display sRGB, and the direction of each stem in the first frame.
LOAD = (
    ((0.96, 0.58, 0.14), (0.93, 0.45, 0.07), (-0.55, -0.60, 0.58)),
    ((0.96, 0.65, 0.18), (0.94, 0.53, 0.10), (0.15, -0.35, 0.92)),
    ((0.96, 0.57, 0.13), (0.93, 0.45, 0.07), (0.50, -0.80, 0.35)),
)


def film_material(stage, folder, cuts):
    """Thin polyethylene: it passes light straight through, and every layer adds a little milky scatter."""
    maps = finish.film_maps(folder, cuts)
    return omni_surface(
        stage,
        "/World/Looks/Carrier",
        thin_walled=True,
        diffuse_reflection_weight=1.0,
        diffuse_reflection_color_image=maps["colour"],
        enable_diffuse_transmission=True,
        subsurface_weight=0.45,
        subsurface_transmission_color_image=maps["colour"],
        subsurface_scattering_color_image=maps["colour"],
        enable_specular_transmission=True,
        specular_transmission_weight_image=maps["clear"],
        specular_reflection_weight=1.0,
        specular_reflection_ior=1.52,
        specular_reflection_roughness=0.085,
        geometry_normal_image=maps["normal"],
        geometry_normal_strength=1.0,
    )


def gripper_materials(stage, folder):
    metal, shell = finish.metal_maps(folder), finish.housing_maps(folder)
    looks = {
        "Alloy": dict(metalness=1.0, diffuse_reflection_color=(0.62, 0.63, 0.65), **metal),
        "Steel": dict(metalness=1.0, diffuse_reflection_color=(0.36, 0.37, 0.39), **metal),
        "Housing": dict(specular_reflection_weight=0.6, **shell),
        "Rubber": dict(diffuse_reflection_color=(0.020, 0.021, 0.022), specular_reflection_weight=0.4, specular_reflection_roughness=0.58),
        "Band": dict(diffuse_reflection_color=(0.030, 0.300, 0.170), specular_reflection_weight=0.7, specular_reflection_roughness=0.30),
    }
    base = dict(diffuse_reflection_weight=1.0, specular_reflection_weight=1.0)
    return {name: omni_surface(stage, f"/World/Looks/{name}", **(base | inputs)) for name, inputs in looks.items()}


def relocatable(stage, folder):
    """Point every texture at ``./...`` beside the layer, so the exported folder can move."""
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        for item in shader.GetInputs() if shader else ():
            value = item.Get()
            if isinstance(value, Sdf.AssetPath) and Path(value.path).is_absolute():
                item.Set(Sdf.AssetPath("./" + Path(value.path).relative_to(folder).as_posix()))


def shading_filter(chart, tris):
    """Weights that average each film particle with its lattice neighbours, twice.

    Film normals come from these averages. They drop the one-cell ripple of the solver mesh, which would cut every
    long highlight into beads. The rendered surface itself keeps the solved positions.
    """
    pairs = edges(tris)
    pairs = pairs[(abs(np.diff(chart[pairs], axis=1)[:, 0]) > 1e-6).sum(1) == 1]
    a, b = np.r_[pairs, pairs[:, ::-1]].T
    near = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(len(chart), len(chart)))
    once = 0.5 * sparse.identity(len(chart)) + 0.5 * sparse.diags(1 / np.asarray(near.sum(1)).ravel()) @ near
    return once @ once


def camera_path(jaws):
    """Follow the grippers from a low customer's view. ``jaws`` holds the mean grip point of every frame."""
    x, y, z = jaws.T
    rise, time = z - 0.305, np.arange(len(jaws)) / FPS
    aim = np.column_stack([0.49 * x, 0.4 * y, 0.186 + 0.56 * rise])
    angle = 0.29 - 0.19 * time / 6.0
    # Ease back to retain the ground shadow as the handles rise.
    distance = 1.215 + 0.86 * rise
    return aim + np.column_stack([distance * np.sin(angle), -distance * np.cos(angle), np.full(len(jaws), 0.25)]), aim


def export(record, output, device):
    output = Path(output)
    path = output / "carry.usdc"
    frames = len(record["film"])
    stage = new_stage(path, frames=frames, fps=FPS)
    folder = market(stage, output).folder
    lights = output / "lights.usda"
    lighting(lights)

    # The same Loop maps serve every frame, and texture coordinates belong to material points.
    sm, tri = subdivided(record["film"].shape[1], record["tris"], FILM_LEVELS)
    fm, ft = subdivided(record["fruit"].shape[2] - 1, record["fruit_faces"], FRUIT_LEVELS)
    uv = finish.panel_uv(record["chart"], record["tris"], sm, tri)
    unique, slots = edges(tri, slots=True)
    cut = np.bincount(slots.ravel(), minlength=len(unique))[slots] == 1
    cuts = np.stack([uv, np.roll(uv, -1, 1)], 2)[cut]
    shade = sm @ shading_filter(record["chart"], record["tris"])
    si, fi = incidence(sm.shape[0], tri), incidence(fm.shape[0], ft)
    film = write_mesh(stage, "/World/Film", sm @ record["film"][0], tri, uv=uv, material=film_material(stage, folder, cuts))
    film.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    fruit = []
    for i, (ripe, blush, stem) in enumerate(LOAD):
        maps = finish.peel_maps(folder, f"citrus{i}", ripe, blush, 70 + i)
        material = omni_surface(
            stage, f"/World/Looks/Citrus{i}", diffuse_reflection_weight=1.0, specular_reflection_weight=0.6, **maps
        )
        rest = fm @ record["fruit"][0, i, :-1]
        mesh = write_mesh(
            stage, f"/World/Mandarin{i}", rest, ft, uv=finish.sphere_uv(rest - rest.mean(0), ft, stem), material=material
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        fruit.append(mesh)

    materials = gripper_materials(stage, folder)
    pieces = {name: creased(part.vertices, part.faces, 32) for name, part in jaw().items()}
    grippers = []
    for i in range(2):
        grippers.append(UsdGeom.Xform.Define(stage, f"/World/Gripper{i}").AddTranslateOp())
        for name, part in pieces.items():
            write_mesh(stage, f"/World/Gripper{i}/{name}", *part, materials[name], tile=0.08)

    check = Intersections(tri, ft, device)
    report = []
    # Released handles can move independently of the jaws. Older captures
    # only recorded the material points of permanently attached handles.
    if "jaw_centres" in record:
        jaws = np.asarray(record["jaw_centres"], dtype=float)
    else:
        jaws = record["film"][:, record["grips"]].mean(2).astype(float)
    for k, (raw, tets) in enumerate(zip(record["film"], record["fruit"], strict=True)):
        q = sm @ raw
        set_points(film, q, vertex_normals(shade @ raw, si, tri), k)
        skins = np.stack([fm @ tet[:-1] for tet in tets])
        for mesh, p in zip(fruit, skins, strict=True):
            set_points(mesh, p, vertex_normals(p, fi, ft), k)
        report.append(check(q, skins))
        for op, centre in zip(grippers, jaws[k], strict=True):
            op.Set(Gf.Vec3d(*centre), k)
    eyes, aims = camera_path(jaws.mean(1))
    film_camera(stage, "/World/ReleaseCamera", eyes, aims, aims - (0.0, 0.03, 0.0), 50.0, 2.8)
    relocatable(stage, output)
    stage.GetRootLayer().Save()
    info = dict(
        frames=frames,
        film_triangles=len(tri),
        skin_triangles_per_fruit=len(ft),
        total_edge_crossings=sum(report),
        intersecting_frames=[i for i, v in enumerate(report) if v],
    )
    (output / "surface_checks.json").write_text(json.dumps(info, indent=2) + "\n")
    if any(report):
        raise AssertionError(f"subdivided surfaces intersect: {info}")
    return path, lights, frames
