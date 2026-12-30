"""Export solved positions and material coordinates for a camera-following USD replay."""

import json

import numpy as np
from demos.laboratory.trash_bag.export_replay import _mesh, _sample
from demos.laboratory.trash_bag.mesh import incidence, subdivided, vertex_normals
from PIL import Image

from .checks import Intersections
from .finish import carrier_print, coords, film_uv, surface, wrinkles
from .hardware import COLORS, ORANGES, jaw
from .market import lighting, market, static
from .pattern import FPS


def export(record, output, device):
    from pxr import Gf, Usd, UsdGeom

    path = output / "carry.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    frames = len(record["film"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(frames - 1)

    market(stage, output)
    lights = output / "lights.usda"
    lighting(lights)
    Image.fromarray(carrier_print()).save(output / "carrier.png")
    material = surface(
        stage, "Carrier", (0.81, 0.9, 0.88), 0.205, texture="carrier.png", opacity=True, coat=0.46
    )
    wrinkles(stage, material, output)
    # Same Loop map for every frame. The UVs follow material points through folds.
    sm, tri = subdivided(record["film"].shape[1], record["tris"], 1)
    fm, ft = subdivided(record["fruit"].shape[2] - 1, record["fruit_faces"], 1)
    film = _mesh(stage, "/World/Film", tri, material)
    coords(film, sm @ film_uv(record["chart"]))
    fruit = [
        _mesh(stage, f"/World/Mandarin{i}", ft, surface(stage, f"Citrus{i}", color, 0.38, coat=0.26))
        for i, color in enumerate(ORANGES)
    ]
    for mesh in (film, *fruit):
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    fi = incidence(fm.shape[0], ft)
    si = incidence(sm.shape[0], tri)
    check = Intersections(tri, ft, device)
    pieces = jaw()
    materials = {
        name: surface(
            stage,
            name,
            COLORS[name],
            0.26 if name in ("Alloy", "Steel") else 0.46,
            0.76 if name in ("Alloy", "Steel") else 0.05,
        )
        for name in pieces
    }
    trans = []
    for i in range(2):
        jaw_path = f"/World/Gripper{i}"
        trans.append(UsdGeom.Xform.Define(stage, jaw_path).AddTranslateOp())
        for name, part in pieces.items():
            static(stage, f"{jaw_path}/{name}", part, materials[name])

    camera = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateFocalLengthAttr(47.5)
    camera.CreateClippingRangeAttr((0.02, 20.0))
    camera.CreateFocusDistanceAttr(1.21)
    pose = camera.AddTransformOp()
    report = []
    for k, (raw, tets) in enumerate(zip(record["film"], record["fruit"], strict=True)):
        q = sm @ raw
        _sample(film, q, k, vertex_normals(q, si, tri))
        skins = np.stack([fm @ tet[:-1] for tet in tets])
        for obj, p in zip(fruit, skins, strict=True):
            _sample(obj, p, k, vertex_normals(p, fi, ft))
        report.append(check(q, skins))
        # Older records only have material points from non-releasing jaws.
        jaws = (record["jaw_centres"][k] if "jaw_centres" in record
                else raw[record["grips"]].mean(1)).astype(float)
        for op, center in zip(trans, jaws, strict=True):
            op.Set(Gf.Vec3d(*center), k)
        x, y, z = jaws.mean(0)
        aim = Gf.Vec3d(0.49 * x, 0.4 * y, 0.186 + 0.56 * (z - 0.305))
        angle = 0.29 - 0.19 * (k / FPS / 6.0)
        # Ease back to retain the ground shadow as the handles rise.
        distance = 1.154 + 0.86 * (z - 0.305)
        eye = aim + Gf.Vec3d(distance * np.sin(angle), -distance * np.cos(angle), 0.35)
        pose.Set(Gf.Matrix4d().SetLookAt(eye, aim, Gf.Vec3d(0, 0, 1)).GetInverse(), k)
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
