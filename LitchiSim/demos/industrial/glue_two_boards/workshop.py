"""Render-only carpentry materials and set for the board joint."""
from pathlib import Path

import numpy as np
from PIL import Image


def finish_maps(out: Path, source: Path) -> dict:
    """Generate once for the shot, including when the stage writer is used directly."""
    from demos.household.courier_bag.props import blotches, image, relief, save_normals, scratches

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(913)
    shape = (1024, 1024)
    wear = 100 + 8 * blotches(shape, 47, rng) + 5 * blotches(shape, 7, rng)
    wear += 65 * scratches(shape, 1250, rng, (8, 112), (40, 215))
    Image.fromarray(np.clip(wear, 0, 255).astype(np.uint8)).save(out / "satin.png")

    # Shallow vertical grip flutes, fading before the cap's end faces.
    v, u = np.indices((128, 1024), dtype=np.float32)
    ribs = np.cos(2 * np.pi * 64 * u / 1024) * np.clip(np.minimum(v, 127 - v) / 12, 0, 1)
    save_normals(out / "cap.png", ribs, 0.84)
    return dict(pine=pine_maps(out, source), satin=dict(roughness=image(out / "satin.png")),
                cap=dict(normal=relief(out / "cap.png")))


def pine_maps(out: Path, source: Path) -> dict:
    """Pack the two long cuts and a strip of crosscut grain into one local atlas."""
    from demos.household.courier_bag.props import image, relief

    # Preserve the knots and fine grain of the registered scan. A little latewood
    # contrast survives the matte finish, especially near the joint.
    scan = np.asarray(Image.open(source / "coated_pine_diff_2k.jpg"), dtype=np.float32)
    normal = np.array(Image.open(source / "coated_pine_nor_gl_2k.jpg"))
    lightness = scan[..., 1]
    tone = (lightness - lightness.mean()) * 0.95
    rgb = np.array([161, 136, 105], np.float32) + tone[..., None] * [0.85, 0.95, 0.90]
    rough = 154 + tone * 0.55

    # A 12 mm cut intersects a small arc of each growth ring. The pith is
    # outside the timber. Distances here are millimetres at 6 pixels/mm.
    row, col = np.indices((2048, 224), dtype=np.float32)
    x, z = col / 6, (row - 1024) / 6
    radius = np.hypot(x + 54, z + 30)
    phase = radius / 2.9 + 0.35 * np.sin(radius / 5) + 0.23 * np.sin(z / 12)
    late = np.exp(-((phase % 1 - 0.78) / 0.145) ** 2)
    pores = np.random.default_rng(38).normal(0, 4, radius.shape)
    rgb[:, -224:] = [146, 114, 81] + pores[..., None] - late[..., None] * [38, 37, 31]
    rough[:, -224:] = 171 - 18 * late + pores
    dy, dx = np.gradient(pores * 0.008 - late * 0.18)
    normal[:, -224:] = np.stack((128 - 127 * dx, 128 + 127 * dy, np.full_like(dx, 255)), axis=-1)
    for name, pixels in (("albedo", rgb), ("normal", normal), ("roughness", rough)):
        Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(out / f"pine_{name}.png", compress_level=1)
    return dict(albedo=image(out / "pine_albedo.png"), normal=relief(out / "pine_normal.png", 0.55),
                roughness=image(out / "pine_roughness.png"))


def pine_uv(mesh, second: bool) -> None:
    """Remap the original box's 24 face vertices without changing its geometry."""
    from pxr import UsdGeom, Vt

    points = np.asarray(mesh.GetPointsAttr().Get()).reshape(6, 4, 3)
    center = (points.max((0, 1)) + points.min((0, 1))) / 2
    uv = []
    for face in points - center:
        x, y, z = face.T * 6000
        axis = np.argmin(np.ptp(face, axis=0))
        if axis == 1:  # Only the two narrow ends face along the fibre axis.
            u = (1980 if y[0] > 0 else 1880) + x
            v = (1330 if second else 780) + z
        else:  # The edge and the broad face share the same longitudinal coordinate.
            u = 910 + y
            v = (1670 if second else 525) + z
            if axis == 2:
                v += np.sign(z) * (36 - x)
        uv.append(np.column_stack((u, v)) / 2048)
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(np.vstack(uv), np.float32)))


def shop_layer(out, base, plywood, cylinder, fps):
    """Compose shop lighting above the source, whose lights OVRTX disables."""
    from pxr import UsdGeom
    from litchisim.render.ovrtx.film import area_light, new_stage
    from demos.household.courier_bag.export_replay import _material
    from demos.household.courier_bag.props import box

    path = out / "shop.usda"
    stage = new_stage(path, fps=fps)
    stage.GetRootLayer().subLayerPaths = [str(base)]
    stage.GetPrimAtPath("/Environment/Shop").GetAttribute("inputs:intensity").Set(770.)
    stage.GetPrimAtPath("/Environment/Overhead").SetActive(False)
    joint = (0.5, 0.02, 0.31)
    area_light(stage, "/Shop/Window", (1.04, 0.78), (1.14, 0.58, 1.10), joint, 6150, (0.88, 0.94, 1))
    area_light(stage, "/Shop/Batten", (1.05, 0.20), (0.18, -0.22, 1.36), joint, 5900, (1, 0.88, 0.72))
    area_light(stage, "/Shop/Rake", (0.58, 0.118), (0.14, 0.28, 0.55), joint, 6100, (1, 0.96, 0.90))

    area_light(stage, "/Shop/BenchBounce", (0.84, 0.042), (1.16, 0.15, 0.195),
               joint, 13700, (0.96, 0.98, 1))
    area_light(stage, "/Shop/SideStrip", (0.79, 0.105), (0.19, -0.64, 0.35), joint, 6200, (0.90, 0.94, 1))

    # The bead curls under the seam. A narrow return off the loading shelf
    # reaches its underside even when the gripper shadows the overhead light.
    area_light(stage, "/Shop/ShelfBounce", (0.54, 0.005), (0.389, -0.10, 0.258),
               (0.5, -0.10, 0.31), 9900, (0.86, 0.95, 1))

    # A horizontal strip can reach the bead through the narrowing gap.
    # Keep its diffuse contribution small relative to the broad window.
    strip = area_light(stage, "/Shop/JointStrip", (0.48, 0.006), (0.389, -0.12, 0.311),
                       (0.50, -0.12, 0.311), 24200, (0.88, 0.94, 1))
    strip.CreateDiffuseAttr(0.22)

    paint = _material(stage, "MillPaint", (0.365, 0.40, 0.45), 0.78)
    recess = _material(stage, "ShadowGap", (0.106, 0.115, 0.116), 0.75)
    floor = _material(stage, "ShopFloor", (0.27, 0.245, 0.225), 0.82)
    rack = dict(plywood)
    rack["albedo"] = (plywood["albedo"][0], (0.58, 0.60, 0.64, 1), (0, 0, 0, 0))
    oak = _material(stage, "Rack", textures=rack)
    edge = _material(stage, "RackEdge", (0.30, 0.26, 0.22), 0.60)
    paper = _material(stage, "Paper", (0.49, 0.47, 0.40), 0.64)
    steel = _material(stage, "AngleIron", (0.28, 0.30, 0.32), 0.39, metallic=0.84)
    tin = _material(stage, "Tin", (0.68, 0.69, 0.66), 0.28, metallic=0.93)
    cans = [_material(stage, f"Enamel{i}", c, 0.36, metallic=0.16) for i, c in enumerate(
        [(0.33, 0.19, 0.125), (0.18, 0.26, 0.26), (0.415, 0.393, 0.34)])]
    box(stage, "/Shop/Floor", (-1, -1.35, -0.9), (3, 2.5, -0.86), floor)
    box(stage, "/Shop/Opposite", (3, -1.35, -0.86), (3.05, 2.5, 2.3), paint)
    box(stage, "/Shop/Return", (-1, 2.5, -0.86), (3, 2.55, 2.3), paint)

    # Local x points into the room. Each shelf rests on two steel angles
    # fastened to the rail. The shallow cabinet stops below the lowest shelf.
    for name, origin, yaw, lo, hi, start in (
        ("Rear", (-1, 0, 0), 0, -1.35, 2.5, -0.82),
        ("Side", (0, -1.35, 0), 90, -3.0, 1.0, -2.45),
    ):
        root = f"/Shop/{name}"
        wall = UsdGeom.Xform.Define(stage, root)
        wall.AddTranslateOp().Set(origin)
        wall.AddRotateZOp().Set(yaw)

        def block(label, low, high, mat):
            box(stage, f"{root}/{label}", low, high, mat, tile=0.65)

        block("Wall", (-0.05, lo, -0.86), (-0.009, hi, 2.3), recess)
        for i, y in enumerate(np.arange(lo, hi, 0.31)):
            block(f"Panel{i}", (-0.009, y, -0.86), (0, min(y+0.308, hi), 2.3), paint)
        block("Cabinet", (0, start, -0.86), (0.345, start+2.88, -0.15), recess)
        block("Counter", (0, start-0.01, -0.15), (0.39, start+2.89, -0.11), oak)
        for i in range(6):
            y = start + 0.48*i
            block(f"Door{i}", (0.345, y, -0.81), (0.365, y+0.476, -0.154), paint)
            block(f"Pull{i}", (0.365, y+0.14, -0.25), (0.39, y+0.33, -0.227), steel)
        for level, z in enumerate((0.105, 0.52)):
            block(f"Rail{level}", (0, start, z-0.138), (0.025, start+2.88, z-0.028), oak)
            block(f"Shelf{level}", (0, start, z-0.028), (0.21, start+2.88, z), oak)
            block(f"Lip{level}", (0.21, start, z-0.028), (0.216, start+2.88, z-0.004), edge)
            for i, offset in enumerate((0.1, 0.96, 1.84, 2.78)):
                y = start + offset
                block(f"Bracket{level}_{i}", (0.025, y, z-0.138), (0.034, y+0.032, z-0.037), steel)
                block(f"Seat{level}_{i}", (0.025, y, z-0.037), (0.195, y+0.032, z-0.028), steel)
            for i, offset in enumerate((0.31, 0.68, 1.15, 2.51)):
                peg = UsdGeom.Xform.Define(stage, f"{root}/Peg{level}_{i}")
                peg.AddTranslateOp().Set((0.025, start+offset, z-0.102))
                peg.AddRotateYOp().Set(90)
                cylinder(stage, f"{peg.GetPath()}/Pin", 0.008, 0.008, 0, 0.078, steel, n=16)
            for i, offset in enumerate((0.22, 0.39, 0.54, 1.52, 1.68, 2.58)):
                j = (i+level) % 3
                r, h = [(0.057, 0.135), (0.049, 0.109), (0.044, 0.152)][j]
                can = UsdGeom.Xform.Define(stage, f"{root}/Finish{level}_{i}")
                can.AddTranslateOp().Set((0.105+0.012*j, start+offset, z))
                cylinder(stage, f"{can.GetPath()}/Body", r, r, 0, h, cans[j], n=32)
                if j == 0:
                    cylinder(stage, f"{can.GetPath()}/Band", r+0.0005, r+0.0005, 0.033, 0.075, paper, n=32)
                cylinder(stage, f"{can.GetPath()}/Lid", r+0.003, r+0.003, h, h+0.006, tin, n=32)
            for i, length in enumerate((0.63, 0.52, 0.59, 0.365)):
                y = start + 1.81 + (i % 3)*0.028
                block(f"Cut{level}_{i}", (0.035, y, z+0.026*i),
                      (0.187-0.012*i, y+length, z+0.026*(i+1)), oak)
    stage.GetRootLayer().Save()
    return path
