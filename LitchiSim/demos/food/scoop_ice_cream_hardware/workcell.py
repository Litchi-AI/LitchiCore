"""Workcell geometry in the native replay frame, metres and Z up."""

import numpy as np
import trimesh

from demos.food.scoop_ice_cream.geometry import (
    cup_mesh,
    spoon_bowl_mesh,
)

from .geometry import handle_mesh, pan_mesh, ring_solid, rounded_outline


def moved(mesh, at):
    mesh.apply_translation(at)
    return mesh


def panel(width, depth, thickness, radius):
    bevel = min(thickness * 0.23, 0.0017)
    rings = []
    for inset, z in [(bevel, 0.0), (0.0, bevel), (0.0, thickness - bevel), (bevel, thickness)]:
        q = rounded_outline(width / 2 - inset, depth / 2 - inset, max(0.0001, radius - inset))
        rings.append(np.c_[q, np.full(len(q), z)])
    return ring_solid(rings)


def lathe(profile, sections=144):
    mesh = trimesh.creation.revolve(np.asarray(profile), sections=sections)
    mesh.fix_normals()
    return mesh


def tool_parts(cfg):
    s = cfg["spoon"]
    parts = [("bowl", spoon_bowl_mesh(s), "steel"), ("tang", handle_mesh(s), "steel")]
    if "fr3" in cfg:
        from .fr3 import adapter, print_mesh

        spec = cfg["fr3"]
        wrist, flange = adapter(spec)
        if spec["prints"]:
            collar = print_mesh(spec, 2).apply_transform(flange)
        else:
            # Show the wrist boss and the sleeve around the 31 mm bore.
            height = spec["bore_offset"] - 0.017
            boss = trimesh.creation.cylinder(radius=0.026, height=height)
            boss.apply_translation([0, 0, height / 2]).apply_transform(wrist)
            sleeve = trimesh.creation.annulus(r_min=0.0155, r_max=0.022, height=0.051)
            sleeve.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            sleeve.apply_translation(spec["bore_center"])
            collar = trimesh.util.concatenate([boss, sleeve])
        parts.append(("adapter", collar, "rubber"))
    return parts


def board_mesh(cfg):
    b = cfg["board"]
    return panel(*b["size"], b["corner"]).apply_translation(b["position"])


def static_parts(cfg):
    out = []

    def add(n, m, mat, at):
        out.append((n, moved(m, at), mat))

    if "fr3" in cfg:
        add("table_slot_recess", panel(0.805, 1.46, 0.049, 0.009), "charcoal", (0.214, 0, -0.063))
        for i in range(36):
            add(
                f"aluminium_slat_{i}",
                panel(0.805, 0.038, 0.037, 0.0017),
                "alum" + str(i % 3),
                (0.214, 0.04 * i - 0.70, -0.037),
            )
        add("table_edge", panel(0.014, 1.442, 0.052, 0.003), "metal_base", (0.621, 0, -0.055))
        add("backdrop", trimesh.creation.box((0.04, 3.65, 2.55)), "wall", (-0.319, -0.217, 0.067))
        add("floor", trimesh.creation.box((6, 6, 0.05)), "wall", (0, 0, -0.791))
    else:
        add("table_slot_recess", trimesh.creation.box((1.36, 1.25, 0.025)), "charcoal", (0.47, 0, -0.021))
        for i, y in enumerate(np.arange(-0.62, 0.63, 0.049)):
            add(
                "aluminium_slat_" + str(i),
                panel(1.34, 0.045, 0.012, 0.003),
                "alum" + str(i % 3),
                (0.47, y, -0.012),
            )
    pan = cfg["pan"]
    cup = cfg["receiving_cup"]
    if "board" in cfg:
        out.append(("wooden_insert", board_mesh(cfg), "wood"))
    else:
        add("wooden_insert", panel(0.212, 0.365, 0.022, 0.015), "wood", (0.48, 0.064, 0.0))
    add("stainless_pan", pan_mesh(pan), "pan", pan["position"])
    paper = "kraft" if "fr3" in cfg else "ivory"
    add("serving_cup", cup_mesh(cup), paper, cup["position"])
    r = cup["top_radius"]
    h = cup["height"]
    ring = np.linspace(0, 2 * np.pi, 19)
    add(
        "cup_lip",
        lathe([(r - 0.00025 + 0.0012 * np.cos(t), h + 0.0012 * np.sin(t)) for t in ring]),
        paper,
        cup["position"],
    )
    if "fr3" in cfg:
        return out  # The carrier and jaws are part of the mounted robot.
    # Keep each jaw pad tangent to the tapered cup over its full height.
    x, y, z = cup["position"]
    pad_base = 0.022
    thickness = 0.010
    slope = (r - cup["bottom_radius"]) / h
    for j, side in enumerate((-1, 1)):
        pad = panel(thickness, 0.039, 0.021, 0.004)
        radius = cup["bottom_radius"] + slope * (pad_base + pad.vertices[:, 2])
        pad.vertices[:, 0] += side * (radius + thickness / 2)
        add(f"cup_pad_{j}", pad, "rubber", (x, y + 0.005, z + pad_base))
    # Bolt heads and the dual-arm mounting plate at the side of the slotted bench.
    add("mount_plate", panel(0.18, 0.47, 0.011, 0.007), "metal_base", (0.785, 0.02, 0.0))
    for i, yy in enumerate((-0.18, -0.04, 0.09, 0.21)):
        add(
            "plate_bolt_" + str(i),
            trimesh.creation.cylinder(radius=0.0038, height=0.0014, sections=16),
            "charcoal",
            (0.706, yy, 0.0116),
        )
    return out


LOOKS = {
    "steel": ((0.82, 0.83, 0.84), 0.17, 0.97),
    "pan": ((0.77, 0.79, 0.80), 0.235, 0.90),
    "charcoal": ((0.10, 0.105, 0.11), 0.41, 0.12),
    "alum0": ((0.68, 0.70, 0.71), 0.31, 0.72),
    "alum1": ((0.71, 0.72, 0.72), 0.32, 0.73),
    "alum2": ((0.66, 0.68, 0.69), 0.29, 0.73),
    "metal_base": ((0.60, 0.63, 0.65), 0.36, 0.74),
    "wall": ((0.735, 0.75, 0.74), 0.65, 0.0),
    "kraft": ((0.86, 0.77, 0.56), 0.58, 0.0),
    "wood": ((0.50, 0.352, 0.24), 0.55, 0.0),
    "ivory": ((0.96, 0.932, 0.85), 0.53, 0.0),
    "rubber": ((0.14, 0.15, 0.155), 0.55, 0.0),
    "vanilla": ((0.975, 0.928, 0.811), 0.43, 0.0),
    "robot_light": ((0.83, 0.845, 0.86), 0.35, 0.18),
    "robot_dark": ((0.17, 0.18, 0.19), 0.40, 0.13),
}


def robot_finish(name, color):
    return "robot_dark" if "finger" in name or np.mean(color) <= 0.38 else "robot_light"
