"""Procedural kitchen scenery shared by the viewer and RGB-D renderers.

The work surface remains in its calibrated world frame. The room floor is
below it, so the furniture has normal kitchen proportions without moving any
robot, fruit, container, camera, or collision geometry.
"""

from __future__ import annotations

import numpy as np
import trimesh

from litchisim.engine.backend.newton_rigid import RigidVisualSpec


def kitchen_visuals(cfg: dict) -> list[RigidVisualSpec]:
    environment = cfg.get("indoor_environment", {}) or {}
    if not environment.get("enabled", False):
        return []

    colors = {
        "wall": (0.82, 0.79, 0.72),
        "wood": (0.38, 0.20, 0.09),
        "cabinet": (0.68, 0.70, 0.67),
        "metal": (0.28, 0.30, 0.31),
        "floor": (0.59, 0.56, 0.50),
        "tile": (0.91, 0.91, 0.86),
    }
    for name, default in colors.items():
        value = np.asarray(environment.get(f"{name}_color", default), dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all() or np.any((value < 0) | (value > 1)):
            raise ValueError(f"indoor_environment.{name}_color must be RGB values in [0, 1]")
        colors[name] = tuple(value)
    floor = float(environment.get("floor_z_m", -0.72))
    if not np.isfinite(floor) or floor >= -0.10:
        raise ValueError("indoor_environment.floor_z_m must be finite and below -0.10 m")
    # Kitchen heights are relative to the floor; the picking table stays fixed.
    counter_top = floor + 0.90
    ceiling = floor + 2.80
    white = (0.94, 0.95, 0.93)
    dark = (0.07, 0.09, 0.10)
    steel = (0.63, 0.67, 0.68)
    visuals = []

    def box_mesh(size, position):
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(position)
        return mesh

    def add(name, mesh, color):
        visuals.append(RigidVisualSpec(
            name=f"indoor/{name}", vertices=np.asarray(mesh.vertices, dtype=np.float32),
            indices=np.asarray(mesh.faces, dtype=np.int32), color=color,
        ))

    def box(name, size, position, color):
        add(name, box_mesh(size, position), color)

    def cylinder(name, start, end, radius, color):
        start, end = np.asarray(start), np.asarray(end)
        direction = end - start
        mesh = trimesh.creation.cylinder(radius=radius, height=np.linalg.norm(direction), sections=20)
        mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction))
        mesh.apply_translation((start + end) / 2)
        add(name, mesh, color)

    # A closed room surrounds the workspace and all calibrated camera poses.
    box("floor", (4.2, 4.0, 0.08), (0.35, 0.0, floor - 0.044), colors["floor"])
    box("ceiling", (4.2, 4.0, 0.08), (0.35, 0.0, ceiling + 0.04), white)
    box("back_wall", (4.36, 0.08, 2.8), (0.35, 2.04, floor + 1.4), colors["wall"])
    box("front_wall", (4.36, 0.08, 2.8), (0.35, -2.04, floor + 1.4), colors["wall"])
    box("left_wall", (0.08, 4.0, 2.8), (-1.79, 0.0, floor + 1.4), colors["wall"])
    box("right_wall", (0.08, 4.0, 2.8), (2.49, 0.0, floor + 1.4), colors["wall"])
    tiles = [[], []]
    for ix in range(7):
        for iy in range(8):
            tiles[(ix + iy) % 2].append(box_mesh(
                (0.596, 0.496, 0.004), (-1.45 + ix * 0.6, -1.75 + iy * 0.5, floor - 0.002),
            ))
    for shade, meshes in enumerate(tiles):
        color = tuple(min(1., value + 0.035 * shade) for value in colors["floor"])
        add(f"floor_tiles_{shade}", trimesh.util.concatenate(meshes), color)
    for side, y in (("back", 1.99), ("front", -1.99)):
        box(f"{side}_skirting", (4.2, 0.018, 0.09), (0.35, y, floor + 0.045), white)
    for side, x in (("left", -1.74), ("right", 2.44)):
        box(f"{side}_skirting", (0.018, 4.0, 0.09), (x, 0.0, floor + 0.045), white)

    # Rear cabinetry and a return along the left wall leave the work area clear.
    box("lower_cabinets", (3.04, 0.54, 0.80), (-0.10, 1.69, floor + 0.48), colors["cabinet"])
    box("cabinet_plinth", (3.00, 0.44, 0.08), (-0.10, 1.73, floor + 0.04), colors["metal"])
    box("countertop", (3.10, 0.62, 0.04), (-0.10, 1.67, counter_top - 0.02), colors["wood"])
    box("side_cabinets", (0.55, 1.85, 0.80), (-1.43, 0.46, floor + 0.48), colors["cabinet"])
    box("side_countertop", (0.61, 1.85, 0.04), (-1.43, 0.46, counter_top - 0.02), colors["wood"])
    for i in range(6):
        x = -1.36 + i * 0.505
        box(f"cabinet_door_{i}", (0.488, 0.025, 0.73), (x, 1.406, floor + 0.475), colors["cabinet"])
        box(f"cabinet_handle_{i}", (0.16, 0.025, 0.014), (x, 1.38, floor + 0.74), colors["metal"])
    for i in range(3):
        y = -0.15 + i * 0.60
        box(f"side_cabinet_door_{i}", (0.025, 0.58, 0.73), (-1.142, y, floor + 0.475), colors["cabinet"])
        box(f"side_cabinet_handle_{i}", (0.025, 0.16, 0.014), (-1.116, y, floor + 0.74), colors["metal"])

    box("backsplash", (3.10, 0.02, 0.61), (-0.10, 1.984, counter_top + 0.305), colors["metal"])
    backsplash = []
    for row in range(4):
        for column in range(20):
            backsplash.append(box_mesh(
                (0.151, 0.008, 0.146),
                (-1.5725 + column * 0.155, 1.969, counter_top + 0.078 + row * 0.15),
            ))
    add("backsplash_tiles", trimesh.util.concatenate(backsplash), colors["tile"])
    box("upper_cabinets", (1.80, 0.32, 0.64), (0.50, 1.82, counter_top + 1.00), white)
    for i in range(4):
        x = -0.175 + i * 0.45
        box(f"upper_door_{i}", (0.438, 0.022, 0.62), (x, 1.648, counter_top + 1.00), white)
        box(f"upper_handle_{i}", (0.012, 0.025, 0.14), (x + 0.17, 1.625, counter_top + 0.80), colors["metal"])
    for level in range(2):
        z = counter_top + 0.72 + level * 0.37
        box(f"open_shelf_{level}", (0.92, 0.29, 0.035), (-1.02, 1.83, z), colors["wood"])
        for i, color in enumerate((white, colors["cabinet"], colors["wood"])):
            x, y = -1.30 + i * 0.26, 1.82
            cylinder(f"shelf_jar_{level}_{i}", (x, y, z + 0.02), (x, y, z + 0.18), 0.055, color)
            cylinder(f"jar_lid_{level}_{i}", (x, y, z + 0.18), (x, y, z + 0.195), 0.058, colors["wood"])

    # A dark inset and raised stainless rim suggest a basin without a new asset.
    box("sink_basin", (0.48, 0.36, 0.008), (-0.80, 1.65, counter_top + 0.004), dark)
    for sign in (-1, 1):
        box(f"sink_side_{sign}", (0.018, 0.40, 0.012), (-0.80 + sign * 0.25, 1.65, counter_top + 0.006), steel)
        box(f"sink_edge_{sign}", (0.52, 0.018, 0.012), (-0.80, 1.65 + sign * 0.19, counter_top + 0.006), steel)
    cylinder("faucet_stem", (-0.80, 1.91, counter_top), (-0.80, 1.91, counter_top + 0.28), 0.014, steel)
    cylinder("faucet_spout", (-0.80, 1.91, counter_top + 0.28), (-0.80, 1.71, counter_top + 0.28), 0.014, steel)
    cylinder("faucet_tip", (-0.80, 1.71, counter_top + 0.28), (-0.80, 1.71, counter_top + 0.24), 0.014, steel)
    box("hob", (0.58, 0.46, 0.012), (0.75, 1.65, counter_top + 0.006), dark)
    for i, (x, y) in enumerate(((0.60, 1.53), (0.90, 1.53), (0.60, 1.77), (0.90, 1.77))):
        ring = trimesh.creation.annulus(r_min=0.061, r_max=0.066, height=0.004, sections=28)
        ring.apply_translation((x, y, counter_top + 0.014))
        add(f"hob_ring_{i}", ring, steel)
    box("oven_front", (0.44, 0.01, 0.50), (0.66, 1.388, floor + 0.43), dark)
    box("oven_glass", (0.36, 0.008, 0.29), (0.66, 1.38, floor + 0.40), (0.16, 0.20, 0.22))
    box("oven_handle", (0.32, 0.045, 0.022), (0.66, 1.35, floor + 0.62), steel)

    box("fridge", (0.68, 0.68, 1.90), (1.91, 1.62, floor + 0.95), white)
    for name, height, z in (("freezer", 0.48, floor + 0.27), ("door", 1.36, floor + 1.22)):
        box(f"fridge_{name}", (0.65, 0.025, height), (1.91, 1.267, z), white)
        box(f"fridge_{name}_handle", (0.022, 0.04, min(0.38, height - 0.1)), (1.67, 1.235, z), colors["metal"])

    # Window and door detail make side and reverse views read as an interior.
    box("window_frame", (0.03, 1.36, 1.02), (2.428, 0.05, floor + 1.65), white)
    box("window_glass", (0.008, 1.24, 0.90), (2.407, 0.05, floor + 1.65), (0.60, 0.78, 0.86))
    box("window_vertical", (0.02, 0.035, 0.90), (2.395, 0.05, floor + 1.65), white)
    box("window_horizontal", (0.02, 1.24, 0.035), (2.395, 0.05, floor + 1.65), white)
    box("window_sill", (0.12, 1.40, 0.035), (2.39, 0.05, floor + 1.13), colors["wood"])
    box("door_frame", (0.98, 0.04, 2.16), (-0.82, -1.97, floor + 1.08), white)
    box("door_panel", (0.86, 0.025, 2.08), (-0.82, -1.94, floor + 1.04), colors["wood"])
    box("door_handle", (0.13, 0.04, 0.02), (-0.52, -1.91, floor + 1.03), steel)
    for i, y in enumerate((-0.65, 0.85)):
        box(f"ceiling_light_{i}", (0.72, 0.32, 0.025), (0.35, y, ceiling - 0.015), white)
    if environment.get("stem_fixture", False):
        # The single-fruit preset locks the branch in world space. Show the
        # corresponding central saddle, leaving both manipulated ends clear.
        scene = cfg["scene"]
        x, y, z = (np.asarray(scene["tomato_position"]) +
                   np.asarray(scene["branch_collision_center_offset_m"]))
        floor_z = float(cfg["solver"]["ground_z"])
        box("fixture_foot", (.116, .119, .009), (x, y, floor_z + .0045), dark)
        for sign in (-1, 1):
            yp = y + sign * .032
            cylinder(f"saddle_post_{sign}", (x, yp, floor_z + .009),
                     (x, yp, z - .013), .0095, steel)
            box(f"saddle_{sign}", (.024, .014, .008), (x, yp, z - .009), dark)
            box(f"saddle_pad_{sign}", (.021, .012, .003), (x, yp, z - .0035), (.22, .39, .34))
            for side in (-1, 1):
                xp = x + side * .039
                cylinder(f"bolt_{sign}_{side}", (xp, yp, floor_z + .009),
                         (xp, yp, floor_z + .011), .0045, steel)
    return visuals
