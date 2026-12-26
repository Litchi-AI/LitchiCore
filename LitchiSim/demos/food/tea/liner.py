"""One-piece cotton strainer with a turned hem, sized for the source stockpot."""

import numpy as np
from scipy.spatial import Delaunay


def center_rig(scene):
    """Keep interpolated fittings close to the hand, even with remote CAD pivots.

    Each transform now interpolates at its own mesh centroid. At every source
    key the rigid geometry is unchanged. Do this before building SDFs and
    collecting the finger targets, so renderer and physics share the pivot.
    """
    for name, obj in scene.objects.items():
        if name in ("模拟", "Bag", "平面.020") or obj["controller"] < 8:
            continue
        vertices = scene.mesh(name)[0]
        offset = vertices.astype(float).mean(0)
        i = obj["controller"]
        track = scene.arrays["transforms"][:, i]
        track[:, :3, 3] += scene._rotations[i](scene.times).apply(offset)
        vertices -= offset


def liner(scene, top, scale):
    # At quarter scale the rolled pot edge spans 114 to 118.3 mm radius.
    # The bag is already threaded into the pot, with one side still held up.
    count = 96
    angle = 2 * np.pi * np.arange(count) / count
    angle -= 0.53 * (angle - 0.972) * np.exp(-(((angle - 0.972) / 0.21) ** 2))
    xy = np.column_stack((np.cos(angle), np.sin(angle)))
    # Rounded reliefs clear the two side handles, beginning 20 mm below the rim.
    drop = 0.012 + 0.046 * np.clip((abs(xy[:, 1]) - 0.35) / 0.36, 0, 1)
    lift = np.exp(-(((angle - 0.972) / 0.195) ** 2))
    flute = np.sin(13 * angle + 0.4) + 0.57 * np.sin(19 * angle + 1.7) + 0.28 * np.cos(7 * angle)
    panels = []

    def ring(r, z):
        panels.append(
            np.column_stack(
                (xy * np.broadcast_to(r, (count,))[:, None], np.broadcast_to(z, (count,)))
            )
        )

    # Keep a fine angular spacing at the lip and a regular floor triangulation.
    ring(0.082, -0.207)
    ring(0.091, -0.202)
    for u in np.linspace(0, 1, 24):
        ring(
            0.097 + 0.010 * u + 0.0022 * flute - 0.019 * lift * u**5,
            -0.194 + 0.191 * u + 0.029 * lift * u**5,
        )
    ring(0.109 + 0.001 * flute - 0.025 * lift, 0.006 + 0.031 * lift)
    grip_ring = len(panels) - 1
    ring(0.115 - 0.022 * lift, 0.008 + 0.026 * lift)
    ring(0.121 - 0.010 * lift, 0.007 + 0.017 * lift)
    ring(0.124 + 0.001 * flute, 0.003 + 0.008 * lift)
    lip = len(panels) - 1
    for u in np.linspace(0.2, 1, 5):
        ring(
            0.124 + 0.004 * u + (0.001 + 0.003 * u) * flute,
            0.003 - u * drop + 0.008 * lift * (1 - u),
        )

    cloth = np.concatenate(panels)
    j = np.arange(len(cloth) - count)
    k = j - j % count + (j + 1) % count
    wall = np.concatenate(
        [np.column_stack((j, j + count, k)), np.column_stack((k, j + count, k + count))]
    )
    grid = np.mgrid[-9:10, -9:10].reshape(2, -1).T * 0.0083
    grid = grid[np.linalg.norm(grid, axis=1) < 0.075]
    floor = np.column_stack((grid, np.full(len(grid), -0.207)))
    index = np.r_[0:count, len(cloth) : len(cloth) + len(floor)]
    points = np.vstack((cloth, floor))
    bottom = index[Delaunay(points[index, :2]).simplices]
    faces = np.vstack((wall, bottom)).astype(np.int32)
    cuff = np.arange(grip_ring * count, (grip_ring + 1) * count, dtype=np.int32)
    uv = np.column_stack(
        (
            np.tile(np.arange(count) / count, len(panels)),
            np.repeat(np.linspace(0, 0.58, len(panels)), count),
        )
    )
    wall_uv = uv[wall]
    seam = np.ptp(wall_uv[:, :, 0], axis=1) > 0.5
    wall_uv[seam, :, 0] += wall_uv[seam, :, 0] < 0.5
    tex = np.vstack((wall_uv, points[bottom, :2] * 1.6 + 0.5))
    return (
        (points * scale + top).astype(np.float32),
        faces,
        cuff,
        tex.astype(np.float32),
        lip * count,
        count,
    )


def cotton_albedo():
    """Unbleached cotton in panel coordinates, with two stitched selvedge lines."""
    rows, cols = 1024, 2048
    y, x = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(52)
    warp = np.cos(x * np.pi / 2)
    weft = np.cos(y * np.pi / 2)
    thread = (warp + weft) * 4.5 + rng.normal(0, 3.0, (rows, cols))
    thread += rng.normal(0, 2.0, (1, cols)) + rng.normal(0, 2.0, (rows, 1))
    tone = np.empty((rows, cols, 3), dtype=np.float32)
    tone[:] = (221, 206, 174)
    # The selvage is the final ring at v=.58. Lower values point up the cuff.
    edge = (1 - 0.58) * rows
    tone[(y > edge + 2) & (y < edge + 7)] = (173, 146, 100)
    tone[(y > edge + 10) & (y < edge + 19)] = (42, 100, 103)
    tone[(y > edge + 22) & (y < edge + 26)] = (66, 112, 110)
    tone[(abs(y - edge - 30) < 1.3) & (x % 12 < 8)] = (148, 121, 78)
    return np.clip(tone + thread[..., None], 0, 255).astype(np.uint8)


def register_liner(task, frontend):
    from litchisim.assets.portable_scene import surface_normals

    tex = cotton_albedo()
    v = task.faces.ravel()
    frontend.add_deformable_mesh(
        "cotton_filter",
        task.rest[v],
        np.arange(len(v)).reshape(-1, 3),
        color=(0.93, 0.85, 0.7),
        solid=False,
        texcoords=task.tex.reshape(-1, 2),
        albedo_texture=tex,
        normals=surface_normals(task.rest, task.faces)[v],
    )
    frontend.set_source_metadata("cotton_filter", {"pbr": {"roughness": 0.92}})
