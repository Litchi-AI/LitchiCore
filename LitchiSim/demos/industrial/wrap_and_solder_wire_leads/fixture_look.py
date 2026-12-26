"""The jig, the device, the terminal block and its posts at their simulated sizes and places.

Holes, printing, edge breaks and offcuts are drawn only.
"""
from __future__ import annotations

import numpy as np

from litchisim.render.ovrtx.solids import Part, grid_faces, rounded_box, tube

from . import surfaces
from .fixture import Fixture
from .shapes import Prop, facet_uv


def holed_sheet(lo, hi, holes, radius, tile, sections):
    """A flat rectangle with round holes: a square ring round each hole, rectangles elsewhere.

    Returns 2D points, triangles and the closed rim of each hole.
    """
    holes = np.asarray(holes)
    across, up = (np.unique(np.r_[lo[k], hi[k], holes[:, k] - tile, holes[:, k] + tile]) for k in (0, 1))
    blocks = []
    for a, b in zip(across, across[1:]):
        for c, d in zip(up, up[1:]):
            if (abs(holes - [(a + b) / 2, (c + d) / 2]).max(1) > tile - 1e-9).all():
                blocks.append((np.array([(a, c), (b, c), (a, d), (b, d)]), grid_faces(2, 2)))
    angle = np.linspace(0, 2 * np.pi, sections + 1)
    circle = np.c_[np.cos(angle), np.sin(angle)]
    square = circle / abs(circle).max(1, keepdims=True)
    blocks += [(np.r_[tile * square, radius * circle] + hole, grid_faces(2, sections + 1)) for hole in holes]
    start = np.cumsum([0] + [len(p) for p, _ in blocks[:-1]])
    return (np.concatenate([p for p, _ in blocks]), np.concatenate([f + k for (_, f), k in zip(blocks, start)]),
            [radius * circle + hole for hole in holes])


def drilled_slab(prop, lo, hi, holes):
    """A milled plate whose top has countersunk threaded holes at ``holes`` (x, y)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    edge, radius, depth, tile = 0.0006, 0.0024, 0.009, 0.12
    rim, down = 1.25 * radius, -0.25 * radius
    block = facet_uv(rounded_box(hi - lo, (lo + hi) / 2, edge))
    on_top = (block.v[block.f][..., 2] > hi[2] - 1e-9).all(1)
    prop.mesh(block._replace(f=block.f[~on_top]), "aluminium", tile)
    xy, faces, _ = holed_sheet(lo[:2] + edge, hi[:2] - edge, holes, rim, 2.2 * radius, 32)
    prop.mesh(Part(np.c_[xy, np.full(len(xy), hi[2])], faces, np.tile([0.0, 0.0, 1.0], (len(xy), 1)), xy), "aluminium", tile)
    thread = np.arange(1, 15)
    bore = (np.r_[down, down - thread * depth / 15, down - depth, down - depth],
            np.r_[radius, radius * (1 - 0.07 * (thread % 2)), radius, 0.0])
    for x, y in holes:
        prop.turned([0.0, down], [rim, radius], "aluminium", (x, y, hi[2]), sections=32)
        prop.turned(*bore, "bore", (x, y, hi[2]), sections=32)


def add_jig(stage, palette, cfg):
    jig, dev, block = Prop(stage, palette, "/World/Jig"), cfg["device"], cfg["terminal"]["block"]
    *feet, plate, rail = cfg["jig"]["parts"]
    for lo, hi in feet:
        jig.box(lo, hi, "aluminium", 0.0008)
    drilled_slab(jig, *plate, [(x, y) for x in (plate[0][0] + 0.015, plate[0][0] + 0.040, plate[1][0] - 0.020)
                               for y in np.arange(-0.150, 0.151, 0.025)])
    drilled_slab(jig, *rail, [(x, y) for x in np.arange(rail[0][0] + 0.015, rail[1][0], 0.025)
                              for y in np.arange(-0.1375, 0.14, 0.025)
                              if not (block[0][0] - 0.008 < x < block[1][0] + 0.008 and abs(y) < block[1][1] + 0.008)
                              and not (x > dev["plate_x"] - 0.008 and abs(y) < dev["y"][1] + 0.008)])
    for x in (0.455, 0.605):
        for y in (-0.1375, 0.1375):
            jig.rod((x, y, rail[1][2] + 0.002), 0.0044, 0.004, "black", edge=0.0005)


def add_device(stage, palette, cfg, hole_centres):
    """A printed front plate with three grommeted holes over a vented housing."""
    device, dev = Prop(stage, palette, "/World/Device"), cfg["device"]
    x, thickness, depth = (float(dev[k]) for k in ("plate_x", "plate_thickness", "body_depth"))
    (y0, y1), (z0, z1) = dev["y"], dev["z"]
    device.box((x + dev["body_gap"], y0, z0), (x + depth, y1, z1 - 0.006), "housing", 0.0015)
    for y in -0.052 + 0.008 * np.arange(14):
        device.box((x + depth - 0.0002, y, z0 + 0.030), (x + depth + 0.0001, y + 0.0035, z1 - 0.028), "black", 0.0001)

    def upright(x, yz):
        return np.c_[np.full(len(yz), x), yz]

    grommet = float(dev["grommet_tube"])
    ring = float(dev["hole_radius"]) + grommet
    sheet, faces, rims = holed_sheet((y0, z0), (y1, z1), [h[1:] for h in hole_centres], ring, 0.006, 40)
    names = [dict(red="+24 V", white="SENSE", black="0 V")[w["name"]] for w in cfg["wires"]]
    front = palette.mapped("device_front", lambda: surfaces.device_front((y0, y1), (z0, z1), hole_centres, names))
    device.mesh(Part(upright(x, sheet), faces[:, ::-1], np.tile([-1.0, 0.0, 0.0], (len(sheet), 1)),
                     (sheet - [y1, z0]) / [y0 - y1, z1 - z0]), front)
    device.mesh((upright(x + thickness, sheet), faces, None, None), "housing")
    border = np.array([[y0, z0], [y1, z0], [y1, z1], [y0, z1], [y0, z0]])
    for loop in (border, *rims):
        walls = np.r_[upright(x, loop), upright(x + thickness, loop)]
        device.mesh((walls, grid_faces(2, len(loop)), None, None), "housing")
    for y in (y0 + 0.0045, y1 - 0.0045):
        for z in (z0 + 0.0045, z1 - 0.0045):
            device.rod((x - 0.0006, y, z), 0.0023, 0.0012, "zinc", (-1, 0, 0), 0.0004)
            for half in ((1e-5, 0.00127, 0.00028), (1e-5, 0.00028, 0.00127)):                # the crossed drive
                device.box(np.subtract((x - 0.0012, y, z), half), np.add((x - 0.0012, y, z), half), "drive", 1e-5)
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.c_[0 * angle, np.cos(angle), np.sin(angle)]
    for hole in hole_centres:
        for offset, radius, thick in ((thickness / 2, ring, grommet), (-0.0002, ring + 0.0007, 0.0007),
                                      (thickness + 0.0002, ring + 0.0007, 0.0007)):
            device.mesh(tube(hole + [offset, 0, 0] + radius * circle, thick, 20, closed=True), "rubber")


def add_terminal(stage, palette, cfg, fixture):
    """The terminal block, its barrier ribs, its printed face and the turret posts."""
    terminal, term = Prop(stage, palette, "/World/Terminal"), cfg["terminal"]
    lo, hi = np.asarray(term["block"], float)
    terminal.box(lo, hi, "terminal", 0.00035, 0.022)
    for rib_lo, rib_hi in fixture.rib_boxes():
        terminal.box(rib_lo - [0, 0, 0.001], rib_hi, "terminal", 0.00025, 0.022)
    (y0, z0), (y1, z1) = lo[1:] + 0.0004, hi[1:] - 0.0004
    posts = sorted((p[1] for p in fixture.posts), reverse=True)
    front = palette.mapped("terminal_front", lambda: surfaces.terminal_front((y0, y1), (z0, z1), posts, "123"))
    corners = [[lo[0] - 2e-5, y, z] for z in (z0, z1) for y in (y1, y0)]             # a hair in front of the moulding
    terminal.mesh(Part(np.array(corners), grid_faces(2, 2), np.tile([-1.0, 0.0, 0.0], (4, 1)),
                       np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])), front)
    foot, top, edge = hi[2], float(term["post_top"]), 0.00012
    head, neck = top - float(term["head_height"]), float(term["post_radius"])
    rim = float(term["head_radius"])
    z = [foot, foot, foot + 0.0003, foot + 0.00035, head, head, head + edge, top - edge, top, top, top - 0.0001]
    r = [0.0, 0.00125, 0.00125, neck, neck, rim - edge, rim, rim, rim - edge, 0.35 * rim, 0.0]
    for x, y, _ in fixture.posts:
        terminal.turned(z, r, "tinned", (x, y, 0.0), sections=72)


def add_offcuts(stage, palette, top):
    """What a morning of stripping leads leaves on the jig: insulation ends and clipped strands."""
    offcuts, rng = Prop(stage, palette, "/World/Offcuts"), np.random.default_rng(3)
    for x, y, name in ((0.522, -0.083, "black"), (0.534, -0.094, "white"), (0.512, -0.099, "red"),
                       (0.497, 0.081, "red"), (0.518, 0.092, "black"), (0.452, -0.066, "white")):
        a, c = rng.uniform(0, np.pi), np.array([x, y, top + 0.0008])
        along = 0.0036 * np.array([np.cos(a), np.sin(a), 0.0])
        offcuts.cable([c - along, c, c + along], 0.0008, f"jacket_{name}", 20)
    for _ in range(9):
        c = np.array([rng.uniform(0.485, 0.545), rng.choice([-1, 1]) * rng.uniform(0.070, 0.108), top + 0.00014])
        a, length = rng.uniform(0, 2 * np.pi), rng.uniform(0.002, 0.005)
        t = np.linspace(-1, 1, 12)[:, None]
        along, bend = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
        offcuts.cable(c + length * (t * along + 0.3 * t * t * bend), 0.000127, "copper", 8)


def add_fixture(stage, palette, cfg):
    fixture = Fixture(cfg)
    add_jig(stage, palette, cfg)
    add_device(stage, palette, cfg, fixture.holes)
    add_terminal(stage, palette, cfg, fixture)
    add_offcuts(stage, palette, cfg["jig"]["parts"][-1][1][2])
