"""Small tools and thread storage around the existing display and worktop."""

import numpy as np
import trimesh as tm

from demos.food.ice_scooping.visual import block
from demos.food.lime_slicing.bar import BLACK, STEEL

from ._surfaces import bind, box_uv

BRASS = (0.54, 0.32, 0.108)
PAPER = (0.68, 0.585, 0.445)
SLATE = (0.034, 0.090, 0.098)
LINEN = (0.319, 0.282, 0.222)
SPINES = (SLATE, LINEN, (0.40, 0.184, 0.09), (0.115, 0.148, 0.163), PAPER)


def _shelf(bar):
    # Both rails and the dividers touch the plaster at y = 0.755.
    root = "/World/Shelf"
    for x in np.arange(-0.80, 0.81, 0.16):
        block(bar, root, [x, 0.751, -0.15], [0.012, 0.008, 1.076], 0.001,
              (0.27, 0.33, 0.315), "satin")
    for x in (-0.407, 0.407):
        block(bar, root, [x, 0.750, 0.327], [0.026, 0.010, 0.122], 0.002, SLATE, "steel")
        block(bar, root, [x, 0.680, 0.383], [0.026, 0.130, 0.010], 0.002, SLATE, "steel")
        for z in (0.283, 0.359):
            bar.cylinder([x, 0.744, z], 0.0035, 0.002, BRASS, "steel", root, axis=1)
    for z in (0.397, 0.557):
        rail = block(bar, root, [0, 0.68, z], [1.72, 0.15, 0.018], 0.002, LINEN)
        bind(bar, rail, "ash", box_uv(rail) / [1.45, 0.68], corners=True)
    for i in range(9):
        x = 0.212 * (i - 4)
        block(bar, root, [x, 0.68, 0.477], [0.016, 0.15, 0.142], 0.001, LINEN)
        if i == 8:
            break
        for j in range(4):
            pos = x + 0.0355 + 0.047 * j
            tint = SPINES[(2 * i + j // 3) % len(SPINES)]
            h = 0.065 + 0.017 * ((i + j // 2) % 4)
            y = 0.65 + 0.004 * np.cos(3 * i + j)
            bar.cylinder([pos, y, 0.406 + h / 2], 0.021, h, tint, "vinyl", root)
            bar.cylinder([pos, y, 0.406 + h + 0.004], 0.008, 0.008, PAPER, "satin", root)
            bar.cylinder([pos, y, 0.422], 0.0214, 0.015, PAPER, "satin", root)


def _desk_tools(bar):
    root = "/World/Needles"
    piece = block(bar, root, [0.336, -0.118, 0.002], [0.149, 0.206, 0.004], 0.0018, LINEN)
    bind(bar, piece, "knit4", box_uv(piece) / [0.059, 0.073], corners=True)
    for x, y, angle in [(0.226, -0.138, 0.075), (0.245, -0.114, 0.028)]:
        # Double points on the desk, each tangent to z = 0 along the shaft.
        r = 0.0034
        shaft = tm.creation.revolve(
            np.array([(0, -0.138), (r, -0.116), (r, 0.116), (0, 0.138)]), sections=32
        )
        u, v, w = np.asarray(shaft.vertices).T
        sa, ca = np.sin(angle), np.cos(angle)
        verts = np.c_[x + w * sa + u * ca, y + w * ca - u * sa, r - v]
        needle = bar.mesh(verts, shaft.faces, PAPER, "satin", root, True)
        bind(bar, needle, "ash", np.c_[w, u] / 0.35 + x, corners=False)


def workroom(bar):
    _shelf(bar)
    _desk_tools(bar)
    root = "/World/Bar"
    # Existing steel stand and display envelope.
    block(bar, root, [0, 0.492, 0.005], [0.196, 0.123, 0.010], 0.004, BLACK)
    block(bar, root, [0, 0.548, 0.059], [0.040, 0.024, 0.111], 0.006, STEEL, "steel")
    block(bar, root, [0, 0.564, 0.215], [0.520, 0.02, 0.288], 0.009, BLACK, "satin")
    screen = block(bar, root, [0, 0.553, 0.217], [0.507, 0.002, 0.270], 0.0008, BLACK)
    uv = (box_uv(screen, (0, 2)) - [0, 0.217]) / [0.507, 0.270] + 0.5
    bind(bar, screen, "chart", uv, corners=True)
    block(bar, root, [0.235, 0.553, 0.076], [0.008, 0.002, 0.0015], 0.0004, SLATE)
    for x in (-0.023, 0.023):
        block(bar, root, [x, 0.550, 0.046], [0.004, 0.015, 0.07], 0.001, BLACK)

    # Sample ledgers with recessed paper edges and small foil rules.
    for s in (-1, 1):
        for k, h in enumerate([0.15, 0.167, 0.116, 0.183, 0.172]):
            x = s * (0.291 + k * 0.032)
            col = SPINES[(k + s) % len(SPINES)]
            block(bar, root, [x, 0.512, h / 2], [0.031, 0.085, h], 0.002, col, "vinyl")
            block(bar, root, [x, 0.511, h], [0.026, 0.077, 0.0006], 0.0002, PAPER)
            for z in (0.017, 0.020, h - 0.023):
                bar.box([x, 0.4693, z], [0.024, 0.0004, 0.001], BRASS, "steel")
            block(bar, root, [x, 0.4692, h - 0.049], [0.018, 0.0006, 0.026], 0.0002, LINEN)

    for x, y, h, col in [
        (-0.324, 0.359, 0.084, SPINES[2]),
        (-0.252, 0.388, 0.062, LINEN),
        (0.282, 0.379, 0.081, SLATE),
        (0.345, 0.345, 0.05, SPINES[3]),
    ]:
        for dz in (0.003, h + 0.003):
            cap = bar.cylinder([x, y, dz], 0.03, 0.006, LINEN, "satin")
            bind(bar, cap, "ash", box_uv(cap) / 0.31, corners=True)
        bar.cylinder([x, y, h + 0.0064], 0.012, 0.0008, PAPER, "vinyl")
        bar.cylinder([x, y, h + 0.0073], 0.0058, 0.001, BLACK, "rubber")
        for j in range(21):
            step = (h - 0.006) / 21
            bar.cylinder(
                [x, y, 0.006 + (j + 0.5) * step],
                0.026 + 0.00045 * np.cos(j * 2),
                step, col, "vinyl",
            )

    for j in range(4):
        block(bar, root, [-0.257, 0.255, 0.001 + j * 0.002], [0.126, 0.139, 0.002], 0.0008, PAPER)
    for k in range(4):
        y = 0.297 - 0.028 * k
        card = block(bar, root, [-0.257, y, 0.0089], [0.076, 0.017, 0.0018], 0.0006, LINEN)
        bind(bar, card, f"knit{k}", box_uv(card) / 0.043, corners=True)
        bar.cylinder([-0.307, y, 0.0083], 0.002, 0.0006, BRASS, "steel")
        for j, width in enumerate([0.010, 0.006, 0.008]):
            bar.box([-0.211 + width / 2, y + 0.003 * (1 - j), 0.00805],
                    [width, 0.0007, 0.0001], SLATE, "vinyl")
