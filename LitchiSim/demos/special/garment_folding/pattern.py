"""Construct a two-panel, open-neck jersey with sewn shoulders and side seams."""

import numpy as np


def pattern(cell=0.0125, thickness=0.0024, *, long_sleeve=False, flat_uv=False):
    """Return rest positions, outward triangles, panel ids and 2-D cutting coordinates."""
    half_span = 0.625 if long_sleeve else 0.325
    pts, tri, panels, cut, boundary = [], [], [], [], {}
    for side in (0, 1):
        nodes, edges = {}, {}

        def index(i, j, nodes=nodes, side=side):
            if (i, j) not in nodes:
                x, y = cell * i, cell * j
                # Angle each sleeve toward the waist and taper its outer edge.
                if long_sleeve and abs(y) > 0.175:
                    t = (abs(y) - 0.175) / 0.450
                    cross = (x - 0.16875) * (1.0 - 0.48 * t)
                    angle = 1.18 * t * 3.2 / (1.0 + 2.2 * t)
                    curve = 1.0 - np.exp(-5.0 * t)
                    x = 0.16875 - 0.418 * t + 0.030 * curve + cross * np.cos(angle)
                    y = np.sign(y) * (
                        0.175 + 0.155 * t + 0.052 * curve + cross * np.sin(angle)
                    )
                elif not long_sleeve:
                    reach = max(0.0, (abs(y) - 0.175) / 0.15)
                    x += reach * (-0.032 - 0.17 * (x - 0.16))
                # Map the upper cells to a continuous round neckline on each panel.
                if abs(y) < 0.0875 and x > 0.0875:
                    scoop = (0.061 if side else 0.022) * np.sqrt(
                        max(0.0, 1.0 - (y / 0.0875) ** 2)
                    )
                    x -= scoop * ((x - 0.0875) / 0.1625)
                z = 0.0035 + side * thickness
                nodes[i, j] = len(pts)
                pts.append((x, y, z))
                cut.append((cell * i, cell * j) if flat_uv else (x, y))
            return nodes[i, j]

        for i in range(round(-0.25 / cell), round(0.25 / cell)):
            for j in range(round(-half_span / cell), round(half_span / cell)):
                x, y = cell * (i + 0.5), abs(cell * (j + 0.5))
                if y > 0.175 and x < 0.0875:
                    continue
                corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                a, b, c, d = [index(*p) for p in corners]
                pair = (
                    [(a, b, c), (c, d, a)]
                    if (i + j + side) % 2
                    else [(a, b, d), (b, c, d)]
                )
                tri.extend(pair if side else [face[::-1] for face in pair])
                panels.extend([side, side])
                for p, q in zip(corners, corners[1:] + corners[:1]):
                    if (q, p) in edges:
                        del edges[q, p]
                    else:
                        edges[p, q] = (nodes[p], nodes[q])
        if not side:
            boundary = edges
    for (p, q), (a, b) in boundary.items():
        if (p, q) not in edges:
            continue
        x = (p[0] + q[0]) * cell / 2
        y = abs(p[1] + q[1]) * cell / 2
        if (
            x < -0.25 + cell * 0.49
            or y > half_span - cell * 0.49
            or (x > 0.165 and y < 0.084)
        ):
            continue
        c, d = edges[p, q]
        tri.extend([(a, b, d), (a, d, c)])
        panels.extend([2, 2])
    return (
        np.asarray(pts),
        np.asarray(tri, np.int32),
        np.asarray(panels),
        np.asarray(cut),
    )


def sheet(x, y, z):
    """Alternating diagonals on a rectangular sheet in the work plane."""
    u, v = np.meshgrid(x, y, indexing="ij")
    xyz = np.c_[u.ravel(), v.ravel(), np.broadcast_to(z, u.shape).ravel()]
    ids = np.arange(len(xyz)).reshape(u.shape)
    a = ids[:-1, :-1].ravel()
    b, c, d = a + len(y), a + 1 + len(y), a + 1
    f = np.stack([a, b, c, d], axis=1)
    i, j = np.indices((len(x) - 1, len(y) - 1))
    f[(i + j).ravel() % 2 == 0] = f[(i + j).ravel() % 2 == 0][:, [1, 2, 3, 0]]
    return xyz, np.vstack([f[:, [0, 1, 2]], f[:, [2, 3, 0]]])


def card():
    return sheet(np.linspace(0.010, 0.195, 16), np.linspace(-0.093, 0.093, 16), 0.00865)
