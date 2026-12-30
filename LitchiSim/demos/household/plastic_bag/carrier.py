"""Flat rest metrics and mass lumping for the CUDA training carrier."""

from collections import defaultdict

import numpy as np

from .pattern import pattern

# One block per bag. The three fruit follow the sheet nodes in the state.
BLOCK = 256
FRUIT = ((-0.052, -0.010, 0.048, 0.032),
         (0.052, -0.010, 0.048, 0.033),
         (0.002, 0.022, 0.108, 0.032))


def rest_area(grid):
    e = grid["corners"][:, 1:] - grid["corners"][:, :1]
    return np.abs(np.linalg.det(e)).sum() * 0.5


def _bending(triangles, edges, n, cell):
    """Reference slope jumps on interior hinges, condensed into sparse rows."""
    opposite = defaultdict(list)
    for face in triangles:
        for a, b, c in (face, face[1:]+face[:1], face[2:]+face[:2]):
            opposite[min(a, b), max(a, b)].append(c)

    def length(i, j):
        return edges[min(i, j), max(i, j)][0]

    stiffness = np.zeros((n, n))
    for (a, b), other in opposite.items():
        if len(other) < 2:
            continue
        w = length(a, b)
        slope = np.zeros(n)
        distance = 0.
        for c in other:
            s = length(a, c)
            x = (s*s + w*w - length(b, c)**2) / (2*w)
            h = np.sqrt(s*s - x*x)
            distance += h/2
            slope[c] = 1/h
            slope[b] -= x/(w*h)
            slope[a] -= (1-x/w)/h
        # Native hinge energy is proportional to edge length * angle^2.
        # Scale for the coarser distance between slopes under unit curvature.
        fine_distance = cell if edges[a, b][2] else cell/np.sqrt(2.)
        ids = [a, b, *other]
        local = slope[ids]
        stiffness[np.ix_(ids, ids)] += (w*fine_distance/distance) * np.outer(local, local)
    rows = [np.flatnonzero(np.abs(row) > 1.e-6) for row in stiffness]
    bend = np.zeros((max(map(len, rows)), BLOCK, 2), np.float32)
    for i, indices in enumerate(rows):
        bend[:len(indices), i, 0] = indices
        bend[:len(indices), i, 1] = stiffness[i, indices]
    return bend


def carrier(cfg):
    """Integrate both diagonals of each rectangular membrane element.

    In a square of the native grid there are two axial springs (sharing
    perimeter edges) and one diagonal, alternating in sign. Match its
    small-strain energy per unit area, including engineering shear, using
    the coarse panel's actual aspect ratio. Free boundaries on the native
    grid contribute an additional half spring per exposed edge.
    """
    film, motion = cfg["film"], cfg["motion"]
    fine = pattern(film["cell_m"])
    area = rest_area(fine)
    # Redistribute the four rounded throat returns over the straps.
    width = (area - 0.240 * 0.128 - 2 * (0.240 + 0.128) * 0.216) / (4 * 0.128)
    x = np.r_[-0.120, -0.096, np.linspace(width - 0.120, 0.120 - width, 6), 0.096, 0.120]
    nx, ny, nz, reach = len(x) - 1, 4, 6, 4
    dy, dz, ds = 0.128 / ny, 0.216 / nz, 0.128 / reach
    points, uvw, triangles, pins = [], [], [], []
    ids, edges = {}, {}
    mass = defaultdict(float)
    density = film["areal_density_kg_m2"]

    def vertex(i, j, k):
        if k == nz + reach:
            j = 0
        key = i, j, k
        if key not in ids:
            ids[key] = len(points)
            u = max(0, k - nz) / reach
            a, b = x[i], (j * dy - 0.064) * (1 - u)
            c = dz * min(k, nz) + u * (np.sqrt(0.128**2 - 0.064**2) - 0.025)
            if k == nz + reach and i in (1, nx - 1):
                pins.append(len(points))
            # The flat rest chart is independent of these assembly creases.
            w = np.sin(np.pi * min(k, nz) / nz)
            b += w * (0.0018 * np.sin(113*a + 5*c) + 0.0011 * np.sin(182*a - 32*c))
            a += w * 0.0016 * np.sin(83*b + 18*c)
            points.append((a - motion["travel_m"]/2, b, c + 0.003))
            uvw.append(((x[i] + 0.12) / 0.24, j / ny, 1 + u*0.128/0.216 if u else k/nz))
        return ids[key]

    def link(i, j, length, weight, seam=False):
        key = min(i, j), max(i, j)
        if key not in edges:
            edges[key] = [length, 0., 0]
        item = edges[key]
        item[1] += weight
        item[2] += int(seam)

    def cell(a, b, c, d, w, h, flip):
        triangles.extend(((a, c, b), (a, d, c)) if flip else ((a, b, c), (a, c, d)))
        for p in a, b, c, d:
            mass[p] += density * w * h / 4
        kw, kh = (3*h/w - w/h)/4, (3*w/h - h/w)/4
        kd = (w/h + h/w)/4
        if min(kw, kh) <= 0:
            raise ValueError("unsupported carrier aspect ratio")
        link(a, b, w, kw, True)
        link(d, c, w, kw, True)
        link(a, d, h, kh, True)
        link(b, c, h, kh, True)
        link(a, c, np.hypot(w, h), kd)
        link(b, d, np.hypot(w, h), kd)

    for i, w in enumerate(np.diff(x)):
        for j in range(ny):
            cell(vertex(i,j,0), vertex(i+1,j,0), vertex(i+1,j+1,0), vertex(i,j+1,0), w, dy, True)
        for j in (0, ny):
            for k in range(nz + (reach if i < 2 or i >= nx-2 else 0)):
                cell(vertex(i,j,k), vertex(i+1,j,k), vertex(i+1,j,k+1), vertex(i,j,k+1),
                     w, ds if k >= nz else dz, bool(j))
    for i in (0, nx):
        for j in range(ny):
            for k in range(nz):
                cell(vertex(i,j,k), vertex(i,j+1,k), vertex(i,j+1,k+1), vertex(i,j,k+1),
                     dy, dz, not i)

    n = len(points)
    links = defaultdict(list)
    for (i, j), (length, weight, count) in edges.items():
        if count == 1:
            weight += 0.5 * film["cell_m"] / length
        links[i].append((j, length, weight))
        links[j].append((i, length, weight))
    degree = max(map(len, links.values()))
    if n + len(FRUIT) > BLOCK or len(pins) != 2 or degree > 8:
        raise ValueError("unsupported carrier grid")
    # Structure of arrays with contiguous CUDA lanes for each neighbor.
    adj = np.zeros((degree, BLOCK, 3), np.float32)
    for i, row in links.items():
        adj[:len(row), i, :] = row
    fruit = np.asarray(FRUIT).copy()
    fruit[:, 0] -= motion["travel_m"] / 2
    pos = np.zeros((BLOCK, 3), np.float32)
    pos[:n], pos[n:n+3] = points, fruit[:, :3]
    masses = np.zeros(BLOCK, np.float32)
    masses[:n] = [mass[i] for i in range(n)]
    masses[n:n+3] = cfg["produce"]["mass_kg"]
    bend = _bending(triangles, edges, n, film["cell_m"])
    return dict(count=n, positions=pos, mass=masses, adj=adj, bend=bend, pins=np.array(pins), area=area,
                triangles=np.asarray(triangles, np.int32), chart=np.array(uvw), radii=fruit[:, 3],
                pairs=np.array(list(edges)), lengths=np.array([v[0] for v in edges.values()]))
