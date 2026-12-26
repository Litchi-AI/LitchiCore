"""The house front (lapped siding, door, window, steps, lantern, fittings) and the houses far behind it.

Coordinates as in ``build_set.py``: ``u`` towards the camera from the wall, ``v`` to the left of the
shovel (right in the picture), z up. The wall stands at ``HOUSE_U``.
"""
from __future__ import annotations

import numpy as np

from parts import box, fbm, flat, grid, hull, noise, smooth, tube

HOUSE_U, HOUSE_V = -4.3, (-1.75, 13.0)   # front wall, its ends (left and right in the picture)
DOOR_V, WINDOW_V = (1.45, 2.36), (3.35, 4.45)
SILL = 0.45                             # door threshold above the paving
BOARD = 0.115                           # exposed height of one lap


def build_house(site):
    _walls(site)
    _window(site)
    _door(site)
    _steps(site)
    _fittings(site)


def _walls(site):
    u0, (v0, v1) = HOUSE_U, HOUSE_V
    rng = np.random.default_rng(8)
    openings = [(DOOR_V[0] - 0.12, DOOR_V[1] + 0.12, 0.0, SILL + 2.18), (WINDOW_V[0] - 0.11, WINDOW_V[1] + 0.11, 0.98, 2.38)]
    boards = []
    for k in range(3, 26):
        z0, z1 = k * BOARD, (k + 1) * BOARD
        rows = [(v0, v1)]
        for left, right, bottom, top in openings:
            if z1 > bottom and z0 < top:
                rows = [s for x, y in rows for s in ((x, min(y, left)), (max(x, right), y)) if s[1] - s[0] > 0.02]
        for v, stop in rows:
            while v < stop - 1e-6:
                end = min(stop, v + rng.uniform(2.2, 3.7))
                end = stop if stop - end < 0.35 else end
                boards.append(box((u0 - 0.02, v + 0.0007, z0 + 0.001),
                                  (u0 + 0.013 + rng.normal(0, 0.0007), end - 0.0007, z1 + 0.012), 0.0015, shear=-0.010))
                v = end
    site.mesh("Siding", boards, "siding")
    site.mesh("SideWall", [box((u0 - 8.0, v0 + 0.02, 0.0), (u0 - 0.65, v1, 2.95), 0.01),
                           box((u0 - 0.66, v0 + 0.02, 0.0), (u0 - 0.02, v0 + 0.05, 2.95), 0.005)], "siding_side")
    site.mesh("WallTrim", [
        box((u0 - 0.10, v0 - 0.012, 0.33), (u0 + 0.026, v0 + 0.095, 2.95), 0.003),         # corner board
        box((u0 - 0.02, v0, 0.315), (u0 + 0.030, v1, 0.347), 0.003),                       # water table
        box((u0 - 0.70, v0 - 0.3, 2.72), (u0 + 0.45, v1, 2.75), 0.003),                    # soffit
        box((u0 + 0.43, v0 - 0.3, 2.70), (u0 + 0.46, v1, 2.90), 0.003)], "trim")           # fascia
    site.mesh("Foundation", [box((u0 - 0.03, v0 + 0.01, -0.1), (u0 - 0.004, v1, 0.345), 0.004)], "concrete")


def _window(site):
    u0, (w0, w1) = HOUSE_U, WINDOW_V
    trim = [box((u0 - 0.06, a, 1.05), (u0 + 0.028, b, 2.30), 0.003) for a, b in ((w0 - 0.10, w0), (w1, w1 + 0.10))]
    trim.append(box((u0 - 0.06, w0 - 0.12, 2.30), (u0 + 0.038, w1 + 0.12, 2.40), 0.004))
    trim.append(box((u0 - 0.06, w0 - 0.13, 1.00), (u0 + 0.060, w1 + 0.13, 1.05), 0.005))
    mid = 0.5 * (w0 + w1)
    for z0, z1, u in ((1.05, 1.68, u0), (1.66, 2.30, u0 - 0.02)):      # the two sashes
        for a, b, c, e in ((w0, w0 + 0.045, z0, z1), (w1 - 0.045, w1, z0, z1), (w0, w1, z0, z0 + 0.05),
                           (w0, w1, z1 - 0.045, z1), (mid - 0.011, mid + 0.011, z0, z1)):
            trim.append(box((u - 0.065, a, c), (u - 0.030, b, e), 0.002))
    site.mesh("WindowTrim", trim, "trim")
    site.mesh("WindowPane", [box((u0 - 0.052, w0, 1.05), (u0 - 0.048, w1, 2.30), 0.0005)], "pane")
    site.mesh("Room", [box((u0 - 0.60, w0 - 0.3, 0.9), (u0 - 0.58, w1 + 0.3, 2.5), 0.001)], "room")
    for side, (a, b) in enumerate(((w0, w0 + 0.33), (w1 - 0.30, w1))):      # two gathered curtains
        V, Z = np.meshgrid(np.linspace(a, b, 70), np.linspace(1.0, 2.32, 12), indexing="ij")
        U = u0 - 0.15 + 0.018 * np.sin((V - a) * 95 + 2.0 * np.sin(Z * 1.5)) + 0.004 * noise(V * 40, Z * 3, 0, 31)
        p, f, n = grid(V, Z, U)
        site.mesh(f"Curtain{side}", [(p[:, [2, 0, 1]], f, n[:, [2, 0, 1]])], "curtain")


def _door(site):
    u0, (d0, d1), s = HOUSE_U, DOOR_V, SILL
    mid = 0.5 * (d0 + d1)
    trim = [box((u0 - 0.06, a, s), (u0 + 0.030, b, s + 2.09), 0.003) for a, b in ((d0 - 0.11, d0), (d1, d1 + 0.11))]
    trim.append(box((u0 - 0.06, d0 - 0.135, s + 2.09), (u0 + 0.042, d1 + 0.135, s + 2.20), 0.004))
    site.mesh("DoorTrim", trim, "trim")
    # stiles and rails around two raised panels and a light
    door = [box((u0 - 0.055, d0 + 0.004, s + 0.015), (u0 - 0.040, d1 - 0.004, s + 2.08), 0.002)]
    for a, b, c, e in ((d0 + 0.004, d0 + 0.13, 0.015, 2.08), (d1 - 0.13, d1 - 0.004, 0.015, 2.08), (d0, d1, 0.015, 0.24),
                       (d0, d1, 0.78, 0.94), (d0, d1, 1.14, 1.28), (d0, d1, 1.92, 2.08), (mid - 0.055, mid + 0.055, 0.24, 0.80)):
        door.append(box((u0 - 0.045, a, s + c), (u0 - 0.018, b, s + e), 0.004))
    for a, b in ((d0 + 0.16, mid - 0.085), (mid + 0.085, d1 - 0.16)):
        door.append(box((u0 - 0.045, a, s + 0.275), (u0 - 0.026, b, s + 0.745), 0.012))
    site.mesh("Door", door, "door")
    site.mesh("DoorLight", [box((u0 - 0.034, d0 + 0.13, s + 1.28), (u0 - 0.030, d1 - 0.13, s + 1.92), 0.0005)], "pane")
    bars = [box((u0 - 0.036, d0 + 0.12, z - 0.009), (u0 - 0.020, d1 - 0.12, z + 0.009), 0.003)
            for z in (s + 1.28 + 0.64 / 3, s + 1.28 + 1.28 / 3)]
    bars.append(box((u0 - 0.036, mid - 0.009, s + 1.27), (u0 - 0.020, mid + 0.009, s + 1.93), 0.003))
    site.mesh("DoorBars", bars, "door")
    u, v, z = u0 - 0.018, d0 + 0.075, s + 1.0
    site.mesh("DoorMetal", [
        tube([(u, v, z), (u + 0.012, v, z)], 0.030, 20), tube([(u, v, z), (u + 0.055, v, z)], 0.010, 12),       # lever handle
        tube([(u + 0.048, v, z), (u + 0.052, v + 0.11, z - 0.004)], [0.010, 0.008], 12),
        tube([(u, v, z + 0.14), (u + 0.014, v, z + 0.14)], 0.026, 20),                                          # deadbolt
        box((u0 - 0.06, d0, s - 0.005), (u0 + 0.05, d1, s + 0.016), 0.003)], "metal")                           # threshold


def _steps(site):
    u0, (d0, d1) = HOUSE_U, DOOR_V
    a, b = d0 - 0.42, d1 + 0.42
    site.mesh("Steps", [box((u0, a, 0.0), (u0 + 1.15, b, 0.435), 0.008), box((u0 + 1.14, a, 0.0), (u0 + 1.46, b, 0.290), 0.008),
                        box((u0 + 1.45, a, 0.0), (u0 + 1.77, b, 0.145), 0.008)], "concrete")
    site.mesh("Doormat", [box((u0 + 0.10, d0 + 0.08, 0.434), (u0 + 0.56, d1 - 0.08, 0.448), 0.004)], "rubber")

    def trodden(U, V):
        """Trodden down the middle, deeper along the sides."""
        x = U - u0
        z0, nosing = (np.where(x < 1.15, p, np.where(x < 1.46, q, r)) for p, q, r in ((0.435, 0.290, 0.145), (1.15, 1.46, 1.77)))
        edge = np.abs(V - 0.5 * (a + b) - 0.06 * noise(U * 3.0, 2.0, seed=41)) - 0.36 - 0.07 * noise(U * 5.0, V * 3.0, 2.0, 42)
        t = 0.055 * smooth(0.0, 0.14, edge) * (1 + 0.30 * noise(U * 6.0, V * 6.0, 1.0, 43))
        t = t + 0.022 * np.clip(fbm(U * 7.0, V * 7.0, 3.0, 44, 4) + 0.12, 0, 1)
        t = t * smooth(0.0, 0.030, nosing - x) * smooth(0.0, 0.02, np.minimum(V - a, b - V))
        return np.where(t > 0.004, z0 + t, z0 - 0.02), np.full_like(U, 0.5), t > 0.004
    site.snow_field("StepSnow", (u0, u0 + 1.77), (a, b), 0.01, trodden)


def _fittings(site):
    u0 = HOUSE_U
    u, v, z = u0 + 0.03, 0.92, 1.92             # wall lantern between the corner and the door
    c = u + 0.12
    iron = [box((u - 0.015, v - 0.055, z - 0.02), (u + 0.005, v + 0.055, z + 0.20), 0.004),
            tube([(u, v, z + 0.14), (u + 0.06, v, z + 0.20), (u + 0.12, v, z + 0.17)], 0.009, 8)]
    iron += [tube([(c + a * 0.048, v + b * 0.048, z - 0.10), (c + a * 0.062, v + b * 0.062, z + 0.10)], 0.0055, 6)
             for a in (-1, 1) for b in (-1, 1)]
    iron.append(box((c - 0.06, v - 0.06, z - 0.115), (c + 0.06, v + 0.06, z - 0.10), 0.003))
    iron.append(tube([(c, v, z + 0.10), (c, v, z + 0.17)], [0.095, 0.02], 4))
    site.mesh("Lantern", iron, "iron")
    site.mesh("Lamp", [tube([(c, v, z - 0.09), (c, v, z + 0.09)], 0.038, 16)], "lamp")
    v = HOUSE_V[0] + 0.17                       # downspout at the corner, its straps, and a covered socket
    white = [tube([(u0 + 0.06, v, 2.70), (u0 + 0.06, v, 0.32), (u0 + 0.10, v, 0.24), (u0 + 0.30, v, 0.19)], 0.036, 4)]
    white += [box((u0 + 0.012, v - 0.05, z), (u0 + 0.10, v + 0.05, z + 0.025), 0.002) for z in (0.7, 1.55, 2.4)]
    white.append(box((u0 + 0.012, -1.28, 0.60), (u0 + 0.045, -1.19, 0.73), 0.006))
    site.mesh("Fittings", white, "trim")
    v, z = -0.98, 0.62
    site.mesh("HoseBib", [tube([(u0, v, z), (u0 + 0.07, v, z), (u0 + 0.085, v, 0.585)], 0.011, 10),
                          tube([(u0 + 0.05, v, z), (u0 + 0.05, v, 0.665)], 0.006, 8),
                          tube([(u0 + 0.05, v, 0.660), (u0 + 0.05, v, 0.672)], 0.026, 10)], "metal")


def neighbour(site, name, u, v, width, depth, height, look):
    """A gabled house seen from far away: siding, windows, a snow-covered roof."""
    v0, v1, rise, over = v - width / 2, v + width / 2, 0.36 * width, 0.4
    gables = [(x, *corner) for x in (u, u - depth) for corner in ((v0, height), (v1, height), (v, height + rise))]
    site.mesh(f"{name}Walls", [box((u - depth, v0, 0), (u, v1, height), 0.02), flat(gables, [[0, 1, 2], [3, 5, 4]])], look)
    trim, roof, windows = [], [], []
    ridge = np.array([v, height + rise])
    for s in (-1, 1):
        eave = np.array([v + s * (width / 2 + over), height - over * rise / (width / 2)])
        up = np.array([-(ridge - eave)[1], (ridge - eave)[0]])
        up *= np.sign(up[1]) / np.linalg.norm(up)
        for t0, t1, layer in ((0.0, 0.12, trim), (0.12, 0.34, roof)):
            section = [c + up * t for c in (eave, ridge) for t in (t0, t1)]
            layer.append(hull([(x, *corner) for x in (u + over, u - depth - over) for corner in section]))
    for m in (v - 0.28 * width, v + 0.28 * width):
        trim.append(box((u, m - 0.62, 0.8), (u + 0.05, m + 0.62, 2.25), 0.01))
        windows.append(box((u + 0.02, m - 0.52, 0.9), (u + 0.06, m + 0.52, 2.15), 0.005))
    site.mesh(f"{name}Roof", roof, "snow")
    site.mesh(f"{name}Windows", windows, "pane_dark")
    site.mesh(f"{name}Trim", trim, "trim")
