"""Precurved negative strip and the exposed face of its contact rivet (SI)."""

import numpy as np

from litchisim.engine.backend.custom.beam import SupportedBeam

M = 0.001
L = 0.0156
W = 0.0065
D = 0.000076
YOUNG = 196e9
beam = SupportedBeam(
    np.linspace(0, L, 25),
    (0, 24),
    bending_rigidity_nm2=YOUNG * W * D**3 / 12,
    shear_rigidity_n=(5 / 6) * 76e9 * D * W,
)
response = beam.point_load_response(np.zeros(25), 12)
Y = -0.009
Z = 0.008
R = 0.0071

NEG = -0.02425
WALL = -0.0292
STROKE = 0.00205
CAMBER = 0.00212
STANDOFF = 0.00152
SEAT = NEG - CAMBER - STANDOFF
NECK = 0.00124
PEEN = 0.00024
CELL_END = 0.02505
TIP_END = 0.02528
# The pad is carried by the middle of the strip. Its axial translation is
# the beam's centre deflection. Both seats have a free end rotation.
MODE = response.unit.deflection_m / response.compliance
STATIONS = beam.stations_m - L / 2
SLOT = 0.00098
BACK_SLOPE = 0.5


def button():
    """Positive end cap, from the shoulder to the centre of its contact face."""
    t = (np.arange(64) + 0.5) * 2 * np.pi / 64
    # A shallow crown lets the force move across the button as the cell
    # seats, without switching abruptly between opposite edges of a flat cap.
    profile = ((1.44, 2.6), (0.18, 2.6), (0.018, 2.34), (0.0, 0.2))
    return np.stack(
        [
            np.c_[
                np.full_like(t, TIP_END - depth * M),
                radius * M * np.sin(t),
                radius * M * np.cos(t),
            ]
            for depth, radius in profile
        ]
    )


def face(sign):
    """Convex contact head with a shallow crown, also used for the USD surface."""
    phi = np.arange(48) * np.pi / 24
    r = np.r_[np.linspace(0.12, 2.40, 14), 2.50, 2.56, 2.56, 2.52, 2.43]
    d = np.r_[0.88 * (r[:14] / 2.4) ** 2, 0.965, 1.07, 1.14, 1.2, NECK / M]
    return M * np.stack(
        np.broadcast_arrays(
            -sign * d[:, None],
            sign * r[:, None] * np.cos(phi),
            r[:, None] * np.sin(phi),
        ),
        axis=-1,
    )


def section(depth):
    """Front of the sprung strip at all stations in the first bay."""
    return SEAT + (CAMBER - np.asarray(depth)[..., None]) * MODE


def arc(front):
    return np.hypot(np.diff(front, axis=-1), np.diff(STATIONS)).sum(axis=-1)


# The strip passes through smooth bearings. As it flattens, material slides
# past the ends of the effective span instead of shortening the metal.
CUT_LENGTH = arc(section(0)) + 0.00056


def tails(front):
    slope = (front[..., 1] - front[..., 0]) / (STATIONS[1] - STATIONS[0])
    travel = (CUT_LENGTH - arc(front)) / (2 * np.hypot(1.0, slope))
    return travel, SEAT - slope * travel


def outline(depth):
    front = section(depth)
    travel, x = tails(front)
    y = L / 2 + travel
    return (
        np.concatenate([x[..., None], front, x[..., None]], axis=-1),
        np.concatenate(
            [-y[..., None], np.broadcast_to(STATIONS, front.shape), y[..., None]],
            axis=-1,
        ),
    )


def rear_clearance(depth):
    # Check the rolled tail of the stud, both slip ends and the whole blade.
    front = section(depth)
    _, x = tails(front)
    return (
        np.minimum(np.minimum(x, front.min(axis=-1)), front[..., 12] - PEEN) - D - WALL
    )


def bearings():
    """Back of the slotted guide. The inside edge carries the beam reaction."""
    for i, sign in enumerate((1, -1)):
        for j, side in enumerate((-1, 1)):
            xy = np.array(
                [[-0.0012, 0], [-D, 0], [-D - BACK_SLOPE * SLOT, SLOT], [-0.0012, SLOT]]
            )
            xy[:, 0] = (SEAT + xy[:, 0]) * sign
            xy[:, 1] = sign * Y + side * (L / 2 + xy[:, 1])
            if sign * side < 0:
                xy = xy[::-1]
            yield (
                f"bearing{i}{j}",
                np.vstack([np.c_[xy, np.full(4, h)] for h in (0.0116, 0.0186)]),
            )


def housing():
    """End walls and spring seats in mm. Split each wall at the recessed bay."""
    for i, sign in enumerate((1, -1)):
        h = 1.4 if i == 0 else 2.4
        x = (WALL / M - h) * sign
        weight = 4 if i == 0 else 6
        y = sign * Y / M
        yield f"sill{i}", [x, 0, 10], [2 * h, 46, 4], weight * 0.44
        for j, (a, b) in enumerate([(-23, y - L / 2 / M), (y + L / 2 / M, 23)]):
            yield (
                f"shoulder{i}{j}",
                [x, (a + b) / 2, 16.4],
                [2 * h, b - a, 8.8],
                weight * 0.56 * (b - a) / (46 - L / M),
            )
        for j, u in enumerate((-1, 1)):
            offset = y + u * (L / 2 + SLOT / 2) / M
            yield (
                f"seat{i}{j}",
                [SEAT / M * sign, offset, 9.8],
                [2.4, SLOT / M, 3.6],
                0.025,
            )
            yield (
                f"lip{i}{j}",
                [(SEAT / M + 0.65) * sign, offset, 15.1],
                [1.1, SLOT / M, 7],
                0.025,
            )
