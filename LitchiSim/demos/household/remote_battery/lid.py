"""Moulded slide-on cover and its four retaining lips.

ORIGIN is a world position in metres. Local part dimensions are in mm,
and part masses are in grams.
"""

ORIGIN = (0.105, 0.067, 0.00785)
SEAT_HEIGHT = 10.4
HALF_HEIGHT = 7.8
TAB_X = (-21.0, 18.9)


def keepers():
    for i, x in enumerate(TAB_X):
        for j, s in enumerate((-1, 1)):
            yield f"keeper{i}{j}", (x, s * 21.0, 14.3), (6.0, 3.8, 2.4), 0.16


def panels():
    yield "back", (1.4, 0, 6.6), (66.6, 51.4, 2.4), 6.25
    yield "skirt", (34.0, 0, -1.2), (1.4, 47.8, 13.2), 1.3
    for j, s in enumerate((-1, 1)):
        yield f"edge{j}", (1.4, s * 24.8, -1.2), (66.6, 1.8, 13.2), 2.0
        for i, x in enumerate(TAB_X):
            yield f"tab{i}{j}", (x, s * 22.15, -6.8), (4.5, 3.5, 2.0), 0.15
