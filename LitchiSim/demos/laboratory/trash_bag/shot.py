"""The trash-bag shot's frame: constants shared by the film, the hem drive and the scores.

World = the set's frame lifted 0.9 m (the counter top). Real metres, 24 fps, shot frames 1-216.
"""

import numpy as np

FPS = 24
FRAMES = 216
VIDEO_FPS = 30                         # the film's rate; README.md lists what is read at it and what is interpolated
BIN_C = (0.0, -0.12, 0.9)              # the bin's axis on its floor; the simulation runs in this frame
FLOOR = 0.9 + 0.003                    # the bin's inner floor [m]
BAG_W, BAG_H = 0.549, 0.584            # one face of the flat bag
H_STR = BAG_H - 0.0125                 # the drawstring's centre line (film height)
HEM_FROM = 0.5602                      # film height where the hem band starts
STRING_L0 = 0.549                      # drawstring length per face (= bag width)
NECK_Z = 1.38                          # the hem's height at full gather (world z, before the lift)
FILM = (0.76, 0.79, 0.81)              # film colour: between the measured single (0.70) and doubled (0.78) albedo
FINISH = {"Graphite": (0.055, 0.07, 0.083), "Ceramic": (0.72, 0.76, 0.8), "Pad": (0.16, 0.2, 0.24)}
CORD_RADIUS = .0026
CORD_COLOR = (.55, .055, .035)
FINISH["Knot"] = CORD_COLOR
SOLIDS = ["TB_bin", "TB_contents", "TB_contents_carton"] + [f"TB_contents_paper_{k}" for k in range(1, 5)]
CONTENTS = SOLIDS[1:]                  # one kinematic body; TB_contents is the hidden proxy the Blender cloth used


def mj(t):
    """Minimum jerk 0..1."""
    t = min(max(t, 0.0), 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def contents_rise(frames, lift, span):
    """The contents' rise [m] at each shot frame: min-jerk by ``lift`` over span = (first, last frame)."""
    f0, f1 = span
    return np.array([lift * mj((f - f0) / (f1 - f0)) for f in frames])
