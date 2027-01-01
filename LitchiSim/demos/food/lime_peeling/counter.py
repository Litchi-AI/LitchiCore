"""Render-only ceramic, glass and stainless prep station around the original board."""

import numpy as np

from demos.food.lime_slicing.bar import ENAMEL, STEEL, Counter
from demos.food.lime_slicing.citrus import bind, material

from .finishes import butcher_block, finish, flavedo, grind, housings, sections, stone

CELADON = (0.043, 0.122, 0.112)
OAK = (0.27, 0.135, 0.065)


class PrepCounter(Counter):
    board_base = (204.0, 209.0, 184.0)

    def build(self):
        slab = self.box([0, 0, -0.043], [1.68, 1.58, 0.050], (0.37, 0.39, 0.38), "satin")
        stone(self.look.folder)
        quartz = material(self.s, self.look.folder, "quartz", 0.4)
        finish(self.look, "quartz")
        xy = np.asarray(slab.GetPointsAttr().Get())[:, :2]
        bind(slab, quartz, xy / 0.54)
        self.board()
        butcher_block(self.look.folder)
        finish(self.look, "board")
        flavedo(self.look.folder)
        finish(self.look, "zest", coat=0.29)
        sections(self.look.folder)
        finish(self.look, "pulp", coat=0.145)
        grind(self.look.folder)
        self.blade = {}
        for name in ("steel", "honed"):
            self.blade[name] = material(self.s, self.look.folder, name, 0.26)
            finish(self.look, name, metal=0.89)
        housings(self.look.folder)
        self.polymers = {}
        for name in ("shell", "pad"):
            self.polymers[name] = material(self.s, self.look.folder, name, 0.5)
            finish(self.look, name)
        self.backdrop()
        self.prep()

    def backdrop(self):
        self.box([0, 1.09025, 0.749], [4.8, 0.0445, 3.142], (0.14, 0.16, 0.15), "vinyl")
        for row in range(11):
            for i in range(-10, 11):
                x = 0.20 * i + 0.10 * (row % 2)
                tint = 0.53 + 0.01 * ((row + i * 3) % 4)
                self.box([x, 1.063, 0.1 * row + 0.032], [0.197, 0.01, 0.097],
                         (tint, tint + 0.025, tint), "porcelain")
        self.box([0, 0.993, 0.51], [2.9, 0.130, 0.031], OAK, "satin")
        for x in (-0.62, -0.52, 0.437, 0.762):
            self.tumbler([x, 0.99, 0.5255])
        for i in range(3):
            self.dish([0.168, 0.971, 0.5255 + i * 0.012], ENAMEL, nested=i < 2)
        self.box([0, 0, -0.445], [1.64, 1.53, 0.754], OAK, "satin")
        self.box([0, 0, -0.8495], [6, 5, 0.055], (0.25, 0.225, 0.211), "satin")

    def dish(self, p, color, *, nested=False):
        # Leave the inside of the lip clear of the next bowl in a stack.
        shoulder = (0.0784, 0.049) if nested else (0.078, 0.052)
        self.lathe(p, [(0, 0), (0.039, 0), (0.04, 0.004), (0.054, 0.008),
                       (0.068, 0.02), (0.078, 0.037), (0.084, 0.052),
                       (0.083, 0.054), (0.08, 0.054), shoulder,
                       (0.069, 0.03), (0.056, 0.016), (0.039, 0.01), (0, 0.009)],
                   color, "porcelain")

    def tumbler(self, p):
        self.lathe(p, [(0, 0), (0.03, 0), (0.031, 0.003), (0.036, 0.107),
                       (0.035, 0.109), (0.033, 0.108), (0.028, 0.011),
                       (0.026, 0.009), (0, 0.009)], (0.8, 0.92, 0.91), "glass")

    def juicer(self, p):
        self.dish(p, CELADON)
        # Flutes taper into the rounded tip of a ceramic citrus reamer.
        theta = np.arange(120) * np.pi / 60
        profile = np.array([
            (0, 0.009), (0.038, 0.011), (0.065, 0.028),
            (0.067, 0.032), (0.063, 0.035), (0.048, 0.033),
            (0.036, 0.035), (0.032, 0.041), (0.031, 0.049),
            (0.028, 0.060), (0.022, 0.074), (0.014, 0.083),
            (0.007, 0.086), (0, 0.087),
        ])
        r, z = profile.T[:, :, None]
        radius = r + np.where(z > 0.036, 0.096 * r * np.cos(12 * theta), 0.0)
        v = np.stack((radius * np.cos(theta), radius * np.sin(theta),
                      z + np.zeros_like(radius)), axis=-1).reshape(-1, 3)
        i = np.arange(len(v) - 120)
        j = i // 120 * 120 + (i + 1) % 120
        f = np.vstack((np.c_[i, j, j + 120], np.c_[i, j + 120, i + 120]))
        self.mesh(v + p, f, (0.56, 0.55, 0.44), "porcelain", smooth=True)

    def prep(self):
        self.juicer([-0.225, 0.282, -0.018])
        self.tumbler([-0.346, 0.274, -0.018])
        self.tumbler([-0.422, 0.244, -0.018])
        for z in (-0.018, -0.006):
            self.dish([0.303, 0.295, z], (0.52, 0.465, 0.376), nested=z < -0.01)
        self.lathe([-0.301, -0.07, -0.018],
                   [(0, 0), (0.031, 0), (0.045, 0.045), (0.047, 0.046),
                    (0.047, 0.048), (0.044, 0.047), (0.03, 0.002), (0, 0.002)],
                   STEEL, "polish")

    def mesh(self, v, f, col=STEEL, finish="steel", parent="/World/Bar", smooth=False):
        if parent.startswith(("/World/l_", "/World/r_")):
            if parent.endswith(("distal", "sensor_frame", "mount")):
                col, finish = (0.026, 0.036, 0.042), "rubber"
            elif parent.endswith("_abd"):
                col, finish = (0.28, 0.31, 0.33), "steel"
            else:
                col, finish = (0.65, 0.645, 0.595), "satin"
            if finish != "steel":
                mesh = super().mesh(v, f, col, finish, parent, smooth)
                # Project the fine grain in link space, never in camera space.
                a, b, c = np.asarray(v)[f].transpose(1, 0, 2)
                axis = np.abs(np.cross(b - a, c - a)).argmax(axis=1)
                axes = np.array([[1, 2], [2, 0], [0, 1]])[axis]
                uv = np.take_along_axis(v[f], axes[:, None, :], axis=2) / 0.052
                bind(mesh, self.polymers["pad" if finish == "rubber" else "shell"], uv)
                return mesh
        elif parent in ("/World/palm0", "/World/tool_body0") and finish != "steel":
            col = (0.033, 0.052, 0.056)
        elif parent == "/World/SlicingKnife" and finish == "blade":
            mesh = super().mesh(v, f, col, finish, parent, smooth)
            name = "honed" if col[0] > 0.6 else "steel"
            uv = np.column_stack((v[:, 1] / 0.184 + 0.5, v[:, 2] / 0.065 + 0.01))
            bind(mesh, self.blade[name], uv)
            return mesh
        elif parent == "/World/Bar" and col == ENAMEL and finish == "vinyl":
            col = OAK
        return super().mesh(v, f, col, finish, parent, smooth)
