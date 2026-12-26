"""OVRTX workshop assembled around measured rigid-body and contact samples."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh as tm
from pxr import Gf, UsdGeom
from scipy.interpolate import PchipInterpolator

from litchisim.engine.robot.panda_grasp import coupled_pose
from litchisim.render.ovrtx.hand_pair import shape
from litchisim.render.ovrtx.stage import render_usd
from litchisim.render.ovrtx.workshop import (
    BLACK,
    DARK,
    ROOT,
    STEEL,
    TEAL,
    WHITE,
    Workshop,
    matrix,
    tube,
    verts,
)

from .bench import BRACKETS, PADS, build, layout

RUBBER = (0.033, 0.044, 0.051)
ORANGE = (0.962, 0.234, 0.024)
RED = (0.64, 0.025, 0.018)
YELLOW = (0.95, 0.63, 0.024)
COPPER = (0.7, 0.186, 0.047)
MAT = (0.021, 0.155, 0.31)


class Bench(Workshop):
    def robots(self, m, model, art, tv):
        self.pair(m, model, art, layout(tv)[0])
        for a in range(2):
            col = BLACK if not a else (TEAL if tv else RED)
            self.parent = f"/World/tool{a}"
            if a == 0:
                for name in (
                    "socket",
                    "bridge",
                    "fork",
                    "eye0",
                    "eye1",
                    "eye2",
                    "eye3",
                ):
                    shape(
                        self.mesh,
                        m,
                        m.geom(name).id,
                        self.parent,
                        DARK if "eye" in name else STEEL,
                    )
            if not tv:
                if not a:
                    shape(self.mesh, m, m.geom("boss").id, self.parent, RUBBER)
                else:
                    shape(self.mesh, m, m.geom("coupler").id, self.parent, STEEL)
                p = m.geom(f"pen{a}").pos
                self.disk(p, 0.008, 0.053, col, "rubber")
                for j in range(5):
                    self.disk(
                        p + [0.0, 0.0, -0.015 + 0.003 * j],
                        0.0085,
                        0.0016,
                        WHITE if j == 0 else col,
                        "rubber",
                    )
                self.disk(p - [0.0, 0.0, 0.025], 0.011, 0.004, col, "rubber")
                self.group(m, f"spring{a}")
                self.disk([0.0, 0.0, 0.021], 0.00126, 0.041)
                shape(
                    self.mesh,
                    m,
                    m.geom(f"tip{a}").id,
                    self.parent,
                    (0.75, 0.511, 0.144),
                )
            elif a:
                self.disk([0.0, 0.0, 0.101], 0.021, 0.053, DARK, "rubber")
                for j in range(6):
                    self.disk(
                        [0.0, 0.0, 0.093 + 0.004 * j], 0.0217, 0.002, BLACK, "rubber"
                    )
                self.disk([0.0, 0.0, 0.079], 0.0215, 0.008, RED, "")
                self.disk([0.0, 0.0, 0.119], 0.0214, 0.003, RED, "")
                self.disk([0.0, 0.0, 0.066], 0.0145, 0.018, RUBBER)
                self.disk([0.0, 0.0, 0.057], 0.012, 0.006, STEEL)
                self.group(m, "spindle")
                for g in ("bit", "shank"):
                    shape(self.mesh, m, m.geom(g).id, self.parent, STEEL)
                self.disk([0.0, 0.0, 0.037], 0.007, 0.016, DARK)
                self.disk([0.0, 0.0, 0.031], 0.0071, 0.002, ORANGE, "")
                self.box([0.0, -0.00696, 0.038], [0.003, 0.0006, 0.011], ORANGE, "")

    def bench(self, tv):
        self.parent = ROOT
        self.box([0.0, 0.0, -0.033], [1.88, 1.488, 0.066], (0.157, 0.115, 0.086), "")
        self.box(
            [0.0, 0.0, -0.003], [1.84, 1.464, 0.006], (0.068, 0.087, 0.102), "rubber"
        )
        self.box([0.0, 0.0, -0.94], [5.0, 5.0, 0.1], (0.17, 0.19, 0.203), "")
        self.box([0.0, 0.82, 0.37], [3.8, 0.06, 2.9], (0.231, 0.299, 0.327), "")
        self.box([-1.37, 0.0, -0.29], [0.062, 3.2, 1.36], (0.211, 0.276, 0.312), "")
        self.box([0.0, 0.768, 0.249], [1.86, 0.038, 0.035], DARK)
        for y in [-0.39, -0.14, 0.11, 0.36]:
            self.box([-1.10, y, 0.19], [0.165, 0.241, 0.464], DARK)
            for i in range(6):
                z = 0.042 + i * 0.067
                self.box(
                    [-0.997, y, z], [0.042, 0.223, 0.058], (0.118, 0.148, 0.164), ""
                )
                self.box([-0.969, y, z], [0.03, 0.051, 0.016], STEEL)
        for x in [-0.84, -0.44, 0.44, 0.84]:
            self.box([x, 0.76, 0.26], [0.024, 0.032, 0.52], STEEL)
        for j in range(7):
            p = np.array([-0.66 + 0.066 * j, 0.621, 0.045])
            self.box(p, [0.062, 0.158, 0.082], ORANGE if j in (1, 5) else DARK, "")
            self.box(p + [0.0, -0.08, 0.009], [0.046, 0.002, 0.024], WHITE, "")
            self.box(p + [0.0, -0.088, -0.014], [0.027, 0.018, 0.005], RUBBER)
        for j in range(5):
            self.disk(
                [0.53 + 0.037 * j, 0.54, 0.089],
                0.013,
                0.109,
                ORANGE if j in (1, 3) else BLACK,
                "rubber",
            )
            self.disk([0.53 + 0.037 * j, 0.54, 0.039], 0.003, 0.078)
        self.box([0.606, 0.544, 0.035], [0.243, 0.085, 0.07], DARK)
        self.box([0.53, -0.407, 0.006], [0.197, 0.117, 0.012], DARK)
        for i in range(3):
            for j in range(4):
                p = [0.46 + i * 0.019, -0.441 + 0.019 * j, 0.015]
                self.disk(p, 0.004, 0.006, n=6)
                self.disk(np.add(p, [0.0, 0.0, 0.003]), 0.002, 0.002, BLACK)
        if tv:
            self.box([0.0, -0.064, 0.0225], [0.608, 0.31, 0.045], MAT, "rubber")
            for j in range(6):
                self.box([0.0, -0.213 + 0.002 * j, 0.045], [0.57, 0.0007, 0.0001], DARK)
        else:
            self.box(
                [0, 0, 0.002], [0.856, 0.78, 0.004], (0.025, 0.084, 0.103), "rubber"
            )
        _, pivot, _pin = layout(tv)
        for s in (-1.0, 1.0):
            x = s * (0.30 if tv else 0.174)
            self.box([x, pivot[1], pivot[2] / 2], [0.016, 0.038, pivot[2]], STEEL)
            self.box([x, pivot[1], 0.011], [0.046, 0.101, 0.014], DARK)
            self.disk([x, pivot[1], pivot[2]], 0.022, 0.018, DARK, "metal", "x")
            self.disk([x, pivot[1], pivot[2]], 0.008, 0.034, STEEL, "metal", "x")
            self.disk(
                [x + s * 0.018, pivot[1], pivot[2]],
                0.006,
                0.006,
                BLACK,
                "metal",
                "x",
                6,
            )

    def work(self, m, tv):
        self.group(m, "work")
        _, _, pin = layout(tv)
        shape(self.mesh, m, m.geom("roller").id, self.parent, (0.757, 0.448, 0.129))
        x = 0.288 if tv else 0.16
        self.disk(
            [(pin[0] - x) / 2, pin[1], 0.0], 0.004, abs(pin[0]) - x, STEEL, "metal", "x"
        )
        if tv:
            self.display(m)
        else:
            self.board()

    def display(self, m):
        self.box([0.0, -0.151, 0.0], [0.576, 0.338, 0.024], RUBBER, "")
        self.box(
            [0.0, -0.157, -0.0121],
            [0.563, 0.312, 0.0005],
            (0.011, 0.019, 0.031),
            "screen",
        )
        self.box([0.0, 0.006, -0.0122], [0.558, 0.008, 0.0008], DARK)
        self.box([0.262, 0.005, -0.0128], [0.006, 0.002, 0.0006], RED, "")
        self.box([0.0, -0.107, 0.018], [0.510, 0.221, 0.012], BLACK, "")
        self.box([0.0, -0.107, 0.027], [0.5, 0.210, 0.010], RUBBER, "")
        self.box([0.0, -0.107, 0.032], [0.485, 0.002, 0.0003], DARK)
        for x in np.linspace(-0.229, 0.229, 72):
            for y in (-0.188, -0.172, -0.015):
                self.box([x, y, 0.0321], [0.003, 0.011, 0.0006], BLACK, "rubber")
        for y in (-0.081, -0.142):
            for x in (-0.088, 0.088):
                self.disk([x, y, 0.0322], 0.008, 0.001, DARK)
                self.disk([x, y, 0.0326], 0.004, 0.001, BLACK, "rubber")
        for y in [-0.308, -0.265, -0.117, -0.018]:
            for x in [-0.274, 0.274]:
                self.disk([x, y, 0.012], 0.0037, 0.0005, BLACK)
                self.disk([x, y, 0.0122], 0.0022, 0.0006, DARK, n=6)
        self.box([0.181, -0.117, 0.0324], [0.073, 0.041, 0.0006], BLACK, "rubber")
        for i in range(3):
            self.box([0.16 + 0.02 * i, -0.12, 0.033], [0.016, 0.008, 0.001], STEEL)
            self.box([0.16 + 0.02 * i, -0.12, 0.0336], [0.014, 0.006, 0.001], BLACK, "")
        self.box([-0.161, -0.124, 0.0324], [0.062, 0.035, 0.0006], WHITE, "")
        for i in range(22):
            self.box(
                [-0.185 + i * 0.0016, -0.13, 0.0328],
                [0.0006 + 0.0004 * (i % 2), 0.012, 0.0002],
                BLACK,
                "",
            )
        for i in range(3):
            self.box(
                [-0.165, -0.115 + 0.003 * i, 0.0329],
                [0.040 - 0.005 * i, 0.001, 0.0001],
                DARK,
                "",
            )
        for j, p in enumerate(BRACKETS):
            self.parent = "/World/work"
            self.box(np.add(p, [0.0, 0.0, -0.003]), [0.070, 0.044, 0.006], DARK)
            for s in (-1.0, 1.0):
                a = np.add(p, [0.026 * s, 0.0, 0.001])
                self.disk(a, 0.0037, 0.002, STEEL)
                self.disk(a + [0.0, 0.0, 0.001], 0.0019, 0.001, BLACK, n=6)
            self.disk(np.add(p, [0.0, 0.0, -0.0001]), 0.009, 0.00035, STEEL)
            self.group(m, f"screw{j}")
            # Enamel on one slot rail makes the passive rotation visible.
            self.disk([0.0032, 0.00335, 0.00301], 0.00092, 0.00004, ORANGE, "")
            self.disk([0.0, 0.0, -0.009], 0.00285, 0.018)
            u = np.linspace(0.0, np.pi * 23, 310)
            self.wire(
                np.c_[
                    0.00304 * np.cos(u),
                    0.00304 * np.sin(u),
                    0.0015 * u / (2 * np.pi) - 0.01735,
                ],
                0.00037,
                (0.231, 0.267, 0.313),
            )
            for name in (f"bed{j}", f"slot{j}_0", f"slot{j}_1"):
                shape(
                    self.mesh,
                    m,
                    m.geom(name).id,
                    self.parent,
                    STEEL if "slot" in name else DARK,
                )

    def board(self):
        pcb = (0.012, 0.20, 0.102)
        self.box([0.0, 0.0, 0.0], [0.32, 0.252, 0.004], pcb, "")
        for x in [-0.065, 0.063]:
            self.box([x, 0.012, 0.005], [0.02, 0.18, 0.006])
            for i in range(6):
                self.box([x - 0.009 + i * 0.0036, 0.012, 0.022], [0.0013, 0.18, 0.032])
            for y in [-0.048, -0.004, 0.048, 0.084]:
                self.box([x + 0.014, y, 0.010], [0.008, 0.014, 0.016], BLACK, "")
                self.disk([x + 0.015, y, 0.018], 0.002, 0.001, n=6)
        for p in PADS:
            s = np.sign(p[2])
            self.box(p - [0.0, 0.0, 0.0026 * s], [0.014, 0.014, 0.0047], RUBBER, "")
            self.box(
                p - [0.0, 0.0, 0.0003 * s], [0.010, 0.010, 0.0006], (0.88, 0.565, 0.132)
            )
        rng = np.random.default_rng(407)
        for s in [-1, 1]:
            z = s * 0.00212
            for _ in range(84):
                start = rng.uniform([-0.144, -0.107], [0.144, 0.107])
                end = np.clip(
                    start + rng.uniform(-0.058, 0.058, 2),
                    [-0.149, -0.111],
                    [0.149, 0.111],
                )
                x, y = start
                a, b = end
                c = (0.027, 0.286, 0.157) if _ % 3 else (0.032, 0.24, 0.144)
                w = rng.uniform(0.0006, 0.00155)
                self.box([(a + x) / 2, y, z], [abs(a - x) + w, w, 0.00019], c, "")
                self.box([a, (b + y) / 2, z], [w, abs(b - y) + w, 0.00019], c, "")
                for xx, yy in [(x, y), (a, b)]:
                    self.disk([xx, yy, z * 1.05], 0.00145, 0.0006, STEEL, n=12)
                    self.disk([xx, yy, z * 1.23], 0.00053, 0.0005, DARK, n=8)
        for x in [-0.145, -0.045, 0.042, 0.139]:
            for i in range(6):
                y = -0.06 + 0.021 * i
                self.box(
                    [x, y, -0.00234], [0.012, 0.006, 0.00059], (0.047, 0.325, 0.216), ""
                )
                for dx in [-0.004, 0.0, 0.004]:
                    self.disk([x + dx, y, -0.00292], 0.00136, 0.001, STEEL, n=12)
        for x, y in [(-0.119, 0.026), (0.115, 0.026), (0.0, 0.034), (0.0, -0.052)]:
            u = np.linspace(0.0, 2.0 * np.pi, 1420)
            r = 0.0176 + 0.0072 * np.cos(39.0 * u)
            self.disk([x, y, 0.016], 0.021, 0.013, DARK, "rubber")
            self.wire(
                np.c_[
                    x + r * np.cos(u),
                    y + r * np.sin(u),
                    0.018 + 0.011 * np.sin(39.0 * u),
                ],
                0.00123,
                COPPER,
            )
        for i, (x, y) in enumerate(
            [
                (-0.123, -0.078),
                (-0.124, 0.094),
                (0.122, -0.078),
                (0.123, 0.089),
                (-0.024, 0.088),
                (0.021, 0.088),
            ]
        ):
            self.box(
                [x, y, 0.014], [0.027, 0.032, 0.024], YELLOW if i < 4 else BLACK, ""
            )
            self.box([x, y, 0.026], [0.02, 0.006, 0.00045], (0.37, 0.25, 0.02), "")
        for x in [-0.029, 0.0, 0.029]:
            self.disk([x, -0.006, 0.015], 0.011, 0.026, BLACK, "")
            self.disk([x, -0.006, 0.0283], 0.0094, 0.001, STEEL)
            self.box([x, -0.006, 0.02889], [0.014, 0.00065, 0.0003], DARK)
        for x in [-0.1, 0.1, 0.012]:
            self.box([x, 0.115, 0.010], [0.051, 0.012, 0.016], WHITE, "")
            for i in range(11):
                self.disk(
                    [x - 0.022 + 0.0044 * i, 0.115, 0.018], 0.0012, 0.001, DARK, n=8
                )
        for x, y in [
            (-0.093, -0.028),
            (0.094, -0.026),
            (-0.031, -0.093),
            (0.024, -0.096),
        ]:
            self.box([x, y, 0.005], [0.014, 0.025, 0.006], BLACK, "")
            for s in [-1.0, 1.0]:
                for j in range(7):
                    self.box(
                        [x + s * 0.008, y - 0.01 + 0.003 * j, 0.003],
                        [0.004, 0.0015, 0.002],
                    )

    def instrument(self):
        self.parent = ROOT
        self.display_ops = []
        self.meter = np.array([-0.315, -0.230, 0.022])
        p = self.meter
        self.box(p, [0.113, 0.206, 0.036], ORANGE, "")
        self.box(p + [0.0, 0.0, 0.016], [0.097, 0.19, 0.013], RUBBER, "")
        self.box(
            p + [0.0, 0.051, 0.024], [0.086, 0.046, 0.005], (0.473, 0.566, 0.412), ""
        )
        self.disk(p + [0.0, -0.022, 0.025], 0.032, 0.010, BLACK, "rubber")
        self.box(p + [0.0, -0.022, 0.035], [0.011, 0.049, 0.013], DARK)
        self.box(p + [0.0, -0.005, 0.042], [0.007, 0.007, 0.001], WHITE, "")
        for a in np.linspace(-0.35, 3.5, 14):
            self.disk(
                p + [0.037 * np.cos(a), -0.022 + 0.037 * np.sin(a), 0.024],
                0.0017,
                0.001,
                WHITE,
            )
        for i in range(4):
            for j, (x, y) in enumerate(
                [(0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1), (0, 0)]
            ):
                h = [0.009, 0.0019, 0.0004] if x == 0 else [0.0019, 0.010, 0.0004]
                obj = tm.creation.box(extents=h)
                m = self.geo(
                    obj.vertices
                    + p
                    + [(i - 1.5) * 0.018 + x * 0.005, 0.051 + y * 0.006, 0.0268],
                    obj.faces,
                    BLACK,
                    "",
                    ROOT,
                )
                self.display_ops.append(m.CreateVisibilityAttr())
        self.cables = []
        for a, c in enumerate([BLACK, RED]):
            port = p + [-0.027 + 0.054 * a, -0.074, 0.031]
            self.disk(port, 0.009, 0.018, c, "rubber")
            path = np.c_[np.linspace(0.0, 1.0, 54), np.zeros((54, 2))]
            _, faces = tube(path, 0.002)
            self.cables.append(
                (port, self.geo(None, faces, c, "rubber", ROOT).CreatePointsAttr())
            )

    def reading(self, r, k, d, m, frame):
        value = r["meter"][k, 1]
        text = (
            f"{min(9999, round(value)):4d}" if max(r["meter"][k, 2:]) > 0.18 else "  OL"
        )
        segments = {
            " ": "",
            "0": "abcdef",
            "1": "bc",
            "2": "abdeg",
            "3": "abcdg",
            "4": "bcfg",
            "5": "acdfg",
            "6": "acdefg",
            "7": "abc",
            "8": "abcdefg",
            "9": "abcdfg",
            "O": "abcdef",
            "L": "def",
        }
        for j, op in enumerate(self.display_ops):
            lit = "abcdefg"[j % 7] in segments[text[j // 7]]
            op.Set("inherited" if lit else "invisible", frame)
        for a, (port, geo) in enumerate(self.cables):
            p = d.geom_xpos[m.geom(f"pen{a}").id] + [0.0, -0.006, 0.016]
            if a:
                sweep = [
                    [0.195, -0.361, 0.008],
                    [0.277, -0.249, 0.014],
                    [max(0.251, p[0] + 0.089), -0.158, p[2] * 0.67],
                ]
            else:
                sweep = [
                    [-0.435, -0.385, 0.008],
                    [-0.461, -0.231, 0.023],
                    [-0.37, -0.179, p[2] * 0.75],
                ]
            side = 1.0 if a else -1.0
            pts = [
                port,
                port + [side * 0.012, -0.022, 0.022],
                port + [side * 0.032, -0.081, -0.022],
                *sweep,
                p + [side * 0.095, -0.101, -0.015],
                p + [side * 0.043, -0.061, -0.002],
                p,
            ]
            path = PchipInterpolator(np.arange(9.0), pts)(np.linspace(0.0, 8.0, 54))
            path[:, 2] = np.maximum(path[:, 2], 0.007)
            geo.Set(verts(tube(path, 0.002)[0]), frame)

    def camera(self, tv, idx, view, ratio):
        cam = UsdGeom.Camera.Define(self.s, "/World/ReleaseCamera")
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.003, 30.0))
        cam.CreateHorizontalApertureAttr(24.0 * ratio)
        cam.CreateVerticalApertureAttr(24.0)
        cam.CreateFocalLengthAttr(12.0 / np.tan(np.radians(36.0) / 2.0))
        op = cam.AddTransformOp()
        for j, i in enumerate(idx):
            t = (i + 1) / 25.0
            eye, at = (0.872, -1.609, 1.19), (-0.045, 0.051, 0.196)
            up = (0.0, 0.0, 1.0)
            if view == "service":
                if tv:
                    # Look along the back panel so the wrist stays beyond the bit.
                    if 3.56 <= t < 11.36:
                        u = np.clip((t - 6.52) / 1.56, 0.0, 1.0)
                        x = BRACKETS[1][0] * (1.0 - 2.0 * u * u * (3.0 - 2.0 * u))
                        if 4.44 <= t < 6.48 or 8.08 <= t < 10.12:
                            at = np.array([x, 0.100, 0.118])
                            eye = at + [0.031, -0.113, 0.087]
                        else:
                            at = np.array([x, 0.100, 0.169])
                            eye = at + [0.082, -0.338, 0.344]
                        up = (-1.0, -0.18, 0.0)
                    else:
                        eye, at = (0.292, -0.887, 0.642), (-0.012, 0.048, 0.161)
                else:
                    if 1.32 < t < 1.8 or 11.52 < t < 12.12:
                        eye, at = (-0.302, -0.37, 0.322), (-0.304, -0.184, 0.044)
                    elif 0.65 < t < 2.38 or 10.84 < t < 12.48:
                        eye, at = (
                            (0.044, -0.446, 0.406),
                            (0.0, -0.052 if t < 3.0 else 0.043, 0.168),
                        )
                    elif 2.38 <= t < 4.81 or 8.13 < t <= 10.84:
                        eye, at = (-0.518, -0.654, 0.69), (-0.15, -0.036, 0.226)
                    elif 4.81 <= t <= 8.13:
                        eye, at = (0.308, -0.738, 0.496), (-0.062, -0.005, 0.187)
                    elif t >= 12.48:
                        eye, at = (0.094, -0.915, 0.986), (-0.064, -0.052, 0.117)
            op.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(*up))
                .GetInverse(),
                j,
            )

    def export(self, r, idx, view, ratio):
        tv = bool(r["tv"])
        m, (model, art), _, _ = build(tv, 0.001)
        d = mj.MjData(m)
        self.robots(m, model, art, tv)
        self.bench(tv)
        self.work(m, tv)
        if not tv:
            self.instrument()
        self.camera(tv, idx, view, ratio)
        self.flush()
        for frame, k in enumerate(idx):
            coupled_pose(m, d, r["q"][k], r["v"][k])
            for link, op in self.links.items():
                op.Set(matrix(d.xmat[link], d.xpos[link]), frame)
            if not tv:
                self.reading(r, k, d, m, frame)
        self.s.GetRootLayer().Save()


def shoot(
    r,
    output,
    view="service",
    width=1152,
    height=768,
    spp=12,
    python=None,
    device="cuda:0",
    frames=None,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    idx = list(range(len(r["q"]))) if frames is None else frames
    path = output / (view + ".usdc")
    Bench(path, len(idx)).export(r, idx, view, width / height)
    return render_usd(
        path,
        output / view,
        start=0,
        end=len(idx) - 1,
        fps=25,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=frames is not None,
    )
