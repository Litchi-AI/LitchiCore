"""Assembly jig, the device with its stamped face plate, the terminal block and the three leads (MJCF).

The device sits on an aluminium jig. Its leads leave the plate through grommeted holes, run down and forward over
the jig rail and pass beside their solder posts with the stripped tips pointing at the robot. The leads are formed so
that their own weight brings them to that shape (pre-camber); their roots are fixed inside the device, as they are
soldered to its board.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from .wire import Wire, vec

# contact bits: the robot's geoms use contype = conaffinity = 1
ROBOT, WIRE, FIX, PLATE, GROMMET, TOOL = 1, 2, 4, 8, 16, 32
AFFINITY = {"wire": ROBOT | WIRE | FIX | GROMMET | TOOL, "fix": ROBOT | WIRE | TOOL, "plate": ROBOT | TOOL,
            "grommet": WIRE, "tool": WIRE | FIX | PLATE}


def _box(parent, name, lo, hi, kind, **kw):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    bit = {"fix": FIX, "plate": PLATE, "tool": TOOL}[kind]
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vec((lo + hi) / 2), size=vec((hi - lo) / 2),
                         contype=str(bit), conaffinity=str(AFFINITY[kind]), **kw)


def bezier(p0, t0, p1, t1, n=40):
    """Cubic Hermite-Bezier from p0 leaving along t0 to p1 arriving along t1 (tangent lengths ~ chord/3)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    c = np.linalg.norm(p1 - p0) / 3
    a, b = p0 + c * np.asarray(t0, float), p1 - c * np.asarray(t1, float)
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s * s * b + s ** 3 * p1


class Fixture:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        dev, term = cfg["device"], cfg["terminal"]
        core = float(cfg["wire_material"]["bundle_diameter"]) / 2
        self.wires: list[Wire] = []
        self.posts = []
        for k, spec in enumerate(cfg["wires"]):
            post = np.array([term["post_x"], term["post_y"][k], term["wire_z"]])
            self.posts.append(post)
            side = float(spec["side"])          # the lead passes the post on this y side
            lane = post[1] + side * (float(term["post_radius"]) + core + float(term["post_gap"]))
            hole = np.array([dev["plate_x"], float(spec["hole_y"]), float(spec["hole_z"])])
            root = hole + [float(dev["root_depth"]), 0, 0]
            exit_ = hole - [float(dev["exit_length"]), 0, 0]
            run = float(term["run"])                         # straight jacket before the strip point
            strip = float(spec["strip"])
            tip = np.array([post[0] - float(term["tip_past"]), lane, post[2]])
            straight0 = tip + [strip + run, 0, 0]
            path = np.vstack([root, bezier(exit_, [-1, 0, 0], straight0, [-1, 0, 0]), tip])
            self.wires.append(Wire(spec["name"], path, {"strip": strip}, cfg["wire_material"],
                                   camber=bool(term["pre_camber"])))
        self.holes = [w.nodes[0] - [float(dev["root_depth"]), 0, 0] for w in self.wires]
        self.lanes = [float(w.nodes[-1][1]) for w in self.wires]

    def rib_boxes(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Barrier ribs on the terminal block between the leads' jacket channels behind the posts."""
        term = self.cfg["terminal"]
        ribs, blk = term["ribs"], term["block"]
        half = float(self.cfg["wire_material"]["jacket"]["outer_diameter"]) / 2 + float(ribs["clearance"])
        edges = [float(blk[0][1])] + [y for lane in sorted(self.lanes) for y in (lane - half, lane + half)] + \
            [float(blk[1][1])]
        z0, z1 = float(blk[1][2]), float(ribs["top"])
        return [(np.array([ribs["x"][0], a, z0]), np.array([ribs["x"][1], b, z1]))
                for a, b in zip(edges[0::2], edges[1::2]) if b - a > 1e-4]

    def add_to(self, world: ET.Element, contact: ET.Element):
        cfg = self.cfg
        b, jig, dev, term = cfg["bench"], cfg["jig"], cfg["device"], cfg["terminal"]
        box = _box
        alu = vec([float(jig["friction"]), 0.005, 0.0001])
        box(world, "bench", [b["x"][0], b["y"][0], -b["thickness"]], [b["x"][1], b["y"][1], 0.0], "fix",
            friction=vec([b["friction"], 0.005, 0.0001]))
        for k, part in enumerate(jig["parts"]):
            box(world, f"jig_{k}", part[0], part[1], "fix", friction=alu)
        # device body behind the plate, the plate itself (wires pass its holes: grommets are their contacts)
        box(world, "device", [dev["plate_x"] + dev["body_gap"], dev["y"][0], dev["z"][0]],
            [dev["plate_x"] + dev["body_depth"], dev["y"][1], dev["z"][1] - 0.006], "plate")
        box(world, "plate", [dev["plate_x"], dev["y"][0], dev["z"][0]],
            [dev["plate_x"] + dev["plate_thickness"], dev["y"][1], dev["z"][1]], "plate")
        r, tube = float(dev["hole_radius"]), float(dev["grommet_tube"])
        for k, h in enumerate(self.holes):
            ring = r + tube
            for j in range(8):
                a0, a1 = 2 * np.pi * j / 8, 2 * np.pi * (j + 1) / 8
                p0 = h + [dev["plate_thickness"] / 2, ring * np.cos(a0), ring * np.sin(a0)]
                p1 = h + [dev["plate_thickness"] / 2, ring * np.cos(a1), ring * np.sin(a1)]
                ET.SubElement(world, "geom", name=f"grommet_{k}_{j}", type="capsule", fromto=vec(np.r_[p0, p1]),
                              size=f"{tube:.9g}", contype=str(GROMMET), conaffinity=str(AFFINITY["grommet"]),
                              friction="0.6 0.005 0.0001")
        blk = term["block"]
        box(world, "terminal_block", blk[0], blk[1], "fix", friction="0.4 0.005 0.0001")
        for k, (lo, hi) in enumerate(self.rib_boxes()):
            box(world, f"terminal_rib_{k}", lo, hi, "fix", friction="0.4 0.005 0.0001")
        top = float(blk[1][2])
        pr, ph = float(term["post_radius"]), float(term["post_top"]) - top
        hr, hh = float(term["head_radius"]), float(term["head_height"])
        for k, p in enumerate(self.posts):
            for name, rad, z0, z1 in ((f"post_{k}", pr, top, top + ph), (f"post_head_{k}", hr, top + ph - hh, top + ph)):
                ET.SubElement(world, "geom", name=name, type="cylinder", pos=vec([p[0], p[1], (z0 + z1) / 2]),
                              size=vec([rad, (z1 - z0) / 2]), contype=str(FIX), conaffinity=str(AFFINITY["fix"]),
                              friction="0.5 0.005 0.0001")
        for w in self.wires:
            w.add_excludes(contact)
            w.add_to(world, contype=WIRE, conaffinity=AFFINITY["wire"])

    def seen_posts(self, body_q) -> list[np.ndarray]:
        """Each post with the height at which its lead actually passes (the stripped part's mean height): the
        wrap is aimed where the hanging lead is, as an operator or a camera sees it."""
        out = []
        for post, w in zip(self.posts, self.wires):
            line = w.centerline(body_q)
            bare = [i for i, k in enumerate(w.kinds) if k == "bare"]
            out.append(np.array([post[0], post[1], float(line[bare, 2].mean())]))
        return out
