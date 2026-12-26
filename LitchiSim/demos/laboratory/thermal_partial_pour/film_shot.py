"""The recorded pour as a photographed shot: glassware, water, robot, stirrer, thermometer reading and camera.

Every moving thing follows ``states.h5`` from ``newton_mpm_pour/cradle_capture.py``. The paddle is drawn as thin
sheet metal on a round shaft inside its recorded collider. The bench thermometer shows the recorded temperature of
the water behind its probe on the receiving glass, refreshed 2.5 times a second.
"""

from __future__ import annotations

import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import h5py
import mujoco
import numpy as np
import trimesh
import yaml
from PIL import Image, ImageDraw
from pxr import Vt
from scipy.spatial.transform import Rotation

from demos.food.newton_mpm_pour.cradle_stage import _transform
from demos.food.newton_mpm_pour.cup_hand import Glass
from litchisim.render.ovrtx.film import film_camera, new_stage, set_points, write_mesh
from litchisim.render.ovrtx.solids import Part, lathe, merge, rounded_box, tube

from .film_kit import Builder, curved_card, fillet, font, rotation, sheet
from .film_set import COLUMN, METER, METER_TURN, on_meter_face
from .film_water import COLD, dye_map, poses_between, water_frame

ROBOTS = Path(__file__).resolve().parents[3] / "data/runtime/robots"
PROBE_HEIGHT, PROBE_AZIMUTH, PROBE_REACH = 0.040, np.radians(-28), 0.010  # thermocouple taped to the receiving glass
PROBE_SIDE = np.array([np.cos(PROBE_AZIMUTH), np.sin(PROBE_AZIMUTH), 0])
REFRESH_S = 0.4
SHUTTER = 0.16  # open part of the frame interval, centred on the recorded instant
CUTS = (6.6, 13.6)  # seconds


# ---------------------------------------------------------------- solids of the shot


def graduation(cup, path):
    """Enamel marks whose heights follow the inner cone's volume. Returns their lower and upper edge and width."""
    z0, r0 = cup["bottom_thickness"], cup["inner_radius_bottom"]
    slope = (cup["inner_radius_top"] - r0) / (cup["height"] - z0)
    z = np.linspace(z0, cup["height"], 4000)
    ml = np.pi / (3 * slope) * ((r0 + slope * (z - z0)) ** 3 - r0**3) * 1e6
    low, high, width, scale = 0.020, 0.128, 0.036, 26000  # metres, pixels per metre
    image = Image.new("L", (int(width * scale), int((high - low) * scale)), 0)
    draw, (w, h) = ImageDraw.Draw(image), image.size
    for value in range(25, 350, 25):
        y = h - (np.interp(value, ml, z) - low) * scale
        if value < 325:
            draw.rectangle((w * 0.10, y - 6, w * (0.34 if value % 50 else 0.52), y + 6), fill=255)
        if value % 50 == 0 or value == 325:
            draw.text((w * 0.57, y), "ml" if value == 325 else str(value), font=font(118), fill=255, anchor="lm")
    image.save(path)
    return low, high, width


def paddle_blade() -> Part:
    """One pitched sheet-metal blade, inside the recorded collider's outline."""
    reach, height = np.meshgrid(np.linspace(0.0025, 0.0168, 40), np.linspace(-0.0088, 0.0088, 40), indexing="ij")
    edge = np.clip(np.minimum(0.0168 - reach, 0.0088 - np.abs(height)) / 0.0007, 0, 1)
    dx, dz = np.maximum(reach - 0.0138, 0), np.maximum(np.abs(height) - 0.0058, 0)
    squeeze = 1 / np.maximum(np.hypot(dx, dz) / 0.0030, 1)  # rounded outer corners
    reach = np.minimum(reach, 0.0138) + dx * squeeze
    height = np.sign(height) * (np.minimum(np.abs(height), 0.0058) + dz * squeeze)
    half = 0.00095 * np.sqrt(1 - 0.75 * (1 - edge) ** 2)
    twist = 0.72 * np.clip((reach - 0.004) / 0.013, 0, 1) * height

    def around(thickness):
        """Up one face and down the other, closed into a loop."""
        faces = [np.dstack([reach, twist + side * thickness, height]) for side in (-1, 1)]
        return np.hstack([faces[0], faces[1][:, ::-1], faces[0][:, :1]])

    grid = np.vstack([around(half), around(0 * half)[-1:]])
    return sheet(grid, grid[..., [0, 2]])


def motor_lead(stirrer) -> Part:
    """The motor's flexible lead: an arch of fixed length between the motor and the carriage, which slide apart."""
    p = np.array([stirrer[0] + 0.004, stirrer[1] + 0.010, stirrer[2] + 0.210])
    q = np.array([COLUMN[0] - 0.008, COLUMN[1] - 0.0415, stirrer[2] + 0.198])
    d = np.linalg.norm(q - p)
    s = np.linspace(0, 1, 60)[:, None]
    rise = np.sqrt(3 * d * max(0.205 - d, 0.01) / 8)
    return tube(p + s * (q - p) + rise * (1 - (2 * s - 1) ** 2) ** 0.8 * np.array([0, 0.12, 1.0]), 0.0017)


# ---------------------------------------------------------------- manufacturer meshes


def lettering(v, f, band):
    """Faces of the white base that fill the cut-out letters of the dark band around it."""
    def bins(q):
        return ((np.arctan2(q[..., 1], q[..., 0]) / (2 * np.pi) + 0.5) * 720).astype(int) % 720

    p = trimesh.sample.sample_surface(band, 400_000, seed=1)[0]
    low, high = np.full(720, np.inf), np.full(720, -np.inf)
    np.minimum.at(low, bins(p), p[:, 2])
    np.maximum.at(high, bins(p), p[:, 2])
    tri = v[f]
    k = bins(tri)
    return ((tri[..., 2] > low[k] - 0.0004) & (tri[..., 2] < high[k] + 0.0004)).all(1)


def link_parts(path):
    """Split a manufacturer mesh into our finishes by its own colours; lettering takes the finish of its cover."""
    scene = trimesh.load(path, process=False, force="scene")
    parts = dict(shell=[], seam=[], ring=[])
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        v, f = trimesh.transformations.transform_points(mesh.vertices, transform), np.asarray(mesh.faces)
        material = getattr(mesh.visual, "material", None)
        color = np.full(3, 0.8) if material is None else np.asarray(material.main_color, float)[:3] / 255
        finish = "seam"
        if color[2] > 0.5 and np.ptp(color) > 0.3:
            finish = "ring"
        elif color.mean() > 0.6 and np.ptp(color) < 0.2 and name != "FR3_Version2_Link0_2-mesh" and len(f) >= 400:
            finish = "shell"
        parts[finish].append((v, f))
        if name == "FR3_Version2_Link0_0-mesh":
            band = trimesh.Trimesh(v, f, process=False)
    if path.name == "link0.dae":
        for i, (v, f) in enumerate(parts["shell"]):
            letters = lettering(v, f, band)
            parts["shell"][i] = v, f[~letters]
            parts["seam"].append((v, f[letters]))
    return {finish: merge((v, f, v, v[:, :2]) for v, f in some) for finish, some in parts.items() if some}


def hand_part(model, i):
    """Display shape and look of one visible hand geometry."""
    name, size = model.geom(i).name, model.geom_size[i]
    grips = dict(grip=(0.0095, "polymer"), heel=(0.0070, "link"), stem=(0.0018, "stainless"), root=(0.0024, "stainless"))
    if name in grips:
        radius, look = grips[name]
        return rounded_box(size * 2.0, radius=radius, steps=3), look
    if model.geom_dataid[i] < 0:
        pin = fillet([(0, -size[1]), (size[0], -size[1]), (size[0], size[1]), (0, size[1])], 0.0008, 4)
        return lathe(pin), "stainless"
    look = "link"
    if "tip_sensor" in name:
        look = "pad"
    elif any(key in name for key in ("proximal_abd", "mount", "wrist", "distal")):
        look = "graphite"
    mesh = model.mesh(model.geom_dataid[i])
    v0, nv, f0, nf = mesh.vertadr[0], mesh.vertnum[0], mesh.faceadr[0], mesh.facenum[0]
    v = model.mesh_vert[v0:v0 + nv]
    return Part(v, model.mesh_face[f0:f0 + nf], None, v[:, :2]), look


# ---------------------------------------------------------------- the moving shot


class Shot:
    def __init__(self, stage, maps, cfg):
        self.cfg, self.cup = cfg, cfg["cups"]["collision"]
        self.b = Builder(stage, "/World", maps)
        self.pose = {name: _transform(stage, f"/World/{name}") for name in ("Source", "Receiver", "Stirrer", "Motor", "Carriage")}
        self._looks()
        self._glasses()
        self._probe()
        self._stirrer()
        self._digits()
        self._robot()

    def _looks(self):
        b = self.b
        b.finish_maps()
        moulded, satin, gloss = (b.maps / name for name in ("moulded_n.png", "satin_r.png", "gloss_r.png"))
        b.pbr("shell", (0.79, 0.80, 0.795), 0.27, rough_map=gloss, tile=0.35)
        b.pbr("seam", (0.085, 0.088, 0.092), 0.5, normal=moulded, tile=0.05, bump_factor=0.5)
        b.pbr("ring", (0.03, 0.24, 0.48), 0.35)
        b.pbr("graphite", (0.060, 0.063, 0.068), 0.42, normal=moulded, tile=0.05, bump_factor=0.5)
        b.pbr("link", (0.47, 0.485, 0.50), 0.36, 0.75, normal=moulded, rough_map=satin, tile=0.08, bump_factor=0.35)
        b.pbr("pad", (0.030, 0.031, 0.033), 0.66, normal=moulded, tile=0.05, bump_factor=0.9)
        b.pbr("polymer", (0.050, 0.052, 0.055), 0.46, normal=moulded, tile=0.05)
        b.pbr("stainless", (0.60, 0.605, 0.61), 0.25, 1.0, rough_map=satin, tile=0.10)
        b.pbr("paddle", (0.56, 0.565, 0.57), 0.40, 1.0)
        b.pbr("anodised", (0.64, 0.65, 0.66), 0.36, 0.9, normal=moulded, tile=0.05, bump_factor=0.3)
        b.pbr("black", (0.028, 0.029, 0.031), 0.38)
        b.pbr("ink", (0.020, 0.026, 0.023), 0.5)
        b.pbr("wire", (0.60, 0.40, 0.03), 0.45)
        b.pbr("patch", (0.80, 0.80, 0.76), 0.35)
        b.label("rating", (640, 640), [(60, 190, "OVERHEAD STIRRER", 52), (60, 300, "24 V DC   18 W", 48),
                                       (60, 390, "60 - 400 rpm", 48), (60, 500, "No. 0417", 40)], 0.4,
                paper=(0.78, 0.79, 0.78), band=(0.10, 0.14, 0.20))
        self.marks = graduation(self.cup, b.maps / "marks.png")
        b.pbr("enamel", (0.86, 0.86, 0.84), 0.45, enable_opacity=True, enable_opacity_texture=True, opacity_threshold=0.5,
              opacity_texture=b.maps / "marks.png")
        b.glass("borosilicate", tint=(0.992, 0.998, 0.995))
        b.glass("water", 1.333, glass_color_texture=dye_map(b.maps / "dye.png"))

    def _wall(self, z):
        """Outer radius of a glass at height ``z``."""
        cup = self.cup
        return cup["radius_bottom"] + (cup["radius_top"] - cup["radius_bottom"]) * z / cup["height"]

    def _glasses(self):
        b, cup = self.b, self.cup
        h, foot, floor = cup["height"], cup["radius_bottom"], cup["bottom_thickness"]
        outline = [(0, 0.0012), (foot - 0.006, 0.0006), (foot - 0.0035, 0), (foot, 0), (cup["radius_top"], h),
                   (cup["inner_radius_top"], h), (cup["inner_radius_bottom"], floor), (0, floor)]
        profile = fillet(outline, [0, 0.002, 0.001, 0.0016, 0.00098, 0.00098, cup["corner_radius"], 0], 9)
        rings = []  # long straight runs get intermediate rings for clean normals
        for p, q in zip(profile, profile[1:]):
            rings.extend(np.linspace(p, q, 10 if np.linalg.norm(q - p) > 0.03 else 1, endpoint=False))
        glass = lathe([*rings, profile[-1]], 256)
        low, high, width = self.marks
        for name, offset in (("Source", 0.10), ("Receiver", -0.16)):
            b.mesh(f"{name}/Glass", glass, "borosilicate", crease=50)
            marks = curved_card(lambda z: self._wall(z) + 0.00005, low, high, width, -np.pi / 2 + offset)
            b.mesh(f"{name}/Marks", marks, "enamel", crease=80)
        # a thin stainless band holds the handle's bracket on the pouring glass
        z = self.cfg["motion"]["hand"].get("height", 0.087) - 0.039
        for name, half, grow, look in (("Liner", 0.0046, 0.0007, "pad"), ("Band", 0.0036, 0.0014, "stainless")):
            section = ((0.0001, z - half), (grow, z - half), (grow, z + half), (0.0001, z + half), (0.0001, z - half))
            b.mesh(f"Source/{name}", lathe([(self._wall(at) + out, at) for out, at in section], 160), look)

    def _probe(self):
        """Thermocouple on the receiving glass: a bead under a patch of tape, and its lead to the thermometer."""
        b, z = self.b, PROBE_HEIGHT
        patch = curved_card(lambda q: self._wall(q) + 0.0003, z - 0.009, z + 0.009, 0.020, PROBE_AZIMUTH, 49)
        off = (patch.uv[:, 0] - 0.5) * 20  # millimetres across the patch
        bulge = 0.0016 * np.exp(-((off / 1.5) ** 2)) * np.clip((z + 0.0045 - patch.v[:, 2]) / 0.002, 0, 1)
        outward = patch.v * (1, 1, 0) / np.linalg.norm(patch.v[:, :2], axis=1, keepdims=True)
        b.mesh("Receiver/Patch", patch._replace(v=patch.v + bulge[:, None] * outward), "patch", crease=80)
        r = self._wall(z) + 0.0009
        down = [(r, 0, z), (r + 0.0002, 0, z - 0.012), (r + 0.006, 0, 0.010), (r + 0.018, -0.004, 0.0016)]
        down = [out * PROBE_SIDE + (0, aside, height) for out, aside, height in down]
        plug = METER_TURN @ (-0.0520, 0.008, 0.0140) + METER - self.cfg["cups"]["dest"]["pos_zup"]
        lead = [*down, plug + (-0.034, 0.006, -0.0150), plug + (-0.014, 0.0024, -0.0040), plug]
        b.cable("Receiver/Lead", lead, 0.00075, "wire")

    def _stirrer(self):
        b = self.b
        shaft = fillet([(0, -0.0088), (0.0046, -0.0088), (0.0046, 0.0060), (0.0037, 0.0070), (0.0037, 0.145), (0, 0.145)],
                       [0, 0.0012, 0.0006, 0.0005, 0.0004, 0], 4)
        b.mesh("Stirrer/Shaft", lathe(shaft, 64), "paddle", crease=40)
        for i, degrees in enumerate((0, 180)):
            b.mesh(f"Stirrer/Blade{i}", paddle_blade(), "paddle", turn=rotation("z", degrees), crease=40)
        b.cylinder("Stirrer/Chuck", (0, 0, 0.1445), 0.0085, 0.017, "black", edge=0.0015)
        b.cylinder("Stirrer/Collar", (0, 0, 0.1372), 0.0066, 0.004, "stainless", edge=0.0008)
        # motor can, end bells, a rating plate, and the clamp that takes the rod
        b.cylinder("Motor/Front", (0, 0, 0.1575), 0.0208, 0.008, "anodised", edge=0.001)
        b.cylinder("Motor/Can", (0, 0, 0.1800), 0.0200, 0.037, "black")
        b.cylinder("Motor/Rear", (0, 0, 0.2025), 0.0208, 0.008, "anodised", edge=0.0016)
        for i in range(3):
            t = i * 2 * np.pi / 3 + 0.5
            b.cylinder(f"Motor/Screw{i}", (0.0155 * np.cos(t), 0.0155 * np.sin(t), 0.2068), 0.0018, 0.0012, "stainless")
        b.mesh("Motor/Plate", curved_card(0.02008, 0.170, 0.190, 0.020, -np.pi / 2 + 0.25, 12), "rating", crease=80)
        b.box("Motor/Clamp", (-0.015, 0.012, 0.168), (0.015, 0.048, 0.192), "anodised", 0.0025)
        b.cylinder("Motor/ClampScrew", (0, 0.030, 0.1935), 0.0032, 0.004, "stainless")
        b.cylinder("Motor/Rod", (0.098, 0.034, 0.180), 0.0050, 0.226, "stainless", axis="x")
        b.cylinder("Motor/Gland", (0.004, 0.010, 0.2085), 0.0030, 0.006, "black", edge=0.0008)
        # carriage: local x, y are world offsets from the column; z follows the recorded stroke
        b.box("Carriage/Plate", (-0.020, -0.02825, 0.151), (0.020, -0.02075, 0.209), "anodised", 0.0012)
        b.box("Carriage/Block", (-0.017, -0.0545, 0.165), (0.017, -0.0285, 0.195), "black", 0.002)
        for i, (x, z) in enumerate(((-0.013, 0.157), (0.013, 0.157), (-0.013, 0.203), (0.013, 0.203))):
            b.cylinder(f"Carriage/Screw{i}", (x, -0.0290, z), 0.0027, 0.0026, "stainless", axis="y")
        b.cylinder("Carriage/Gland", (-0.008, -0.0415, 0.1965), 0.0030, 0.006, "black", edge=0.0008)
        b.cylinder("Carriage/Knob", (0, -0.0575, 0.180), 0.0085, 0.010, "black", axis="y", edge=0.0012, sections=12)
        self.lead = write_mesh(b.stage, "/World/Lead", *motor_lead((0.356, -0.1, 0.06)), b.looks["pad"])

    def _digits(self):
        """Seven-segment liquid crystal digits on the thermometer's sloped face."""
        wide, tall, half, lean, middle = 0.0105, 0.0190, 0.00125, 0.10, 0.0334
        self.digits = []
        for k, x in enumerate((-0.0185, -0.0030, 0.0150)):
            segments = []
            for letter, u, w in zip("abcdefg", (0, 1, 1, 0, -1, -1, 0), (1, 0.5, -0.5, -1, -0.5, 0.5, 0)):
                end = (tall / 4 if u else wide / 2) - 0.0004
                tip = end - half
                bar = np.array([(-end, 0), (-tip, -half), (tip, -half), (end, 0), (tip, half), (-tip, half)])
                if u:
                    bar = bar @ [[0, 1], [-1, 0]]  # upright
                points = (bar + (u * wide / 2, w * tall / 2)) @ [[1, 0], [lean, 1]] + (x, middle)
                fan = np.array([(0, i, i + 1) for i in range(1, 5)])
                prim = self.b.mesh(f"Display/D{k}_{letter}", Part(on_meter_face(points, 0.0006), fan, None, points), "ink")
                segments.append((letter, prim.CreateVisibilityAttr()))
            self.digits.append(segments)
        x, s = 0.0056, middle - tall / 2
        dot = [(x - 0.0014, s - 0.0013), (x + 0.0014, s - 0.0013), (x + 0.0014, s + 0.0015), (x - 0.0014, s + 0.0015)]
        self.b.quad("Display/Point", on_meter_face(dot, 0.0006), "ink")

    def _robot(self):
        self.station = Glass(self.cfg)
        model = self.station.model
        self.links, self.hand = [], []
        for i in range(8):
            self.links.append((model.body(f"r_panda_link{i}").id, _transform(self.b.stage, f"/World/Arm/Link{i}")))
            # the Panda package ships only collision hulls for its base and flange
            file = f"franka_panda/meshes/visual/link{i}.obj"
            if i in (0, 7):
                file = f"dual_fr3_linker_l20/meshes/fr3v2/visual/link{i}.dae"
            for look, part in link_parts(ROBOTS / file).items():
                self.b.mesh(f"Arm/Link{i}/{look}", part, look, crease=32)
        for i in range(model.ngeom):
            name = model.geom(i).name
            if model.geom_rgba[i, 3] > 0 and "_panda_link" not in name:
                self.hand.append((i, _transform(self.b.stage, f"/World/Hand/{name}")))
                self.b.mesh(f"Hand/{name}/Visual", *hand_part(model, i), crease=32)

    # -------------------------------------------------------- time samples

    def move_robot(self, joints, code):
        model, data = self.station.model, self.station.data
        data.qpos[:] = joints[:model.nq]
        mujoco.mj_kinematics(model, data)
        for body, pose in self.links:
            pose(np.r_[data.xpos[body], data.xquat[body][[1, 2, 3, 0]]], code)
        turns = Rotation.from_matrix(data.geom_xmat.reshape(-1, 3, 3)).as_quat()
        for geom, pose in self.hand:
            pose(np.r_[data.geom_xpos[geom], turns[geom]], code)

    def move_bench(self, source, target, stirrer, code):
        upright = (0, 0, 0, 1)
        for name, pose in (("Source", source), ("Receiver", target), ("Stirrer", stirrer), ("Motor", np.r_[stirrer[:3], upright]),
                           ("Carriage", np.r_[COLUMN, stirrer[2], upright])):
            self.pose[name](pose, code)
        lead = motor_lead(stirrer)
        set_points(self.lead, lead.v, lead.n, code)

    def show_temperature(self, value, code):
        lit = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
        for segments, digit in zip(self.digits, f"{round(10 * value):03d}"):
            for letter, visibility in segments:
                visibility.Set("inherited" if letter in lit[int(digit)] else "invisible", code)

    def add_water(self, frames):
        """``frames`` yields (points per instant, faces, corner normals, uv) in order; the topology changes every frame."""
        code, water = 0, None
        for instants, f, normals, uv in frames:
            for points in instants:
                if water is None:
                    water = write_mesh(self.b.stage, "/World/Water", points, f, normals, uv, self.b.looks["water"])
                set_points(water, points, normals, code)
                water.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)), code)
                water.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(f.ravel().astype(np.int32)), code)
                water.GetPrim().GetAttribute("primvars:st").Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)), code)
                code += 1


# ---------------------------------------------------------------- camera


def ease(t, start, duration):
    u = np.clip((t - start) / duration, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def view(t):
    """Eye, aim, frame height at the aim (m), f-number."""
    if t < CUTS[0]:  # bench-height view of the whole pour, easing in as the arm lifts the glass
        u = ease(t, 0.2, 2.6)
        eye = (1 - u) * np.array([0.360, -1.220, 0.358]) + u * np.array([0.388, -1.100, 0.298])
        aim = (1 - u) * np.array([0.315, -0.060, 0.155]) + u * np.array([0.338, -0.085, 0.139])
        return eye, aim, 0.370 - 0.064 * u, 5.6
    if t < CUTS[1]:  # close on both glasses while the paddle goes in and the colours fold together
        u = np.clip((t - CUTS[0]) / (CUTS[1] - CUTS[0]), 0, 1)
        eye = np.array([0.624, -0.795, 0.268]) + u * np.array([-0.030, 0.022, -0.010])
        aim = np.array([0.366, -0.100, 0.092]) + u * np.array([0.002, 0.0, -0.004])
        return eye, aim, 0.214 - 0.012 * u, 7.1
    u = np.clip((t - CUTS[1]) / 7.0, 0, 1)  # the whole station from higher up, still stirring
    eye = np.array([0.575, -1.055, 0.500]) + u * np.array([0.020, 0.020, -0.020])
    return eye, np.array([0.333, -0.055, 0.126]), 0.350 - 0.016 * u, 5.6


# ---------------------------------------------------------------- export


def probe_reading(h5, index, window):
    """Mean recorded temperature of the water within reach of the probe since the previous reading."""
    total, count = 0.0, 0
    for i in range(max(index - window + 1, 0), index + 1, 2):
        frame = h5[str(i)]
        at = frame["target"][:3] + 0.0335 * PROBE_SIDE + (0, 0, PROBE_HEIGHT)
        near = np.linalg.norm(frame["xyz"][:] - at, axis=1) < PROBE_REACH
        total, count = total + frame["temperature"][:][near].sum(dtype=float), count + int(near.sum())
    return total / count if count else COLD


def export(capture: Path, out: Path, frames, instants: int) -> Path:
    """Write ``shot.usdc`` for the given recorded frames.

    Each frame holds ``instants`` consecutive time codes spread over the open shutter. The robot uses the 960 Hz
    joint record at those instants.
    """
    cfg = yaml.safe_load((capture / "config.yaml").read_text())
    report = json.loads((capture / "summary.json").read_text())
    if not report["native_verification"] or not report.get("grasp", {}).get("success"):
        raise ValueError("the film needs a verified recording")
    fps, record = report["fps"], capture / "states.h5"
    out.mkdir(parents=True)
    stage = new_stage(out / "shot.usdc", frames=len(frames) * instants, fps=fps)
    shot = Shot(stage, out / "maps", cfg)
    offsets = ((np.arange(instants) + 0.5) / instants - 0.5) * SHUTTER
    eyes, aims, spans, stops = map(np.array, zip(*(view(i / fps) for i in frames for _ in offsets)))
    lens = 20.25 * np.linalg.norm(aims - eyes, axis=1) / spans
    film_camera(stage, "/World/ReleaseCamera", eyes, aims, aims, lens, stops)
    refresh, readings = round(REFRESH_S * fps), {}
    with h5py.File(record) as h5:
        rate = h5.attrs["contact_rate_hz"]
        for code, (index, offset) in enumerate((i, offset) for i in frames for offset in offsets):
            held = index // refresh * refresh
            if held not in readings:
                readings[held] = probe_reading(h5, held, refresh)
            shot.move_robot(h5["contact"][np.clip(round((index + offset) * rate / fps), 0, len(h5["contact"]) - 1)], code)
            shot.move_bench(*poses_between(h5, index, offset), code)
            shot.show_temperature(readings[held], code)
    job = partial(water_frame, record=record, cfg=cfg, offsets=offsets, fps=fps)
    with get_context("spawn").Pool(min(12, len(frames))) as pool:
        shot.add_water(pool.starmap(job, zip(frames, eyes[::instants]), chunksize=1))
    stage.GetRootLayer().Save()
    return out / "shot.usdc"
