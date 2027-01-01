"""A timber-framed work bay around the recorded robots, hammer and offcut."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from demos.industrial.insole_trimming.replay import (
    CARBON,
    CERAMIC,
    RUBBER,
    STEEL,
    Replay,
)
from demos.industrial.measure_board.finishes import MAPS, planar
from demos.industrial.measure_board.scene import L, T, W
from litchisim.render.ovrtx.film import (
    area_light,
    look_at,
    matrix,
    omni_surface,
    write_mesh,
)
from litchisim.render.ovrtx.solids import (
    Part,
    crease_normals,
    lathe,
    merge,
    rounded_box,
    tube,
)
from litchisim.render.ovrtx.workshop import Workshop

from . import maps
from .scene import M
from .tools import (
    BAND,
    BLACK,
    BRASS,
    IRON,
    POLISH,
    RECESS,
    ZINC,
    lining,
    opening,
    pierce,
)

BENCH = np.array([1740.0, 1300.0])
PLANKS = 9
MAT = np.array([428.0, 300.0])
WALL = 1.26
COUNTER = 0.03
PANEL = np.array([8.6, 82.0])
# The window opening (y, z) and the direction towards the sun, in metres.
SASH = (0.36, 1.22), (0.76, 1.76)
SUN = np.array([-1.60, 0.72, 1.15])
# Finish of every colour that the recorded robots and tools already carry.
ROLE = {
    (CERAMIC, ""): ("shell", 0.30),
    (CARBON, ""): ("carbon", 0.30),
    (RUBBER, "rubber"): ("pad", 0.06),
    (STEEL, ""): ("fitting", 0.09),
    (POLISH, "metal"): ("steel", 0.050),
    (ZINC, "metal"): ("zinc", 0.034),
    (BLACK, "rubber"): ("grip", 0.055),
    (BAND, "rubber"): ("band", 0.055),
    (BRASS, "metal"): ("trim", 0.05),
    (RECESS, "metal"): ("recess", 0.05),
}


def turn(degrees, axis="z"):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    k = {"z": 0, "x": 1, "y": 2}[axis]
    return np.roll(r, (k, k), (0, 1))


def slab(outline, thickness):
    """A flat convex plate in the xz plane."""
    p, n = np.asarray(outline, float), len(outline)
    i = np.arange(n)
    j = (i + 1) % n
    fan = np.c_[0 * i[2:], i[1:-1], i[2:]]
    v = np.vstack([np.c_[p[:, 0], np.full(n, y), p[:, 1]] for y in (-thickness / 2, thickness / 2)])
    f = np.vstack((fan, fan[:, ::-1] + n, np.c_[i, j + n, j], np.c_[i, i + n, j + n]))
    corners = v[f]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return Part(corners.reshape(-1, 3), np.arange(3 * len(f)).reshape(-1, 3), np.repeat(normal, 3, 0),
                corners.reshape(-1, 3)[:, [0, 2]])


class Bay(Replay):
    """Recorded poses with photographic finishes. Lights live in a separate layer."""

    def __init__(self, path, model, poses, fps):
        Workshop.__init__(self, path, len(poses))
        self.m, self.poses, self.fps = model, poses, float(fps)
        self.s.SetDefaultPrim(self.s.GetPrimAtPath("/World"))
        self.s.SetFramesPerSecond(self.fps)
        self.s.SetTimeCodesPerSecond(self.fps)
        self.finishes = {}
        self.rng = np.random.default_rng(5)
        self.shift = np.zeros(3)
        self.folder = Path(path).resolve().parent
        self.textures = self.folder / "maps"
        self.textures.mkdir()
        self.looks = self.finish()

    def finish(self):
        out = self.textures
        jobs = {
            "offcut": lambda: maps.offcut(out),
            "bench": lambda: maps.bench(out, BENCH, PLANKS),
            "head": lambda: maps.head(out),
            "shaft": lambda: maps.shaft(out),
            "panel": lambda: maps.panel(out, PANEL),
            "steel": lambda: maps.steel(out),
            "shell": lambda: maps.housing(out),
            "painted": lambda: maps.painted(out),
            "lumber": lambda: maps.lumber(out),
            "mat": lambda: maps.mat(out, MAT),
        }
        with ThreadPoolExecutor(5) as pool:
            made = dict(zip(jobs, pool.map(lambda job: job(), jobs.values()), strict=True))
        for name in ("rubber_normal.jpg", "rubber_rough.jpg", "shop.hdr"):
            shutil.copyfile(MAPS / name, out / name)
        rubber = {"rough": out / "rubber_rough.jpg", "normal": out / "rubber_normal.jpg"}
        shell, steel = made["shell"], made["steel"]
        plain = {k: shell[k] for k in ("rough", "normal")}
        worn = {k: steel[k] for k in ("rough", "normal")}

        def look(name, textures=None, **inputs):
            slots = {
                "color": "diffuse_reflection_color_image",
                "rough": "specular_reflection_roughness_image",
                "normal": "geometry_normal_image",
            }
            inputs |= {slots[k]: v for k, v in (textures or {}).items()}
            if "color" in inputs:
                inputs["diffuse_reflection_color"] = inputs.pop("color")
            if "gloss" in inputs:
                inputs["specular_reflection_roughness"] = inputs.pop("gloss")
            return omni_surface(self.s, f"/World/Looks/{name}", **inputs)

        metal = {"metalness": 1.0}
        return {
            "offcut": look("offcut", made["offcut"], specular_reflection_weight=0.55),
            "bench": look("bench", made["bench"], specular_reflection_weight=0.8),
            "head": look("head", made["head"], **metal),
            "shaft": look("shaft", made["shaft"], **metal),
            "steel": look("steel", steel, **metal),
            "zinc": look("zinc", worn, color=(0.46, 0.47, 0.475), **metal),
            "recess": look("recess", made["panel"], **metal),
            "shell": look("shell", shell, specular_reflection_weight=0.9),
            "carbon": look("carbon", plain, color=(0.028, 0.030, 0.033)),
            "fitting": look("fitting", worn, color=(0.42, 0.43, 0.44), **metal),
            "pad": look("pad", rubber, color=(0.030, 0.033, 0.038)),
            "grip": look("grip", rubber, color=(0.018, 0.019, 0.021), specular_reflection_weight=0.55),
            "band": look("band", rubber, color=(0.024, 0.032, 0.034), specular_reflection_weight=0.55),
            "trim": look("trim", color=(0.56, 0.30, 0.035), gloss=0.42),
            "brass": look("brass", worn, color=(0.640, 0.455, 0.215), **metal),
            "painted": look("painted", made["painted"], specular_reflection_weight=0.5),
            "lumber": look("lumber", made["lumber"], specular_reflection_weight=0.4),
            "mat": look("mat", made["mat"], specular_reflection_weight=0.5),
            "cabinet": look("cabinet", plain, color=(0.075, 0.110, 0.118)),
            "crate": look("crate", plain, color=(0.300, 0.060, 0.035)),
            "tin": look("tin", worn, color=(0.55, 0.55, 0.54), **metal),
            "label": look("label", color=(0.52, 0.43, 0.27), gloss=0.55),
            "cream": look("cream", color=(0.60, 0.52, 0.36), gloss=0.38),
            "orange": look("orange", color=(0.60, 0.17, 0.02), gloss=0.40),
            "handle": look("handle", color=(0.265, 0.125, 0.055), gloss=0.34),
            "dark": look("dark", color=(0.018, 0.017, 0.016), gloss=0.60),
            "floor": look("floor", color=(0.20, 0.19, 0.175), gloss=0.75),
            "raw": look("raw", color=(0.66, 0.46, 0.27), gloss=0.60),
            "fibre": look("fibre", color=(0.17, 0.085, 0.036), gloss=0.80),
            "glass": look(
                "glass",
                color=(0.0, 0.0, 0.0),
                gloss=0.04,
                diffuse_reflection_weight=0.0,
                specular_transmission_weight=1.0,
                specular_transmission_color=(0.93, 0.97, 0.95),
                thin_walled=True,
            ),
        }

    def coat(self, color, finish):
        if (color, finish) in ROLE:
            return self.looks[ROLE[color, finish][0]]
        return self.looks["steel" if finish == "metal" else "fibre"]

    def geo(self, v, f, color, finish, parent, smooth=False):
        self.count += 1
        path, f = f"{parent}/mesh{self.count}", np.asarray(f)
        if (color, finish) == (IRON, "metal"):
            # All forged parts arrive as one mesh; only the shaft is longer than the head.
            normal = crease_normals(v, f, 32)
            link = coo_matrix((np.ones(3 * len(f)), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(v),) * 2)
            part = connected_components(link, directed=False)[1][f[:, 0]]
            high = np.array([np.ptp(v[f[part == k], 2]) for k in range(part.max() + 1)])
            long = high[part] > 100 * M
            self.forged(path + "_head", v, f[~long], normal[~long])
            self.shaft(path + "_shaft", v, f[long], normal[long])
            return None
        if (color, finish) == (RECESS, "metal"):
            corner, normal = v[f] / M, crease_normals(v, f, 34)
            across = corner[:, :, 0] * np.where(corner[:, :, 1] < 0, 1, -1)
            uv = np.stack((across / PANEL[0] + 0.5, (corner[:, :, 2] - 96.7) / PANEL[1] + 0.5), -1)
            return write_mesh(self.s, path, v, f, normal, uv, self.looks["recess"])
        tool = parent in (self.links_of("hammer"), self.links_of("nail"))
        look, span = ROLE.get((color, finish), ("fibre", 0.05))
        normal = crease_normals(v, f, 34 if tool else 42) if smooth or tool else None
        if normal is None:
            corner = v[f]
            normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
            normal = np.repeat(normal[:, None], 3, 1)
        return write_mesh(self.s, path, v, f, normal, planar(v, f, span), self.looks[look])

    def links_of(self, name):
        return f"/World/Link{self.m.body(name).id}"

    def forged(self, path, v, f, normal):
        corner = v[f] / M
        flat = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        axis = np.argmax(abs(flat), axis=1)
        sign = np.where((flat * normal.mean(1)).sum(1) < 0, -1, 1)
        sign = np.where(np.take_along_axis(flat, axis[:, None], 1)[:, 0] * sign < 0, -1, 1)
        uv = np.empty((len(f), 3, 2))
        for key in maps.HEAD.charts:
            here = (axis == key[0]) & (sign == key[1])
            uv[here] = maps.chart(maps.HEAD, key, corner[here].reshape(-1, 3)).reshape(-1, 3, 2)
        write_mesh(self.s, path, v, f, normal, uv, self.looks["head"])

    def shaft(self, path, v, f, normal):
        corner = v[f] / M
        side = abs(normal[:, :, 0].mean(1)) > abs(normal[:, :, 1].mean(1))
        across = np.where(side[:, None], corner[:, :, 1] + 45, corner[:, :, 0] + 15)
        uv = np.stack((across / 80, (corner[:, :, 2] - 15) / 160), axis=-1)
        write_mesh(self.s, path, v, f, normal, uv, self.looks["shaft"])

    def place(self, name, part, look, *, tile=1.0, fixed=False):
        """Static dressing; every piece shows its own patch of a tiled finish."""
        uv = part.uv if fixed else part.uv + self.rng.uniform(0, 1, 2) * tile
        write_mesh(
            self.s, f"/World/Set/{name}", part.v + self.shift, part.f, part.n, uv,
            self.looks[look], tile=1.0 if fixed else tile,
        )

    def offcut(self):
        """The recorded board: same outline, rounded edges and square contact bore."""
        parent = self.anchor(self.m.body("stock").id)
        size = np.array([L, W, T])
        part = rounded_box(size, radius=0.55)
        lip, mouth = opening()
        side = len(part.v) // 6
        for i, key in enumerate((a, s) for a in range(3) for s in (-1, 1)):
            here = np.s_[i * side : (i + 1) * side]
            v, n = part.v[here], part.n[here]
            f = part.f[(part.f[:, 0] // side) == i] - i * side
            if key[0] == 2:
                v, f = pierce(v, f, key[1], lip)
                n = np.vstack((n, np.tile([0, 0, key[1]], (len(v) - len(n), 1))))
            write_mesh(
                self.s, f"{parent}/face{i}", v * M, f, n, maps.chart(maps.BOARD, key, v),
                self.looks["offcut"],
            )
        lining(self, parent, lip, mouth)

    def save(self):
        super().save()
        # The stage and its maps travel together.
        for prim in self.s.TraverseAll():
            for attribute in prim.GetAttributes():
                value = attribute.Get() if attribute.GetTypeName() == "asset" else None
                if value and Path(value.path).is_absolute():
                    local = Path(value.path).relative_to(self.folder).as_posix()
                    attribute.Set(Sdf.AssetPath("./" + local))
        self.s.GetRootLayer().Save()


def room(bay):
    pitch = BENCH[1] * M / PLANKS
    for i in range(PLANKS):
        y = (i + 0.5) * pitch - BENCH[1] * M / 2
        part = rounded_box((BENCH[0] * M, pitch - 0.0011, 0.046), (0, y, -0.023), 0.0014)
        uv = part.v[:, :2] + np.c_[0 * part.v[:, 2], 0.4 * part.v[:, 2] * np.sign(part.v[:, 1] - y)]
        bay.place(f"Plank{i}", part._replace(uv=uv / (BENCH * M) + 0.5), "bench", fixed=True)
    bay.place("Underside", rounded_box((1.70, 1.26, 0.010), (0, 0, -0.045)), "dark")
    for i, (x, y) in enumerate(((-0.78, -0.56), (0.78, -0.56), (-0.78, 0.56), (0.78, 0.56))):
        bay.place(f"Leg{i}", rounded_box((0.09, 0.09, 0.76), (x, y, -0.43)), "lumber", tile=(0.6, 0.15))
    bay.place("Floor", rounded_box((9.0, 7.0, 0.04), (0.8, -0.6, -0.83)), "floor")
    for i, z in enumerate(np.arange(-0.72, 1.7, 0.176)):
        bay.place(f"Board{i}", rounded_box((5.2, 0.018, 0.173), (0.85, WALL, z), 0.003), "painted", tile=(1.0, 0.18))
        bay.place(f"Gable{i}", rounded_box((3.4, 0.018, 0.173), radius=0.003).moved((3.45, -0.4, z), turn(90)),
                  "painted", tile=(1.0, 0.18))
    for i, x in enumerate(np.arange(-1.65, 3.4, 0.52)):
        post = rounded_box((2.5, 0.046, 0.075), radius=0.003).moved((x, WALL - 0.048, 0.42), turn(90, "y"))
        bay.place(f"Stud{i}", post, "lumber", tile=(0.6, 0.15))


def counter(bay):
    """Low cabinet along the wall, with tools in daily use."""
    bay.place("CabinetTop", rounded_box((4.4, 0.40, 0.034), (1.15, 1.00, COUNTER - 0.017), 0.003),
              "lumber", tile=(0.9, 0.30))
    bay.place("Cabinet", rounded_box((4.3, 0.34, 0.76), (1.15, 1.01, COUNTER - 0.42)), "cabinet", tile=0.3)
    for i, x in enumerate(np.arange(-0.72, 3.2, 0.52)):
        for j, (z, h) in enumerate(((-0.095, 0.15), (-0.27, 0.17), (-0.50, 0.26))):
            bay.place(f"Drawer{i}_{j}", rounded_box((0.495, 0.020, h), (x, 0.838, z), 0.003), "cabinet", tile=0.3)
            grip = tube([(x - 0.05, 0.829, z), (x - 0.048, 0.806, z), (x + 0.048, 0.806, z), (x + 0.05, 0.829, z)], 0.0045)
            bay.place(f"Pull{i}_{j}", grip, "tin", tile=0.09)

    def can(name, x, y, r, h, look):
        body = [(0, 0), (r, 0), (r * 1.03, 0.003), (r, 0.006), (r, h - 0.008), (r * 1.03, h - 0.004),
                (r * 1.03, h), (r * 0.9, h), (r * 0.88, h - 0.005), (0, h - 0.005)]
        bay.place(name, lathe(body).moved((x, y, COUNTER)), "tin", tile=0.09)
        band = [(r * 1.004, 0.016), (r * 1.004, h - 0.018)]
        bay.place(name + "Label", lathe(band).moved((x, y, COUNTER)), look)

    can("Varnish", 0.30, 0.96, 0.050, 0.125, "label")
    can("Primer", 0.42, 1.03, 0.054, 0.140, "cabinet")
    can("Oil", 0.36, 0.86, 0.032, 0.080, "crate")
    for i, (x, y, r, h) in enumerate(((0.95, 0.95, 0.040, 0.115), (1.045, 1.02, 0.043, 0.135), (1.14, 0.93, 0.036, 0.10))):
        glass = [(0, 0.002), (r * 0.96, 0.002), (r, 0.008), (r, h * 0.84), (r * 0.86, h * 0.93), (r * 0.86, h)]
        bay.place(f"Jar{i}", lathe(glass).moved((x, y, COUNTER)), "glass")
        bay.place(f"Lid{i}", lathe([(r * 0.9, h - 0.012), (r * 0.9, h + 0.004), (0, h + 0.005)]).moved((x, y, COUNTER)),
                  "tin", tile=0.09)
        rods = []
        for _ in range(110):
            a, q = bay.rng.uniform(0, 2 * np.pi), 0.70 * r * np.sqrt(bay.rng.uniform())
            c = np.array([q * np.cos(a), q * np.sin(a), bay.rng.uniform(0.010, h * (0.42 + 0.1 * i))])
            d = bay.rng.normal(size=3) * (1, 1, 0.5)
            d *= 0.26 * r / np.linalg.norm(d)
            rods.append(tube([c - d, c + d], 0.0016, 6))
        bay.place(f"Screws{i}", merge(rods).moved((x, y, COUNTER)), "brass" if i == 1 else "tin", tile=0.05)
    # A stack of planed offcuts, a tool case and a glue bottle.
    for i, (x, y, z, l, w, h, a) in enumerate(((0.02, 1.02, 0.0, 0.40, 0.11, 0.032, 3), (0.04, 1.01, 0.032, 0.34, 0.09, 0.032, -4),
                                               (0.00, 1.03, 0.064, 0.26, 0.10, 0.022, 7), (1.98, 1.00, 0.0, 0.5, 0.12, 0.04, -3),
                                               (2.02, 1.00, 0.04, 0.42, 0.10, 0.04, 5))):
        bay.place(f"Stack{i}", rounded_box((l, w, h), radius=0.0015).moved((x, y, COUNTER + z + h / 2), turn(a)),
                  "lumber", tile=(0.6, 0.15))
    case = (1.52, 1.00, COUNTER)
    bay.place("Case", rounded_box((0.42, 0.20, 0.13), (0, 0, 0.065), 0.008).moved(case, turn(-4)), "crate", tile=0.3)
    bay.place("CaseLid", rounded_box((0.424, 0.204, 0.045), (0, 0, 0.156), 0.012).moved(case, turn(-4)), "crate", tile=0.3)
    bay.place("CaseGrip", tube([(-0.09, 0, 0.178), (-0.08, 0, 0.212), (0.08, 0, 0.212), (0.09, 0, 0.178)], 0.008).moved(case, turn(-4)), "dark")
    for x in (-0.13, 0.13):
        bay.place(f"Latch{x > 0:d}", rounded_box((0.03, 0.006, 0.045), (x, -0.105, 0.128), 0.002).moved(case, turn(-4)), "tin", tile=0.09)
    glue = [(0, 0), (0.031, 0), (0.034, 0.004), (0.034, 0.12), (0.028, 0.142), (0.013, 0.152), (0.013, 0.158)]
    bay.place("Glue", lathe(glue).moved((0.70, 0.93, COUNTER)), "cream")
    bay.place("GlueTip", lathe([(0.014, 0.156), (0.014, 0.170), (0.004, 0.198), (0, 0.199)]).moved((0.70, 0.93, COUNTER)), "orange")
    # Chisels in a rack, a saw and two bar clamps hang from the studs.
    bay.place("Rack", rounded_box((0.42, 0.05, 0.022), (0.69, WALL - 0.105, 0.185), 0.002), "lumber", tile=(0.6, 0.15))
    grip = [(0, 0), (0.010, 0), (0.012, 0.01), (0.015, 0.05), (0.013, 0.085), (0.016, 0.105), (0.012, 0.118), (0, 0.12)]
    for i, x in enumerate(np.linspace(0.52, 0.86, 6)):
        at = (x, WALL - 0.105, 0.198)
        bay.place(f"Chisel{i}", lathe(grip).moved(at), "handle" if i % 3 else "orange")
        blade = rounded_box((0.010 + 0.003 * i, 0.004, 0.11), (0, 0, -0.063), 0.0008)
        bay.place(f"ChiselBlade{i}", blade.moved(at), "steel", tile=0.05)
    saw = (1.62, WALL - 0.095, 0.30)
    bay.place("SawBlade", slab([(0, -0.055), (0.46, 0.005), (0.46, 0.045), (0, 0.060)], 0.0012).moved(saw, turn(68, "y")), "steel", tile=0.12)
    loop = [(0.02, 0.055), (-0.05, 0.075), (-0.11, 0.045), (-0.10, -0.01), (-0.115, -0.06), (-0.05, -0.062), (0.02, -0.05)]
    bay.place("SawGrip", tube([(x, 0, z) for x, z in loop], 0.012, closed=True).moved(saw, turn(68, "y")), "handle")
    for i, x in enumerate((1.18, 1.30)):
        at = (x, WALL - 0.115, 0.22 + 0.03 * i)
        bay.place(f"Bar{i}", rounded_box((0.024, 0.008, 0.62), at, 0.001), "steel", tile=0.05)
        for j, z in enumerate((-0.10, 0.22)):
            bay.place(f"Jaw{i}_{j}", rounded_box((0.10, 0.018, 0.028), np.add(at, (0.045, 0, z)), 0.004), "dark")
        bay.place(f"Screw{i}", tube([np.add(at, (0.085, 0, -0.20)), np.add(at, (0.085, 0, -0.02))], 0.006), "steel", tile=0.05)
        bay.place(f"Knob{i}", lathe(grip).moved(np.add(at, (0.085, 0, -0.30))), "handle")
    bay.place("Socket", rounded_box((0.115, 0.010, 0.075), (0.18, WALL - 0.013, 0.155), 0.004), "cream")
    for i, x in enumerate((0.155, 0.205)):
        bay.place(f"Outlet{i}", rounded_box((0.034, 0.004, 0.044), (x, WALL - 0.019, 0.155), 0.0015), "label")
        slots = [rounded_box((0.003, 0.002, 0.012), (x + k * 0.007, WALL - 0.0215, 0.163), 0.0005) for k in (-1, 1)]
        slots.append(rounded_box((0.006, 0.002, 0.007), (x, WALL - 0.0215, 0.144), 0.0005))
        bay.place(f"Slots{i}", merge(slots), "dark")


def bench_tools(bay):
    """Layout tools beyond the reach of either arm."""
    mat = rounded_box((MAT[0] * M, MAT[1] * M, 0.003), (0, 0, 0.0015), 0.0008)
    uv = mat.v[:, :2] / (MAT * M) + 0.5
    at, tilt = np.array([0.084, 0.414, 0.0]), turn(-3.5)
    bay.place("Mat", mat._replace(uv=uv).moved(at, tilt), "mat", fixed=True)

    def on_mat(name, part, look, tile=1.0):
        bay.place(name, part.moved((0, 0, 0.003)).moved(at, tilt), look, tile=tile)

    on_mat("Rule", rounded_box((0.240, 0.026, 0.0016), (0.045, -0.055, 0.0068), 0.0003), "steel", 0.16)
    on_mat("Stock", rounded_box((0.022, 0.135, 0.0135), (-0.085, -0.002, 0.0068), 0.0015), "handle")
    for i, x in enumerate((-0.0965, -0.0735)):
        on_mat(f"Wearplate{i}", rounded_box((0.0012, 0.134, 0.0136), (x, -0.002, 0.0069), 0.0003), "brass", 0.05)
    for i, y in enumerate((-0.055, -0.040, -0.062)):
        on_mat(f"Rivet{i}", lathe([(0.0028, 0), (0.0028, 0.0004), (0, 0.0005)]).moved((-0.085 + 0.006 * (i - 1), y, 0.0134)), "brass", 0.05)
    marks = [rounded_box((0.00035, 0.0085 if k % 10 == 0 else 0.0055 if k % 5 == 0 else 0.0035, 0.00006),
                         (-0.070 + 0.001 * k, -0.0635 if k % 10 else -0.0625, 0.00764), 0.00002, 1) for k in range(0, 232)]
    on_mat("Graduations", merge(marks), "dark")
    pencil = tube([(-0.075, 0, 0), (0.085, 0, 0)], 0.0036, 6)
    tip = tube([(-0.095, 0, 0), (-0.092, 0, 0), (-0.075, 0, 0)], (0.0003, 0.0009, 0.0034), 12)
    for name, part, look in (("Pencil", pencil, "crate"), ("PencilTip", tip, "raw")):
        on_mat(name, part.moved((0.06, 0.055, 0.0036), turn(24)), look)
    # An open tin and a few loose nails of the same pattern as the one in the board.
    r, h, tin = 0.036, 0.030, (0.375, 0.300, 0.0)
    bay.place("Tin", lathe([(0, 0), (r, 0), (r, h), (r - 0.001, h), (r - 0.001, 0.001), (0, 0.001)]).moved(tin), "tin", tile=0.09)
    spike = lathe([(0, 0), (0.0014, 0.004), (0.0015, 0.031), (0.0049, 0.0321), (0.0052, 0.0325), (0.0050, 0.0336), (0, 0.0338)], 20)
    heap = []
    for _ in range(42):
        a, q = bay.rng.uniform(0, 2 * np.pi), 0.016 * np.sqrt(bay.rng.uniform())
        pose = turn(bay.rng.uniform(0, 360)) @ turn(bay.rng.uniform(72, 100), "y")
        heap.append(spike.moved((0, 0, -0.016)).moved((q * np.cos(a), q * np.sin(a), bay.rng.uniform(0.006, 0.026)), pose))
    bay.place("TinNails", merge(heap).moved(tin), "zinc", tile=0.034)
    for i, (x, y, a) in enumerate(((0.318, 0.262, 20), (0.345, 0.238, 118), (0.432, 0.262, 205), (0.300, 0.335, 300))):
        # Resting on the rim of the head and the point.
        lean = np.degrees(np.arcsin(0.0052 / 0.0325))
        bay.place(f"Loose{i}", spike.moved((x, y, 0.0002), turn(a) @ turn(90 - lean, "y")), "zinc", tile=0.034)
    for i, (x, y, a, turns) in enumerate(((-0.215, 0.235, 30, 2.3), (-0.245, 0.405, 100, 1.7), (-0.265, 0.330, 160, 2.8),
                                          (0.352, 0.190, 75, 1.9), (0.500, 0.330, 15, 2.2))):
        # Thin plane shavings: loose helices that open towards one end.
        t = np.linspace(0, 1, 90)
        radius = 0.0050 + 0.0065 * t**1.4
        angle = 2 * np.pi * turns * t
        curl = np.c_[radius * np.cos(angle), 0.030 * t, radius * np.sin(angle)]
        curl[:, 2] -= curl[:, 2].min()
        width = 0.0065 * np.sqrt(np.clip(np.minimum(t, 1 - t) * 9, 0.02, 1)) + 0.0008 * np.sin(23 * t)
        v = np.stack([curl + np.c_[0 * t, side * width, 0 * t] for side in (-1, 1)], 1).reshape(-1, 3)
        k = np.arange(len(t) - 1) * 2
        f = np.vstack((np.c_[k, k + 1, k + 3], np.c_[k, k + 3, k + 2]))
        n = np.repeat(np.c_[np.cos(angle), 0 * t, np.sin(angle)], 2, 0)
        bay.place(f"Shaving{i}", Part(v, f, n, v[:, :2]).moved((x, y, 0.0002), turn(a)), "raw")


def dress(bay, shift):
    room(bay)
    counter(bay)
    window(bay)
    bay.shift = np.array([shift, 0, 0])
    bench_tools(bay)


def window(bay):
    """Left wall with the sash that shapes the sun; it stays outside every shot."""
    x, (y0, y1), (z0, z1) = -1.75, SASH[0], SASH[1]
    for name, a, b, c, d in (
        ("Low", -2.6, WALL, -0.81, z0),
        ("High", -2.6, WALL, z1, 2.2),
        ("Near", -2.6, y0, z0, z1),
        ("Far", y1, WALL, z0, z1),
    ):
        bay.place(f"Side{name}", rounded_box((0.05, b - a, d - c), (x, (a + b) / 2, (c + d) / 2)), "painted")
    for i, y in enumerate(np.linspace(y0, y1, 4)[1:-1]):
        bay.place(f"Mullion{i}", rounded_box((0.03, 0.026, z1 - z0), (x, y, (z0 + z1) / 2)), "cream")
    for i, z in enumerate(np.linspace(z0, z1, 4)[1:-1]):
        bay.place(f"Bar{i}h", rounded_box((0.03, y1 - y0, 0.026), (x, (y0 + y1) / 2, z)), "cream")


def lights(path):
    """Low sun and sky through the left window, a high rear light and a warm bench lamp."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    dome = UsdLux.DomeLight.Define(stage, "/Light/Shop")
    dome.CreateTextureFileAttr(Sdf.AssetPath("./maps/shop.hdr"))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(380.0)
    UsdGeom.Xformable(dome).AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 117))
    sun = UsdLux.DistantLight.Define(stage, "/Light/Sun")
    sun.CreateIntensityAttr(4300.0)
    sun.CreateAngleAttr(0.9)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.89, 0.74))
    UsdGeom.Xformable(sun).AddTransformOp().Set(matrix(look_at(SUN, (0, 0, 0))))
    area_light(stage, "/Light/Sky", (0.98, 0.98), (-1.70, 0.79, 1.26), (0.05, 0.0, 0.0), 6500, (0.88, 0.95, 1.0))
    area_light(stage, "/Light/Rear", (1.3, 0.35), (0.45, 1.05, 1.05), (0.0, 0.0, 0.05), 6200, (0.90, 0.96, 1.0))
    area_light(stage, "/Light/Lamp", 0.10, (0.55, -0.85, 0.95), (0.0, 0.0, 0.03), 9000, (1.0, 0.74, 0.47))
    # A pale wall behind the camera fills the cheek that rolls on the wood.
    area_light(stage, "/Light/Bounce", (0.9, 0.6), (-0.55, -1.15, 0.30), (0.0, 0.0, 0.05), 1500, (1.0, 0.95, 0.88))
    area_light(stage, "/Light/Counter", (0.5, 0.12), (0.75, 0.72, 0.95), (0.75, 1.15, 0.0), 6000, (1.0, 0.78, 0.52))
    stage.GetRootLayer().Save()
