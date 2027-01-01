"""The handled objects of the lemon-tea bar and its liquid surfaces.

The origin of either vessel is at the centre of its inside floor. The
tumbler's liquid is clipped against the measured plane in that same frame.
The tap origin is the centre of the nozzle's bottom face.
"""

import numpy as np
import trimesh as tm
from pxr import UsdGeom, UsdShade, Vt
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.solids import grid_faces, rounded_box, unit
from litchisim.render.ovrtx.usd import set_mdl_surface
from litchisim.render.ovrtx.workshop import tube, verts

from ..lime_slicing import citrus

GLOW = 230.0  # lux, from inside the cut fruit
SATIN = (0.56, 0.59, 0.61)
FORGED = (0.34, 0.345, 0.35)
CHROME = (0.74, 0.745, 0.74)
RUBBER = (0.022, 0.022, 0.024)
BAKELITE = (0.030, 0.030, 0.032)
CREAM = (0.83, 0.80, 0.71)
INK = (0.025, 0.030, 0.030)
PRODUCE = (0.018, 0.155, 0.070)


def glass(w, name, tint, *, ior=1.5, depth=0.0, thin=False, frost=0.0):
    """Refractive material; ``depth`` is the path length in metres that reaches ``tint``."""
    path = f"/World/Looks/{name}"
    material = UsdShade.Material.Define(w.s, path)
    optics = dict(glass_color=tint, reflection_color=(1.0, 1.0, 1.0), thin_walled=thin, depth=depth, glass_ior=ior,
                  frosting_roughness=frost)
    set_mdl_surface(material, f"{path}/Optics", "OmniGlass.mdl", "OmniGlass", optics)
    return material


def loft(rings):
    """Closed skin over ``(stations, sides, 3)`` rings, with a fan at either end."""
    n, m = rings.shape[:2]
    wrapped = np.concatenate([rings, rings[:, :1]], 1).reshape(-1, 3)
    i, last, tip = np.arange(m), (n - 1) * (m + 1), len(wrapped)
    faces = np.vstack([grid_faces(n, m + 1), np.c_[i + 1, i, i * 0 + tip], np.c_[last + i, last + i + 1, i * 0 + tip + 1]])
    return np.vstack([wrapped, rings[0].mean(0), rings[-1].mean(0)]), faces


def superellipse(a, b, power, n=48):
    """An oval with flattened sides, as ``(n, 2)`` points."""
    t = np.arange(n) * 2 * np.pi / n
    return np.c_[a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** power, b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** power]


def board(w, centre, size):
    """A thick edge-glued hardwood block; its top is scored and wet from the last fruit."""
    part = rounded_box(size, np.subtract(centre, [0, 0, size[2] / 2 + 0.0001]), 0.0035, 5)
    v, f = part.v, part.f
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    top = face[:, 2] > 0.35 * np.linalg.norm(face, axis=1)
    end = ~top & (np.abs(face[:, 0]) > np.abs(face[:, 1]))
    corner = np.divide(centre[:2], size[:2]) - 0.5
    w.planar(v, f[top], w.photo("board"), size[:2], axes=(0, 1), offset=-corner)
    plain = dict(specular_reflection_roughness=0.5, specular_reflection_weight=0.7)
    w.planar(v, f[~top & ~end], w.photo("stave", **plain), (size[0], 0.0538), axes=(0, 2))
    w.planar(v, f[end], w.photo("endgrain", **plain), (size[1], 0.0538), axes=(1, 2))


def dispenser(w, spout, table_z, yaw):
    """A brushed tea urn on a tube stand. Returned rotateX op is in degrees about the lever pivot."""
    outer = w.parent
    w.node(outer + "/Urn", spout, Rotation.from_euler("z", yaw).as_matrix())
    floor = table_z - spout[2]
    r, cy = 0.133, 0.203
    steel = w.photo("steel", metalness=1.0, diffuse_reflection_weight=0.86, specular_reflection_anisotropy=0.5)
    # Four square legs carry two rails under the barrel and leave the glass path unobstructed.
    for x in (-0.143, 0.143):
        for y in (0.076, 0.321):
            w.block([x, y, (floor - 0.013) / 2 + 0.005], [0.017, 0.017, -0.013 - floor - 0.010], 0.0022, SATIN, "metal")
            w.block([x, y, floor + 0.006], [0.020, 0.020, 0.012], 0.003, RUBBER, "rubber")
        for z in (-0.023, floor + 0.060):
            w.block([x, 0.1985, z], [0.018, 0.226, 0.018], 0.0022, SATIN, "metal")
    for y, z in ((0.076, -0.023), (0.321, -0.023), (0.321, floor + 0.060)):
        w.block([0, y, z], [0.267, 0.018, 0.018], 0.0022, SATIN, "metal")
    body = [(0, -0.0135), (0.112, -0.0135), (0.126, -0.010), (r, -0.002)]
    for z in (0.052, 0.205):
        body += [(r, z - 0.008), (r + 0.0022, z - 0.004), (r + 0.0022, z + 0.004), (r, z + 0.008)]
    body += [(r, 0.252), (r + 0.0028, 0.255), (r + 0.0028, 0.259), (r, 0.262)]
    w.revolve([0, cy, 0], body, steel, height=0.3, turns=3.0)
    lid = [(0, 0.262), (r + 0.004, 0.262), (r + 0.005, 0.266), (r + 0.004, 0.276), (0.122, 0.283), (0.05, 0.288), (0, 0.289)]
    w.lathe([0, cy, 0], lid, BAKELITE)
    handle = np.array([[-0.045, 0, 0.284], [-0.040, 0, 0.306], [0, 0, 0.314], [0.040, 0, 0.306], [0.045, 0, 0.284]])
    w.rod(handle + [0, cy, 0], 0.0075, BAKELITE)
    for side in (-1, 1):
        grip = np.array([[0, -0.040, 0.215], [0.028, -0.034, 0.217], [0.030, 0, 0.217], [0.028, 0.034, 0.217], [0, 0.040, 0.215]])
        w.rod(grip * [side, 1, 1] + [side * (r - 0.002), cy, 0], 0.0055, CHROME, "metal")
    # A blank strip of masking tape, the way a bar marks its brews.
    a = np.linspace(-0.30, 0.22, 24)
    tape = np.c_[(r + 0.0004) * np.sin(a), cy - (r + 0.0004) * np.cos(a)]
    strip = np.vstack([np.c_[tape, np.full(24, z)] for z in (0.125, 0.148)])
    w.mesh(strip, grid_faces(2, 24), (0.78, 0.71, 0.50), "matte", smooth=True)
    # Black self-closing faucet on a chromed shank.
    for y, radius, length in ((0.069, 0.021, 0.006), (0.061, 0.017, 0.012), (0.050, 0.0135, 0.014)):
        w.disk([0, y, 0.044], radius, length, CHROME, "metal", "y", 64)
    w.disk([0, 0.024, 0.044], 0.0115, 0.050, BAKELITE, "", "y", 64)
    nozzle = [(0.0052, 0.002), (0.0060, 0), (0.0098, 0), (0.0104, 0.001), (0.0118, 0.012), (0.0126, 0.026), (0.0168, 0.033),
              (0.0174, 0.038), (0.0174, 0.055), (0.0160, 0.060), (0.0120, 0.063), (0, 0.063)]
    w.lathe([0, 0, 0], nozzle, BAKELITE)
    w.ring([0, 0, 0.0565], 0.0170, 0.0009, CHROME, "metal")
    w.disk([0, 0, 0.070], 0.0095, 0.016, BAKELITE, "", n=48)
    w.disk([0, 0, 0.078], 0.0042, 0.027, CHROME, "metal", "x", 32)
    w.parent = outer + "/Urn/Lever"
    lever = UsdGeom.Xform.Define(w.s, w.parent)
    lever.AddTranslateOp().Set((0.0, 0.0, 0.078))
    w.block([0, 0, 0.024], [0.015, 0.012, 0.055], 0.004, BAKELITE)
    w.block([0, 0, 0.065], [0.038, 0.014, 0.046], 0.0065, BAKELITE)
    w.parent = outer
    return lever.AddRotateXOp()


def tumbler(w, radius, height, base=0.006):
    """Clear cylindrical mixing glass: 2.2 mm wall, heavy foot, fire-polished lip."""
    r, h = radius, height
    outside = [(0, 0.0012 - base), (r - 0.012, 0.0010 - base), (r - 0.006, -base), (r - 0.003, -base),
               (r + 0.0008, 0.0007 - base), (r + 0.0019, 0.0020 - base), (r + 0.0022, 0.0040 - base),
               (r + 0.0022, h - 0.0022), (r + 0.0021, h - 0.0010)]
    lip = [(r + 0.0017, h - 0.0003), (r + 0.0011, h), (r + 0.0005, h - 0.0003)]
    inside = [(r + 0.0001, h - 0.0010), (r, h - 0.0022), (r, 0.0040), (r - 0.0006, 0.0018), (r - 0.0020, 0.0005),
              (r - 0.0045, 0), (0, 0)]
    # Refraction follows the triangle layout of the wall, so this one part keeps trimesh's.
    part = tm.creation.revolve(np.array(outside + lip + inside), sections=160)
    body = w.skin(part.vertices, part.faces, glass(w, "Tumbler", (0.982, 0.994, 0.988)), degrees=50.0)
    body.CreateDoubleSidedAttr(False)
    graduations(w, r + 0.0022, h, 50e-6 / (np.pi * r * r))


def numerals():
    """Screen-print figures on a 0.62 x 1 body, one stroke each, for the 200 mL marks."""

    def arc(cy, rx, ry, start, stop, n=40):
        t = np.radians(np.linspace(start, stop, n))
        return np.c_[0.31 + rx * np.cos(t), cy + ry * np.sin(t)]

    return {
        "0": arc(0.5, 0.29, 0.48, 90, 450),
        "2": np.vstack([arc(0.71, 0.28, 0.27, 165, -35), [[0.03, 0.02], [0.60, 0.02]]]),
        "4": np.array([[0.46, 0.02], [0.46, 0.98], [0.02, 0.30], [0.62, 0.30]]),
        "6": np.vstack([[[0.50, 0.96]], arc(0.30, 0.28, 0.28, 150, 510)]),
        "8": np.vstack([arc(0.74, 0.23, 0.23, -90, 270), arc(0.27, 0.28, 0.26, 90, 450)]),
    }


def graduations(w, r, h, step, facing=-1.42):
    """Printed 50 mL marks, longer and numbered every 200 mL, on the side the bar hand sees."""
    figures = numerals()

    def ink(points, width):
        """A flat strip along a 2-D polyline, wrapped around the glass."""
        t = np.arange(8 * len(points) - 7) / 8
        p = np.stack([np.interp(t, np.arange(len(points)), column) for column in np.transpose(points)], 1)
        along = unit(np.gradient(p, axis=0))
        p[[0, -1]] += along[[0, -1]] * [[-0.4 * width], [0.4 * width]]
        side = np.c_[-along[:, 1], along[:, 0]] * width / 2
        strip = np.vstack([p - side, p + side])
        angle = facing + strip[:, 0] / r
        v = np.c_[(r + 0.00012) * np.cos(angle), (r + 0.00012) * np.sin(angle), strip[:, 1]]
        w.mesh(v, grid_faces(2, len(p)), INK, "matte", smooth=True)

    for j, z in enumerate(np.arange(step, h - 0.01, step), 1):
        major = j % 4 == 0
        half = 0.0060 if major else 0.0030
        ink([[-half, z], [half, z]], 0.0007 if major else 0.00045)
        for k, digit in enumerate(str(j * 50) if major else ""):
            ink(figures[digit] * 0.0062 + [0.0088 + 0.0049 * k, z - 0.0031], 0.00075)


def paper_cup(w, radius, height, bottom_radius):
    """Tapered printed cup with a cream lining and a rolled lid bead."""
    r, h, b = radius, height, bottom_radius
    wrap = w.photo("cup", specular_reflection_weight=0.6, specular_reflection_roughness=0.42)
    w.revolve([0, 0, 0], [(b, -0.004), (b + 0.0008, -0.0035), (r + 0.0008, h)], wrap, height=h + 0.004)
    w.lathe([0, 0, 0], [(0, -0.001), (b, -0.001), (b, 0), (r - 0.00022, h), (b - 0.00022, 0), (0, 0)], CREAM)
    w.ring([0, 0, h], r + 0.0007, 0.0016, CREAM)
    w.ring([0, 0, -0.0032], b, 0.0008, CREAM)


def muddler(w, length, radius):
    """Flat nylon shoe on a stainless shaft with a ribbed grip."""
    r, h = radius, length
    shoe = [(0, 0), (r - 0.0015, 0), (r, 0.0015), (r, 0.011), (r - 0.001, 0.0125), (r * 0.6, 0.019), (r * 0.57, 0.021),
            (r * 0.57, 0.026), (0, 0.026)]
    shaft = [(0, 0.023), (0.010, 0.023), (0.010, 0.026), (0.0085, 0.035), (0.0085, h - 0.104), (0.0105, h - 0.100),
             (0.0105, h - 0.096), (0, h - 0.096)]
    rib = ((0.0136, -0.0012), (0.0129, 0), (0.0136, 0.0012))
    ribs = [(x, z + dz) for z in np.linspace(h - 0.092, h - 0.012, 16) for x, dz in rib]
    grip = [(0, h - 0.100), (0.0120, h - 0.100), (0.0136, h - 0.097), *ribs, (0.0136, h - 0.004), (0.0115, h), (0, h)]
    w.lathe([0, 0, 0], shoe, BAKELITE)
    w.lathe([0, 0, 0], shaft, CHROME, "metal")
    w.lathe([0, 0, 0], grip, RUBBER, "rubber")


def cleaver(w, span, width, grip, twist):
    """Single-bevel slicing cleaver with a cranked tang. Edge centre at the origin, back along +Z."""
    section = ((-0.00008, 0), (0.00008, 0), (0.0021, 0.016), (0.0021, width), (-0.00028, width))
    blade = tm.convex.convex_hull([(x, y, z) for y in (-span / 2, span / 2) for x, z in section])
    v, f = blade.vertices, blade.faces
    ground = v[f][:, :, 2].max(1) < 0.0161
    steel = dict(metalness=1.0, specular_reflection_anisotropy=0.45)
    satin = w.photo("blade", "steel", diffuse_reflection_weight=0.90, **steel)
    honed = w.photo("edge", diffuse_reflection_weight=0.95, **steel)
    w.planar(v, f[~ground], satin, 0.3, axes=(2, 1), offset=(0.37, 0.18))
    w.planar(v, f[ground], honed, 0.3, axes=(2, 1), offset=(0.61, 0.18))
    grip, heel = np.asarray(grip, float), span / 2
    start = grip[1] - 0.0555
    # The bolster: a flat leaf let into the heel of the blade that cranks out and rounds up to the grip.
    stations = np.array([   # x, y, half thickness, half height
        (0.0009, heel - 0.016, 0.0013, 0.0125), (0.0009, heel - 0.006, 0.0015, 0.0130), (0.0013, heel + 0.002, 0.0022, 0.0118),
        (grip[0] * 0.34, heel + 0.013, 0.0042, 0.0085), (grip[0] * 0.82, start - 0.004, 0.0052, 0.0066),
        (grip[0], start + 0.010, 0.0054, 0.0062)])
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stations[:, :2], axis=0), axis=1))]
    path = CubicSpline(u, stations)(np.linspace(0, u[-1], 56))
    along = unit(np.gradient(path[:, :2], axis=0))
    side = np.c_[along[:, 1], -along[:, 0]] * path[:, 2:3]
    c, d = superellipse(1, 1, 0.75).T
    plan = path[:, None, :2] + side[:, None] * c[:, None]
    w.mesh(*loft(np.dstack([plan, grip[2] - 0.002 + path[:, 3:] * d])), FORGED, "metal", smooth=True)
    # A moulded produce-green handle: an oval section that swells in the palm.
    u = np.linspace(0, 1, 40)
    swell = 1 + 0.07 * np.sin(np.pi * u) - 0.05 * np.exp(-(((u - 0.16) / 0.07) ** 2))
    cap = 0.75 + 0.25 * np.sqrt(np.clip(1 - np.clip((np.abs(u - 0.5) - 0.455) / 0.045, 0, 1) ** 2, 0.02, 1))
    oval = superellipse(0.0140, 0.0120, 0.7) * (swell * cap)[:, None, None]
    length = np.broadcast_to((start + 0.111 * u - grip[1])[:, None], oval.shape[:2])
    v, f = loft(np.dstack([oval[..., 0], length, oval[..., 1]]))
    w.mesh(v @ Rotation.from_euler("y", -twist, degrees=True).as_matrix() + grip, f, PRODUCE, smooth=True)


def lemon_materials(w):
    """Waxed peel and wet flesh, both translucent, on the shared citrus texture coordinates."""
    body = dict(enable_diffuse_transmission=True, subsurface_anisotropy=0.2)
    zest = w.photo("zest", **body, subsurface_weight=0.15, subsurface_scale=0.0012, subsurface_scattering_color=(1.0, 0.74, 0.18),
                   subsurface_transmission_color_image=w.maps / "zest.png", coat_weight=0.22, coat_roughness=0.22)
    pulp = w.photo("pulp", **body, subsurface_weight=0.55, subsurface_scale=0.0022, subsurface_scattering_color=(1.0, 0.80, 0.26),
                   subsurface_transmission_color_image=w.maps / "pulp.png", specular_reflection_weight=0.45,
                   coat_weight=0.10, coat_roughness=0.08,
                   # Light that has wandered through the whole fruit: keeps a half-open cut pale, as real pith is.
                   emission_weight=1.0, emission_intensity=GLOW, emission_color_image=w.maps / "pulp.png")
    return zest, pulp


class _Fluid:
    """A watertight, variable-topology surface for a recorded liquid region."""

    def __init__(self, w, tint, label, depth):
        self.m = w.geo(None, np.empty((0, 3), dtype=int), tint, "", w.parent)
        mat = glass(w, f"Liquid{w.count}_{label}", tint, ior=1.333, depth=depth)
        UsdShade.MaterialBindingAPI.Apply(self.m.GetPrim()).Bind(mat)
        self.m.CreateDoubleSidedAttr(False)
        self.m.SetNormalsInterpolation("vertex")

    def _update(self, frame, v=None, f=None, normals=None):
        if v is None:
            v = np.empty((0, 3))
            f = np.empty((0, 3), dtype=int)
            normals = v
        elif normals is None:
            normals = citrus.normals(v, f)
        self.m.GetPointsAttr().Set(verts(v), frame)
        self.m.GetNormalsAttr().Set(verts(normals), frame)
        self.m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f), 3, "i")), frame)
        self.m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), "i")), frame)


class Pool(_Fluid):
    """Intersect the reported half space n·x < level with a tumbler or frustum."""

    def __init__(
        self, w, radius=0.048, height=0.13, bottom_radius=None, paper=False, juice=False
    ):
        if juice:
            super().__init__(w, (0.965, 0.90, 0.55), "juice", 0.05)
        else:
            super().__init__(w, (0.93, 0.40, 0.065), "brew", 0.05)
        if bottom_radius is None:
            bottom_radius = 0.032 if paper else radius
        n = 96
        a = np.arange(n) * (2 * np.pi / n)
        ring = np.c_[np.cos(a), np.sin(a), a * 0]
        self.rim = np.vstack(
            [
                ring * (bottom_radius - 0.00042) + [0, 0, 0.00008],
                ring * (radius - 0.00042) + [0, 0, height],
            ]
        )
        i = np.arange(n)
        j = (i + 1) % n
        self.edges = np.vstack([np.c_[i, j], np.c_[i + n, j + n], np.c_[i, i + n]])
        self.taper = (radius - bottom_radius) / height

    def sample(self, frame, normal_local, level):
        n = np.asarray(normal_local, dtype=float)
        d = self.rim @ n - float(level)
        if d.min() > -1e-6:
            self._update(frame)
            return
        a, b = self.edges.T
        take = (d[a] < 0) != (d[b] < 0)
        i, j = a[take], b[take]
        t = d[i] / (d[i] - d[j])
        cut = self.rim[i] + (self.rim[j] - self.rim[i]) * t[:, None]
        v = np.vstack([self.rim[d < 0], cut])
        if len(v) < 4:
            self._update(frame)
            return
        hull = ConvexHull(v)
        f = hull.simplices.copy()
        u1, u2, u3 = v[f].transpose(1, 0, 2)
        flat = hull.equations[:, :3]
        flip = (np.cross(u2 - u1, u3 - u1) * flat).sum(1) < 0
        f[flip] = f[flip, ::-1]
        # Smooth the curved sides only. Split the boundary to retain sharp
        # normals on the free surface without introducing a visible seam.
        lid = (np.abs(flat[:, 2]) > 0.9999) | (flat @ n > 0.999999)
        normals = v.copy()
        normals[:, 2] = -self.taper * np.linalg.norm(v[:, :2], axis=1)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-12)
        lid_faces = f[lid]
        m = len(v)
        self._update(
            frame,
            np.vstack([v, v[lid_faces].reshape(-1, 3)]),
            np.vstack([f[~lid], np.arange(lid_faces.size).reshape(-1, 3) + m]),
            np.vstack([normals, np.repeat(flat[lid], 3, axis=0)]),
        )


class Stream(_Fluid):
    """Turn ordered liquid parcels into free jet sections and separated drops."""

    def __init__(self, w, outlet=None):
        self.outlet = outlet
        super().__init__(w, (0.97, 0.66, 0.30), "jet", 0.05)
        self.ball = tm.creation.icosphere(subdivisions=1)

    def sample(self, frame, position, amount, tick):
        v, f = [], []
        p = np.asarray(position, dtype=float)
        amount = np.asarray(amount, dtype=float).ravel()
        j = (np.arange(len(p)) + int(tick)) % len(p)
        js = np.where(amount[j] > 1e-13)[0]
        if not len(js):
            self._update(frame)
            return
        cuts = (
            np.flatnonzero(
                (np.diff(js) > 1)
                | (np.linalg.norm(np.diff(p[j[js]], axis=0), axis=1) > 0.028)
            )
            + 1
        )
        count = 0
        for run in np.split(j[js], cuts):
            x = p[run]
            q = amount[run]
            if len(x) < 3 or np.linalg.norm(x[0] - x[-1]) < 0.002:
                r = (q.sum() * 3 / (4 * np.pi)) ** (1 / 3)
                pts = self.ball.vertices * r + np.average(x, axis=0, weights=q)
                faces = self.ball.faces
            else:
                spacing = np.linalg.norm(np.gradient(x, axis=0), axis=1)
                r = np.clip(
                    np.sqrt(q / (np.pi * np.maximum(spacing, 1e-7))), 0.00014, 0.007
                )
                sel = np.unique(
                    np.r_[np.arange(0, len(x), max(1, len(x) // 56)), len(x) - 1]
                )
                x, r = x[sel], r[sel]
                # Flight has already advanced the newest section one tick.
                # Only that slot can reach back to the fixed tap.
                attached = self.outlet is not None and run[-1] == j[-1]
                if attached:
                    length = np.linalg.norm(self.outlet - x[-1])
                    # Use centred spacing at the last sample and preserve
                    # the section's mean area (issued volume / travel).
                    area = q[-1] / length
                    end_area = 2 * q[-1] / (length + spacing[-1])
                    r[-1] = np.sqrt(end_area / np.pi)
                    r = np.append(r, np.sqrt((2 * area - end_area) / np.pi))
                    x = np.vstack([x, self.outlet])
                pts, faces = tube(x, r[:, None, None], 12)
                if attached:
                    # Give the flat inlet cap its own normals.
                    pts = np.vstack([pts, pts[-12:]])
                pts = np.vstack([pts, x[0], x[-1]])
                i = np.arange(12)
                j2 = (i + 1) % 12
                k = len(pts) - 14
                faces = np.vstack(
                    [
                        faces,
                        np.c_[j2, i, i * 0 + k + 12],
                        np.c_[i + k, j2 + k, i * 0 + k + 13],
                    ]
                )
            v.append(pts)
            f.append(faces + count)
            count += len(pts)
        self._update(frame, np.vstack(v), np.vstack(f))
