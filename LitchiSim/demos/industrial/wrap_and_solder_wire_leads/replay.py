"""The recorded film as a time-sampled USD stage: nothing here moves except as recorded.

Leads are PVC tubes along their simulated centrelines with seven tinned strands at the stripped end. Tweezers, iron
and solder wire are drawn round their simulated shapes at their recorded poses. The solder is the recorded pool
surface with a finish that follows the joint's recorded liquid fraction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import splu

from litchisim.render.ovrtx.film import film_camera, new_stage
from litchisim.render.ovrtx.solids import Part, creased, grid_faces, lathe, unit

from . import surfaces
from .fixture_look import add_fixture
from .shapes import Prop, facet_uv, placed, rounded_outline, smooth_normals, soft_tube
from .tweezers import SIDES

FINISHES = 9                # steps between frozen and molten solder


def add_camera(stage, shots, frames):
    """The one camera, cutting between ``render.look.shots``; each shot moves evenly between its two ends.

    The last shot stays at its end for as long as the record goes on.
    """
    def view(frame):
        shot = next((s for s in shots if frame < s["frames"][1]), shots[-1])
        first, end = shot["frames"]
        u = min((frame - first) / (end - 1 - first), 1.0)

        def at(key):
            value = np.asarray(shot[key], float)
            return (1 - u) * value[0] + u * value[1] if value.ndim == 2 else value

        return at("position"), at("target"), at("focus" if "focus" in shot else "target"), shot["focal_length_mm"], shot["f_stop"]

    film_camera(stage, "/World/MainCamera", *map(np.array, zip(*map(view, frames))))


# ---------------------------------------------------------------- leads
def lead_shape(nodes, strip, wire) -> list[Part]:
    """The jacket of one lead and its seven strands; ``strip`` is the node where the jacket ends."""
    path = CubicSpline(np.arange(len(nodes)), nodes.astype(float))
    covered = np.linspace(0, strip, 8 * strip + 1)
    bare = np.linspace(strip - 0.15, len(nodes) - 1, 14 * (len(nodes) - 1 - strip) + 2)
    radius = np.full(len(covered), float(wire["jacket"]["outer_diameter"]) / 2)
    radius[-1] *= 0.93                                                      # the stripper's blade leaves a rounded end
    along = unit(path(np.r_[covered, bare], 1))
    side, sides = np.array([0.0, 0.0, 1.0]), []
    for t in along:                                                         # carried along the lead without twist
        side = unit(side - t * (t @ side))
        sides.append(side)
    n = np.array(sides)[len(covered):]
    b = np.cross(along[len(covered):], n)
    core, strand = path(bare), float(wire["strand_diameter"]) / 2
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(core, axis=0), axis=1))]
    lay = 12 * float(wire["bundle_diameter"])
    parts = [soft_tube(path(covered), radius, 28), soft_tube(core, strand, 14)]
    for k in range(6):
        angle = 2 * np.pi * (k / 6 + length / lay)[:, None]
        parts.append(soft_tube(core + 2 * strand * (np.cos(angle) * n + np.sin(angle) * b), strand, 14))
    return parts


def add_leads(stage, palette, cfg, rec, frames):
    counts = rec["wire_counts"]
    nodes = np.split(rec["wires"], np.cumsum(counts)[:-1], axis=1)
    kinds = np.split(rec["wire_kinds"], np.cumsum(counts - 1)[:-1])
    for name, line, kind in zip(rec["wire_names"], nodes, kinds):
        lead, strip = Prop(stage, palette, f"/World/Leads/{name}"), list(kind).index("bare")
        jacket, *strands = zip(*(lead_shape(line[f], strip, cfg["wire_material"]) for f in frames))
        lead.moving(jacket, f"jacket_{name}")
        for strand in strands:
            lead.moving(strand, "copper")


# ---------------------------------------------------------------- tools
def tweezer_leaf(length, side) -> Part:
    """One leg: a smooth taper inside the simulated stepped boxes; the gripping face is their common plane x = 0."""
    z = np.unique(np.r_[np.linspace(0, 0.010, 6), np.linspace(0.010, 0.060, 40), np.linspace(0.060, length - 0.006, 14)])
    w = np.interp(z, [0, 0.0098, 0.0345], [0.0003, 0.0004, 0.0012])         # half width
    w += 0.0033 * np.sin(np.pi / 2 * np.clip((z - 0.0345) / 0.0215, 0, 1)) ** 1.5
    t = np.interp(z, [0, 0.010, 0.012, 0.035, 0.037], [0.0006, 0.0006, 0.0009, 0.0009, 0.0012])
    e = 0.00012                                                             # edge break
    x = np.stack([0 * t + e, t - e, t, t, t - e, 0 * t + e, 0 * t, 0 * t, 0 * t + e], 1)
    y = np.stack([-w, -w, e - w, w - e, w, w, w - e, e - w, -w], 1)
    v = np.dstack([side * x, y, np.broadcast_to(z[:, None] - length, x.shape)]).reshape(-1, 3)
    fan = np.c_[np.zeros(6, int), np.arange(1, 7), np.arange(2, 8)]
    f = np.concatenate([grid_faces(len(z), 9), fan[:, ::-1], fan + len(v) - 9])
    return facet_uv(creased(v, f if side > 0 else f[:, ::-1], 25.0))


def add_tweezers(stage, palette, length, poses):
    """``poses`` holds the body and the two legs on every frame."""
    body = Prop(stage, palette, "/World/Tweezers", poses[:, 0])
    body.box((-0.0014, -0.0048, length - 0.008), (0.0014, 0.0048, length), "stainless", 0.0005, 0.02)
    for k, (tag, side) in enumerate(SIDES):
        leg = body.child(f"leg_{tag}", np.linalg.inv(poses[:, 0]) @ poses[:, 1 + k])
        leg.mesh(tweezer_leaf(length, side), "stainless", 0.02)
        for z in 0.052 - length + 0.0022 * np.arange(11):                   # grip grooves where the fingers press
            leg.box((side * 0.00118, -0.0036, z), (side * 0.00121, 0.0036, z + 0.0006), "steel", 0.00001)
    return body


def concave_envelope(z, r):
    """Smallest concave outline over ``r(z)``."""
    hull = [0]
    for i in range(1, len(z)):
        while len(hull) > 1:
            a, b = hull[-2:]
            if (r[b] - r[a]) * (z[i] - z[a]) > (r[i] - r[a]) * (z[b] - z[a]):
                break
            hull.pop()
        hull.append(i)
    return np.interp(z, z[hull], r[hull])


def iron_outline(segments, z):
    """Radii of the iron: a straight cone over the simulated tip's spheres, then its barrel, collar and handle as
    cylinders with broken edges."""
    r, edge = np.zeros_like(z), 0.0007
    for z0, z1, radius in segments:
        if z0 < 0.006:
            r = np.maximum(r, np.sqrt(np.clip(radius ** 2 - (z - (z0 + z1) / 2) ** 2, 0.0, None)))
        else:
            past = np.maximum(0.0, np.maximum(z0 + edge - z, z - (z1 - edge)))
            r = np.maximum(r, np.where(past <= edge, radius - edge + np.sqrt(np.clip(edge ** 2 - past ** 2, 0.0, None)), 0.0))
    tip = z < 0.012
    r[tip] = concave_envelope(z[tip], r[tip])
    return r


def add_iron(stage, palette, path, spec, pose):
    iron, hot = Prop(stage, palette, path, pose), 0.035
    segments = np.asarray(spec["segments"], float)
    end = segments[:, 1].max()
    breaks = np.array([hot, 0.047, 0.118, 0.137])
    z = np.unique(np.r_[np.linspace(0, 0.012, 120), np.linspace(0.012, end, 600), breaks, breaks + 1e-6])
    r = iron_outline(segments, z)
    r[(z > 0.050) & (z < 0.118) & (np.sin(2 * np.pi * z / 0.0042) > 0.35)] -= 0.00035          # the grip's rings
    metal = palette.mapped("iron", lambda: surfaces.iron(hot, float(spec["tinned"])), 1.0)
    for lo, hi, material in zip((0.0, *breaks), (*breaks, end), (metal, "collar", "grip", "collar", "black")):
        inside = (z >= lo) & (z <= hi)
        part = lathe(np.c_[r, z][inside], 96)
        turn = part.uv[:, 0] / part.uv[:, 0].max()
        iron.mesh((part.v, part.f, smooth_normals(part.v, part.f), np.c_[turn, part.v[:, 2] / hot]), material)
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):                 # knurled nut
        iron.turned(*rounded_outline(-0.0035, 0.0035, 0.00035, 0.00012), "collar",
                    (0.0049 * np.cos(a), 0.0049 * np.sin(a), 0.041), sections=8)
    return iron


def add_tools(stage, palette, cfg, rec, frames):
    """Tweezers while the leads are wrapped, then iron and solder wire; until then the iron waits in its stand."""
    soldering = rec["shot"][frames] == 1
    add_tweezers(stage, palette, float(cfg["tweezers"]["length"]), rec["tweezers"][frames]).show(~soldering)
    add_iron(stage, palette, "/World/Iron", cfg["iron"], rec["iron"][frames]).show(soldering)
    in_stand = placed((0.865, 0.475, 0.0022), yaw=8) @ placed((0, 0.026, 0.0255), roll=53.13)
    add_iron(stage, palette, "/World/IronInStand", cfg["iron"], in_stand).show(~soldering)

    wire = Prop(stage, palette, "/World/SolderWire", rec["stick"][frames])
    radius, tail = float(cfg["solder_wire"]["radius"]), float(cfg["solder_wire"]["tail"])
    a = np.linspace(0, np.pi / 2, 7)
    ends = np.r_[np.sin(a), np.cos(a)] * radius
    bars = [lathe(np.c_[ends, np.r_[radius - tail - radius * np.cos(a), free - radius + radius * np.sin(a)]], 24)
            for free in np.maximum(rec["stick_free"][frames], 2 * radius).astype(float)]
    wire.moving([bar._replace(n=smooth_normals(bar.v, bar.f)) for bar in bars], "solder_wire")
    wire.show(soldering)


# ---------------------------------------------------------------- solder
def taut_surface(v, f, cutoff, cell=4e-5):
    """A recorded pool surface without features narrower than about ``cutoff`` (m), at the same volume.

    Marching cubes on the nearly binary phase field leaves voxel steps that a mirror finish shows as crumpled foil,
    where the liquid is drawn taut. This is a biharmonic low-pass; the volume it takes goes back as one even offset
    along the normals. Returns (vertices, normals).
    """
    def volume(p):
        return np.einsum("ij,ij->", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])) / 6

    start, end = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
    edges = sparse.coo_matrix((np.ones(2 * len(start)), (np.r_[start, end], np.r_[end, start])), (len(v), len(v))).tocsr()
    edges.data[:] = 1.0
    laplacian = sparse.eye(len(v)) - sparse.diags(1.0 / np.asarray(edges.sum(1)).ravel()) @ edges
    k = (2 * np.pi * cell / cutoff) ** 2 / 4                                # its eigenvalue at that wavelength
    centre = v.mean(0)
    v = v - centre
    p = splu((sparse.eye(len(v)) + laplacian @ laplacian / k ** 2).tocsc()).solve(v)
    for _ in range(4):
        area = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum() / 2
        p += smooth_normals(p, f) * (volume(v) - volume(p)) / area
    return p + centre, smooth_normals(p, f)


def add_solder(stage, palette, spec, rec, frames):
    """Each recorded pool surface on the frames that show it, mirror bright while molten and satin once frozen."""
    def blend(u, key):
        return (1 - u) * np.asarray(spec["frozen"][key]) + u * np.asarray(spec["molten"][key])

    finishes = [surfaces.preview_surface(stage, f"solder_{i}", color=blend(i / (FINISHES - 1), "color"), metallic=1.0,
                                         roughness=float(blend(i / (FINISHES - 1), "roughness"))) for i in range(FINISHES)]
    shown = rec["surface_index"][frames]
    finish = np.rint(rec["joint_liquid"][frames] * (FINISHES - 1)).astype(int)
    v_start, f_start = (np.r_[0, np.cumsum(rec[f"surface_{k}_counts"])] for k in ("vertex", "face"))
    for s in np.unique(shown[shown >= 0]):
        f = rec["surface_faces"][f_start[s]:f_start[s + 1]]
        v, n = taut_surface(rec["surface_vertices"][v_start[s]:v_start[s + 1]].astype(float), f, float(spec["smoothing"]))
        for i in np.unique(finish[shown == s]):
            pool = Prop(stage, palette, f"/World/Solder/pool_{s:05d}_{i}")
            pool.mesh((v, f, n, None), finishes[i])
            pool.show(((shown == s) & (finish == i)).any(1))


# ---------------------------------------------------------------- robot
def finish_groups(part):
    """Which faces of a robot mesh take which material: white FR3 covers with grey joints and status lamps, light
    Sharpa shells with dark knuckles and black finger pads."""
    color = np.asarray(part.vertex_colors, float)[part.faces[:, 0]]
    every = np.ones(len(color), bool)
    if "dual_arm_base" in part.name:
        return {"carrier": every}
    if "_sharpa/" in part.name:
        dark = any(tag in part.name for tag in ("flange", "wrist", "_VL_"))
        return {"pad" if "elastomer" in part.name else "link_dark" if dark else "shell": every}
    mean, lamp = color.mean(1), np.ptp(color, axis=1) > 0.3
    return {"led_red": lamp & (color[:, 0] > 0.5), "led_green": lamp & (color[:, 1] > 0.5),
            "led_blue": lamp & (color[:, 2] > 0.5), "link_dark": ~lamp & (mean < 0.3),
            "link_grey": ~lamp & (mean >= 0.3) & (mean < 0.75), "shell": mean >= 0.75}


def add_robot(stage, palette, robot, rec, frames):
    poses = robot.poses(rec, frames)
    for k, part in enumerate(robot.parts):
        link = Prop(stage, palette, f"/World/Robot/{part.name.replace('/', '_')}", poses[:, k])
        for material, faces in finish_groups(part).items():
            if faces.any():
                link.mesh(facet_uv(creased(part.vertices, part.faces[faces], 38.0)), material, 0.09)


def write_stage(path: Path, cfg: dict, rec: dict, robot, frames, maps: Path) -> None:
    look = cfg["render"]["look"]
    stage = new_stage(path, frames=len(frames), fps=float(rec["fps"]))
    palette = surfaces.Palette(stage, maps)
    add_camera(stage, look["shots"], frames)
    add_fixture(stage, palette, cfg)
    add_leads(stage, palette, cfg, rec, frames)
    add_tools(stage, palette, cfg, rec, frames)
    add_solder(stage, palette, look["solder"], rec, frames)
    add_robot(stage, palette, robot, rec, frames)
    stage.GetRootLayer().Save()
