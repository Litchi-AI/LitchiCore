"""The wipe's look for the frontends, in the render frame (layout.py: the room at y < 0, the writing face the
plane y = 0, the wall at y = board depth): fixed-topology meshes for the board and its field window, the frame,
the tray, the wall's dressing, the pieces, the eraser and a Franka Panda look arm on its post. Static parts
are registered once with their world vertices; the pieces, the eraser and the arm's links are posed every
recorded frame. The field window and the felt's working face take live albedo maps (``update_texture``).

Only what the locked-off camera (``render.camera``, the OVRTX frontend's look-at camera) sees is built: the Isaac
stage's windows, lamps and ceiling lit the room and have no counterpart in the OVRTX bundle's lighting.
"""

from pathlib import Path

import numpy as np
import trimesh
from loguru import logger
from scipy.spatial.transform import Rotation

from .arm import Arm, base, hand_from_eraser, link_poses
from .textures import ChalkLive, ChalkTextures, InkLive, MarkerTextures, linear

PANDA = Path(__file__).resolve().parents[3] / "data" / "runtime" / "robots" / "franka_panda" / "meshes"
PANDA_MESHES = {f"panda_link{i}": ("visual", f"link{i}") for i in range(1, 7)} | {
    "panda_link0": ("collision", "link0"), "panda_link7": ("collision", "link7"), "panda_hand": ("visual", "hand"),
    "panda_leftfinger": ("visual", "finger"), "panda_rightfinger": ("visual", "finger")}


class Part:
    """One registered mesh: triangles, per-vertex normals, and a colour, vertex colours or an albedo map."""

    def __init__(self, name, vertices, faces, normals=None, uv=None, texture=None, color=(0.8, 0.8, 0.8), colors=None):
        self.name = name
        self.vertices, self.faces = np.asarray(vertices, np.float32), np.asarray(faces, np.int32)
        self.normals = None if normals is None else np.asarray(normals, np.float32)
        self.uv = None if uv is None else np.asarray(uv, np.float32)
        self.texture, self.color, self.colors = texture, tuple(float(c) for c in color), colors

    def register(self, fe):
        fe.add_mesh(self.name, self.vertices, self.faces, color=self.color, solid=True, normals=self.normals,
                    vertex_colors=self.colors, texcoords=self.uv, albedo_texture=self.texture)


def quads_part(name, quads, **kwargs):
    """A Part of quads [(4 corners, normal, 4 st)], each two triangles with its own (flat) normal."""
    v, n, st, f = [], [], [], []
    for corners, normal, uv in quads:
        k = len(v)
        v += [np.asarray(c, float) for c in corners]
        n += [np.asarray(normal, float)] * 4
        st += list(uv)
        f += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return Part(name, v, f, n, st if kwargs.get("texture") is not None else None, **kwargs)


def box_quads(lo, hi, uv=1.0, faces="xXyYzZ"):
    """An axis-aligned box's faces [(4 corners, normal, 4 st)], st in metres / ``uv``."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    q = []
    if "x" in faces:
        q.append(([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0), [(y0, z0), (y0, z1), (y1, z1), (y1, z0)]))
    if "X" in faces:
        q.append(([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]))
    if "y" in faces:
        q.append(([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]))
    if "Y" in faces:
        q.append(([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], (0, 1, 0), [(x0, z0), (x0, z1), (x1, z1), (x1, z0)]))
    if "z" in faces:
        q.append(([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], (0, 0, -1), [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]))
    if "Z" in faces:
        q.append(([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
    return [(c, np.asarray(n, float), [(a / uv, b / uv) for a, b in s]) for c, n, s in q]


def face_quad(x0, x1, z0, z1, st, y=0.0):
    """A quad on the plane y facing the room (-y), st at (x0,z0), (x1,z0), (x1,z1), (x0,z1)."""
    return ([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], np.array([0, -1.0, 0]), st)


def solid_part(name, mesh, color, transform=None):
    """A Part of a trimesh primitive (smooth normals), optionally moved by a 4x4 ``transform``."""
    if transform is not None:
        mesh = mesh.copy()
        mesh.apply_transform(transform)
    return Part(name, mesh.vertices, mesh.faces, mesh.vertex_normals, color=color)


def _pose(R=None, t=(0.0, 0.0, 0.0)):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    T[:3, 3] = t
    return T


def _y_axis():  # a trimesh primitive's z axis turned onto -y (towards the room)
    return np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


# ----------------------------------------------------------------------------- the board, frame and tray
def board_parts(L, look, field_rect, outer):
    """The field window (live albedo, st 0..1 over it), the rest of the face (``outer`` albedo over the whole
    face), the frame bars and the tray."""
    B, F, T = L.BOARD, L.FRAME, L.TRAY
    (fx0, fx1), (fz0, fz1), depth, w = B["x"], B["z"], B["depth"], F["width"]
    x0, z0 = field_rect["x0"], field_rect["z0"]
    x1, z1 = x0 + field_rect["width"], z0 + field_rect["height"]
    parts = [quads_part("board_field", [face_quad(x0, x1, z0, z1, [(0, 0), (1, 0), (1, 1), (0, 1)])],
                        texture=look.field0, color=(1, 1, 1))]
    st = lambda x, z: ((x - fx0) / (fx1 - fx0), (z - fz0) / (fz1 - fz0))  # noqa: E731
    pieces = [(fx0, x0, fz0, fz1), (x1, fx1, fz0, fz1), (x0, x1, fz0, z0), (x0, x1, z1, fz1)]
    quads = [face_quad(a, b, c, d, [st(a, c), st(b, c), st(b, d), st(a, d)]) for a, b, c, d in pieces if b > a and d > c]
    parts.append(quads_part("board_outer", quads, texture=outer, color=(1, 1, 1)))
    X0, X1, Z0, Z1, front = fx0 - w, fx1 + w, fz0 - w, fz1 + w, -F["proud"]
    bars = [((X0, front, fz1), (X1, depth, Z1)), ((X0, front, Z0), (X1, depth, fz0)),
            ((X0, front, fz0), (fx0, depth, fz1)), ((fx1, front, fz0), (X1, depth, fz1))]
    parts.append(quads_part("frame", [q for lo, hi in bars for q in box_quads(lo, hi)], color=look.colors["frame"]))
    out = -T["depth"]
    tray = [((X0, front, T["floor"]), (X1, depth, Z0)),  # the bar's step down to the floor
            ((X0, out, T["floor"] - T["wall"]), (X1, depth, T["floor"])),  # the floor
            ((X0, out, T["floor"]), (X1, out + T["wall"], T["floor"] + T["lip"])),  # the lip
            ((X0 - 0.008, out - 0.002, T["floor"] - 0.004), (X0, depth, Z0 + 0.002)),  # end caps
            ((X1, out - 0.002, T["floor"] - 0.004), (X1 + 0.008, depth, Z0 + 0.002))]
    parts.append(quads_part("tray", [q for lo, hi in tray for q in box_quads(lo, hi)], color=look.colors["tray"]))
    return parts


def chalk_dressing(L, look, tex):
    """The classroom's front wall (old paint over glazed tiles), the wall clock, the tray's dust under the
    window."""
    room, depth = look.room, L.BOARD["depth"]
    (rx0, rx1), H, dado = room["x"], room["height"], room["dado"]
    F, w = L.FRAME, L.FRAME["width"]
    frame_x = (L.BOARD["x"][0] - w - rx0, L.BOARD["x"][1] + w - rx0)  # in wall coordinates (from its left end)
    frame_z = (L.BOARD["z"][0] - w, L.BOARD["z"][1] + w)
    paint = tex.wall((rx1 - rx0, H - dado, dado), room["paint"], (frame_x, frame_z),
                     hands=[(frame_x[0] - 0.4, frame_x[0]), (frame_x[1], frame_x[1] + 0.4)])
    parts = [quads_part("wall", [face_quad(rx0, rx1, dado, H, [(0, 0), (1, 0), (1, 1), (0, 1)], y=depth)],
                        texture=paint, color=(1, 1, 1)),
             quads_part("dado", [face_quad(rx0, rx1, room["skirt"], dado, [(0, 0)] * 4, y=depth)], color=room["dado_color"])]
    c = look.cfg["clock"]
    x, z, r = c["x"], c["z"], c["radius"]
    rim = trimesh.creation.cylinder(radius=r + 0.012, height=0.04, sections=48)
    parts.append(solid_part("clock_rim", rim, (0.025, 0.025, 0.027), _pose(_y_axis(), (x, depth - 0.02, z))))
    n, y = 48, depth - 0.0405
    v, st, f = [(x, y, z)], [(0.5, 0.5)], []
    for k in range(n):
        a = 2 * np.pi * k / n
        v.append((x + r * np.cos(a), y, z + r * np.sin(a)))
        st.append((0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)))
        f.append((0, 1 + k, 1 + (k + 1) % n))
    parts.append(Part("clock", v, f, [(0, -1.0, 0)] * len(v), st, texture=tex.clock(), color=(1, 1, 1)))
    # The tray's dust under the board window, a 1 mm map with row 0 at the face.
    win, T = L.window_rect(), L.TRAY
    tx0, tx1 = win["x0"], win["x0"] + win["width"]
    ny = round(T["depth"] / 0.001)
    dust = tex.tray_dust(tx0, round((tx1 - tx0) / 0.001), ny)
    y0, y1, zt = -(T["depth"] - T["wall"]), -F["proud"], T["floor"] + 0.0003
    st = lambda xx, yy: ((xx - tx0) / (tx1 - tx0), 1 + yy / (ny * 0.001))  # noqa: E731
    corners = [(tx0, y0, zt), (tx1, y0, zt), (tx1, y1, zt), (tx0, y1, zt)]
    parts.append(quads_part("tray_dust", [(corners, np.array([0, 0, 1.0]), [st(c[0], c[1]) for c in corners])],
                            texture=dust, color=(1, 1, 1)))
    return parts


def marker_dressing(L, look, tex):
    """The meeting room's front wall, the cork notice board left of the whiteboard with a pin, and two magnets
    left on the board's top left corner."""
    room, depth, w = look.room, L.BOARD["depth"], L.FRAME["width"]
    (rx0, rx1), H = room["x"], room["height"]
    frame = ((L.BOARD["x"][0] - w, L.BOARD["x"][1] + w), (L.BOARD["z"][0] - w, L.BOARD["z"][1] + w))
    paint = tex.wall((rx1 - rx0, H, rx0), room["paint"], frame)
    st = lambda x, z: ((x - rx0) / (rx1 - rx0), z / H)  # noqa: E731
    parts = [quads_part("wall", [face_quad(rx0, rx1, 0.0, H, [st(rx0, 0), st(rx1, 0), st(rx1, H), st(rx0, H)], y=depth)],
                        texture=paint, color=(1, 1, 1))]
    C = look.cfg["cork"]
    (x0, x1), (z0, z1), f, face = C["x"], C["z"], C["frame"], C["face"]
    parts.append(quads_part("cork", [face_quad(x0, x1, z0, z1, [(0, 0), (1, 0), (1, 1), (0, 1)], y=face)],
                            texture=tex.cork((x1 - x0, z1 - z0)), color=(1, 1, 1)))
    front = face - 0.004
    bars = [((x0, front, z1 - f), (x1, depth, z1)), ((x0, front, z0), (x1, depth, z0 + f)), ((x1 - f, front, z0), (x1, depth, z1))]
    parts.append(quads_part("cork_frame", [q for lo, hi in bars for q in box_quads(lo, hi)], color=look.colors["frame"]))
    pin = trimesh.creation.cylinder(radius=0.005, height=0.007, sections=24)
    parts.append(solid_part("pin", pin, (0.55, 0.03, 0.03), _pose(_y_axis(), (x1 - f - 0.035, face - 0.0035, 1.86))))
    for k, (x, z, colour) in enumerate(look.cfg["magnets"]):
        disc = trimesh.creation.cylinder(radius=0.015, height=0.009, sections=32)
        parts.append(solid_part(f"magnet{k}", disc, colour, _pose(_y_axis(), (x, -0.0045, z))))
    return parts


def post_parts(L, look, base):
    """The look arm's post: an aluminium extrusion from a steel plate on the floor (or podium) to an adapter
    plate under link0 (``base``: its 4 x 4 pose)."""
    p = look.cfg["post"]
    half, floor, plate = p["half"], p["floor"], p["plate"]
    top = base[2, 3]
    T = base.copy()
    T[2, 3] = 0.0
    boxes = [((-plate, -plate, floor), (plate, plate, floor + 0.015), (0.25, 0.25, 0.26)),
             ((-half, -half, floor + 0.015), (half, half, top - 0.012), (0.75, 0.75, 0.74)),
             ((-0.09, -0.09, top - 0.012), (0.09, 0.09, top), (0.25, 0.25, 0.26))]
    parts = []
    for k, (lo, hi, colour) in enumerate(boxes):
        part = quads_part(f"post{k}", box_quads(lo, hi), color=colour)
        part.vertices = (part.vertices @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        part.normals = (part.normals @ T[:3, :3].T).astype(np.float32)
        parts.append(part)
    return parts


# ----------------------------------------------------------------------------- moving parts
def eraser_parts(L, look, tex):
    """The eraser in its body frame (the physics': origin at the felt face's centre, x the short side, y the long
    side, z out of the felt): the felt's working face (live albedo), its sides, and the backing or handle with a
    grip groove along each long side at the hand's height."""
    E, Lk = L.ERASER, L.ERASER_LOOK
    Wf, Lf, f, top = Lk["felt_width"], E["felt_length"], Lk["felt"], Lk["felt"] + Lk["backing"]
    face = [([(-Wf / 2, -Lf / 2, 0.0), (-Wf / 2, Lf / 2, 0.0), (Wf / 2, Lf / 2, 0.0), (Wf / 2, -Lf / 2, 0.0)],
             np.array([0, 0, -1.0]), [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])]  # s along y, t = 1 at +x
    parts = [quads_part("eraser_felt_face", face, texture=look.felt0, color=(1, 1, 1))]
    sides = box_quads((-Wf / 2, -Lf / 2, 0.0), (Wf / 2, Lf / 2, f), 0.16, "xXyY")
    if L.MEDIUM == "chalk":
        sides = [(c, n, [((p[0] if abs(n[0]) < 0.5 else p[1]) / 0.16 + 0.5, p[2] / f) for p in c]) for c, n, _ in sides]
        parts.append(quads_part("eraser_felt", sides, texture=tex.felt_side(f), color=(1, 1, 1)))
    else:
        parts.append(quads_part("eraser_felt", sides, color=Lk["felt_albedo"]))
    w, ln, gd = E["width"], E["length"], Lk["groove_d"]
    g0, g1 = Lk["grip_z"] - Lk["groove_w"] / 2, Lk["grip_z"] + Lk["groove_w"] / 2
    quads = (box_quads((-w / 2, -ln / 2, f), (w / 2, ln / 2, g0), 0.16, "xXyYz")
             + box_quads((-w / 2 + gd, -ln / 2, g0), (w / 2 - gd, ln / 2, g1), 0.16, "xXyY")
             + box_quads((-w / 2, -ln / 2, g1), (w / 2, ln / 2, top), 0.16, "xXyYZ")
             + box_quads((-w / 2, -ln / 2, g0 - 1e-4), (-w / 2 + gd, ln / 2, g0), 0.16, "Z")
             + box_quads((w / 2 - gd, -ln / 2, g0 - 1e-4), (w / 2, ln / 2, g0), 0.16, "Z")
             + box_quads((-w / 2, -ln / 2, g1), (-w / 2 + gd, ln / 2, g1 + 1e-4), 0.16, "z")
             + box_quads((w / 2 - gd, -ln / 2, g1), (w / 2, ln / 2, g1 + 1e-4), 0.16, "z"))
    if L.MEDIUM == "chalk":
        quads = [(c, n, [(p[0] / 0.16 + 0.5, p[1] / 0.16 + 0.5) if abs(n[2]) > 0.5 else
                          ((p[1] if abs(n[0]) > 0.5 else p[0]) / 0.16 + 0.5, p[2] / 0.16) for p in c]) for c, n, _ in quads]
        parts.append(quads_part("eraser_backing", quads, texture=tex.pine(), color=(1, 1, 1)))
    else:
        parts.append(quads_part("eraser_backing", quads, color=Lk["handle_color"]))
    return parts


def piece_parts(L, look, specs):
    """{piece: [Part]} in each piece's body frame (physics.piece_specs): chalk sticks or capped markers."""
    out = {}
    colors = look.cfg["piece_colors"]
    for k, (name, shapes, _, _, _) in enumerate(specs):
        parts = []
        for shape, _, centre, (radius, half) in shapes:
            mesh = trimesh.creation.capsule(height=2 * half, radius=radius, count=[16, 16])
            colour = colors.get(shape, colors[L.PIECES["items"][k]["color"]])  # a shape's own (a marker's barrel)
            parts.append(solid_part(f"{name}_{shape}", mesh, colour, _pose(t=centre)))
        out[name] = parts
    return out


def arm_parts(look):
    """{link: Part} of the Panda's visual meshes (link0 and link7: their collision meshes) in each link's frame,
    the texture palette sampled into vertex colours and the white shell given the configured satin albedo."""
    shell = np.asarray(look.cfg["arm"]["shell"], np.float32)
    out = {}
    for link, (kind, stem) in PANDA_MESHES.items():
        mesh = trimesh.load(PANDA / kind / f"{stem}.obj", force="mesh", process=False)
        try:
            colors = linear(np.asarray(mesh.visual.to_color().vertex_colors, np.float32)[:, :3] / 255.0)
        except (AttributeError, ValueError):
            colors = np.tile(shell, (len(mesh.vertices), 1))
        bright = colors.mean(axis=1) > 0.35
        colors[bright] = shell
        out[link] = Part(link, mesh.vertices, mesh.faces, mesh.vertex_normals, colors=colors.astype(np.float32))
    return out


# ----------------------------------------------------------------------------- the look
# Each medium's static albedo maps, live albedo maps and room dressing.
MEDIA = {"chalk": (ChalkTextures, ChalkLive, chalk_dressing), "marker": (MarkerTextures, InkLive, marker_dressing)}


class Look:
    """Registration and per-frame poses and textures of the wipe's look; shared by every visual frontend."""

    def __init__(self, L, cfg, field, piece_specs, eraser_mid):
        self.L, self.cfg, self.field = L, cfg["look"], field
        self.colors = self.cfg["colors"]
        self.room = {**L.ROOM, **self.cfg["room"]}  # the drawn wall: the physics room's x and height unless given
        self.piece_specs, self.eraser_mid = piece_specs, eraser_mid
        self.parts, self._key, self._images = None, None, {}

    def _build(self):
        """The look's meshes and textures, made on the first visual frontend's registration."""
        L = self.L
        logger.info("board_wipe: building the {} look", L.MEDIUM)
        textures, live, dressing = MEDIA[L.MEDIUM]
        tex = textures(L, L.SEED)
        self.live = live(L, tex, self.field)
        self.field0, self.felt0 = self.live.board(), self.live.felt_face()
        static = board_parts(L, self, L.window_rect(), tex.board_outer(self.field))
        static += dressing(L, self, tex)
        self.arm = Arm(L, L.to_stage(np.concatenate(self.eraser_mid)))
        static += post_parts(L, self, base(L)[0])
        self.static = static
        self.eraser = eraser_parts(L, self, tex)
        self.pieces = piece_parts(L, self, self.piece_specs)
        self.links = arm_parts(self)
        self.parts = static + self.eraser + [p for ps in self.pieces.values() for p in ps] + list(self.links.values())

    def register(self, fe):
        if self.parts is None:
            self._build()
        for part in self.parts:
            part.register(fe)

    def _frame(self, body_q, eraser, pieces):
        """This frame's poses {part: (position, xyzw)} and changed images {part: uint8 image}."""
        L = self.L
        poses = {p.name: (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])) for p in self.static}
        p, R = L.to_stage(body_q[eraser])
        for part in self.eraser:
            poses[part.name] = (p, R.as_quat())
        for name, body in pieces.items():
            pp, PR = L.to_stage(body_q[body])
            for part in self.pieces[name]:
                poses[part.name] = (pp, PR.as_quat())
        q = self.arm.solve(p, R)
        opening = hand_from_eraser(L, p, R)[1]
        for link, T in link_poses(L, q, opening).items():
            if link in self.links:
                poses[link] = (T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat())
        images = {"eraser_felt_face": self.live.felt_face()}
        if self.field.take_dirty():
            images["board_field"] = self.live.board()
        return poses, images

    def snapshot(self, fe, t, body_q, eraser, pieces):
        if self._key != t:  # one IK solve and texture pass per recorded frame, shared by the frontends
            self._poses, self._images = self._frame(body_q, eraser, pieces)
            self._key = t
        for name, (p, q) in self._poses.items():
            fe.update_pose(name, p, q)
        for name, image in self._images.items():
            fe.update_texture(name, image)
