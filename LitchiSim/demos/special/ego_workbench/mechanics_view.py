"""Procedural moving assemblies for the three contact tasks, in millimetres.

All motion comes from recorded SI state. Work surfaces and small detailing
(e.g. cable loops) are visual. The contact fixtures are rigid in the solver.
"""
from math import cos, pi, sin

import numpy as np


_STEEL = (.75, .78, .81, "metal")
_DARK = (.23, .26, .29, "metal")
_BRASS = (.85, .61, .26, "metal")
_GOLD = (.96, .77, .36, "metal")
_BLACK = (.11, .13, .15, "rubber")
_PLASTIC = "#283239"
_IVORY = (.94, .92, .87, "ceramic")
_RED = (.80, .085, .09, "rubber")
_ANGLE = 2 * pi


def _z(a):
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def _y(a):
    return np.array([[cos(a), 0, sin(a)], [0, 1, 0], [-sin(a), 0, cos(a)]])


def _shift(a, b):
    return np.add(a, b)


def _arc(r, start=0.0, stop=_ANGLE, n=48):
    a = np.linspace(start, stop, n, endpoint=stop-start < _ANGLE - 1.e-9)
    return np.stack((r * np.cos(a), r * np.sin(a)), axis=1)


class _Parts:
    """Work in drawing units and convert once at the geometry boundary."""

    def __init__(self, geometry):
        self.g = geometry

    def camera(self, eye, target, fov):
        self.g.camera(np.multiply(eye, .001), np.multiply(target, .001), fov)

    def box(self, center, extent, color, rot=None):
        self.g.box(np.multiply(center, .001), np.multiply(extent, .001), color, rot)

    def shaft(self, a, b, r, color):
        self.g.cylinder(np.multiply(a, .001), np.multiply(b, .001), .001*r, color)

    def skin(self, rings, color, caps=True):
        """Join a sequence of counterclockwise rings, capping convex ends."""
        m, n = rings.shape[:2]
        a = np.arange((m - 1) * n)
        b = np.where((a + 1) % n == 0, a + 1 - n, a + 1)
        faces = [np.stack((a, b, b+n), axis=1), np.stack((a, b+n, a+n), axis=1)]
        if caps:
            k = np.arange(1, n-1)
            lower = np.stack((np.zeros_like(k), k+1, k), axis=1)
            faces += [lower, lower[:, ::-1] + (m-1) * n]
        self.g.mesh(.001 * rings.reshape(-1, 3), np.concatenate(faces), color)

    def lathe(self, base, profile, color, rot=None, closed=False):
        xy = _arc(1)
        rings = []
        for r, z in profile:
            rings.append(np.column_stack((r*xy, np.full(len(xy), z))))
        if closed:
            rings.append(rings[0])
        vertices = np.stack(rings)
        if rot is not None:
            vertices = vertices @ rot.T
        self.skin(vertices + base, color, not closed)

    def rounded(self, center, size, radius, color, bevel=0.0, rot=None):
        w, d, h = np.multiply(size, .5)
        profiles = [(0, -h), (0, h)]
        if bevel:
            profiles = [(bevel, -h), (0, bevel-h), (0, h-bevel), (bevel, h)]
        rings = []
        for inset, z in profiles:
            points = []
            for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
                arc = _arc(radius-inset, .5*pi*i, .5*pi*(i+1), n=8)
                points.extend(arc + (x*(w-radius), y*(d-radius)))
            rings.append(np.column_stack((points, np.full(len(points), z))))
        vertices = np.stack(rings)
        if rot is not None:
            vertices = vertices @ rot.T
        self.skin(vertices + center, color)

    def tube(self, path, radius, color, ref=(0, 0, 1), sides=12):
        points = np.asarray(path)
        tangent = np.gradient(points, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        x = np.cross(tangent, ref)
        x /= np.maximum(np.linalg.norm(x, axis=1)[:, None], 1.e-12)
        y = np.cross(tangent, x)
        circle = _arc(radius, n=sides)
        rings = (points[:, None] + x[:, None]*circle[None, :, :1]
                 + y[:, None]*circle[None, :, 1:])
        self.skin(rings, color)

    def cable(self, path, radius, color):
        points = np.asarray(path)
        knots = []
        for a, b, c, d in zip(points, points[1:], points[2:], points[3:]):
            t = np.arange(10)[:, None] / 10.
            knots.extend(b + .5*t*(c-a + t*(2*a-5*b+4*c-d + t*(3*(b-c)+d-a))))
        self.tube(knots + [points[-2]], radius, color, ref=(1, .43, -.25))

    def helix(self, base, radius, pitch, length, wire, angle, color):
        t = np.linspace(0., length, 200)
        a = angle + (_ANGLE/pitch) * t
        self.tube(np.stack((radius*np.cos(a), radius*np.sin(a), t), axis=1) + base,
                  wire, color, sides=10)


def _screw(g, xyz, r, angle):
    """Raised crosshead drive, with xyz on the top surface."""
    g.lathe(xyz, [(r*.98, -.53*r), (r, -.17*r), (.83*r, 0)], _STEEL)
    for a in [angle, angle + .5*pi]:
        g.box(_shift(xyz, (0, 0, .012)), (1.3*r, .215*r, .08), _DARK, _z(a))


def _bench(g, color):
    g.box((0, 0, -21), (1150, 800, 42), color)


def _hazard(g, x):
    g.box((x, 0, .12), (19, 400, .24), "#25242a")
    for y in range(-170, 171, 29):
        a = np.array([[-9.5, -14, .28], [9.5, 2, .28], [9.5, 16, .28], [-9.5, 0, .28]])
        g.g.mesh(.001*(a + (x, y, 0)), [(0, 1, 2), (0, 2, 3)], "#fac437")


def _padlock(s, g):
    g.camera((116, -158, 108), (0, -20, 38), 36)
    _bench(g, (.83, .77, .66, "wood"))
    _hazard(g, -74)

    # Rubber foot, rounded brass lock case and spun cylinder.
    g.rounded((0, 0, 1.8), (57, 28, 3.6), 6, _BLACK, .6)
    g.rounded((0, 0, 22), (55, 25, 39), 6, _BRASS, 1.4)
    for h in (5.7, 38.5):
        g.rounded((0, 0, h), (55.15, 25.15, .46), 6, (.58, .37, .14, "metal"))
    for x in (-19, 19):
        g.shaft((x, -12.2, 10), (x, -12.7, 10), 1.5, _GOLD)
        g.shaft((x, -12.2, 34), (x, -12.7, 34), 1.5, _GOLD)
    for x in (-14.5, 14.5):
        g.shaft((x, 0, 41), (x, 0, 42.3), 6.1, _DARK)
        g.shaft((x, 0, 42), (x, 0, 42.5), 5.4, _BLACK)
        g.shaft((x, 0, 42), (x, 0, 42.7), 4.8, "#0d1315")
    lift = float(s["shackle"][0]) * 1000
    top = 59 + lift
    arch = [(-14.5, 0, 16+lift)]
    arch.extend((14.5*cos(t), 0, top + 14.5*sin(t)) for t in np.linspace(pi, 0, 49))
    arch.append((14.5, 0, 38+lift))
    g.tube(arch, 4.6, _STEEL, ref=(0, 1, 0), sides=32)
    g.lathe((14.5, 0, 34+lift), [(3.55, 0), (4.6, .6), (4.6, 1.25),
                                 (3.58, 1.6), (3.58, 3.15), (4.58, 3.55), (4.6, 4.2)], _STEEL)

    face = np.array((0., -15., 27.))
    for r, offset, color in [(12, 1.6, _GOLD), (10.4, 1.35, _DARK), (9.9, .85, _BRASS),
                             (7.4, .67, _BLACK), (6.95, .0, _GOLD)]:
        g.shaft((0, -12, 27), _shift(face, (0, offset, 0)), r, color)
    angle = float(s["joint"][0])
    x, y, d = s["tip"][:3]*1000
    turn = _y(angle if d > 0 else 0)
    g.box(_shift(face, (0, -.08, 0)), (3.9, .18, 9), _BLACK, turn)
    g.box(face + turn @ [-.52, -.22, -.6], (2.4, .21, 6.8), "#080b10", turn)

    # Teeth follow the same five piecewise-linear cuts as the pin solver.
    rot = _y(angle)
    origin = face + (x, d, y)
    shoulder = 1000*float(s["parameters"][1])
    def local(x, u, z):
        return origin + rot @ (x, -u, z)

    rings = []
    for i, height in enumerate((0, 1.45, .55, 1.9, .85, 1.6, 0)):
        u = 3.6*i if i < 6 else shoulder
        bottom = -2.8 if i else -1.4
        rings.append([local(x, u, z) for x, z in ((-1.06, bottom), (1.06, bottom),
                                                  (1.06, 1.2+height), (-1.06, 1.2+height))])
    g.skin(np.array(rings), _STEEL)
    for side in (-1, 1):
        g.shaft(local(1.09*side, 2., -.83), local(1.09*side, shoulder, -.83), .31, _DARK)
    g.box(local(0, shoulder+3.7, 0), (2.55, 7.4, 8.85), _STEEL, rot)
    # Ribbed black plastic key bow with a contrasting orange end and steel eyelet.
    side = rot @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    mid = shoulder+16.0
    g.rounded(local(0, mid, 0), (20, 24, 5.7), 6, _BLACK, 1.15, side)
    for sign in (-1, 1):
        g.rounded(local(sign*2.90, mid, 0), (14.5, 18, .58), 3, "#de5723", .12, side)
        for j in range(5):
            g.box(local(sign*3.25, mid + 2*j - 4, 0), (.36, .86, 10.4), "#8a3419", rot)
    g.lathe(local(-1.4, shoulder+29, 0),
            [(4.8, 0.), (4.8, 2.8), (2.6, 2.8), (2.6, .0)], _STEEL, side, True)

    # Small tablet edge visible in the overhead workcell.
    g.rounded((106, 45, 3.3), (64, 110, 6.6), 7, _BLACK, .8, _z(-.2))
    g.rounded((106, 45, 6.65), (59, 101, .36), 5, "#243745", rot=_z(-.2))


def _bulb(s, g):
    g.camera((223, -306, 208), (0, 0, 82), 34)
    _bench(g, "#c1c6ca")
    # A sample ceramic lamp holder on a low-voltage test fixture.
    g.rounded((0, 0, 6.2), (153, 100, 12), 8, (.65, .43, .24, "wood"), 1.8)
    g.rounded((0, 0, 13.), (137, 84, 1.8), 6, "#333f49", .5)
    for x in (-60, 60):
        for y in (-33, 33):
            _screw(g, (x, y, 14.5), 2.8, x*.2 + y*.6)
    socket = (0, 0, 56)
    g.lathe(socket, [(34, -42), (36, -40.5), (36, -36), (34, -34), (28, -34),
                     (25, -32), (24, -30), (22, -27), (21, -24), (21.5, -22),
                     (22.5, -20), (22.5, -18.5), (21, -17.5), (20, -16.5),
                     (20, -3), (19.5, -1), (18.5, 0), (15., 0), (14., -1),
                     (14., -25.), (11, -28), (11., -42)], _IVORY, closed=True)
    g.lathe(socket, [(13.9, -24), (13.9, -2), (13.3, -2), (13.3, -24)], _BRASS, closed=True)
    g.lathe(socket, [(20.1, -4), (20.1, -3), (19.9, -3), (19.9, -4)],
            _BRASS, closed=True)
    for i, x in enumerate((-31, 31)):
        _screw(g, (x, 0, 23.2), 3.1, .61+i)
    g.rounded((-199, 41, 24), (86, 104, 48), 8, _PLASTIC, 2.)
    g.rounded((-199, 41, 48.8), (79, 96, 2.4), 5, "#506272", .82)
    for i in range(9):
        g.rounded((-199, 27 + 6*i, 50.1), (53, 2.7, .32), 1.2, _BLACK)
    g.shaft((-176, -9, 26), (-176, -17, 26), 10, _DARK)
    g.box((-175, -17.1, 31), (2, .8, 7), _IVORY)
    g.shaft((-197, -10, 26), (-197, -12, 26), 3, (.25, .82, .48, "emissive"))
    ground = [(-47, 24, 14), (-47, 24, 17), (-64, 48, 32), (-92, 60, 10),
              (-121, 45, 8), (-140, 15, 20), (-150, 6, 26), (-166, 6, 26)]
    supply = [(47, 24, 14), (47, 24, 17), (48, 42, 23), (28, 82, 5),
              (-47, 92, 2), (-94, 88, 2), (-120, 64, 6), (-139, 34, 21),
              (-150, 24, 26), (-166, 24, 26)]
    for path, color in ((ground, _BLACK), (supply, _RED)):
        yy = path[-2][1]
        g.shaft((-157, yy, 26), (-147, yy, 26), 5.6, color)
        x, y, _ = path[0]
        g.cable(path, 1.85, color)
        g.shaft((x, y, 13), (x, y, 17), 5.8, _DARK)
        g.shaft((x, y, 17), (x, y, 21), 4.9, color)
        g.shaft((x, y, 21), (x, y, 21.6), 2.85, _BRASS)
    for d in (-1, 1):
        g.box((d*47, -4, 14.5), (2.7, 6, 1.5), _BRASS)
        g.box((d*41, 0, 14.5), (14.7, 2.7, 1.5), _BRASS)
        g.box((d*47, 11, 14.5), (2.7, 21, 1.5), _BRASS)

    # Exposed screw base on the moving lamp. Rotation is clockwise when
    # looking down the feed axis. Bright serrations make twist legible.
    x, y, d = s["tip"][:3] * 1000
    base = np.asarray(socket) + (x, y, -d)
    angle = -float(s["joint"][0])
    pitch = 1000*float(s["parameters"][1])
    g.lathe(base, [(4., 0), (5., .45), (5., 1.45)], _STEEL)
    g.lathe(base, [(6., 1.35), (11., 4.8), (11.8, 6.)], _DARK)
    g.lathe(base, [(11.5, 5.), (11.95, 5.4), (11.95, 23.), (12.7, 23.7)], _STEEL)
    g.helix(base + (0, 0, 6), 11.86, pitch, 16, 1.06, angle, _STEEL)
    g.lathe(base, [(12.65, 23), (14.5, 24), (15.5, 26), (16., 30),
                   (17.5, 36), (21, 43), (27, 52), (28.6, 56), (28.6, 58)], _IVORY)
    for i in range(22):
        a = _ANGLE * i/22 + angle
        p = base + _z(a) @ [16., 0, 30.]
        q = base + _z(a) @ [23., 0, 46.5]
        g.shaft(p, q, .78, "#06796f" if i in (0, 1, 8) else "#d6d9d9")
    g.lathe(base, [(28.5, 56), (28.7, 56.8), (28.7, 57.6), (28.5, 58)], "#3b5262")

    # Slightly recessed opaque diffuser when cold. The inner emitting surface
    # becomes visible as thermal state increases, under an outer glass shell.
    heat = min(1., float(s["lamp"][2]) / .925)
    shape = [(28.4, 57.6), (29.65, 62.), (30, 65.)]
    shape.extend((30*cos(a), 65. + 30*sin(a)) for a in np.linspace(.11, 1.556, 18))
    g.lathe(base, shape, (.92, .94, .99, "glass"))
    diffuse = [(r*.98, 65+(z-65)*.98) for r, z in shape]
    g.lathe(base, diffuse, (.78+.22*heat, .82+.07*heat, .86-.25*heat, "ceramic"))
    scale = .965 + .031*heat
    lit = [(r*scale, 65+(z-65)*scale) for r, z in shape]
    g.lathe(base, lit, (1., .82, .46, "emissive"))


def _chip(g, origin, size):
    x, y, z = origin
    w, d = size
    g.rounded((x, y, z+1.5), (w, d, 2.7), 1.2, _PLASTIC, .45)
    g.shaft((x-.32*w, y+.32*d, z+2.78), (x-.32*w, y+.32*d, z+2.95), .74, "#989b99")
    for i in range(8):
        dx = w*(i-3.5)*.107
        for sign in (-1, 1):
            g.box((x+dx, y+sign*d*.54, z+.6), (.74, 3, 1.1), _STEEL)


def _chassis(g):
    _bench(g, (.59, .40, .27, "wood"))
    g.rounded((0, 0, 6.1), (370, 235, 12.2), 9, _BLACK, 2.)
    g.rounded((0, 0, 11.), (350, 220, 6.8), 7, _DARK, 1.2)
    g.rounded((0, 0, 15.), (330, 205, 6.), 6, (.48, .55, .60, "metal"), 2.)
    for x in (-148, 145):
        for y in (-89, 89, 0):
            g.shaft((x, y, 17.), (x, y, 19.), 7, _DARK)
            _screw(g, (x, y, 20.), 3.3, .3*y)
        g.rounded((x, -48, 18.), (13, 64, 4), 5, _STEEL, 1.2)
    for x in (-131, 82):
        for i in range(11):
            g.rounded((x+4.5*i, -78, 18.1), (2.35, 24, .32), 1, _DARK)
    for x in (-37, 30):
        g.rounded((x, -82, 18), (56, 14, 4.8), 5, _STEEL, 1.5)
    for i in range(3):
        g.rounded((-37, 75+7*i, 18.), (122, 4, 3.2), 1.9, _STEEL, 1.)


def _pcb(g):
    # Four standoffs isolate the PCB except for the clamped return strap.
    for x in (-94, 16):
        for y in (-53, 51):
            g.shaft((x, y, 17.8), (x, y, 24.5), 4.2, _BRASS)
            g.shaft((x, y, 25.5), (x, y, 26.9), 4.8, _STEEL)
            _screw(g, (x, y, 28.5), 3.5, .23*x)
    g.rounded((-39, -1, 25), (121, 116, 2.), 4, "#075944", .36)
    g.rounded((-39, -1, 26.08), (120, 115, .32), 4, "#118a54")
    for i in range(6):
        a = i*2.2
        for path in ([(-86+a, 10, 26.35), (-86+a, -18+a, 26.35),
                                (-67+a, -37+a, 26.35), (2, -37+a, 26.35)],
                     [(-66, 36-a, 26.35), (-12+a, 36-a, 26.35),
                              (4+a, 20-a, 26.35), (4+a, -13, 26.35)]):
            g.tube(path, .34, "#55bd80")
    g.tube([(-47, 21, 26.4), (-47, 1, 26.4), (-30, -15, 26.4)], .84, _GOLD)
    g.tube([(-76, -7, 26.4), (-58, -7, 26.4), (-42, -23, 26.4),
            (2, -23, 26.4), (11, -32, 26.4)], .56, "#bfa259")
    g.tube([(-83, 29, 26.45), (-68, 14, 26.45), (-34, 14, 26.45),
            (-4, -15, 26.45), (6, -15, 26.45), (19, -28, 26.45)], 1., "#275751")
    for xy in [(-30, -15), (-83, 29)]:
        x, y = xy
        for r, h, color in [(5.2, 26.68, _IVORY), (4.7, 26.75, "#045841"), (3., 27, _GOLD)]:
            g.shaft((x, y, 26.18), (x, y, h), r, color)
    for i in range(16):
        x = i*4.1-70
        g.shaft((x, -53, 26.1), (x, -53, 26.52), 1.2, _GOLD)
        g.shaft((x, -53, 26.5), (x, -53, 26.6), .6, _DARK)
    _chip(g, (-47, 26, 26.3), (29, 19))
    _chip(g, (-78, -29, 26.3), (18, 10))
    for x, y in ((-8, 42), (5, 42), (5, 25), (-81, -5), (-81, 9)):
        g.shaft((x, y, 26.25), (x, y, 38.85), 5.4, "#214258")
        g.shaft((x, y, 38.84), (x, y, 39.15), 4.6, _STEEL)
        for a in (0, .5*pi):
            g.box((x, y, 39.16), (7., .45, .15), _DARK, _z(a))
    for x in (-67, -51, -35, -19):
        g.box((x, 49, 29.7), (13.3, 8, 6.8), _IVORY)
        g.box((x, 49, 33.15), (11, 5.1, .26), "#837d70")
        for off in (-3, 0, 3):
            g.box((x+off, 49, 33.8), (.79, 1, 1.4), _BRASS)
    for i in range(8):
        for x, y in ((-58 + 5*i, 6), (-16 + 4*i, -42)):
            g.box((x, y, 26.78), (2.2, 5.5, 1.05), _STEEL)
            g.box((x, y, 26.99), (2.35, 3.6, 1.35), "#dfb266")


def _meter(s, g):
    # A black live pointer and a retained red peak needle.
    g.rounded((85, 52, 29), (87, 88, 22), 9, "#f6b12a", 2)
    g.rounded((85, 52, 40), (79, 80, 5), 5, _PLASTIC, 1.1)
    g.rounded((85, 70, 42.5), (73, 39, 1.2), 4, "#fcf6df")
    center = np.array([85, 54, 43.66])
    for i in range(25):
        a = .59 + i*(pi-1.18)/24
        delta = np.array((cos(a), sin(a), 0))
        g.shaft(center + delta*31, center + delta*(26 if i%4==0 else 29), .44,
                "#c90d25" if i <= 4 else _PLASTIC)
    for k, color in ((1, _BLACK), (2, _RED)):
        a = pi - .59 - (pi-1.18)*s["meter"][k] / 3.65
        base = center + (0, 0, k-.4)
        g.shaft(base, base + [31*cos(a), 31*sin(a), 0], .57, color)
    g.shaft((85, 54, 43.), (85, 54, 46.1), 3.1, _DARK)
    g.lathe((85, 31, 42), [(14, 0), (14, 1.9), (12, 2.5), (10.1, 2.5),
                            (10., 8.), (8.8, 9.3)], _DARK)
    g.rounded((85, 31, 52), (6., 17., 2.3), 2.6, "#dbdbcb", .45, _z(.65))
    for x, color in ((57, _RED), (113, _BLACK)):
        g.shaft((x, 27, 42), (x, 27, 46), 6.4, color)
        g.shaft((x, 27, 46), (x, 27, 55), 4.2, color)


def _test(s, g):
    # The reference lead stays on the return pad. Only the measurement probe
    # is controlled; the cable bend follows its top strain relief.
    g.cable([(113, 27, 38), (113, 27, 54), (127, 55, 61), (122, 99, 42),
             (72, 112, 26), (-58, 96, 24), (-107, 66, 30), (-109, 36, 36),
             (-98, 29, 35), (-80, 29, 30)], 1.55, _BLACK)
    g.box((-97, 29, 33), (18, 8, 7), _BLACK, _y(.22))
    g.box((-87, 29, 28.8), (10, 5.6, 2.2), _STEEL, _y(.31))
    g.box((-87, 29, 32.4), (10, 5.6, 2.2), _STEEL, _y(.67))
    x, y, d = s["probe"][:3] * 1000
    base = np.array([-30+x, -15+y, 27-d])
    g.lathe(base, [(.14, 0.), (1.04, 3.5), (1.04, 14)], _STEEL)
    g.lathe(base, [(2.2, 14), (4.5, 29), (4.6, 35), (9., 36), (9., 39),
                   (6.1, 40), (6.1, 79), (5.4, 81), (3., 81), (2.7, 91)], _RED)
    for i in range(6):
        g.lathe(base + (0, 0, 44 + i*4),
                [(6.1, 0.), (6.45, .5), (6.45, 1.9), (6.1, 2.35)], "#852025")
    g.cable([(57, 27, 40), (57, 27, 54), (46, 42, 75), (23, 55, 107),
             base + (26, 44, 109), base + (3, 18, 113), base + (0, 0, 90),
             base + (0, 0, 77)], 1.65, _RED)


def _driver(s, g):
    # The bright copper return lug loses continuity as the screw backs out.
    head = np.array([68., -29., 20.4])
    g.box((43.5, -29, 21.1), (52, 12.3, 1.2), _BRASS, _y(.135))
    g.shaft((68, -29, 18), (68, -29, 18.7), 8.7, _BRASS)
    g.shaft((68, -29, 18.6), (68, -29, 19), 5.6, _DARK)
    theta = float(s["joint"][2])
    pitch = 1000*float(s["parameters"][1])
    rise = theta*pitch/_ANGLE
    top = head + (0, 0, rise)
    g.shaft(top-(0, 0, 11), top-(0, 0, 2), 1.65, _STEEL)
    g.helix(top-(0, 0, 10.8), 1.82, pitch, 8.6, .29, theta, _STEEL)
    _screw(g, top, 4.8, theta)

    x, y, d = s["tip"][:3] * 1000
    base = head + (x, y, -d)
    spin = float(s["joint"][0])
    for delta in (0., pi*.5):
        g.box(base+(0, 0, 1.8), (3.5, .82, 3.6), _DARK, _z(spin+delta))
    g.lathe(base, [(1.2, 2), (2.7, 6), (2.7, 21), (3.5, 24), (3.5, 31)], _DARK)
    g.lathe(base, [(5.5, 29), (7.3, 30), (7.3, 44), (8.7, 45), (8.7, 49)], _STEEL)
    for i in range(8):
        a = spin + i*pi*.25
        g.box(base + _z(a) @ [7.32, 0, 37.3], (.36, 2., 11.3),
              "#f36a30" if i==0 else _DARK, _z(a))
    g.lathe(base, [(9., 47), (11.8, 49), (13., 56), (13.7, 61),
                   (13.7, 122), (12., 125), (10., 126)], _BLACK)
    g.lathe(base, [(12.9, 56), (13.65, 57), (13.85, 62), (13.7, 63)], "#f06028")
    for h in (67, 71, 75, 110, 114, 118):
        g.lathe(base, [(13.68, h), (14., h+.45), (14., h+1.4), (13.68, h+2)], _DARK)
    g.rounded(base+(0, -13.1, 92), (9., 3.5, 25), 1.65, _DARK, .64)
    g.box(base + (0, -15., 96), (6., 1.4, 12), "#de5521")
    g.shaft(base+(0, -13.5, 84), base+(0, -15.5, 84), 1.95,
            "#5de988" if abs(float(s["joint"][1])) > 3 else "#393c38")
    g.shaft(base+(0, 0, 125), base+(0, 0, 126.5), 7., _DARK)
    g.box(base+(0, 0, 126.75), (7., 3.2, .8), _BLACK)


def _board(s, g):
    g.camera((180, -303, 296), (4, -3, 57), 31.5)
    _chassis(g)
    _pcb(g)
    _meter(s, g)
    _test(s, g)
    _driver(s, g)


def draw(task, s, g):
    functions = {"E607": _padlock, "R002": _bulb, "E617": _board}
    functions[task](s, _Parts(g))
