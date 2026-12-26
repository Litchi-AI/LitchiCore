"""Presentation geometry in metres. All changing surfaces are driven by recorded states."""
from math import cos, sin, sqrt, tau

import numpy as np


STEEL = (.74, .79, .82, "metal")
NICKEL = (.48, .54, .57, "metal")
WHITE = (.97, .96, .92, "ceramic")
WATER = (.38, .81, .9, "glass")


def _lathe(g, center, profile, color, n=64):
    angle = np.arange(n)*tau/n
    rings = [np.stack((r*np.cos(angle), r*np.sin(angle), np.zeros(n)+z), axis=1)
             for r, z in profile]
    cells = np.arange((len(profile)-1)*n)
    adjacent = cells - cells % n + (cells+1) % n
    tri = np.vstack([np.stack([cells, adjacent, adjacent+n], 1),
                     np.stack([cells, adjacent+n, cells+n], 1)])
    g.mesh(np.vstack(rings)+center, tri, color)


def _basin(g, x, y, z, w, d, h, body, rim):
    g.box((x, y, z-.004), (w+.008, d+.008, .008), body)
    for i in (-1, 1):
        g.box((x+i*(w+.004)/2, y, z+h/2), (.004, d+.008, h), body)
        g.box((x, y+i*(d+.004)/2, z+h/2), (w, .004, h), body)
        g.box((x+i*(w+.004)/2, y, z+h), (.009, d+.012, .004), rim)
        g.box((x, y+i*(d+.004)/2, z+h), (w, .009, .004), rim)


def _counter(g, color="#7d9293", z=0.):
    g.box((0, 0, z-.03), (3, 3, .06), color)


def roll(s, g):
    g.camera((.165, -.435, .61), (0., .012, .008), 35)
    _counter(g, "#344349", -.023)
    wood = (.77, .55, .34, "wood")
    g.box((0, 0, -.012), (.636, .389, .021), wood)
    rng = np.random.default_rng(125)
    for j in range(13):
        tint = rng.uniform(.91, 1.02)
        col = (.79*tint, .59*tint, .393*tint, "wood")
        g.box((0, .03*(j-6), -.00076), (.636, .02995, .0015), col)
    for j in range(43):
        u = rng.uniform(-.165, .165)
        v = rng.uniform(-.136, .136)
        if abs(u) < .077:
            u += .109 if u > 0 else -.109
        g.sphere((u, v, .00005), (rng.uniform(.0008, .003), .0012, .00028), "#eedfca")
    # Small flour bowl and steel bench scraper outside the swept volume.
    _lathe(g, (-.251, .127, 0), [(.001, 0), (.043, 0), (.061, .046),
                                  (.059, .047), (.039, .006), (.001, .006)], WHITE)
    g.sphere((-.251, .127, .025), (.052, .052, .018), "#f0e7d6")
    g.box((.219, .088, .002), (.084, .14, .002), STEEL)
    g.cylinder((.253, .017, .009), (.253, .159, .009), .009, "#a44f32")
    g.cylinder((.208, .142, .003), (.208, .142, .004), .004, "#635755")
    h = s["h"]
    r = float(s["radius"])
    # Same width and area-preserving lengths as the material discretization.
    l = 2*r*s["start"]/len(h)/h
    cy = np.cumsum(l) - (l+l.sum())*.5
    widths = r*np.sqrt(1-(np.linspace(-1, 1, len(l), endpoint=False)+1/len(l))**2)
    outline = np.vstack([np.stack([widths, cy, h], 1),
                         np.stack([-widths, cy, h], 1)[::-1]])
    n = len(outline)
    vertices, faces = [], []
    for factor, fraction in ((.93, 0.), (1., .22), (.998, .67), (.93, .97), (.77, 1.)):
        vertices.extend(np.stack((factor*outline[:, 0], outline[:, 1], fraction*outline[:, 2]), 1))
    for band in range(4):
        for j in range(n):
            a = band*n+j
            b = band*n+(j+1) % n
            faces += [(a, b, b+n), (a, b+n, a+n)]
    for j in range(len(h)-1):
        a, b = 4*n+j, 5*n-j-1
        faces += [(a, a+1, b-1), (a, b-1, b)]
    g.mesh(vertices, faces, "#f0cf94")
    y, z, a = float(s["y"]), float(s["gap"])+.023, float(s["angle"])
    g.cylinder((-.114, y, z), (.114, y, z), .023, wood)
    for sign in (-1, 1):
        g.cylinder((sign*.114, y, z), (sign*.176, y, z), .011, "#904c29")
        g.cylinder((sign*.112, y, z), (sign*.117, y, z), .018, STEEL)
        g.sphere((sign*.176, y, z), (.009, .011, .011), "#854628")
        for dx in (.093, .099):
            g.cylinder((sign*dx, y, z), (sign*(dx+.002), y, z), .0233, "#9b6035")
    for j in range(4):
        angle = a+j*1.571
        yy, zz = y+.02265*cos(angle), z+.02265*sin(angle)
        g.cylinder((-.085, yy, zz), (.084, yy, zz), .00049, "#ae7143")


def rinse(s, g):
    g.camera((.172, -.36, .63), (-.04, .01, .041), 38)
    _counter(g, NICKEL, -.007)
    _basin(g, -.056, 0, .001, .53, .351, .074, NICKEL, STEEL)
    _basin(g, 0, 0, .013, .243, .193, .058, "#c99b62", "#ebc68e")
    _lathe(g, (-.217, 0, .002), [(.001, 0), (.074, 0), (.092, .049), (.09, .052),
                                 (.087, .049), (.071, .004), (.001, .004)], STEEL)
    for r, n in ((.028, 10), (.044, 16), (.059, 22)):
        for a in np.arange(n)*tau/n:
            g.cylinder((-.217+r*cos(a), r*sin(a), .005), (-.217+r*cos(a), r*sin(a), .0066),
                       .0036, "#394348")
    g.cylinder((.159, -.07, .001), (.159, -.07, .004), .027, STEEL)
    for j in range(4):
        g.box((.159, -.084+.009*j, .0045), (.031, .003, .001), "#364348")
    height = .014+float(s["volume"])*.000022
    g.box((0, 0, height), (.242, .192, .0012), WATER)
    for j, (px, py) in enumerate(s["pieces"]):
        dirt, wet = float(s["dirt"][j]), float(s["wet"][j])
        color = (.95-.44*dirt, .822-.47*dirt, .46-.30*dirt, "ceramic")
        g.sphere((px, py, .036), (.037, .028, .024), color)
        for i in range(6):
            a = i*tau/6
            g.sphere((px+.019*cos(a), py+.012*sin(a), .056),
                     (.004*dirt+.00001, .005*dirt+.00001, .002*dirt+.00001), "#68432c")
        for i in range(4):
            a = tau*i/4+.5
            g.sphere((px+.025*cos(a), py+.019*sin(a), .053+wet*.002), .00001+.00072*wet, WATER)
    x, y = s["xy"]
    fx, fy = s["nozzle"]
    g.cylinder((0, .209, -.004), (0, .209, .234), .014, STEEL)
    g.cylinder((0, .209, 0.), (0, .209, .009), .024, NICKEL)
    g.line([(0., .209, .234), (0., .184, .262), (.52*x, .094+.5*y, .266),
            (x, y, .226), (x, y, .195)], .009, "#465661")
    g.cylinder((x, y, .209), (x, y, .151), .016, STEEL)
    g.cylinder((x, y, .159), (x, y, .15), .0164, "#1c313a")
    radius = sqrt(float(s["flow"])/5.)*.005
    if radius < .0004:
        radius = .00001
    level = .059 if np.linalg.norm(s["pieces"]-(fx, fy), axis=1).min() < .029 else height
    g.cylinder((x, y, .15), (fx, fy, level), radius, (.77, .96, 1., "ceramic"))
    for i, a in enumerate(np.arange(9)*tau/9):
        p = float(s["water"])*.051+i*1.14
        g.sphere((fx+radius*3*cos(a), fy+radius*3*sin(a), level+radius*(1.55+1.51*sin(p))),
                 (.29*radius, .27*radius, .47*radius), WATER)


def frost(s, g):
    g.camera((.31, -.372, .385), (.009, 0., .101), 38)
    _counter(g, "#6b8587")
    _lathe(g, (0, 0, 0), [(.002, .002), (.093, .002), (.094, .009), (.061, .012),
                           (.044, .045), (.132, .045), (.132, .054), (.001, .054)], WHITE)
    g.cylinder((0, 0, .047), (0, 0, .049), .1323, STEEL)
    angle, r = float(s["phase"]), float(s["radius"])
    for i in range(12):
        a = angle + i*tau/12
        g.cylinder((.115*cos(a), .115*sin(a), .054), (.127*cos(a), .127*sin(a), .054),
                   .0008, "#9eaba6")
    for j in range(3):
        z = .054+j*.023
        g.cylinder((0, 0, z), (0, 0, z+.021), r+.006, "#d7974a")
        g.cylinder((0, 0, z+.021), (0, 0, z+.023), r+.005, "#ffebc2")
    g.cylinder((0, 0, .123), (0, 0, .126), r+.006, "#e9b962")
    for j, amount in enumerate(s["ring"]):
        a = angle+tau*j/len(s["ring"])
        # mL -> section area -> strand radius. Below the sponge top when empty.
        strand = sqrt(max(0., float(amount))*1.e-6*len(s["ring"])/(np.pi*tau*r))
        g.sphere((r*cos(a), r*sin(a), .125+.57*strand),
                 max(.00005, strand*1.37), "#fff5da")
    x = r+float(s["offset"])
    p, q = float(s["pressure"]), float(s["rate"])
    g.cylinder((x, 0., .129 if q > .001 else .146), (x, 0., .1462),
               max(.00002, .005*sqrt(q/.28)), "#fff6e1")
    _lathe(g, (x, 0., .146), [(.004, 0), (.006, .002), (.012, .026), (.014, .028)], STEEL)
    _lathe(g, (x, 0., .173), [(.012, 0), (.023, .031), (.036-.004*p, .079),
                              (.03-.005*p, .112), (.009, .127), (.014, .139)], "#f4e0be")
    g.cylinder((x, 0., .298), (x, 0., .304), .01, "#af5951")
    g.box((-.186, .023, .005), (.026, .144, .003), STEEL)
    g.box((-.186, -.083, .009), (.026, .071, .017), "#783e2e")
    for y in (-.1, -.07):
        g.cylinder((-.186, y, .017), (-.186, y, .018), .003, STEEL)
    _lathe(g, (-.194, .164, 0), [(.001, 0), (.052, 0), (.073, .059), (.069, .06),
                                  (.048, .006), (.001, .006)], WHITE)
    g.sphere((-.194, .164, .034), (.061, .061, .018), "#f9e3bc")


def ice(s, g):
    g.camera((.22, -.508, .655), (.057, 0., .076), 35)
    _counter(g, "#d9ae75")
    _basin(g, .152, 0, .020, .294, .210, .042, "#99a6af", "#d8e1e2")
    g.box((.152, 0, .006), (.289, .207, .012), "#737e81")
    for j in range(8):
        g.box((.152, .023*(j-3.5), .0199), (.277, .002, .0004), "#b5c2c7")
    _lathe(g, (-.12, 0, 0), [(.001, 0.), (.072, 0.), (.078, .004), (.078, .103),
                              (.076, .105), (.075, .104), (.075, .009), (.001, .009)], "#edb81e")
    _lathe(g, (-.12, 0, 0), [(.0783, .102), (.079, .105), (.075, .106),
                              (.0747, .102)], "#ffe797")
    for q in s["q"]:
        g.sphere(q, .010, (.82, .96, 1., "glass"))
        g.sphere(q, (.007, .0073, .0076), "#d9eef9")
    x, y, z, a = s["tool"]
    mat = np.array([[cos(a), 0., -sin(a)], [0., 1., 0.], [sin(a), 0., cos(a)]])

    def world(u, v, w):
        return mat@np.array([u, v, w])+(x, y, z)

    purple = (.38, .19, .56, "ceramic")
    g.box(world(0, 0, -.0015), (.114, .104, .003), purple, mat)
    for side in (-1, 1):
        g.box(world(0, side*.052, .020), (.114, .004, .044), purple, mat)
        g.cylinder(world(-.057, side*.052, .042), world(.057, side*.052, .042), .0022, "#a879c7")
    g.box(world(.059, 0, .02), (.004, .108, .044), purple, mat)
    g.cylinder(world(.059, 0, .023), world(.184, 0, .039), .012, purple)
    g.cylinder(world(.098, 0, .028), world(.171, 0, .038), .013, "#9260b2")
    g.sphere(world(.184, 0, .039), .012, purple)
