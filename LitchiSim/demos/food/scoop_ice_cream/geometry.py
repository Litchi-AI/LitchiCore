"""Watertight cup and spoon solids shared by the MPM colliders and the render.

Spoon frame: origin at the centre of the bowl's rim plane, +x towards the tip, +z out of the bowl's opening.
Cup frame: origin at the centre of the cup's base on the table, +z up.
"""
from __future__ import annotations

import numpy as np
import trimesh


def cup_profile(cup):
    """Closed (radius, z) profile of the paper cup's wall and floor, outside then inside."""
    rb, rt, h = cup['bottom_radius'], cup['top_radius'], cup['height']
    w, floor = cup['wall'], cup['floor']
    return np.array([(0., 0.), (rb, 0.), (rt, h), (rt-w, h), (rb-w+(rt-rb)*floor/h, floor), (0., floor)])


def cup_inner_radius(cup, z):
    """Inner wall radius at height ``z`` above the cup base."""
    rb, rt, h, w = cup['bottom_radius'], cup['top_radius'], cup['height'], cup['wall']
    return rb-w+(rt-rb)*np.asarray(z)/h


def cup_mesh(cup, sections=96):
    mesh = trimesh.creation.revolve(cup_profile(cup), sections=sections)
    if not mesh.is_watertight:
        raise RuntimeError('cup solid is not watertight')
    return mesh


def bowl_depth(spoon, u):
    """Depth of the bowl's inner surface below the rim plane at normalised radius ``u``."""
    return spoon['bowl_depth']*(1.-np.asarray(u)**2)


def _bowl_outline(spoon, theta):
    # Slightly egg-shaped: the tip half (+x) is a little fuller than the neck half.
    a, b = spoon['bowl_half_length'], spoon['bowl_half_width']
    x = a*np.cos(theta)
    y = b*np.sin(theta)*(1.+.08*np.cos(theta))
    return x, y


def spoon_bowl_mesh(spoon, rings=14, sectors=64):
    """Closed bowl shell: inner surface, outer surface offset by the sheet thickness, rim band."""
    t = spoon['thickness']
    u = np.linspace(0., 1., rings+1)[1:]
    theta = np.linspace(0., 2*np.pi, sectors, endpoint=False)
    ox, oy = _bowl_outline(spoon, theta)
    inner = [np.array([0., 0., -bowl_depth(spoon, 0.)])]
    outer = [np.array([0., 0., -bowl_depth(spoon, 0.)-t])]
    for ui in u:
        z = -bowl_depth(spoon, ui)
        inner += list(np.stack([ui*ox, ui*oy, np.full(sectors, z)], 1))
        outer += list(np.stack([ui*ox, ui*oy, np.full(sectors, z-t)], 1))
    n = len(inner)
    vertices = np.vstack([inner, outer])
    faces = []
    def ring(k, j):
        return 1+k*sectors+j%sectors
    for j in range(sectors):
        faces.append((0, ring(0, j), ring(0, j+1)))
        faces.append((n, n+ring(0, j+1), n+ring(0, j)))
    for k in range(rings-1):
        for j in range(sectors):
            a, b, c, d = ring(k, j), ring(k, j+1), ring(k+1, j+1), ring(k+1, j)
            faces += [(a, d, c), (a, c, b), (n+a, n+c, n+d), (n+a, n+b, n+c)]
    for j in range(sectors):
        a, b = ring(rings-1, j), ring(rings-1, j+1)
        faces += [(a, n+a, n+b), (a, n+b, b)]
    mesh = trimesh.Trimesh(vertices, np.asarray(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight or mesh.volume <= 0:
        raise RuntimeError('spoon bowl solid is not watertight')
    return mesh


def _handle_centre_z(spoon, x):
    a, t = spoon['bowl_half_length'], spoon['thickness']
    rise = np.tan(np.deg2rad(spoon['handle_rise_deg']))
    return -t/2+np.maximum(0., -a+.001-np.asarray(x))*rise


def spoon_handle_mesh(spoon, stations=48, sides=24):
    """Neck and handle behind the bowl: a closed loft of rounded (superellipse) sections, tapering like flatware."""
    a, t = spoon['bowl_half_length'], spoon['thickness']
    neck_end = -a-spoon['neck_length']
    end = neck_end-spoon['handle_length']
    keys_x = np.array([-a+.001, neck_end, neck_end-.03, end+.014, end+.002])
    keys_w = np.array([.0080, .0052, .0095, .0135, .0090])
    keys_h = np.array([t, 1.8*t, 1.6*t, 1.5*t, 1.3*t])
    x = np.linspace(keys_x[0], keys_x[-1], stations)
    w = np.interp(-x, -keys_x, keys_w)
    h = np.interp(-x, -keys_x, keys_h)
    z = _handle_centre_z(spoon, x)
    phi = np.linspace(0., 2*np.pi, sides, endpoint=False)
    c, s = np.cos(phi), np.sin(phi)
    ey, ez = np.sign(c)*np.abs(c)**.5, np.sign(s)*np.abs(s)**.5     # superellipse, exponent 4
    rings = np.stack([np.stack([np.full(sides, xi), wi/2*ey, zi+hi/2*ez], 1) for xi, wi, hi, zi in zip(x, w, h, z)])
    vertices = np.vstack([rings.reshape(-1, 3), [[x[0], 0., z[0]], [x[-1], 0., z[-1]]]])
    faces = []
    for i in range(stations-1):
        for j in range(sides):
            p, q = i*sides+j, i*sides+(j+1) % sides
            faces += [(p, q, q+sides), (p, q+sides, p+sides)]
    first, last = len(vertices)-2, len(vertices)-1
    for j in range(sides):
        faces.append((first, (j+1) % sides, j))
        faces.append((last, (stations-1)*sides+j, (stations-1)*sides+(j+1) % sides))
    mesh = trimesh.Trimesh(vertices, np.asarray(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight:
        raise RuntimeError('spoon handle solid is not watertight')
    return mesh


def bowl_radius(local, spoon):
    """Normalised radius of the same egg-shaped profile used by the solid."""
    x, y = local[:, 0]/spoon['bowl_half_length'], local[:, 1]/spoon['bowl_half_width']
    u = np.hypot(x, y)
    for _ in range(5):
        u = np.hypot(x, y/(1+.08*x/np.maximum(u, 1e-12)))
    return u


def in_bowl_shell(local, spoon):
    """Points (spoon-frame coordinates) inside the bowl's steel sheet."""
    u = bowl_radius(local, spoon)
    z_in = -bowl_depth(spoon, np.minimum(u, 1.))
    return (u < 1.) & (local[:, 2] < z_in) & (local[:, 2] > z_in-spoon['thickness'])


def in_bowl_cavity(local, spoon, lid=0.022):
    """Points held in the bowl: inside the outline, above the inner surface, up to ``lid`` above the rim."""
    u = bowl_radius(local, spoon)
    z_in = -bowl_depth(spoon, np.minimum(u, 1.))
    return (u < 1.08) & (local[:, 2] > z_in-.0005) & (local[:, 2] < lid)
