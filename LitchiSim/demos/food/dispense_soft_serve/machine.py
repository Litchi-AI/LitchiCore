"""Cap and cup collision solids; nozzle and cup frames have +z up."""
from __future__ import annotations

import numpy as np
import trimesh


def _check(mesh, name):
    if not mesh.is_watertight or mesh.volume <= 0:
        raise RuntimeError(f'{name} solid is not a closed outward mesh')
    return mesh


def ring_prism(outer, inner, z0, z1, name='ring'):
    """Closed solid between two counter-clockwise loops of equal length (N, 2), from z0 to z1."""
    outer, inner = np.asarray(outer, float), np.asarray(inner, float)
    n = len(outer)
    if inner.shape != outer.shape:
        raise ValueError('ring loops must have the same number of points')
    v = np.concatenate([np.c_[outer, np.full(n, z0)], np.c_[outer, np.full(n, z1)],
                        np.c_[inner, np.full(n, z0)], np.c_[inner, np.full(n, z1)]])
    i = np.arange(n)
    j = (i+1) % n
    ob, ot, ib, it = i, i+n, i+2*n, i+3*n
    obj, otj, ibj, itj = j, j+n, j+2*n, j+3*n
    faces = np.concatenate([
        np.c_[ob, obj, otj], np.c_[ob, otj, ot],          # outer wall, outward
        np.c_[ib, it, itj], np.c_[ib, itj, ibj],          # inner wall, facing the hole
        np.c_[ot, otj, itj], np.c_[ot, itj, it],          # top
        np.c_[ob, ib, ibj], np.c_[ob, ibj, obj]])         # bottom
    return _check(trimesh.Trimesh(v, faces, process=True), name)


def circle(r, n, centre=(0., 0.)):
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    return np.c_[centre[0]+r*np.cos(a), centre[1]+r*np.sin(a)]


def star(r_in, r_out, points, n):
    """Star cap orifice: radius between r_in (grooves) and r_out (ridge roots), smooth cosine flutes."""
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    r = r_in+(r_out-r_in)*.5*(1+np.cos(points*a))
    return np.c_[r*np.cos(a), r*np.sin(a)]


def box(x0, x1, y0, y1, z0, z1):
    b = trimesh.creation.box(extents=[x1-x0, y1-y0, z1-z0])
    b.apply_translation([(x0+x1)/2, (y0+y1)/2, (z0+z1)/2])
    return b


class FlowPath:
    """The draw valve and the star cap, nozzle frame (m), from ``cfg['machine']['flow']``.

    Inside the machine (flow law only, not in the MPM domain): the gate slides across the round port, then the throat
    leads to the cap. In the MPM domain: the star cap's bore (``z_cap``) and the valve face closing its top
    (``z_lid``); the serve enters at ``z_inlet``, the top of the cap.
    """

    def __init__(self, flow):
        f = self.f = flow
        self.r_port = f['port_radius']
        self.z_cap = (0., f['cap_length'])
        self.z_inlet = f['cap_length']
        self.z_lid = (f['cap_length'], f['cap_length']+f['lid_thickness'])
        loop = star(f['star_inner_radius'], self.r_port, f['star_points'], 4096)
        self.die_area = float(.5*np.abs(np.sum(loop[:, 0]*np.roll(loop[:, 1], -1)-np.roll(loop[:, 0], -1)*loop[:, 1])))

    def star_radius(self, angle):
        f = self.f
        return f['star_inner_radius']+(self.r_port-f['star_inner_radius'])*.5*(1+np.cos(f['star_points']*angle))

    def die_lattice(self, spacing):
        """Square lattice inside the star bore, half a spacing clear of its wall."""
        gap = spacing/2
        x = np.arange(-self.r_port, self.r_port+spacing/2, spacing)
        p = np.stack(np.meshgrid(x, x, indexing='ij'), -1).reshape(-1, 2)
        keep = np.hypot(p[:, 0], p[:, 1]) < self.star_radius(np.arctan2(p[:, 1], p[:, 0]))-gap
        return p[keep]

    def open_area(self, opening):
        """Uncovered port area (m2) for a gate travel ``opening``: the gate's trailing edge at x = s - half_length."""
        r = self.r_port
        e = float(np.clip(opening-self.f['gate_half_length'], -r, r))
        return float(r*r*np.arccos(-e/r)+e*np.sqrt(r*r-e*e))

    def solids(self):
        """(name, mesh) of the fixed walls in the MPM domain, nozzle frame."""
        f, n = self.f, 256
        rp, w = self.r_port, f['wall']
        cap = ring_prism(circle(rp+w, n), star(f['star_inner_radius'], rp, f['star_points'], n), *self.z_cap, 'cap')
        lid = trimesh.creation.cylinder(radius=rp+w, height=f['lid_thickness'], sections=n)
        lid.apply_translation([0., 0., sum(self.z_lid)/2])
        return [('cap', cap), ('valve_face', _check(lid, 'valve face'))]


def cup_profile(cup):
    """Closed (radius, z) profile of the paper cup's collision shell: the true outer surface and an inner wall
    ``collider_wall`` thick (at least one MPM cell)."""
    rb, rt, h, w = cup['bottom_radius'], cup['top_radius'], cup['height'], cup['collider_wall']
    return np.array([(0., 0.), (rb, 0.), (rt, h), (rt-w, h), (rb-w+(rt-rb)*w/h, w), (0., w)])


def cup_mesh(cup, sections=160):
    return _check(trimesh.creation.revolve(cup_profile(cup), sections=sections), 'cup')
