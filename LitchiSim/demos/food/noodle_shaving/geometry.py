"""Dough shape, finite curved blade and receiving basin."""

import numpy as np
import trimesh


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


def quad_faces(rows, columns, wrap=False):
    stride = columns if wrap else columns-1
    i, j = np.meshgrid(np.arange(rows-1), np.arange(stride), indexing='ij')
    a = i*columns + j
    b = i*columns + (j+1) % columns
    c, d = a + columns, b + columns
    return np.stack((a, c, b, b, c, d), axis=-1).reshape(-1, 3)


class Dough:
    def __init__(self, cfg):
        spec = cfg['dough']
        self.origin = np.asarray(spec['origin_m'])
        angle = np.deg2rad(spec['tilt_deg'])
        self.frame = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        self.length, self.width, self.height = spec['size_m']

    def world(self, local):
        return np.asarray(local) @ self.frame.T + self.origin

    def local(self, world):
        return (np.asarray(world) - self.origin) @ self.frame

    def width_at(self, x):
        u = np.clip(2*x/self.length, -1, 1)
        return self.width/2 * (.66 + .34*np.sqrt(1-u**12))

    def top(self, x, y):
        u = np.clip(2*x/self.length, -1, 1)
        v = np.clip(y/self.width_at(x), -1, 1)
        return self.height * ((.36 + .64*np.sqrt(1-v*v))*(1-.23*u**6) + .015*np.sin(11*u+2*v))

class Basin:
    def __init__(self, spec):
        self.center = np.asarray(spec['center_m'])
        self.radius = spec['inner_radius_m']
        self.floor = spec['floor_m']
        self.rim = spec['rim_m']
        self.water_height = spec.get('water_height_m')
        if self.water_height is not None:
            self.water_radius = self.radius*((self.water_height-self.floor)/(self.rim-self.floor))**(1/3.3)

    def floor_at(self, r):
        return self.floor + (self.rim-self.floor)*(np.clip(r/self.radius, 0, 1)**3.3)

    def mesh(self):
        radii = np.linspace(0, self.radius, 37)
        profile = np.column_stack((radii, self.floor_at(radii)))
        lip = np.array([[self.radius+.002, self.rim+.0015], [self.radius+.005, self.rim+.0005],
                        [self.radius+.006, self.rim-.0035]])
        outer = profile[1:-1][::-1].copy()
        outer[:, 0] += .005*np.linspace(1, 0, len(outer))
        outer[:, 1] -= .006
        profile = np.vstack((profile, lip, outer, [.065, .009], [.056, .001], [0, .001]))
        mesh = trimesh.creation.revolve(profile, sections=120)
        mesh.apply_translation([*self.center, 0])
        mesh.fix_normals()
        return mesh

    def water_mesh(self):
        radius = self.water_radius
        top = np.column_stack((np.linspace(0, radius, 37), np.full(37, self.water_height)))
        lower = np.linspace(radius, 0, 16)
        profile = np.vstack((top, np.column_stack((lower, self.floor_at(lower)-.0007))))
        mesh = trimesh.creation.revolve(profile, sections=120)
        mesh.apply_translation([*self.center, 0])
        mesh.fix_normals()
        return mesh


def edge_polyline():
    y = np.linspace(-.0115, .0115, 15)
    arc = (y/.0115)**2
    return np.column_stack((-.004*arc, y, .012*arc))


def shaver_mesh():
    # The lips of the finite edge leave the surface on both sides of a shave.
    nose = edge_polyline()
    y = nose[:, 1]
    heel = np.column_stack((np.full(len(y), -.047), 1.22*y, .010+.85*nose[:, 2]))
    top = np.stack((nose, heel)).reshape(-1, 3)
    lower = top - [0, 0, .00115]
    faces = quad_faces(2, len(y))
    edge = np.r_[np.arange(len(y)), np.arange(len(top)-1, len(y)-1, -1)]
    other = np.roll(edge, -1)
    m = len(top)
    walls = np.vstack((np.column_stack((edge, other, edge+m)), np.column_stack((other, other+m, edge+m))))
    blade = trimesh.Trimesh(np.vstack((top, lower)), np.vstack((faces, (faces+m)[:, ::-1], walls)), process=False)
    blade.fix_normals()
    return blade
