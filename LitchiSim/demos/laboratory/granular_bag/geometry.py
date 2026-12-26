"""Solver-neutral world-metre geometry with stable vertex identity."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometrySpec:
    width_m: float = .12
    depth_m: float = .10
    height_m: float = .14
    bottom_z_m: float = .06
    spacing_m: float = .008  # Grid pitch; triangle diagonals are at most sqrt(2) times this.
    grip_width_m: float = .024
    grip_height_m: float = .008
    corner_radius_m: float = 0.
    panel_fullness_m: float = 0.
    grip_span_m: float = 0.  # Zero retains width_m; otherwise a tapered, sewn mouth.


@dataclass(frozen=True)
class BagGeometry:
    rest_vertices_world_m: np.ndarray
    triangles: np.ndarray
    rim_vertex_ids: np.ndarray
    grip_left_vertex_ids: np.ndarray
    grip_right_vertex_ids: np.ndarray

    @property
    def pins(self) -> np.ndarray:
        return np.concatenate((self.grip_left_vertex_ids, self.grip_right_vertex_ids)).astype(np.int32)


def build_bag(spec: GeometrySpec) -> BagGeometry:
    """Weld five gridded panels by integer keys, keeping one ordered mouth ring."""
    values = list(vars(spec).values())
    if (not np.isfinite(values).all() or min(spec.width_m, spec.depth_m, spec.height_m,
            spec.spacing_m, spec.grip_width_m, spec.grip_height_m) <= 0 or spec.bottom_z_m < 0
            or spec.grip_width_m >= spec.depth_m or spec.grip_height_m >= spec.height_m):
        raise ValueError('invalid bag dimensions, grid pitch or grip width')
    if (not 0 <= spec.corner_radius_m < min(spec.width_m, spec.depth_m, spec.height_m)/2
            or not 0 <= spec.panel_fullness_m <= .02
            or spec.grip_span_m < 0
            or (spec.grip_span_m and not .6*spec.width_m <= spec.grip_span_m <= spec.width_m)):
        raise ValueError('invalid rounded bag, fullness or mouth span')
    nx, ny, nz = np.ceil(np.array([spec.width_m, spec.depth_m, spec.height_m])/spec.spacing_m).astype(int)
    keys, triangles = {}, []

    def vertex(key):
        if key not in keys:
            keys[key] = len(keys)
        return keys[key]

    def panel(nu, nv, key, reverse=False):
        for u in range(nu):
            for v in range(nv):
                a, b, c, d = [vertex(key(i,j)) for i,j in ((u,v),(u+1,v),(u+1,v+1),(u,v+1))]
                faces = ((a,b,c),(a,c,d)) if (u+v)%2 == 0 else ((a,b,d),(b,c,d))
                triangles.extend(tuple(reversed(f)) if reverse else f for f in faces)

    panel(nx, ny, lambda i,j: (i,j,0), reverse=True)
    panel(nx, nz, lambda i,k: (i,0,k))
    panel(nx, nz, lambda i,k: (i,ny,k), reverse=True)
    panel(ny, nz, lambda j,k: (0,j,k), reverse=True)
    panel(ny, nz, lambda j,k: (nx,j,k))
    points = np.asarray(list(keys), dtype=np.float64)/[nx,ny,nz]
    points = points*[spec.width_m,spec.depth_m,spec.height_m]+[-spec.width_m/2,-spec.depth_m/2,spec.bottom_z_m]
    rim_keys = ([(i,0,nz) for i in range(nx)] + [(nx,j,nz) for j in range(ny)]
        + [(i,ny,nz) for i in range(nx,0,-1)] + [(0,j,nz) for j in range(ny,0,-1)])
    rim = np.array([keys[k] for k in rim_keys], dtype=np.int32)
    left, right = [], []
    for key, index in keys.items():
        i,j,k = key
        if (points[index,2] >= spec.bottom_z_m+spec.height_m-spec.grip_height_m-1e-10
                and abs(points[index,1]) <= spec.grip_width_m/2+1e-10):
            if i == 0:
                left.append(index)
            elif i == nx:
                right.append(index)
    if not left or not right:
        raise ValueError('grid pitch leaves a grip patch without vertices')
    # Keep the welded panel IDs, open rim and closed bottom. This changes the
    # stress-free material surface, never a post-solve display or containment.
    if spec.corner_radius_m:
        r = spec.corner_radius_m
        core = points.copy()
        core[:,0] = np.clip(points[:,0], -spec.width_m/2+r, spec.width_m/2-r)
        core[:,1] = np.clip(points[:,1], -spec.depth_m/2+r, spec.depth_m/2-r)
        core[:,2] = np.maximum(points[:,2], spec.bottom_z_m+r)
        delta = points-core
        norm = np.linalg.norm(delta, axis=1)
        points = core+delta*(r/np.maximum(norm, r))[:,None]
    # Extra developed fabric comes from the declared larger pattern and its
    # broad, smooth fullness, rather than reducing membrane stiffness.
    material = np.asarray(list(keys), dtype=np.float64)/[nx,ny,nz]
    x, y, u = material[:,0]*2-1, material[:,1]*2-1, material[:,2]
    fullness = spec.panel_fullness_m*np.sin(np.pi*u)
    points[:,0] += fullness*x*(1-y*y)
    points[:,1] += fullness*y*(1-x*x)
    if spec.grip_span_m:
        s = np.clip((u-.55)/.45, 0., 1.)
        taper = s*s*(3-2*s)
        points[:,0] *= 1-(1-spec.grip_span_m/spec.width_m)*taper
    return BagGeometry(points.astype(np.float32), np.asarray(triangles,dtype=np.int32), rim,
        np.array(left,dtype=np.int32), np.array(right,dtype=np.int32))
