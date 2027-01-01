"""The recorded action: fixture, leads, tie, lock and robot, posed from ``recording.npz``.

Shapes follow ``station.py``. Bevels, side rails and the pawl's profile stay inside the simulated outlines.
"""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.interpolate import CubicSpline
from scipy.sparse import csr_matrix
import trimesh

from litchisim.render.ovrtx.film import matrix, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased, grid_faces, lathe, merge, rounded_box, unit

from ..cinch import ANGLE, RIDGE, THROAT, N
from .bench import prism, turn


class Replay:
    """Recorded states at any shutter time; neighbouring 60 Hz states are blended linearly."""

    def __init__(self, record, cinch):
        planned = cinch.robot.q
        if planned.shape != record['robot_q'].shape or abs(planned-record['robot_q']).max() > 1e-6:
            raise ValueError('the record does not match this configuration')
        self.record, self.cinch, self.clock = record, cinch, record['times']

    def blend(self, values, times):
        at = np.clip(np.asarray(times)/self.cinch.dt, 0, len(self.clock)-1)
        low = np.minimum(at.astype(int), len(self.clock)-2)
        weight = (at-low).reshape(-1, *[1]*(values.ndim-1))
        return values[low]*(1-weight)+values[low+1]*weight

    def poses(self, geom, times):
        rows = self.cinch.robot.poses[:, geom].copy()
        flips = np.cumprod(np.r_[1, np.where((rows[1:, 3:]*rows[:-1, 3:]).sum(1) < 0, -1, 1)])
        rows[:, 3:] *= flips[:, None]
        rows = self.blend(rows, times)
        result = np.tile(np.eye(4), (len(rows), 1, 1))
        x, y, z, w = unit(rows[:, 3:]).T
        result[:, :3, :3] = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]).transpose(2, 0, 1)
        result[:, :3, 3] = rows[:, :3]
        return result

    def speed(self, focus, reach):
        """Fastest visible motion (m/s) in every 60 Hz step within ``reach`` of ``focus``."""
        geoms = [self.cinch.robot.model.geom(name).id for name, *_ in self.cinch.robot.parts]
        points = np.concatenate([self.record['zip_points'], self.cinch.robot.poses[:, geoms, :3]], axis=1)
        near = np.linalg.norm(points-focus, axis=2) < reach
        step = np.linalg.norm(np.diff(points, axis=0), axis=2)
        return (step*near[1:]).max(axis=1)/self.cinch.dt


def moving(bench, name, poses):
    path = f'/World/Robot/{name}'
    transform = UsdGeom.Xform.Define(bench.stage, path).AddTransformOp()
    for frame, pose in enumerate(poses):
        transform.Set(matrix(pose), Usd.TimeCode(frame))
    return path


class Strap:
    """The tie as moulded: smooth side rails with a ladder of saw teeth between them, at the simulated pitch."""

    # Across the tie: offset from the centre in half widths, height in half thicknesses, tooth weight.
    SECTION = np.array([(-.92, -1, 0), (.92, -1, 0), (.98, -.86, 0), (1, -.5, 0), (1, .5, 0), (.98, .86, 0), (.92, 1, 0),
                        (.77, 1, 0), (.73, 1, 1), (-.73, 1, 1), (-.77, 1, 0), (-.92, 1, 0), (-.98, .86, 0), (-1, .5, 0),
                        (-1, -.5, 0), (-.98, -.86, 0)])

    def __init__(self, p, material):
        every, count = p['samples_per_tooth'], len(material)
        teeth = np.arange(0, count, every)
        teeth = teeth[material[teeth] < p['length']-.004]
        # Each tooth climbs slowly and drops steeply; its crest keeps the simulated sample and height.
        rows = [(m+at, high) for m in teeth for at, high in ((-1.95, 0), (-.30, 1), (.08, 1), (.34, 0))]
        rows += [(m, 0) for m in range(teeth[-1]+1, count)]
        at, high = np.array([row for row in rows if 0 <= row[0] <= count-1], float).T
        spline = CubicSpline(np.arange(count), np.eye(count))
        self.where, self.slope = spline(at), spline(at, 1)
        along = np.interp(at, np.arange(count), material)
        tip = np.minimum(1, .58+.42*(p['length']-along)/.006)
        self.across = .5*p['width']*tip[:, None]*self.SECTION[:, 0]
        self.up = .5*p['thickness']*self.SECTION[:, 1]+RIDGE*high[:, None]*self.SECTION[:, 2]
        n, k = self.across.shape
        i, j = np.meshgrid(np.arange(n-1), np.arange(k), indexing='ij')
        a, b = (i*k+j).ravel(), (i*k+(j+1) % k).ravel()
        ends = np.array([(0, j, j+1) for j in range(1, k-1)])
        self.f = np.vstack([np.c_[a, b+k, b], np.c_[a, a+k, b+k], ends, ends[:, ::-1]+(n-1)*k])
        self.uv = np.dstack(np.broadcast_arrays(along[:, None], np.cumsum(np.r_[0, np.linalg.norm(
            np.diff(self.SECTION[:, :2]*[.5*p['width'], .5*p['thickness']], axis=0), axis=1)])[None])).reshape(-1, 2)
        self.smooth = self.corner_weights(np.c_[along, np.zeros((n, 2))])

    def corner_weights(self, straight):
        """Which triangles share a corner's normal, decided once on the straight tie so that shading cannot flicker."""
        v = self.surface(straight, np.tile([0., 1, 0], (len(straight), 1)), np.tile([0., 0, 1], (len(straight), 1)))
        flat = unit(self.areas(v))
        corner = np.arange(self.f.size)
        member = csr_matrix((np.ones(self.f.size), (corner, self.f.ravel())), shape=(self.f.size, len(v)))
        pairs = (member @ member.T).tocoo()
        keep = (flat[pairs.row//3]*flat[pairs.col//3]).sum(1) > np.cos(np.radians(24))
        return csr_matrix((np.ones(keep.sum()), (pairs.row[keep], pairs.col[keep]//3)), shape=(self.f.size, len(self.f)))

    def surface(self, points, side, normal):
        return (points[:, None]+self.across[..., None]*side[:, None]+self.up[..., None]*normal[:, None]).reshape(-1, 3)

    def areas(self, v):
        a, b, c = (v[self.f[:, k]] for k in range(3))
        return np.cross(b-a, c-a)

    def shape(self, points):
        """Vertices and corner normals of the tie along solver nodes ``points``."""
        tangent = unit(self.slope @ points)
        side = np.tile([-1., 0, 0], (len(tangent), 1))
        v = self.surface(self.where @ points, side, np.cross(side, tangent))
        return v, unit(self.smooth @ self.areas(v)*1e9)


def rounded_loop(half_x, half_z, radius, steps=7):
    """A rounded rectangle in x and z with the same number of points for every size."""
    a = np.concatenate([np.linspace(q, q+np.pi/2, steps) for q in np.arange(4)*np.pi/2])
    sx, sz = np.repeat([1, -1, -1, 1], steps), np.repeat([1, 1, -1, -1], steps)
    return np.c_[sx*(half_x-radius)+radius*np.cos(a), sz*(half_z-radius)+radius*np.sin(a)]


def lock_parts():
    """The head around its throat: a moulded housing with the simulated tunnel, and the sprung pawl inside."""
    mm = 1e-3
    y = -THROAT/mm                                  # the housing spans 8 mm around the throat
    tunnel, skin = (4.4, 1.37), (6.0, 3.87)

    def loop(at, size, grow, radius):
        ring = rounded_loop(size[0]+grow, size[1]+grow, radius)
        return np.c_[ring[:, 0], np.full(len(ring), at), ring[:, 1]]

    rings = [loop(y+3.3, tunnel, 0, .25), loop(y-3.3, tunnel, 0, .25), loop(y-4, tunnel, .5, .6), loop(y-4, skin, -.75, .7),
             loop(y-3.78, skin, -.24, 1.0), loop(y-3.3, skin, 0, 1.2), loop(y+3.3, skin, 0, 1.2), loop(y+3.78, skin, -.24, 1.0),
             loop(y+4, skin, -.75, .7), loop(y+4, tunnel, .5, .6)]
    count, k = len(rings), len(rings[0])
    i, j = np.meshgrid(np.arange(count), np.arange(k), indexing='ij')
    a, b = (i*k+j).ravel(), (i*k+(j+1) % k).ravel()
    c, d = ((i+1) % count*k+j).ravel(), ((i+1) % count*k+(j+1) % k).ravel()
    v, f = np.concatenate(rings)*mm, np.vstack([np.c_[a, b, d], np.c_[a, d, c]])
    if trimesh.Trimesh(v, f, process=False).volume < 0:
        f = f[:, ::-1]
    root = rounded_box((.009, .004, .0026), (0, -.008, -.00464), .0006)
    # Seen from +x: hinged to the roof at the exit, with three teeth at the depth of the simulated pawl.
    tongue = np.array([(-12.7, 1.37), (-12.7, 1.02), (-9.6, .98), (-9.0, .815), (-8.7, 1.02), (-8.0, .81), (-7.7, 1.02),
                       (-7.0, .805), (-6.3, 1.05), (-6.2, 1.30), (-7.2, 1.37)])*mm
    if np.sum(tongue[:, 0]*np.roll(tongue[:, 1], -1)-np.roll(tongue[:, 0], -1)*tongue[:, 1]) < 0:
        tongue = tongue[::-1]
    pawl = prism(tongue, .006).moved((-.003, 0, 0), np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]]))
    return merge([creased(v, f, 32.), root]), pawl


def bolt(radius, height):
    """A hexagon head with a chamfered top, standing on its washer at z = 0."""
    head = lathe([(radius, .0012), (radius, height-.0010), (radius*.90, height), (0, height)], 6)
    return creased(head.v, head.f, 25.), lathe([(radius*1.42, 0), (radius*1.42, .0010), (radius*1.36, .0013), (0, .0013)], 40, 60)


def add_fixture(bench, p):
    """Both bearings with their combs, nuts and boots, and the foot of the arm."""
    along, z = turn(y=90), p['support_z']
    face = [(0, .013), (.030, .013), (.0306, .0122), (.0334, .0122), (.034, .013), (.0535, .013), (.055, .0115)]
    drum = lathe([*((r, -x) for r, x in face), (.055, -.0024), (.0542, -.0016), (.0542, .0016), (.055, .0024), *face[::-1]], 144, 30)
    disc = lathe([(0, -.0035), (.0502, -.0035), (.051, -.0027), (.051, .0027), (.0502, .0035), (0, .0035)], 144, 30)
    cap = lathe([(.0042, 0), (.0042, .0022), (.0037, .0028), (.0023, .0028), (.0023, .0008), (0, .0008)], 32, 30)
    head, washer = bolt(.0058, .006)
    nut = lathe([(0, -.005), (.0074, -.005), (.0085, -.0042), (.0085, .0042), (.0074, .005), (0, .005)], 6)
    nut = creased(nut.v, nut.f, 25.)
    sleeve = lathe([(0, -.003), (.0066, -.003), (.007, -.0026), (.007, .003), (0, .003)], 48, 30)
    boot = lathe([(0, -.003), (.0062, -.003), (.0068, -.0022), (.0068, -.0006), (.0064, 0), (.0068, .0006), (.0068, .0022), (.0062, .003), (0, .003)], 48, 40)
    for side in (-1, 1):
        x = p['span']*.5*side
        y = x+.023*side
        bench.add('graphite', rounded_box((.094, .17, .016), (y, 0, .008), .0014), rounded_box((.031, .052, .064), (y, 0, .045), .0012),
                  drum.moved((y, 0, z), along))
        bench.add('teal', disc.moved((y-.015*side, 0, z), along), rounded_box((.044, .078, .016), (y, 0, .068), .0014))
        bench.add('steel', *(part.moved((y+u*.034, v*.069, .016)) for part in (head, washer) for u in (-1, 1) for v in (-1, 1)),
                  *(cap.moved((y+.013*side, .0445*np.sin(a), z+.0445*np.cos(a)), turn(y=90*side)) for a in np.arange(6)*np.pi/3))
        nuts, boots = [], []
        for j in range(N):
            a = (j+.5)*ANGLE
            at = np.array([0, -p['pitch_radius']*np.sin(a), z+p['pitch_radius']*np.cos(a)])
            nuts += [nut.moved(at+(x+.003*side, 0, 0), along @ turn(z=17*j)), sleeve.moved(at+(x-.005*side, 0, 0), turn(y=90*side))]
            boots.append(boot.moved(at+(x-.009*side, 0, 0), along))
        bench.add('brass', *nuts)
        bench.add('rubber', *boots)
    x, y, z = p['base']
    bench.add('graphite', lathe([(.123, -.012), (.123, -.0012), (.1218, 0), (.110, 0), (.110, .0032), (.1092, .004), (0, .004)], 144, 30).moved((x, y, z)))
    head, washer = bolt(.0065, .0055)
    bench.add('steel', *(part.moved((x+.096*np.cos(a), y+.096*np.sin(a), z+.004)) for part in (head, washer) for a in np.arange(8)*np.pi/4))


def add_leads(bench, replay, times, sides=56, stations=193):
    """Five jacketed leads through the solved beam centrelines."""
    rods, radius = replay.blend(replay.record['rods'], times), replay.cinch.radius
    count = rods.shape[2]
    spline, at = CubicSpline(np.arange(count), np.eye(count)), np.linspace(0, count-1, stations)
    where, slope = spline(at), spline(at, 1)
    a = np.linspace(0, 2*np.pi, sides+1)
    f = grid_faces(stations, sides+1)
    rest = where @ replay.record['rods'][0, ..., 0].T       # jacket marks stay put whichever take a frame falls in
    for k in range(rods.shape[1]):
        material, tile = bench.finishes[f'lead{k}']
        mesh = None
        for frame, line in enumerate(rods[:, k]):
            t = unit(slope @ line)
            y = unit(np.cross([0., 0, 1], t))
            n = y[:, None]*np.cos(a)[:, None]+np.cross(t, y)[:, None]*np.sin(a)[:, None]
            v = (where @ line)[:, None]+radius*n
            if mesh is None:
                uv = np.dstack(np.broadcast_arrays(a[None]*radius, rest[:, k, None]+.071*k))
                mesh = write_mesh(bench.stage, f'/World/Harness/lead_{k}', v.reshape(-1, 3), f, n.reshape(-1, 3), uv.reshape(-1, 2), material, tile=tile)
            set_points(mesh, v.reshape(-1, 3), n.reshape(-1, 3), frame)


def add_tie(bench, replay, times):
    strap = Strap(replay.cinch.p, replay.cinch.material)
    material, tile = bench.finishes['nylon']
    mesh = None
    for frame, points in enumerate(replay.blend(replay.record['zip_points'], times)):
        v, n = strap.shape(points)
        if mesh is None:
            mesh = write_mesh(bench.stage, '/World/Harness/strap', v, strap.f, n.reshape(-1, 3, 3), strap.uv, material, tile=tile)
        set_points(mesh, v, n, frame)
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, 3] = replay.blend(replay.record['slot'], times)+[0, THROAT, 0]
    path = moving(bench, 'lock', poses)
    for finish, part in zip(('nylon', 'pawl'), lock_parts()):
        bench.add(finish, part, parent=path)


def finish_of(name):
    if name in ('r_panda_link0_visual_0', 'r_panda_link7_visual_0'):
        return 'joint'
    if name == 'r_coupler':
        return 'coupler'
    return 'shell' if '_panda_' in name else 'pad' if '_tip_sensor_' in name else 'hand'


def add_robot(bench, replay, times):
    """The arm and hand meshes of the simulation, with split normals so their edges read."""
    robot = replay.cinch.robot
    for name, _, _, mesh, _ in robot.parts:
        path = moving(bench, name, replay.poses(robot.model.geom(name).id, times))
        bench.add(finish_of(name), creased(mesh.vertices, mesh.faces, 38.), parent=path)


def add(bench, replay, times):
    add_fixture(bench, replay.cinch.p)
    add_leads(bench, replay, times)
    add_tie(bench, replay, times)
    add_robot(bench, replay, times)
