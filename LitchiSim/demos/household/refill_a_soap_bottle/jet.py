"""Meter a slender stream through the moving bottle mouth, conserving liquid volume."""
import numpy as np
import trimesh
from litchisim.engine.frontend import HeadlessFrontend
from scipy.spatial.transform import Rotation


class SoapJet:
    outlet_radius = .0022
    mouth_z = .102
    inner_radius = .0245

    def __init__(self):
        self.points = np.empty((0, 3))
        self.volumes = np.empty(0)
        self.pulse = np.empty(0, dtype=int)
        self.stroke = 0
        self.flowing = False
        self.emitted = self.collected = self.spilled = 0.
        self.spill_moment = np.zeros(2)
        self.nozzle = np.zeros(3)

    @property
    def level(self):
        return .004 + self.collected / (np.pi * self.inner_radius**2)

    def centerlines(self):
        """Resample each uninterrupted discharge into overlapping tubular segments."""
        if not len(self.points):
            return
        cuts = np.flatnonzero(np.diff(self.pulse)) + 1
        for ids in np.split(np.arange(len(self.points)), cuts):
            pts, vol = self.points[ids][::-1], self.volumes[ids][::-1]
            attached = self.flowing and self.pulse[ids[-1]] == self.stroke
            if attached:
                pts = np.vstack((self.nozzle, pts))
                vol = np.r_[vol[0], vol]
            if len(pts) < 2:
                continue
            ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            dist = np.r_[0., np.cumsum(ds)]
            if dist[-1] < .0008:
                continue
            # Cross-sectional area comes from the volume and axial stretch of the material.
            rs = np.sqrt(vol[1:] / (np.pi*np.maximum(ds, 1.e-7)))
            edges = np.linspace(0., dist[-1], max(2, 1+int(np.ceil(dist[-1]/.0020))))
            xyz = np.column_stack([np.interp(edges, dist, pts[:, i]) for i in range(3)])
            mid = (edges[:-1]+edges[1:])*.5
            yield xyz, np.clip(np.interp(mid, (dist[:-1]+dist[1:])*.5, rs), 0., self.outlet_radius)


def add_flow_to_setup(setup, world):
    """All frontends replay the same swept tube and fill surface through ordinary rigid meshes."""
    register_base, snapshot_base = setup.register, setup.snapshot
    radii = np.array([.00055, .00095, .00145, .00205])
    count = 112
    spill_radii = (.002, .005, .010, .020, .040)
    color = (.85, .48, .14)
    hidden, identity = np.array([0., 0., -3.]), np.array([0., 0., 0., 1.])
    def register(fe):
        register_base(fe)
        for k,radius in enumerate(radii):
            tube = trimesh.creation.cylinder(radius=radius, height=.00225, sections=12)
            for n in range(count):
                fe.add_mesh(f"flow_{k}_{n}", tube.vertices, tube.faces, solid=True, color=color)
        surfaces = [("fill_surface", world.jet.inner_radius, .00036)]
        surfaces.extend((f"spilled_soap_{i}", radius, .00024) for i,radius in enumerate(spill_radii))
        for name, rx, rz in surfaces:
            mesh = trimesh.creation.icosphere(subdivisions=2)
            mesh.apply_scale([rx, rx, rz])
            fe.add_mesh(name, mesh.vertices, mesh.faces, solid=True, color=color)

    def snapshot(fe, t):
        snapshot_base(fe, t)
        if isinstance(fe, HeadlessFrontend):
            return
        jet = world.jet
        used = [0]*len(radii)
        for xyz, widths in jet.centerlines():
            for a,b,radius in zip(xyz[:-1],xyz[1:],widths):
                if radius < .00025:
                    continue
                k = int(np.abs(radii-radius).argmin())
                n = used[k]
                if n >= count:
                    continue
                direction = (b-a)/max(np.linalg.norm(b-a), 1.e-10)
                # A circular section is invariant to axial roll.
                rot, _ = Rotation.align_vectors([direction], [[0.,0.,1.]])
                fe.update_pose(f"flow_{k}_{n}", (a+b)*.5, rot.as_quat())
                used[k] += 1
        for k,start in enumerate(used):
            for i in range(start,count):
                fe.update_pose(f"flow_{k}_{i}", hidden, identity)
        axes = world.receiver.xmat.reshape(3,3)
        pool = world.receiver.xpos + axes @ [0.,0.,jet.level] if jet.collected > 1.e-10 else hidden
        fe.update_pose("fill_surface", pool, Rotation.from_matrix(axes).as_quat())
        radius = np.sqrt(jet.spilled/(np.pi*.00048))
        patch = int(np.abs(np.asarray(spill_radii)-radius).argmin()) if radius>=.001 else -1
        for i in range(len(spill_radii)):
            point = np.r_[jet.spill_moment/jet.spilled,.00026] if i==patch else hidden
            fe.update_pose(f"spilled_soap_{i}", point, identity)
    setup.register, setup.snapshot = register, snapshot
    return setup
