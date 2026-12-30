"""Ballistic fluid parcels between a moving outlet and a task-specific receiver."""

import numpy as np

from litchisim.engine.backend.custom.hydraulics import liquid_orifice_flow as liquid_orifice_flow


class FreeJet:
    gravity = np.array([0.0, 0.0, -9.81])

    def __init__(self, outlet_radius):
        self.outlet_radius = float(outlet_radius)
        self.points = np.empty((0, 3))
        self.velocity = np.empty((0, 3))
        self.volumes = np.empty(0)
        self.pulse = np.empty(0, dtype=int)
        self.stroke = 0
        self.flowing = False
        self.emitted = 0.0
        self.nozzle = np.zeros(3)

    def emit(self, amount, nozzle, velocity):
        self.nozzle = nozzle.copy()
        flowing = amount > 0.0
        if flowing:
            self.stroke += int(not self.flowing)
            self.points = np.vstack((self.points, nozzle))
            self.velocity = np.vstack((self.velocity, velocity))
            self.volumes = np.append(self.volumes, amount)
            self.pulse = np.append(self.pulse, self.stroke)
            self.emitted += amount
        self.flowing = flowing

    def fall(self, dt):
        self.points += dt * self.velocity + 0.5 * dt**2 * self.gravity
        self.velocity += dt * self.gravity

    def retain(self, mask):
        self.points = self.points[mask]
        self.velocity = self.velocity[mask]
        self.volumes = self.volumes[mask]
        self.pulse = self.pulse[mask]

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
            dist = np.r_[0.0, np.cumsum(ds)]
            if dist[-1] < 0.0008:
                continue
            # Cross-sectional area comes from the volume and axial stretch of the material.
            rs = np.sqrt(vol[1:] / (np.pi * np.maximum(ds, 1.0e-7)))
            edges = np.linspace(
                0.0, dist[-1], max(2, 1 + int(np.ceil(dist[-1] / 0.0020)))
            )
            xyz = np.column_stack([np.interp(edges, dist, pts[:, i]) for i in range(3)])
            mid = (edges[:-1] + edges[1:]) * 0.5
            yield (
                xyz,
                np.clip(
                    np.interp(mid, (dist[:-1] + dist[1:]) * 0.5, rs),
                    0.0,
                    self.outlet_radius,
                ),
            )
