"""Two-way blade contact and work-limited, arbitrary thin-sheet cutting."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from .sheet import ElasticSheet
from .blades import EDGE_X, TOP_EDGE


class CuttableCard:
    # Edge polylines measured in metres from the retained source scissors.
    edge_x, top_y = EDGE_X, TOP_EDGE

    def __init__(self, model, data, cfg, center, rotation, device):
        self.model, self.data, self.cfg = model, data, cfg
        self.sheet = ElasticSheet(cfg, center, rotation, model.opt.timestep, device=device)
        self.hinge_dof = int(model.joint('scissors_hinge').dofadr[0])
        self.hinge_q = int(model.joint('scissors_hinge').qposadr[0])
        self.bearing_friction = float(model.dof_frictionloss[self.hinge_dof])
        self.bottom = model.body('scissors_bottom').id
        self.top = model.body('scissors_top').id
        self.resistance = self.peak_resistance = self.closing_work = self.fracture_work = 0.
        self.severed_time = None
        self.face_gap = float(model.numeric('blade_face_gap').data[0])
        z = self.cfg.get('blade_shear_plane_m', .001)-self.face_gap/2
        self.edge_local = np.column_stack((self.edge_x, self.top_y, np.full(len(self.edge_x), z)))
        self.peak_contact = 0.
        self.parts = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) not in (self.bottom, self.top) or model.geom_group[g] != 3:
                continue
            mesh = int(model.geom_dataid[g])
            a, n = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[a:a+n]
            planes = np.unique(np.round(ConvexHull(vertices).equations, 10), axis=0)
            self.parts.append((g, planes, vertices.min(0), vertices.max(0)))

    def cut(self, state):
        """Commit the paid sweep in segment order, preserving mesh provenance."""
        edge = self.edge_local @ state["rotation"].T + state["center"]
        anchor = self.edge_local @ state["basis"].T + state["anchor"]
        zones = []
        height = self.cfg['thickness_m']*.5+self.cfg.get('edge_radius_m', .000025)
        width = self.cfg['kerf_m']*.5
        for i in range(len(edge)-1):
            points = []
            for positions, R in ((anchor, state["basis"]), (edge, state["rotation"])):
                for k in (i, i+1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            points.append(positions[k]+sy*height*R[:, 1]+sz*width*R[:, 2])
            points = np.asarray(points)
            origin = points.mean(0)
            planes = np.unique(np.round(ConvexHull(points-origin).equations, 12), axis=0)
            normals = planes[:, :3]
            zones.append((normals, normals @ origin-planes[:, 3]))
        return sum(self.sheet.cut(n, d) for n, d in zones)

    def apply(self, time):
        load = self.sheet.step(self.contact)
        self.contact.peak = self.contact.peak.maximum(load)
        if (self.sheet.mass[self.sheet.detached].sum() >= self.sheet.initial_mass*
                self.cfg.get('minimum_detached_mass_fraction', .15) and self.severed_time is None):
            self.severed_time = float(time)

    def metrics(self):
        return dict(**self.sheet.metrics(), cut_work_J=self.closing_work,
                    fracture_work_J=self.fracture_work, cut_resistance_Nm=self.resistance,
                    peak_cut_resistance_Nm=self.peak_resistance,
                    peak_sheet_contact_force_N=self.peak_contact)
