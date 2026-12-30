"""Two-way blade contact and work-limited, arbitrary thin-sheet cutting."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from litchisim.engine.backend.custom.sheet_batch import SheetBatch
from .sheet import SheetView
from .blades import EDGE_X, TOP_EDGE


class CuttableCard:
    # Edge polylines measured in metres from the retained source scissors.
    edge_x, top_y = EDGE_X, TOP_EDGE

    def __init__(self, model, data, cfg, center, rotation, device, n):
        self.model, self.data, self.cfg = model, data, cfg
        self.sheet = SheetView(cfg, center, rotation, model.opt.timestep, device=device)
        offsets = np.asarray(cfg.get("offsets_m", np.zeros((n, 2))), dtype=float)
        if offsets.shape != (n, 2) or not np.isfinite(offsets).all():
            raise ValueError("material.offsets_m requires two in-plane offsets per world")
        capacity = int(cfg.get("vertex_capacity", max(1024, 2*len(self.sheet.x))))
        offsets = offsets @ rotation[:, :2].T
        self.batch = SheetBatch(self.sheet, n, capacity, offsets,
                                clamp_y=self.sheet.clamp_y,
                                detached_fraction=cfg.get("minimum_detached_mass_fraction", .15))
        self.sheet.center = self.sheet.center+offsets[0]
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

    def observe(self):
        """Mirror the visible world only. Never feed its arrays back to CUDA."""
        s, m, p = self.sheet, self.batch.mesh, self.batch.op
        info = m.info[:1].numpy()[0]
        if info["invalid"] or p.failed[:1].numpy()[0]:
            raise RuntimeError(f"invalid world zero sheet: {info}, solver code {p.failed[:1].numpy()[0]}")
        n, nf, ne = int(info["vertices"]), int(info["faces"]), int(info["edges"])
        s.component_count = int(info["components"])
        s.uv = m.uv[0, :n].numpy()
        s.x = m.x[0, :n].numpy()
        s.v = m.v[0, :n].numpy()
        s.faces = m.faces[0, :nf].numpy()
        s.edges = m.edges[0, :ne].numpy()[:, :2]
        s.lengths = p.length[0, :ne].numpy()
        s.resolved_edges = p.resolved[0, :ne].numpy().astype(bool)
        s.labels = m.label[0, :n].numpy()
        s.mass = m.mass[0, :n].numpy()
        s.component_mass = m.total[0, :s.component_count].numpy()
        s.detached = m.anchored[0, :s.component_count].numpy()[s.labels] == 0
        s.pinned = m.fixed[0, :n].numpy().astype(bool)
        s.removed_area = float(info["removed"])
        s.cleanup_area = float(info["cleanup"])
        s.surgeries = int(info["changes"])
        self.severed_time = None if info["severed"] < 0 else float(info["severed"])
        self.peak_contact = float(self.contact.params.peak[:1].numpy()[0])

    def metrics(self):
        return dict(**self.sheet.metrics(), cut_work_J=self.closing_work,
                    fracture_work_J=self.fracture_work, cut_resistance_Nm=self.resistance,
                    peak_cut_resistance_Nm=self.peak_resistance,
                    peak_sheet_contact_force_N=self.peak_contact)
