"""Scissors coupon geometry, end clamp and verification metrics."""
import numpy as np

from litchisim.engine.backend.custom.cuttable_sheet import (
    ElasticSheet as CuttableSheet, SheetGeometry, triangle_areas,
)


class Coupon:
    def __init__(self, cfg, center, rotation, timestep, *, device="cuda"):
        width, length, pitch = (float(cfg[k]) for k in ('width_m', 'length_m', 'mesh_pitch_m'))
        positive = ('width_m', 'length_m', 'mesh_pitch_m', 'fracture_energy_J_m2', 'shear_strength_Pa', 'kerf_m')
        if any(not np.isfinite(cfg[k]) or cfg[k] <= 0 for k in positive):
            raise ValueError('sheet dimensions and constitutive parameters must be finite and positive')
        if not 0 < cfg.get('clamp_fraction', .1) < .5:
            raise ValueError('sheet requires a nonempty end clamp')
        if cfg.get('contact_stiffness_N_m', 100) <= 0 or cfg.get('cut_increment_m', .0002) <= 0:
            raise ValueError('positive contact stiffness and cutting increment are required')
        nx, ny = np.ceil(np.array([width, length])/pitch).astype(int)
        if nx < 2 or ny < 2 or (nx+1)*(ny+1) > 20000:
            raise ValueError('sheet mesh must have 2..20000 cells/vertices per sheet')
        xx, yy = np.meshgrid(np.linspace(-width/2, width/2, nx+1),
                             np.linspace(-length/2, length/2, ny+1))
        uv = np.column_stack((xx.ravel(), yy.ravel()))
        a = (np.arange(ny)[:, None]*(nx+1)+np.arange(nx)).ravel()
        faces = np.vstack((np.column_stack((a, a+1, a+nx+2)),
                           np.column_stack((a, a+nx+2, a+nx+1)))).astype(np.int32)
        self.clamp_y = length*(.5-cfg.get('clamp_fraction', .1))-1e-10
        super().__init__(cfg, uv, faces, center, rotation, timestep,
                         pinned=lambda rest_uv: rest_uv[:, 1] >= self.clamp_y, device=device)

    def metrics(self):
        rest = self.rest_world(self.uv)
        drop = float(np.average(rest[self.detached, 2]-self.x[self.detached, 2],
                                weights=self.mass[self.detached])) if self.detached.any() else 0.
        lengths = np.linalg.norm(self.x[self.edges[:, 1]]-self.x[self.edges[:, 0]], axis=1)
        strain = abs(lengths/self.lengths-1)
        resolved = self.resolved_edges
        return dict(material_components=int(self.component_count), material_vertices=len(self.x),
                    material_triangles=len(self.faces), topology_updates=self.surgeries,
                    material_mass_kg=float(self.mass.sum()), removed_area_m2=self.removed_area,
                    geometric_cleanup_area_m2=float(self.cleanup_area),
                    area_balance_error_m2=float(abs(triangle_areas(self.uv, self.faces).sum()
                                                   +self.removed_area-self.initial_area)),
                    maximum_edge_strain=float(np.max(strain)),
                    maximum_resolved_edge_strain=float(np.max(strain[resolved])) if resolved.any() else 0.,
                    maximum_unresolved_edge_strain=float(np.max(strain[~resolved])) if (~resolved).any() else 0.,
                    unresolved_material_edges=int(np.sum(~resolved)),
                    resolved_material_components=int(np.sum(self.component_mass >= self.resolved_mass)),
                    unresolved_chip_mass_kg=float(self.component_mass[self.component_mass < self.resolved_mass].sum()),
                    detached_mass_kg=float(self.mass[self.detached].sum()),
                    offcut_drop_m=drop, severed=bool(self.mass[self.detached].sum() >=
                        self.initial_mass*self.cfg.get('minimum_detached_mass_fraction', .15)))


class SheetView(Coupon, SheetGeometry):
    """Rest template and observation mirror. SheetBatch owns the live mesh."""


class ElasticSheet(Coupon, CuttableSheet):
    """Reference coupon for the standalone sheet and sweep checks."""
