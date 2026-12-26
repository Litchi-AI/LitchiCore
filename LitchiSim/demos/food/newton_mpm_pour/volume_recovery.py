# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""P0 density feedback using Newton 1.9 or the pinned legacy implementation.

Legacy algorithm adapted from gdaviet/newton@8a718b3d025fa443c9d605430f9a3e371040c57b
PR5021; see density_recovery_upstream/NOTICE.md. This module never writes q/v/Fe/C/Jp or modifies a class
or installed package. Only the legacy path extends strain-offset assembly and restores
pointwise plastic-history normalization for its supported liquid material.
"""
import math
from dataclasses import replace
import hashlib
import inspect
from pathlib import Path
import numpy as np
import warp as wp
import warp.fem as fem
from newton.solvers import SolverImplicitMPM
from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import (
    INFINITY, inverse_scale_sym_tensor,
)
from newton._src.solvers.implicit_mpm.rheology_solver_kernels import vec6, unilateral_offset_to_strain_rhs

from ._volume_recovery_kernels import (
    deformed_particle_volumes, feedback_offset_values, make_free_box_mask_kernel,
    make_grid_volume_kernel, make_grid_capacity_kernel, make_grid_readback_kernel,
    point_density_offset, critical_offset_values, add_critical_strain_offset,
)

from ._point_warmstart import PointTransferChecks, validate_point_scope, transfer_point_impulses

from ._volume_recovery_particle import (
    make_particle_volume_kernel, make_particle_capacity_kernel,
)


NATIVE_SOURCE_SHA256 = {
    "rheology_solver_kernels.py": "62b7db279656447c9746f586b98875e59091e246be00a16abdea0bb2b8ed3330",
    "solver_implicit_mpm.py": "f57463b4d08a574844fb651f0a6b8fda1e9c3ca0773d981ae1cd9f9eba9e67c9",
    "solve_rheology.py": "d51337bb5679bf2f4dabaa8934342eee0619081bb01949fc661d020fb4cd5981",
    "implicit_mpm_solver_kernels.py": "65a1df46a96de03dd79de12a91025e072cb056a6c477b96b2e5cbeed08ad05ec",
    "implicit_mpm_model.py": "9855addb2aaec17f8050ec0d46e550d4cdcccc007ccb26973433a036303f03cb",
}



CENTER_PIC_SOURCE_SHA256 = "445467c594016bbabb4536acb722eb48eb70962d5e4876c9f05ef9c02673a60a"


def validate_recovery_measurement(measurement):
    if measurement not in ("grid", "particle"):
        raise ValueError("fluid.volume_recovery_measurement must be 'grid' or 'particle'")
    return measurement


def validate_critical_packing_fraction(value):
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fluid.critical_packing_fraction must be finite and in [0,1]")
    return fraction


def validate_center_pic_dependency():
    path = Path(inspect.getfile(fem.PicQuadrature)).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CENTER_PIC_SOURCE_SHA256:
        raise RuntimeError("Unreviewed center-PIC CSR implementation; particle measurement refused")
    return {str(path): digest}


def validate_native_signed_offset_consumer():
    """Pin signed consumers, normalization and feature flags before construction."""
    directory = Path(inspect.getfile(SolverImplicitMPM)).parent
    actual = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
              for name in NATIVE_SOURCE_SHA256}
    if actual != NATIVE_SOURCE_SHA256:
        raise RuntimeError("Unreviewed native strain-offset/history implementation; extension refused")
    return actual


@wp.kernel
def add_negative_offset_to_rhs(offsets: wp.array[float], rhs: wp.array[vec6]):
    """Complete the pinned1.7 positive-only preprocess for negative offsets."""
    i = wp.tid()
    if offsets[i] < 0.0:
        rhs[i] = rhs[i] + unilateral_offset_to_strain_rhs(offsets[i])


def add_grid_density_feedback(mpm_model, state_in, scratch, pic, fraction, temporary_store=None):
    """Measure actual collider free space and add weighted divergence feedback.

    This low-level function also accepts Grid3D for CPU analytical checks; the
    solver subclass below deliberately allows only the current sparse Nanogrid.
    Returned diagnostic buffers contain measurements, never modified native state.
    """
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("density recovery fraction must be finite and in [0,1]")
    if fraction == 0:
        return None
    grid, device = scratch.grid, state_in.particle_q.device
    n, cells, h = state_in.particle_q.shape[0], grid.cell_count(), mpm_model.voxel_size
    if scratch.unilateral_strain_offset.device != device:
        raise ValueError("density feedback fields must share the native state device")
    volumes = wp.empty(n, dtype=float, device=device)
    measured = wp.empty(n, dtype=float, device=device)
    available = wp.empty(n, dtype=float, device=device)
    values = wp.empty(n, dtype=float, device=device)
    masks = wp.empty(cells, dtype=wp.uint32, device=device)
    cell_values = wp.zeros(cells, dtype=float, device=device)
    flags = mpm_model.material_particle_flags
    wp.launch(deformed_particle_volumes, dim=n,
              inputs=[mpm_model.material_particle_volume, state_in.mpm.particle_elastic_strain, volumes], device=device)
    collider = mpm_model.collider
    previous_query_distance = collider.query_max_dist
    # Local1.7 SDF returns +INFINITY on a finite-band miss, even in solid.
    # Query true nearest geometry for this measurement only. A finite3h band
    # is insufficient for the3D kernel/readback support; no contact band changes.
    collider.query_max_dist = float(INFINITY)  # native constant; restored below
    collider_inputs = [collider, state_in.body_q, None, None, False]
    try:
        wp.launch(make_free_box_mask_kernel(grid), dim=cells,
                  inputs=[grid.cell_arg_value(device), *collider_inputs, h, masks], device=device)
        wp.launch(make_grid_volume_kernel(grid), dim=n,
                  inputs=[grid.cell_arg_value(device), state_in.particle_q, volumes, flags, None, h, cell_values], device=device)
        readback = make_grid_readback_kernel(grid)
        readback_inputs = [grid.cell_arg_value(device), state_in.particle_q, flags, None]
        wp.launch(readback, dim=n, inputs=[*readback_inputs, cell_values, h, measured], device=device)
        wp.launch(make_grid_capacity_kernel(grid), dim=cells,
                  inputs=[grid.cell_arg_value(device), masks, *collider_inputs, h, cell_values], device=device)
        wp.launch(readback, dim=n, inputs=[*readback_inputs, cell_values, h, available], device=device)
    finally:
        collider.query_max_dist = previous_query_distance
    wp.launch(feedback_offset_values, dim=n,
              inputs=[measured, available, flags, fraction, values], device=device)
    fem.integrate(point_density_offset, quadrature=pic,
                  fields={"tau": scratch.divergence_test},
                  values={"values": values, "flags": flags, "inv_cell_volume": 1.0 / h**3},
                  output=scratch.unilateral_strain_offset, add=True, temporary_store=temporary_store)
    return dict(measured=measured, available=available, particle_offset=values,
                deformed_volume=volumes, free_halfcell_masks=masks)


def validate_center_pic(pic,n):
    """Read the actual one-center CSR prefix. Do not repair prefix, tail or map."""
    if pic._use_domain_element_indices or pic.cell_indices.shape!=(n,):
        raise RuntimeError('Measurement needs a separate one-center geometry-indexed PIC')
    offsets=pic.cell_particle_offsets.numpy()
    indices=pic.cell_particle_indices.numpy()
    if offsets.ndim!=1 or offsets.shape[0]!=pic.domain.geometry.cell_count()+1:
        raise RuntimeError('Unexpected center-PIC offset geometry scope')
    if offsets[0]!=0 or offsets[-1]!=n or np.any(np.diff(offsets)<0) or np.any((offsets<0)|(offsets>n)):
        raise RuntimeError('Center-PIC CSR prefix does not contain every physical particle')
    prefix=indices[:n]
    if len(prefix)!=n or np.any((prefix<0)|(prefix>=n)) or not np.array_equal(np.sort(prefix),np.arange(n)):
        raise RuntimeError('Center-PIC CSR physical IDs must occur exactly once')
    if not np.isfinite(pic.particle_coords.numpy()).all():
        raise RuntimeError('Nonfinite center-PIC coordinates')
    return dict(physical_particles=n,valid_prefix_count=int(offsets[-1]),exposed_index_capacity=len(indices),
        every_physical_ID_exactly_once=True,geometry_index_scope=True,tail_modified=False,
        boundary='Only finalized CSR prefix is read; capacity tail is neither consumed nor changed.')


def add_particle_density_feedback(mpm_model,state_in,scratch,integration_pic,fraction,temporary_store=None):
    """Return buffers, keepalive center-PIC, and readonly CSR diagnostics."""
    fraction=float(fraction)
    if not math.isfinite(fraction) or not 0<=fraction<=1:
        raise ValueError('density recovery fraction must be finite and in[0,1]')
    if fraction==0:return None,None,None
    grid=scratch.grid;device=state_in.particle_q.device
    n=state_in.particle_q.shape[0];h=mpm_model.voxel_size
    if n<=0 or scratch.unilateral_strain_offset.device!=device:
        raise ValueError('Measurement requires physical particles and matching devices')
    # This new center-PIC has exactly one physical center per input array entry.
    # The incoming native GIMP CSR is never used for measurement or modified.
    center=fem.PicQuadrature(domain=integration_pic.domain,positions=state_in.particle_q,
        measures=mpm_model.material_particle_volume,use_domain_element_indices=False,
        temporary_store=temporary_store)
    validation=validate_center_pic(center,n)
    volumes=wp.empty(n,dtype=float,device=device)
    measured=wp.empty(n,dtype=float,device=device);available=wp.empty(n,dtype=float,device=device)
    values=wp.empty(n,dtype=float,device=device)
    masks=wp.empty(grid.cell_count(),dtype=wp.uint32,device=device)
    flags=mpm_model.material_particle_flags
    wp.launch(deformed_particle_volumes,dim=n,
        inputs=[mpm_model.material_particle_volume,state_in.mpm.particle_elastic_strain,volumes],device=device)
    collider=mpm_model.collider;previous=collider.query_max_dist
    collider.query_max_dist=float(INFINITY)
    collider_inputs=[collider,state_in.body_q,None,None,False]
    try:
        wp.launch(make_free_box_mask_kernel(grid),dim=grid.cell_count(),
            inputs=[grid.cell_arg_value(device),*collider_inputs,h,masks],device=device)
        wp.launch(make_particle_volume_kernel(center),dim=n,
            inputs=[grid.cell_arg_value(device),center.domain.element_index_arg_value(device),
                center.cell_particle_offsets,center.cell_particle_indices,state_in.particle_q,
                volumes,flags,None,h,measured],device=device)
        wp.launch(make_particle_capacity_kernel(grid),dim=n,
            inputs=[grid.cell_arg_value(device),state_in.particle_q,flags,None,masks,
                *collider_inputs,h,available],device=device)
    finally:
        collider.query_max_dist=previous
    wp.launch(feedback_offset_values,dim=n,inputs=[measured,available,flags,fraction,values],device=device)
    # Integrate the per-physical-particle offset with the original native GIMP
    # quadrature/weights. This remains independent from center-PIC neighbors.
    fem.integrate(point_density_offset,quadrature=integration_pic,
        fields={'tau':scratch.divergence_test},
        values={'values':values,'flags':flags,'inv_cell_volume':1/h**3},
        output=scratch.unilateral_strain_offset,add=True,temporary_store=temporary_store)
    buffers=dict(measured=measured,available=available,particle_offset=values,deformed_volume=volumes,
        free_halfcell_masks=masks,center_particle_offsets=center.cell_particle_offsets,
        center_particle_indices=center.cell_particle_indices)
    return buffers,center,validation


def assemble_critical_offset(material, scratch, pic, feedback, critical, temporary_store=None):
    """Reuse phi/A and the original native GIMP strain weights once."""
    if critical == 0.0:
        return None
    measured, available = feedback['measured'], feedback['available']
    n = material.material_particle_flags.shape[0]
    device = measured.device
    if measured.shape != (n,) or available.shape != (n,) or available.device != device:
        raise ValueError('Critical compression requires same-device per-physical-particle phi/A')
    if scratch.unilateral_strain_offset.device != device:
        raise ValueError('Critical and recovery fields must share the native device')
    values = wp.empty(n, dtype=float, device=device)
    offset = wp.zeros_like(scratch.unilateral_strain_offset)
    wp.launch(critical_offset_values, dim=n,
              inputs=[measured, available, material.material_particle_flags, critical, values], device=device)
    fem.integrate(point_density_offset, quadrature=pic,
                  fields={'tau': scratch.divergence_test},
                  values={'values': values, 'flags': material.material_particle_flags,
                          'inv_cell_volume': 1.0 / material.voxel_size**3},
                  output=offset, temporary_store=temporary_store)
    return dict(particle_allowance=values, integrated_offset=offset,
                measured=measured, available=available)


def _recovery_profile(model, config, recovery_fraction, recovery_measurement, critical_packing_fraction):
    alpha = float(recovery_fraction)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("recovery_fraction must be finite and in [0,1]")
    critical = validate_critical_packing_fraction(critical_packing_fraction)
    if critical > 0.0 and (alpha <= 0.0 or recovery_measurement != "grid"
                           or config.collider_basis != "pic"):
        raise ValueError("Critical packing requires positive GRID recovery and uncapped pic collision")
    if alpha > 0.0 and str(config.collider_basis).startswith("pic") and config.collider_basis != "pic":
        raise ValueError("Bounds-safe P0 density recovery supports uncapped pic or grid collider bases")
    if config.strain_basis != "P0" or config.critical_fraction != 0:
        raise ValueError("prototype supports only P0 with critical_fraction=0")
    if config.grid_type != "sparse" or config.separate_worlds or int(model.world_count) > 1:
        raise ValueError("prototype supports only current single-world sparse grids")
    worlds = model.particle_world.numpy()
    if np.any((worlds < -1) | (worlds > 0)) or np.unique(worlds).size > 1:
        raise ValueError("prototype requires exactly one material-world ID")
    if alpha > 0.0:
        if config.warmstart_mode != "particles":
            raise ValueError("density recovery requires explicit particles warmstart")
        if np.any(model.mpm.hardening.numpy() != 0.0):
            raise ValueError("density recovery supports only material hardening=0")
        if np.any(model.mpm.young_modulus.numpy() < float(INFINITY)):
            raise ValueError("density recovery supports only effectively infinite stiffness")
    return alpha, critical


def _point_checks(model, config, measurement, alpha, capacity):
    if capacity is None:
        return None
    if config.collider_basis != "pic" or measurement != "grid" or alpha <= 0.0:
        raise ValueError("point storage requires the grid recovery profile with a PIC collider")
    return PointTransferChecks(capacity, model.device)


class _NativeDensityRecoveryMPM(SolverImplicitMPM):
    """Use native signed offsets, point warmstarts and plastic normalization."""

    def __init__(self, model, config, *, native_dt, recovery_fraction, recovery_measurement,
                 critical_packing_fraction, point_storage, **kwargs):
        alpha, critical = _recovery_profile(
            model, config, recovery_fraction, recovery_measurement, critical_packing_fraction)
        if native_dt is None or not math.isfinite(native_dt) or native_dt <= 0:
            raise ValueError("density recovery requires a positive native timestep")
        if config.volume_recovery_time is not None:
            raise ValueError("specify one density recovery law")
        self.point_checks = _point_checks(model, config, recovery_measurement, alpha, point_storage)
        self.recovery_fraction = alpha
        self.recovery_steps = 0
        # Newton solves alpha = 1 - exp(-dt/tau). At 40 time constants
        # the fraction rounds to one even in double precision.
        decay = -math.log1p(-alpha) if alpha < 1.0 else 40.0
        cfg = replace(config, volume_recovery_time=native_dt / decay,
                      volume_recovery_measurement=recovery_measurement,
                      critical_fraction=critical, critical_fraction_measurement="grid")
        super().__init__(model, cfg, **kwargs)

    def _rebuild_scratchpad(self, pic):
        if self.point_checks is not None:
            # With GIMP, 1.9 allocates point colliders on the particle centers,
            # independently of the multi-point strain quadrature.
            contact_pic = self._scratchpad.contact_pic
            self.point_checks.prepare(contact_pic if contact_pic is not None else pic)
        return super()._rebuild_scratchpad(pic)

    def _build_density_strain_offset(self, state_in, scratch, pic, dt):
        super()._build_density_strain_offset(state_in, scratch, pic, dt)
        self.recovery_steps += 1


class P0DensityRecoveryMPM(SolverImplicitMPM):
    """One explicitly constructed solver instance; no global monkeypatch."""
    def __init__(self, model, config, *, recovery_fraction, recovery_measurement="grid",
                 critical_packing_fraction=0.0, point_storage=None, **kwargs):
        self.density_recovery_native_sha256 = validate_native_signed_offset_consumer()
        alpha, critical = _recovery_profile(
            model, config, recovery_fraction, recovery_measurement, critical_packing_fraction)
        self._density_recovery_measurement = validate_recovery_measurement(recovery_measurement)
        self.particle_measurement_dependency_sha256 = (
            validate_center_pic_dependency()
            if alpha > 0.0 and self._density_recovery_measurement == "particle" else {}
        )
        self.last_center_pic = None
        self.last_center_pic_validation = None
        self._density_recovery_fraction = alpha
        self.last_density_feedback = None
        self.point_checks = _point_checks(model, config, recovery_measurement, alpha, point_storage)
        self.masked_warmstart_calls = dict(gather=0, scatter=0)
        self.masked_warmstart_last = None
        self.masked_warmstart_observer = None
        self._critical_packing_fraction = critical
        self.last_critical_feedback = None
        self.critical_assemblies = 0
        self.critical_combines = 0
        self._critical_pending = False
        super().__init__(model, config, **kwargs)
        if self._sparse_rebuildable or self._separate_worlds:
            raise ValueError("rebuildable sparse and multi-world modes are not supported")
        if critical > 0.0:
            if float(self._mpm_model.critical_fraction) != 0.0:
                raise ValueError("Actual native critical_fraction must be zero; no double critical offset")
            self._critical_identity_basis = wp.empty((0, 1, 1), dtype=float, device=model.device)

    def _rebuild_scratchpad(self, pic):
        if self.point_checks is not None:
            self.point_checks.prepare(pic)
        return super()._rebuild_scratchpad(pic)

    def _build_plasticity_system(self, state_in, dt, pic, scratch, inv_cell_volume):
        if self._critical_pending:
            raise RuntimeError("Previous critical allowance was not consumed exactly once")
        super()._build_plasticity_system(state_in, dt, pic, scratch, inv_cell_volume)
        if self._density_recovery_fraction == 0:
            return
        if not isinstance(scratch.grid, fem.Nanogrid):
            raise ValueError("prototype native path requires its sparse Nanogrid")
        if self._density_recovery_measurement == "particle":
            self.last_density_feedback, self.last_center_pic, self.last_center_pic_validation = add_particle_density_feedback(
                self._mpm_model, state_in, scratch, pic, self._density_recovery_fraction, self.temporary_store)
        else:
            self.last_density_feedback = add_grid_density_feedback(
                self._mpm_model, state_in, scratch, pic, self._density_recovery_fraction, self.temporary_store)
        if self._critical_packing_fraction > 0.0:
            self.last_critical_feedback = assemble_critical_offset(
                self._mpm_model, scratch, pic, self.last_density_feedback,
                self._critical_packing_fraction, self.temporary_store)
            self.critical_assemblies += 1
            self._critical_pending = True

    def _uses_point_warmstart_bounds(self):
        return self._density_recovery_fraction > 0.0 and self.collider_basis == "pic"

    def _warmstart_fields(self, last_step_data, scratch, pic):
        if not self._uses_point_warmstart_bounds():
            return super()._warmstart_fields(last_step_data, scratch, pic)
        validate_point_scope(self, last_step_data, scratch, pic)
        if self._stress_warmstart != "particles":
            raise ValueError("Bounds-safe P0 point warmstart requires particles stress warmstart")
        # For P0 / particles stress warmstart, the native method only gathers
        # point impulses here. Native _load_warmstart still integrates stress.
        transfer_point_impulses(self, "gather", last_step_data.ws_impulse_field.dof_values,
                               scratch.impulse_field.dof_values, pic)

    def _save_for_next_warmstart(self, scratch, pic, last_step_data):
        if not self._uses_point_warmstart_bounds():
            return super()._save_for_next_warmstart(scratch, pic, last_step_data)
        validate_point_scope(self, last_step_data, scratch, pic)
        if self._stress_warmstart != "particles":
            raise ValueError("Bounds-safe P0 point warmstart requires particles stress warmstart")
        with self._timer("Save warmstart fields"):
            last_step_data.rebind_collision_space_fields(scratch)
            transfer_point_impulses(self, "scatter", scratch.impulse_field.dof_values,
                                   last_step_data.ws_impulse_field.dof_values, pic)
            # Preserve the native P0 strain-field save operations.
            last_step_data.rebind_strain_space_fields(scratch, smoothed=False)
            last_step_data.ws_stress_field.dof_values.zero_()
            fem.interpolate(scratch.stress_field, dest=last_step_data.ws_stress_field)

    def _solve_rheology(self, pic, scratch, rigidity_operator, last_step_data, inv_cell_volume):
        if self._critical_packing_fraction > 0.0:
            if not self._critical_pending:
                raise RuntimeError("Critical allowance is absent or already consumed")
            # P0 has one unrotated mode. The signed bridge below must see the
            # combined offset so mixed-cell positive/negative cancellation is exact.
            wp.launch(add_critical_strain_offset, dim=scratch.unilateral_strain_offset.shape[0],
                      inputs=[self._critical_identity_basis,
                              self.last_critical_feedback['integrated_offset'],
                              scratch.unilateral_strain_offset], device=self.model.device)
            self.critical_combines += 1
            self._critical_pending = False
        if self._density_recovery_fraction > 0:
            # P0 has no multi-mode rotation. Warmstart does not overwrite this
            # RHS. Native preprocess supplies positive offsets; postprocess
            # retains and subtracts the original signed offset exactly once.
            wp.launch(add_negative_offset_to_rhs, dim=scratch.unilateral_strain_offset.shape[0],
                      inputs=[scratch.unilateral_strain_offset, scratch.elastic_strain_delta_field.dof_values],
                      device=self.model.device)
        return super()._solve_rheology(pic, scratch, rigidity_operator, last_step_data, inv_cell_volume)
    def _unapply_strain_eigenbasis(self, scratch, M_ev):
        super()._unapply_strain_eigenbasis(scratch, M_ev)
        # The pinned legacy solver skips this normalization for our validated
        # liquid profile (particle warmstart, zero hardening). Newton 1.9
        # unconditionally normalizes plastic strains in its own implementation.
        if self._density_recovery_fraction > 0.0:
            wp.launch(
                inverse_scale_sym_tensor,
                dim=scratch.strain_node_count,
                inputs=[
                    scratch.strain_node_particle_volume,
                    scratch.plastic_strain_delta_field.dof_values,
                ],
                device=self.model.device,
            )


UPSTREAM_HEAD = "8a718b3d025fa443c9d605430f9a3e371040c57b"


def make_mpm_solver(model, config, *, native_dt=None, volume_recovery_fraction=0.0, volume_recovery_measurement="grid",
                    critical_packing_fraction=0.0, point_storage=None, **kwargs):
    """Keep the original solver unless density feedback is explicitly enabled."""
    measurement = validate_recovery_measurement(volume_recovery_measurement)
    fraction = float(volume_recovery_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fluid.volume_recovery_fraction must be finite and in [0,1]")
    critical = validate_critical_packing_fraction(critical_packing_fraction)
    if critical > 0.0 and fraction == 0.0:
        raise ValueError("Critical packing requires positive volume_recovery_fraction")
    if fraction == 0.0:
        if point_storage is not None:
            raise ValueError("point storage requires P0 density recovery")
        return SolverImplicitMPM(model, config, **kwargs)
    if hasattr(config, "volume_recovery_time"):
        return _NativeDensityRecoveryMPM(
            model, config, native_dt=native_dt, recovery_fraction=fraction, recovery_measurement=measurement,
            critical_packing_fraction=critical, point_storage=point_storage, **kwargs)
    return P0DensityRecoveryMPM(
        model, config, recovery_fraction=fraction, recovery_measurement=measurement,
        critical_packing_fraction=critical, point_storage=point_storage, **kwargs
    )


def volume_recovery_diagnostics(solver):
    """Return configuration/source metadata without reading particle buffers."""
    if isinstance(solver, _NativeDensityRecoveryMPM):
        return {
            "enabled": True,
            "experimental": True,
            "solver_class": type(solver).__module__ + "." + type(solver).__name__,
            "fraction_per_native_step": solver.recovery_fraction,
            "recovery_time_s": solver._volume_recovery_time,
            "measurement": solver._volume_recovery_measurement,
            "critical_packing_fraction": solver._mpm_model.critical_fraction,
            "critical_measurement": solver._critical_fraction_measurement,
            "measurement_available": solver.recovery_steps > 0,
            "native_recovery_steps": solver.recovery_steps,
            "point_storage_per_cell": solver.point_checks.capacity if solver.point_checks else None,
            "plastic_history_normalization": "native",
            "particle_history_modified_directly": False,
            "Jp_is_measured_density_or_volume": False,
            "quality_evaluated_by_solver": False,
        }
    enabled = isinstance(solver, P0DensityRecoveryMPM)
    return {
        "enabled": enabled,
        "fraction_per_native_step": float(solver._density_recovery_fraction) if enabled else 0.0,
        "critical_packing_fraction": float(solver._critical_packing_fraction) if enabled else 0.0,
        "critical_assembly_calls": int(solver.critical_assemblies) if enabled else 0,
        "critical_combine_calls": int(solver.critical_combines) if enabled else 0,
        "critical_pending": bool(solver._critical_pending) if enabled else False,
        "critical_measurement": "shared GRID phi/A" if enabled and solver._critical_packing_fraction > 0 else None,
        "solver_class": type(solver).__module__ + "." + type(solver).__name__,
        "experimental": enabled,
        "support": "single-world sparse/P0/critical_fraction=0/hardening=0/E>=INFINITY/particles" if enabled else "original native solver",
        "upstream_head": UPSTREAM_HEAD if enabled else None,
        "native_source_sha256": dict(solver.density_recovery_native_sha256) if enabled else {},
        "measurement": solver._density_recovery_measurement if enabled else None,
        "measurement_kernel": (
            {"name": "particle-centered tensor-product cubic B-spline", "support_radius_voxels": 1.0, "scale_voxels": 0.5}
            if enabled and solver._density_recovery_measurement == "particle" else
            ({"name": "quadratic B-spline grid scatter and linear readback", "scale_voxels": 1.0} if enabled else None)
        ),
        "center_pic_validation": dict(solver.last_center_pic_validation) if enabled and solver.last_center_pic_validation is not None else None,
        "particle_measurement_dependency_sha256": dict(solver.particle_measurement_dependency_sha256) if enabled else {},
        "measurement_available": bool(enabled and solver.last_density_feedback is not None),
        "measurement_collider_query": "native INFINITY with finally restoration" if enabled else None,
        "plastic_history_normalization": "native inverse_scale_sym_tensor: 1/(2*M)" if enabled else None,
        "point_impulse_warmstart_bounds": bool(enabled and solver._uses_point_warmstart_bounds()),
        "point_impulse_transfer_calls": dict(solver.masked_warmstart_calls) if enabled else {},
        "point_impulse_duplicate_assignment": "native concurrent assignment retained" if enabled and solver._uses_point_warmstart_bounds() else None,
        "Jp_is_measured_density_or_volume": False,
        "particle_history_modified_directly": False,
        "quality_evaluated_by_solver": False,
    }


def volume_recovery_source_paths():
    """Actual extension, attribution and pinned native consumer/caller sources."""
    directory = Path(__file__).resolve().parent
    native = Path(inspect.getfile(SolverImplicitMPM)).parent
    if hasattr(SolverImplicitMPM.Config(), "volume_recovery_time"):
        return [directory / "volume_recovery.py", directory / "_point_warmstart.py",
                native / "density_measurement.py", Path(inspect.getfile(fem.PicQuadrature)).resolve()
                ] + [native / name for name in NATIVE_SOURCE_SHA256]
    return [directory/name for name in (
        "volume_recovery.py", "_volume_recovery_kernels.py", "_volume_recovery_grid.py", "_volume_recovery_particle.py", "_point_warmstart.py",
        "density_recovery_upstream/NOTICE.md", "density_recovery_upstream/LICENSE.md",
        "density_recovery_upstream/source.json",
    )] + [native/name for name in NATIVE_SOURCE_SHA256] + [Path(inspect.getfile(fem.PicQuadrature)).resolve()]
