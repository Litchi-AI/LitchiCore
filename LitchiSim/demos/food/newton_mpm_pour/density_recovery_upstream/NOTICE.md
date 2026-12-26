# Experimental density recovery source

Selected source is adapted from The Newton Developers' Apache-2.0 implementation
in gdaviet/newton at commit `8a718b3d025fa443c9d605430f9a3e371040c57b`,
[Newton PR #5021](https://github.com/newton-physics/newton/pull/5021).
The PR was draft and unmerged when this adaptation was reviewed. Original SPDX
notices are preserved. See LICENSE.md and source.json.

`_volume_recovery_kernels.py` selects the grid volume measurement, matching
collider-free kernel capacity, signed feedback and strain-quadrature functions
from `density_measurement.py`. `_volume_recovery_grid.py` selects the quadratic
B-spline and cell locator from `rasterized_collisions.py`. Selected function
bodies are unchanged. Local imports target Newton 1.7 and these attributed files.

`volume_recovery.py` supplies instance-local P0 assembly and a signed-RHS bridge
for the pinned 1.7 consumer. Its measurement alone temporarily uses native
INFINITY for nearest-collider queries and restores the original query distance;
the contact query band is unchanged. Particle positions, velocities, strains,
mass and plastic history are never directly repaired. Native signed postprocess
and particle-history updates remain in control. No installed package or global
class is patched.

Local compatibility also completes native plastic-history normalization for the
supported zero-hardening, effectively infinite-stiffness, particle-warmstart
material. After the original P0 unapply, the exact installed
`inverse_scale_sym_tensor` divides the integrated plastic increment by twice its
strain-node particle volume when native hardening normalization did not run.
The factor two is the native symmetric-tensor convention. The native signed
postprocess, particle-history update, material rates and state arrays remain
unchanged. This is local 1.7 compatibility work, not a selected upstream function
or an assertion that Jp is measured fluid volume. Five native consumer, caller,
tensor-kernel and material-model source hashes are checked before construction.

This is an opt-in experiment, not an assertion that liquid density, free-surface
quality or task acceptance passes. Default zero constructs the original solver.

`_volume_recovery_particle.py` additionally selects the unchanged cubic B-spline,
particle-volume and matching particle-capacity functions from the same pinned
`density_measurement.py`. Kernel support is one voxel per axis, with scale0.5.
Particle mode creates a separate geometry-indexed one-center PIC for physical
neighbor measurement and validates the finalized CSR prefix without touching its
capacity tail or the native GIMP integration lists. Each physical ID occurs once
in measurement; the original native quadrature integrates its offset. This is a
local assembly adaptation, not an upstream solver upgrade. The particle mode
also pins the reviewed Warp center-PIC implementation. Grid remains the default;
no particle mode or material recipe is asserted to pass water-quality checks.

The demo-local `_point_warmstart.py` replaces unsafe indexed point-impulse
gather/scatter in the supported positive-recovery P0/particles/pic path with
explicit physical-ID bounds checks. It retains the current native valid
duplicate assignment semantics, P0 strain-field save, stress integration and
material histories. It does not restrict CSR capacity or modify quadrature,
particle state, an installed package or a global class. Other point caps are
outside this compatibility path; grid contact bases use native methods.

The optional `critical_packing_fraction` path additionally selects the unchanged
`critical_offset_values` and `add_critical_strain_offset` functions from the
same pinned `density_measurement.py` and `implicit_mpm_solver_kernels.py`.
The local P0 adapter shares GRID measurements with recovery and integrates a
separate compression allowance using the original strain quadrature. P0 has
one unrotated mode per cell; its nonnegative allowance is combined before the
existing signed RHS bridge. Native `critical_fraction` stays zero to prevent
double counting. This path does not directly edit particle state, imply
complete upstream integration or grant water-quality acceptance. It defaults
to zero and requires positive GRID recovery with uncapped PIC collisions.

The local license copy removes an extra blank line at end of file; its legal
text is unchanged. The license digest in `source.json` identifies the original
upstream bytes.
