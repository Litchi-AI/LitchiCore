# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Unchanged selected functions from PR5021 head8a718b3d025fa443c9d605430f9a3e371040c57b.
import warp as wp
import warp.fem as fem
from warp.fem import cache
import newton
from newton._src.solvers.implicit_mpm.rasterized_collisions import Collider
from ._volume_recovery_grid import make_cell_locator
from ._volume_recovery_kernels import free_box_mask, free_kernel_mass
wp.set_module_options({"enable_backward": False, "max_unroll": 0})
PARTICLE_KERNEL_RADIUS = 1.0
_PARTICLE_KERNEL_SCALE = wp.constant(PARTICLE_KERNEL_RADIUS / 2.0)
@wp.func
def cubic_bspline(x: float):
    x = wp.abs(x)
    if x < 1.0:
        return 2.0 / 3.0 - x * x + 0.5 * x * x * x
    if x < 2.0:
        return (2.0 - x) * (2.0 - x) * (2.0 - x) / 6.0
    return 0.0


def make_particle_volume_kernel(pic):
    """Volume fraction at each particle from its neighbors, with the particle-centered cubic B-spline.

    Neighbors come from the PIC cell lists, one point per particle center.
    """
    domain = pic.domain
    grid = domain.geometry
    domain_indices = pic._use_domain_element_indices
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=f"{grid.name}_{domain.name}_{domain_indices}")
    def particle_volume(
        geo: grid.CellArg,
        domain_arg: domain.ElementIndexArg,
        particle_offsets: wp.array[int],
        particle_indices: wp.array[int],
        positions: wp.array[wp.vec3],
        volumes: wp.array[float],
        flags: wp.array[int],
        environments: wp.array[int],
        h: float,
        values: wp.array[float],
    ):
        p = wp.tid()
        values[p] = 0.0
        if (flags[p] & newton.ParticleFlags.ACTIVE) == 0 or volumes[p] == 0.0:
            return
        environment = int(0)
        if environments:
            environment = environments[p]
        x = positions[p]
        local_cell, containing_center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        scale = h * _PARTICLE_KERNEL_SCALE
        inv_volume = 1.0 / (scale * scale * scale)
        rho = float(0.0)
        for k in range(27):
            offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
            cell = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
            qp_cell = cell
            if wp.static(domain_indices):
                if cell >= 0:
                    qp_cell = domain.element_partition_index(domain_arg, cell)
            if qp_cell >= 0 and qp_cell + 1 < particle_offsets.shape[0]:
                for entry in range(particle_offsets[qp_cell], particle_offsets[qp_cell + 1]):
                    q = particle_indices[entry]
                    if q >= 0 and q < volumes.shape[0]:
                        if flags[q] & newton.ParticleFlags.ACTIVE and volumes[q] > 0.0:
                            separation = (x - positions[q]) / scale
                            rho += (
                                volumes[q]
                                * inv_volume
                                * cubic_bspline(separation[0])
                                * cubic_bspline(separation[1])
                                * cubic_bspline(separation[2])
                            )
        values[p] = rho

    return particle_volume


def make_particle_capacity_kernel(grid):
    """Mass of the particle-centered cubic B-spline outside colliders, from the free half-cell boxes."""
    containing_cell, neighbor_cell = make_cell_locator(grid)

    @cache.dynamic_kernel(suffix=grid.name)
    def particle_capacity(
        geo: grid.CellArg,
        positions: wp.array[wp.vec3],
        flags: wp.array[int],
        environments: wp.array[int],
        masks: wp.array[wp.uint32],
        collider: Collider,
        body_q: wp.array[wp.transform],
        body_qd: wp.array[wp.spatial_vector],
        body_q_prev: wp.array[wp.transform],
        separate_worlds: bool,
        h: float,
        values: wp.array[float],
    ):
        p = wp.tid()
        values[p] = 0.0
        if (flags[p] & newton.ParticleFlags.ACTIVE) == 0:
            return
        environment = int(0)
        if environments:
            environment = environments[p]
        x = positions[p]
        local_cell, containing_center, found = containing_cell(geo, x, environment, h)
        if not found:
            return
        available = float(0.0)
        for k in range(27):
            offset = wp.vec3i(k // 9 - 1, (k // 3) % 3 - 1, k % 3 - 1)
            center = containing_center + h * wp.vec3(float(offset[0]), float(offset[1]), float(offset[2]))
            cell = neighbor_cell(geo, local_cell, containing_center, offset, environment, h)
            mask = wp.uint32(0)
            if cell >= 0 and cell < masks.shape[0]:
                mask = masks[cell]
            else:
                mask = free_box_mask(
                    center, wp.where(separate_worlds, environment, -2), collider, body_q, body_qd, body_q_prev, h
                )
            available += free_kernel_mass((x - center) / h, mask, _PARTICLE_KERNEL_SCALE, True)
        values[p] = available

    return particle_capacity
