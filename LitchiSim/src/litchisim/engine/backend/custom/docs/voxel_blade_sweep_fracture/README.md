# Swept blade cutting in a material field

[`VoxelSweeps.advance`](../../voxel_cut.py) tracks which parts of a
solid remain after a blade passes. It samples the edge between successive
poses, measures each material point's closest distance to the edge and
subtracts the blade radius. A negative result marks a cut.

Keeping the smallest distance seen so far preserves the cut after the
blade leaves. Repeating the same sweep removes no extra material.
[Connectivity](../../voxel_components.py) across voxel faces identifies
pieces that have separated.

The optional `removal` output of `VoxelSweeps.advance` stores the new
crossing count and three sums of grid indices in each world. Overlapping
segments count a cell only on its first crossing. The count times the cell
volume gives the newly removed volume. The index mean gives its undeformed
centroid. A consuming contact model can use these quantities to bound
the work of cutting and apply opposing wrenches at one material point.
