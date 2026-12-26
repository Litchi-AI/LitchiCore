"""Blade geometry shared by quasi-static pin stacks and key meshes."""

import warp as wp


@wp.func
def key_cut(j: int):
    """Nominal pin lift in metres for a five-cut blade, zero beyond the teeth."""
    if j == 0:
        return 0.00145
    if j == 1:
        return 0.00055
    if j == 2:
        return 0.00190
    if j == 3:
        return 0.00085
    if j == 4:
        return 0.00160
    return 0.0
