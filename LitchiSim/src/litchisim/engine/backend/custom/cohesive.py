"""Irreversible zero-rest cohesive spring failure, independent of tool geometry."""
import warp as wp


@wp.func
def cohesive_failure(
    stiffness: float,
    separation_squared: float,
    fracture_energy: float,
    edge_passed: bool,
    inside_process_zone: bool,
):
    """Return failure and stored energy in joules for one candidate bond.

    The caller supplies contact eligibility, tool sweep and process-zone masks.
    Failure consumes the spring's recoverable energy; no separation impulse is
    added. This law does not choose a crack plane or remesh a solid.
    """
    stored = 0.5 * stiffness * separation_squared
    failed = edge_passed or (inside_process_zone and stored >= fracture_energy)
    return failed, stored
