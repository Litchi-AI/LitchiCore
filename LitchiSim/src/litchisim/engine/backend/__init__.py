"""Demo scenes adapt reusable physics backends to the shared runner.

For backends implementing :class:`PhysicsSolver`, ``step()`` advances one
outer ``dt``.  A Litchi solver predicts a distinct, transferable physical
response that can be checked in isolation. It can supply a law within
that step. The custom mechanisms guide defines solver identity and reuse.
Family-specific controls and snapshots stay on the concrete backend.
The runner never imports or selects a solver itself.

Modules:
    sph                  — Warp weakly-compressible SPH
    newton_der           — Newton VBD discrete elastic rods
    newton_mpm           — Newton implicit MPM for particle volumes
    newton_parallel_mpm  — Newton 1.7 implicit MPM with isolated CUDA worlds
    mpm/                 — MPM methods, device reductions and construction
    warp_solid_mpm       — experimental explicit APIC/MLS solid Hencky/J2 MPM
    newton_rigid         — Newton rigid bodies (XPBD / semi-implicit / MuJoCo)
    custom/              — reusable pressure, cutting and deformable mechanisms
"""

from .base import PhysicsSolver

__all__ = [
    "BatchedImpulseReducer",
    "PhysicsSolver",
    "NewtonParallelMPM",
    "WarpSolidMPM",
    "WarpSolidMPMConfig",
]


def __getattr__(name):
    if name == "BatchedImpulseReducer":
        from . import mpm

        return getattr(mpm, name)
    # Register experimental Warp kernels only when explicitly requested, so
    # unrelated backend graph captures do not eagerly compile this module.
    if name == "NewtonParallelMPM":
        from .newton_parallel_mpm import NewtonParallelMPM

        return NewtonParallelMPM
    if name in {"WarpSolidMPM", "WarpSolidMPMConfig"}:
        from .warp_solid_mpm import WarpSolidMPM, WarpSolidMPMConfig

        return {"WarpSolidMPM": WarpSolidMPM, "WarpSolidMPMConfig": WarpSolidMPMConfig}[name]
    raise AttributeError(name)
