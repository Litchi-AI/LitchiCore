"""MPM solver selection and reusable particle, material and boundary builders.

Solvers share the ``dt``/``step()`` contract. Their material, state and control
interfaces remain method-specific; selecting a method never converts its
physical parameters or substitutes a material law.
"""

__all__ = [
    "create_solver",
    "BatchedImpulseReducer",
    "NewtonParallelMPM",
    "WarpSolidMPM",
    "WarpSolidMPMConfig",
]


def __getattr__(name):
    # Keep Newton 1.7 and alternative Warp kernel families opt-in.
    if name == "NewtonParallelMPM":
        from ..newton_parallel_mpm import NewtonParallelMPM

        return NewtonParallelMPM
    if name == "BatchedImpulseReducer":
        from .impulses import BatchedImpulseReducer

        return BatchedImpulseReducer
    if name in {"WarpSolidMPM", "WarpSolidMPMConfig"}:
        from ..warp_solid_mpm import WarpSolidMPM, WarpSolidMPMConfig

        return {"WarpSolidMPM": WarpSolidMPM, "WarpSolidMPMConfig": WarpSolidMPMConfig}[name]
    raise AttributeError(name)


def create_solver(method: str, /, *args, **kwargs):
    """Construct an explicitly selected MPM method with its native arguments.

    ``newton`` forwards a model, Newton 1.7 config and persistent state to
    :class:`NewtonParallelMPM`; native dispatch remains its default and
    ``use_cuda_graph=True`` selects outer replay.
    ``warp-solid`` forwards :class:`WarpSolidMPMConfig` and solid material/state
    arguments to the experimental explicit Hencky/J2 method.

    This is construction-time selection, without fallback or parameter
    translation between methods. State access and selected reset retain each
    method's documented interface. Unknown methods raise ``ValueError``.
    """
    names = {"newton": "NewtonParallelMPM", "warp-solid": "WarpSolidMPM"}
    if method not in names:
        raise ValueError(f"Unknown MPM method {method!r}; choose one of {tuple(names)}")
    return __getattr__(names[method])(*args, **kwargs)
