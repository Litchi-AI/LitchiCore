"""Shared simulation runtime.

``backend`` owns reusable physical model construction and integration;
``frontend`` owns runtime sinks; ``runner`` connects demo callbacks to those
sinks. ``robot`` and ``motion`` are shared control/trajectory helpers, while
``scene`` and ``transforms`` contain small physics/frontend-neutral data and
math types. Demo vocabulary and task policy live under ``demos/<category>/<name>``.
"""

from . import physical

__all__ = ["ParticleBoundaryContactBatch", "physical", "PhysicalBackend"]


def __getattr__(name):
    if name == "ParticleBoundaryContactBatch":
        from .contact import ParticleBoundaryContactBatch
        return ParticleBoundaryContactBatch
    if name == "PhysicalBackend":
        return physical.PhysicalBackend
    raise AttributeError(name)
