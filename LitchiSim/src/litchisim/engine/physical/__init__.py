"""Experimental ``litchisim.physical/v1`` physical boundary.

Importing specification types does not load the Newton runtime.
"""

from .specs import (
    SCHEMA, ArticulationSpec, BackendConfig, ColliderSpec, ContactHandle,
    ContactQuery, ContactView, KinematicView, ObjectHandle, ObjectMetadata,
    ObjectState, PhysicalProperties, RigidSpec, ViewMetadata, VisualSpec,
)

__all__ = [
    "SCHEMA", "ArticulationSpec", "BackendConfig", "ColliderSpec", "ContactHandle",
    "ContactQuery", "ContactView", "KinematicView", "ObjectHandle", "ObjectMetadata",
    "ObjectState", "PhysicalBackend", "PhysicalProperties", "RigidSpec", "ViewMetadata", "VisualSpec",
]


def __getattr__(name):
    if name == "PhysicalBackend":
        from .runtime import PhysicalBackend
        return PhysicalBackend
    raise AttributeError(name)
