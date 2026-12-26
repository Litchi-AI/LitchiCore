"""Compatibility exports for reusable VBD surface construction and constraints."""
from .custom.deformable_surface import (
    DeformableSurfaceMaterial,
    SpatialSurfaceMaterial,
    signed_hinge_angles,
    interpolate_hinge_angles,
    apply_spatial_surface_material,
    BoxColliderSpec,
    MeshColliderSpec,
    SurfaceAttachmentSpec,
    NewtonDeformableSurfaceSolver,
)
