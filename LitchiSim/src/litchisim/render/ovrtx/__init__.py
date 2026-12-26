"""Versioned OVRTX capture bundles and isolated Isaac Lab replay."""

from .bundle import SCHEMA_ID, SCHEMA_ID_V2, SCHEMA_IDS, load_bundle, validate_bundle
from .launcher import OVRTXLaunchResult, render_bundle
from .lighting import OVRTXLighting, lighting_preset_names, resolve_lighting
from .stage import render_bundle_usd

__all__ = [
    "SCHEMA_ID",
    "SCHEMA_IDS",
    "SCHEMA_ID_V2",
    "HandsonPTCameraRig",
    "HandsonPTClient",
    "OVRTXLaunchResult",
    "OVRTXLighting",
    "build_handson_usd",
    "choose_crease_angle_deg",
    "compute_crease_split_normals",
    "compute_facevarying_crease_normals",
    "lighting_preset_names",
    "load_bundle",
    "render_bundle",
    "render_bundle_usd",
    "resolve_lighting",
    "validate_bundle",
]


def __getattr__(name: str):
    # Bundle and USD playback must not import the MJCF builder or camera stack.
    if name in ("HandsonPTCameraRig", "HandsonPTClient"):
        from . import handson_client

        return getattr(handson_client, name)
    if name == "build_handson_usd":
        from .handson_usd import build_handson_usd

        return build_handson_usd
    if name in (
        "choose_crease_angle_deg",
        "compute_crease_split_normals",
        "compute_facevarying_crease_normals",
    ):
        from . import mesh_normals

        return getattr(mesh_normals, name)
    raise AttributeError(name)
