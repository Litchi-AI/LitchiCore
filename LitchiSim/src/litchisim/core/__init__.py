"""Lightweight extension points shared by LitchiSim subsystems.

Importing :mod:`litchisim.core` is intentionally cheap.  In particular, it
does not import a simulation backend, a reconstruction model, or a renderer.
This makes the registry suitable for command-line discovery and tooling on
machines that only have LitchiSim's minimal dependencies installed.
"""

from .registry import (
    PLUGIN_ENTRY_POINT_GROUP,
    DuplicatePluginError,
    PluginDescriptor,
    PluginNotFoundError,
    PluginRegistry,
    builtin_registry,
)

__all__ = [
    "PLUGIN_ENTRY_POINT_GROUP",
    "DuplicatePluginError",
    "PluginDescriptor",
    "PluginNotFoundError",
    "PluginRegistry",
    "builtin_registry",
]
