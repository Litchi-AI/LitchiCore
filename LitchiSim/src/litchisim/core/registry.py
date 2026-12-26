"""Lazy plugin metadata and discovery for the unified LitchiSim platform.

The registry stores *descriptions* of components and only imports a component
when :meth:`PluginDescriptor.load` is called.  Keeping discovery separate from
loading is important because simulation and rendering components
have different (and often GPU-heavy) optional dependency stacks.

Third-party packages may expose an entry point in the ``litchisim.plugins``
group::

    [project.entry-points."litchisim.plugins"]
    my-plugin = "my_package.litchisim_plugin"

The entry point object itself is the lazily loaded plugin.  No particular
runtime protocol is imposed in this first integration phase; individual
capabilities can define a narrower protocol as they are migrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module, metadata
import re
from typing import Any, Callable, Iterable, Iterator


PLUGIN_ENTRY_POINT_GROUP = "litchisim.plugins"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class PluginRegistryError(RuntimeError):
    """Base class for registry failures."""


class DuplicatePluginError(PluginRegistryError):
    """Raised when a plugin name is registered more than once."""


class PluginNotFoundError(PluginRegistryError, KeyError):
    """Raised when a requested plugin is not registered."""


def _validate_name(name: str) -> str:
    normalized = name.strip().lower()
    if not _NAME_RE.fullmatch(normalized):
        raise ValueError(
            "plugin name must start with an ASCII letter or digit and contain "
            f"only lowercase letters, digits, '.', '_' or '-': {name!r}"
        )
    return normalized


def _normalize_capabilities(capabilities: Iterable[str]) -> tuple[str, ...]:
    normalized = {_validate_name(item) for item in capabilities}
    return tuple(sorted(normalized))


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    """Metadata for a lazily importable LitchiSim component."""

    name: str
    module: str
    summary: str = ""
    capabilities: tuple[str, ...] = ()
    source: str = "builtin"
    _loader: Callable[[], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_name(self.name))
        if not self.module or not self.module.strip():
            raise ValueError("plugin module must be a non-empty import path")
        object.__setattr__(
            self,
            "capabilities",
            _normalize_capabilities(self.capabilities),
        )

    def load(self) -> Any:
        """Load and return the plugin object.

        Built-in descriptors load their module.  Discovered entry points use
        the loader supplied by :mod:`importlib.metadata`.
        """

        if self._loader is not None:
            return self._loader()
        return import_module(self.module)

    @property
    def is_builtin(self) -> bool:
        return self.source == "builtin"


class PluginRegistry:
    """Deterministic, lazy registry of LitchiSim extensions."""

    def __init__(self, plugins: Iterable[PluginDescriptor] = ()) -> None:
        self._plugins: dict[str, PluginDescriptor] = {}
        for plugin in plugins:
            self.register(plugin)

    def __len__(self) -> int:
        return len(self._plugins)

    def __iter__(self) -> Iterator[PluginDescriptor]:
        yield from self.list()

    def register(
        self,
        plugin: PluginDescriptor,
        *,
        replace: bool = False,
    ) -> PluginDescriptor:
        """Register ``plugin`` and return it.

        Duplicate names are rejected by default so an installed package cannot
        silently shadow a built-in subsystem.  Callers performing an explicit
        override may opt into ``replace=True``.
        """

        if plugin.name in self._plugins and not replace:
            raise DuplicatePluginError(
                f"plugin {plugin.name!r} is already registered"
            )
        self._plugins[plugin.name] = plugin
        return plugin

    def register_lazy(
        self,
        name: str,
        module: str,
        *,
        summary: str = "",
        capabilities: Iterable[str] = (),
        source: str = "builtin",
        loader: Callable[[], Any] | None = None,
        replace: bool = False,
    ) -> PluginDescriptor:
        """Construct and register a lazy descriptor."""

        plugin = PluginDescriptor(
            name=name,
            module=module,
            summary=summary,
            capabilities=tuple(capabilities),
            source=source,
            _loader=loader,
        )
        return self.register(plugin, replace=replace)

    def get(self, name: str) -> PluginDescriptor:
        """Return a plugin by normalized name."""

        normalized = _validate_name(name)
        try:
            return self._plugins[normalized]
        except KeyError as exc:
            raise PluginNotFoundError(
                f"plugin {normalized!r} is not registered"
            ) from exc

    def list(self, *, capability: str | None = None) -> tuple[PluginDescriptor, ...]:
        """Return descriptors sorted by name, optionally by capability."""

        selected = self._plugins.values()
        if capability is not None:
            normalized = _validate_name(capability)
            selected = (
                plugin
                for plugin in selected
                if normalized in plugin.capabilities
            )
        return tuple(sorted(selected, key=lambda plugin: plugin.name))

    def discover(
        self,
        *,
        group: str = PLUGIN_ENTRY_POINT_GROUP,
        replace: bool = False,
    ) -> tuple[PluginDescriptor, ...]:
        """Discover installed entry points without importing plugin modules.

        Returns only the descriptors added by this call.  A distribution name
        is recorded as the source when available.
        """

        selected = metadata.entry_points(group=group)
        added: list[PluginDescriptor] = []
        for entry_point in sorted(selected, key=lambda item: item.name):
            distribution = entry_point.dist
            distribution_name = distribution.name if distribution is not None else None
            source = (
                f"entry-point:{distribution_name}"
                if distribution_name
                else "entry-point"
            )
            descriptor = self.register_lazy(
                entry_point.name,
                entry_point.module,
                summary=f"Installed extension from {source.removeprefix('entry-point:')}",
                source=source,
                loader=entry_point.load,
                replace=replace,
            )
            added.append(descriptor)
        return tuple(added)


_BUILTINS = (
    PluginDescriptor(
        name="engine",
        module="litchisim.engine",
        summary="Newton/Warp simulation backends and composable frontends.",
        capabilities=("simulation",),
    ),
    PluginDescriptor(
        name="render",
        module="litchisim.render",
        summary="Offline and interactive scene visualization.",
        capabilities=("rendering",),
    ),
)


def builtin_registry(*, discover_external: bool = False) -> PluginRegistry:
    """Build a fresh registry containing LitchiSim's built-in subsystems."""

    registry = PluginRegistry(_BUILTINS)
    if discover_external:
        registry.discover()
    return registry
