"""Discovery and lazy loading for demos in an editable LitchiSim checkout."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import os
from pathlib import Path


_PROJECT_ROOT_ENV = "LITCHISIM_PROJECT_ROOT"
# One CLI entry per task. Other presets are available through --config.
_GALLERY_CONFIGS = {
    "balloon_pump": "balloon_pump_contact",
    "newton_mpm_pour": "newton_mpm_pour_split",
    "pipette_transfer": "pipette_transfer_pair",
    "thermal_partial_pour": "thermal_partial_pour_stirred",
    "tote_braking": "tote_loading",
}


def repository_root() -> Path:
    """Return the checkout that owns the installed editable package."""

    candidates: list[Path] = []
    configured = os.environ.get(_PROJECT_ROOT_ENV)
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((Path(__file__).resolve().parents[3], Path.cwd()))
    for candidate in candidates:
        root = candidate.resolve()
        if (
            (root / "pyproject.toml").is_file()
            and (root / "demos").is_dir()
            and (root / "configs").is_dir()
        ):
            return root
    raise ValueError(
        "could not locate the LitchiSim checkout; install with `pip install -e .` "
        f"or set {_PROJECT_ROOT_ENV}"
    )


@dataclass(frozen=True, slots=True)
class DemoDescriptor:
    """A lazily importable demo and its repository-owned default config."""

    module_name: str
    root: Path
    category: str | None = None

    @property
    def name(self) -> str:
        return self.module_name.replace("_", "-")

    @property
    def package(self) -> str:
        prefix = f"demos.{self.category}" if self.category else "demos"
        return f"{prefix}.{self.module_name}"

    @property
    def module(self) -> str:
        if self.recorded or self.workflow:
            return f"{self.package}.run"
        return f"{self.package}.scene"

    @property
    def workflow(self) -> bool:
        """A task-owned simulation/export pipeline rather than a scene builder."""

        return self.module_name in {
            "apple_peeling",
            "bead_sweeping",
            "toothpaste",
            "watercolor",
            "wring_sponge",
            "measure_board",
            "drive_nail",
            "piggy_bank",
            "remote_battery",
            "flower_arranging",
            "jianbing",
            "piano",
            "pool_shot",
            "newtons_cradle",
            "bottle_flip",
            "tabletop_basketball",
            "pull_nail",
            "shoelace_knot",
            "yolk_separation",
            "juice_box_straw",
            "granular_bag",
            "garment_folding",
            "lemon_tea",
            "lime_slicing",
            "lime_peeling",
            "sand_raking",
            "meat_transfer",
            "stamp_transfer",
            "padlock",
            "carton_knot",
            "tv_service",
            "bulb_installation",
            "dough_shaping",
            "ice_scooping",
            "cake_piping",
            "ingredient_rinsing",
            "insole_trimming",
            "marker_unbundling",
            "yarn_unpacking",
        }

    @property
    def recorded(self) -> bool:
        # Maintained demos now produce their geometry with Newton at launch.
        return False

    @property
    def kind(self) -> str:
        if self.workflow:
            return "simulation_workflow"
        return "recorded_replay" if self.recorded else "simulation"

    @property
    def assets(self) -> tuple[Path, ...]:
        from .asset_store import dependencies

        return tuple(self.root / name for name in dependencies(self.root, self.module_name))

    @property
    def directory(self) -> Path:
        parent = self.root / "demos"
        if self.category:
            parent /= self.category
        return parent / self.module_name

    @property
    def render_module(self) -> str | None:
        if self.workflow:
            return self.module
        if (self.directory / "render_ovrtx.py").is_file():
            return f"{self.package}.render_ovrtx"
        return None

    @property
    def run_path(self) -> Path:
        return self.directory / "run.py"

    @property
    def scene_path(self) -> Path:
        return self.directory / "scene.py"

    @property
    def config_path(self) -> Path | None:
        if self.recorded:
            return None
        if self.workflow:
            config = "config_mpm_vbd.yaml" if self.module_name == "granular_bag" else "config.yaml"
            if (self.directory / config).is_file():
                return self.directory / config
        # Keep a prototype's code and default configuration in the same ignored
        # directory. Mature categories retain the established flat config path.
        local = self.directory / "config.yaml"
        if self.category == "tmp" and local.is_file():
            return local
        config = _GALLERY_CONFIGS.get(self.module_name, self.module_name)
        return self.root / "configs" / f"{config}.yaml"

    @property
    def problems(self) -> tuple[str, ...]:
        missing: list[str] = []
        if not self.run_path.is_file():
            missing.append("run.py")
        if self.recorded:
            for path in self.assets:
                if not path.is_file():
                    missing.append(path.name)
                else:
                    with path.open("rb") as stream:
                        if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                            missing.append(f"{path.name} (Git LFS)")
            return tuple(missing)
        for path in self.assets:
            if not path.is_file():
                missing.append(str(path.relative_to(self.root)))
            else:
                with path.open("rb") as stream:
                    if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                        missing.append(f"{path.relative_to(self.root)} (Git LFS)")
        if not self.workflow and not self.scene_path.is_file():
            missing.append("scene.py")
        if not self.config_path.is_file():
            missing.append("config")
        return tuple(missing)

    @property
    def available(self) -> bool:
        return not self.problems

    def load_builder(self):
        """Import and return the demo's public ``build`` callable."""

        if self.recorded:
            raise ValueError(f"demo {self.name!r} replays recorded motion; use `litchisim run {self.name}`")
        if self.workflow:
            raise ValueError(f"demo {self.name!r} owns a simulation workflow; use `litchisim run {self.name}`")
        problems = self.problems
        if problems:
            missing = ", ".join(problems)
            raise ValueError(f"demo {self.name!r} is incomplete: missing {missing}")
        module = import_module(self.module)
        build = getattr(module, "build", None)
        if not callable(build):
            raise ValueError(f"demo {self.name!r} does not expose callable build(cfg)")
        return build


def list_demos() -> tuple[DemoDescriptor, ...]:
    """Discover demos deterministically without importing GPU-heavy modules."""

    root = repository_root()
    demo_root = root / "demos"
    locations: dict[str, Path] = {}
    for pattern in ("*/run.py", "*/scene.py", "*/*/run.py", "*/*/scene.py"):
        for entry in sorted(demo_root.glob(pattern)):
            if not entry.is_file():
                continue
            directory = entry.parent.relative_to(demo_root)
            if any(part.startswith((".", "_")) for part in directory.parts):
                continue
            # Shared tooling and offline references do not own a public task.
            if directory.as_posix() in {
                "industrial/wrap_and_solder_wire_leads",
                "special/ego_workbench",
            }:
                continue
            name = directory.name
            if name in locations and locations[name] != directory:
                raise ValueError(
                    f"duplicate demo name {name!r}: {locations[name]} and {directory}"
                )
            locations[name] = directory
    return tuple(
        DemoDescriptor(
            name, root,
            category=locations[name].parent.name
            if len(locations[name].parts) == 2 else None,
        )
        for name in sorted(locations)
    )


def get_demo(name: str) -> DemoDescriptor:
    """Resolve a CLI demo name, accepting both kebab-case and snake_case."""

    normalized = name.strip().lower().replace("-", "_")
    if normalized == "carton_strap":
        normalized = "carton_knot"
    demos = list_demos()
    for demo in demos:
        if demo.module_name == normalized:
            return demo
    choices = ", ".join(demo.name for demo in demos)
    raise ValueError(f"unknown demo {name!r}; choose one of: {choices}")


__all__ = [
    "DemoDescriptor",
    "get_demo",
    "list_demos",
    "repository_root",
]
