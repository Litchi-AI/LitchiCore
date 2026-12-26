"""Strict external-asset contract for the place_object_basket extension."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from litchisim.assets.collision_mesh import validate_collision_parts

from .spec import (
    BASKET_MODEL_IDS,
    ROBOTWIN_ASSET_REVISION,
    SOURCE_TARGET_ASSETS,
    TARGET_MASS_KG,
)

ASSET_DATASET_URL = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0"
EXPECTED_TARGET_IDS = (
    "observed_cube_blue",
    "observed_mouse",
    "observed_pillbottle",
)

_COLLISION_MESHES = (
    "base_arm.STL", "link1.STL", "link2.STL", "link3.STL", "link4.STL",
    "link5.STL", "link6.STL", "link7.STL", "link8.STL", "back_link7.STL",
)


def _load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    meshes = [mesh for mesh in loaded.geometry.values()]
    if not meshes:
        raise ValueError(f"No triangle geometry in {path}")
    return trimesh.util.concatenate(meshes)


@dataclass(frozen=True)
class TargetModel:
    target_id: str
    root: Path
    visual: Path
    collision_parts: tuple[Path, ...]
    extents_m: tuple[float, float, float]
    color: tuple[float, float, float]
    observation_sha256: str
    mass_kg: float = TARGET_MASS_KG

    @classmethod
    def load(cls, target_id: str, root: str | Path, *, validate_quality: bool = True) -> "TargetModel":
        root = Path(root).expanduser().resolve()
        metadata_path = root / "model.json"
        visual = root / "visual.obj"
        missing = [path for path in (metadata_path, visual) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Target {target_id!r} is incomplete: " + ", ".join(map(str, missing))
            )
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        part_names = payload.get("parts")
        if not isinstance(part_names, list) or not part_names:
            raise ValueError(f"{metadata_path} needs a non-empty parts list")
        parts = tuple(root / str(name) for name in part_names)
        missing_parts = [path for path in parts if not path.is_file()]
        if missing_parts:
            raise FileNotFoundError(
                f"Target {target_id!r} collision parts are missing: {missing_parts}"
            )
        extents = tuple(float(value) for value in payload.get("extents_m", ()))
        if len(extents) != 3 or not all(math.isfinite(v) and v > 0.0 for v in extents):
            raise ValueError(f"{metadata_path} has invalid extents_m")
        color = tuple(float(value) for value in payload.get("color", (0.5, 0.5, 0.5)))
        if len(color) != 3 or not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in color):
            raise ValueError(f"{metadata_path} has invalid RGB color")
        digest = str(payload.get("observation_sha256", ""))
        if len(digest) != 64:
            raise ValueError(f"{metadata_path} has no immutable observation_sha256")
        if payload.get("collision_inflation_m") != 0.0:
            raise ValueError("Per-object collision padding/inflation is forbidden")
        if not payload.get("collision_equals_authored_geometry", False):
            raise ValueError("Collision geometry is not tied to authored visual geometry")
        if validate_quality:
            visual_mesh = _load_mesh(visual)
            collision_meshes = tuple(_load_mesh(path) for path in parts)
            validate_collision_parts(
                visual_mesh,
                collision_meshes,
                method="frozen_observation_authored",
            )
        return cls(
            target_id=target_id,
            root=root,
            visual=visual,
            collision_parts=parts,
            extents_m=extents,
            color=color,
            observation_sha256=digest,
        )


@dataclass(frozen=True)
class PlaceObjectBasketAssets:
    embodiment_dir: Path
    basket_dir: Path
    targets: tuple[TargetModel, ...]

    @property
    def robot_urdf(self) -> Path:
        return self.embodiment_dir / "urdf" / "arx5_description_isaac.urdf"

    @property
    def robot_config(self) -> Path:
        return self.embodiment_dir / "config.yml"

    @property
    def collision_mesh_dir(self) -> Path:
        return self.embodiment_dir / "urdf" / "aloha_maniskill_sim" / "meshes"

    def basket_collision(self, model_id: int) -> Path:
        return self.basket_dir / "collision" / f"base{model_id}.glb"

    def basket_visual(self, model_id: int) -> Path:
        return self.basket_dir / "visual" / f"base{model_id}.glb"

    def basket_model_data(self, model_id: int) -> Path:
        return self.basket_dir / f"model_data{model_id}.json"

    def validate(self) -> "PlaceObjectBasketAssets":
        required = [self.robot_urdf, self.robot_config]
        required.extend(self.collision_mesh_dir / name for name in _COLLISION_MESHES)
        for model_id in BASKET_MODEL_IDS:
            required.extend((
                self.basket_collision(model_id), self.basket_visual(model_id),
                self.basket_model_data(model_id),
            ))
        missing = [path for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "RoboTwin place_object_basket assets are incomplete:\n  - "
                + "\n  - ".join(str(path) for path in missing[:16])
                + f"\nPinned asset revision: {ROBOTWIN_ASSET_REVISION}"
            )
        if tuple(target.target_id for target in self.targets) != EXPECTED_TARGET_IDS:
            raise ValueError("Target cohort/order differs from the frozen protocol")
        if any(target.target_id in SOURCE_TARGET_ASSETS for target in self.targets):
            raise ValueError("A source-scene target was included in the extension cohort")
        for model_id in BASKET_MODEL_IDS:
            payload = json.loads(self.basket_model_data(model_id).read_text(encoding="utf-8"))
            if payload.get("scale") != [0.12, 0.12, 0.12]:
                raise ValueError(f"Unexpected 110_basket model {model_id} scale")
            if len(payload.get("functional_matrix", ())) != 2:
                raise ValueError(f"110_basket model {model_id} needs two functional points")
        return self

    def collision_only_robot_urdf(self) -> str:
        root = ET.parse(self.robot_urdf).getroot()
        for link in root.findall("link"):
            for visual in list(link.findall("visual")):
                link.remove(visual)
        for mesh in root.findall(".//collision/geometry/mesh"):
            filename = mesh.get("filename")
            if filename:
                mesh.set("filename", str((self.robot_urdf.parent / filename).resolve()))
        return ET.tostring(root, encoding="unicode")


def resolve_assets(
    *,
    asset_root: str | Path | None = None,
    embodiment_dir: str | Path | None = None,
    basket_dir: str | Path | None = None,
    target_roots: dict[str, str | Path] | None = None,
    validate_geometry: bool = True,
) -> PlaceObjectBasketAssets:
    root_value = asset_root or os.environ.get("LITCHISIM_ROBOTWIN_ASSETS")
    root = Path(root_value).expanduser() if root_value else None
    embodiment_value = embodiment_dir or os.environ.get("LITCHISIM_ROBOTWIN_EMBODIMENT_ASSETS")
    basket_value = basket_dir or os.environ.get("LITCHISIM_ROBOTWIN_BASKET_ASSETS")
    embodiment = Path(embodiment_value).expanduser() if embodiment_value else (
        root / "embodiments" / "aloha-agilex" if root else None
    )
    basket = Path(basket_value).expanduser() if basket_value else (
        root / "objects" / "110_basket" if root else None
    )
    if embodiment is None or basket is None:
        raise FileNotFoundError(
            "Set LITCHISIM_ROBOTWIN_ASSETS, or both the embodiment and basket "
            f"asset variables. Source: {ASSET_DATASET_URL}"
        )
    if target_roots is None:
        target_root_value = os.environ.get("LITCHISIM_PLACE_BASKET_TARGET_ROOT")
        if not target_root_value:
            raise FileNotFoundError(
                "Provide frozen target_roots or set LITCHISIM_PLACE_BASKET_TARGET_ROOT"
            )
        target_base = Path(target_root_value).expanduser()
        target_roots = {
            "observed_cube_blue": target_base / "cube_blue",
            "observed_mouse": target_base / "mouse",
            "observed_pillbottle": target_base / "pillbottle",
        }
    if set(target_roots) != set(EXPECTED_TARGET_IDS):
        raise ValueError("target_roots must exactly match the frozen three-object cohort")
    targets = tuple(
        TargetModel.load(target_id, target_roots[target_id], validate_quality=validate_geometry)
        for target_id in EXPECTED_TARGET_IDS
    )
    return PlaceObjectBasketAssets(
        embodiment.resolve(), basket.resolve(), targets
    ).validate()


def mesh(path: Path) -> trimesh.Trimesh:
    return _load_mesh(path)
