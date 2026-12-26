"""External-asset contract for the RoboTwin ``adjust_bottle`` port."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from .spec import MODEL_IDS, ROBOTWIN_ASSET_REVISION

ASSET_DATASET_URL = "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0"

_COLLISION_MESHES = (
    "base_arm.STL",
    "link1.STL",
    "link2.STL",
    "link3.STL",
    "link4.STL",
    "link5.STL",
    "link6.STL",
    "link7.STL",
    "link8.STL",
    "back_link7.STL",
)


@dataclass(frozen=True)
class RoboTwinAssets:
    """Resolved directories without copying third-party files into this repo."""

    embodiment_dir: Path
    object_dir: Path

    @property
    def robot_urdf(self) -> Path:
        return self.embodiment_dir / "urdf" / "arx5_description_isaac.urdf"

    @property
    def robot_config(self) -> Path:
        return self.embodiment_dir / "config.yml"

    @property
    def collision_mesh_dir(self) -> Path:
        return self.embodiment_dir / "urdf" / "aloha_maniskill_sim" / "meshes"

    def bottle_collision(self, model_id: int) -> Path:
        return self.object_dir / "collision" / f"base{model_id}.glb"

    def bottle_visual(self, model_id: int) -> Path:
        return self.object_dir / "visual" / f"base{model_id}.glb"

    def bottle_model_data(self, model_id: int) -> Path:
        return self.object_dir / f"model_data{model_id}.json"

    def validate(self) -> "RoboTwinAssets":
        required = [self.robot_urdf, self.robot_config]
        required.extend(self.collision_mesh_dir / name for name in _COLLISION_MESHES)
        for model_id in MODEL_IDS:
            required.extend(
                (
                    self.bottle_collision(model_id),
                    self.bottle_visual(model_id),
                    self.bottle_model_data(model_id),
                )
            )
        missing = [path for path in required if not path.is_file()]
        if missing:
            shown = "\n  - ".join(str(path) for path in missing[:12])
            suffix = "\n  - ..." if len(missing) > 12 else ""
            raise FileNotFoundError(
                "RoboTwin adjust_bottle assets are incomplete:\n  - "
                f"{shown}{suffix}\nDownload the official MIT-licensed assets from "
                f"{ASSET_DATASET_URL} (validated revision {ROBOTWIN_ASSET_REVISION})."
            )
        for model_id in MODEL_IDS:
            data = json.loads(
                self.bottle_model_data(model_id).read_text(encoding="utf-8")
            )
            if data.get("scale") != [0.132, 0.132, 0.132]:
                raise ValueError(
                    f"Unexpected scale in model_data{model_id}.json: "
                    f"{data.get('scale')}"
                )
            if not data.get("functional_matrix"):
                raise ValueError(f"model_data{model_id}.json has no functional point")
        return self

    def collision_only_robot_urdf(self) -> str:
        """Return URDF XML with visual nodes removed and collision paths absolute.

        The historical Aloha archive lacks a few decorative DAE files. Newton
        parses hidden visuals anyway, so stripping only ``<visual>`` nodes keeps
        the official collision/dynamics tree while avoiding false missing-file
        warnings. The source asset is never modified.
        """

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
    dataset_root: str | Path | None = None,
    embodiment_dir: str | Path | None = None,
    object_dir: str | Path | None = None,
) -> RoboTwinAssets:
    """Resolve the official dataset layout or explicit split asset roots."""

    root_value = dataset_root or os.environ.get("LITCHISIM_ROBOTWIN_ASSETS")
    root = Path(root_value).expanduser() if root_value else None
    embodiment_value = embodiment_dir or os.environ.get("LITCHISIM_ROBOTWIN_EMBODIMENT_ASSETS")
    object_value = object_dir or os.environ.get("LITCHISIM_ROBOTWIN_OBJECT_ASSETS")
    embodiment = (
        Path(embodiment_value).expanduser()
        if embodiment_value
        else (root / "embodiments" / "aloha-agilex" if root else None)
    )
    bottle = (
        Path(object_value).expanduser()
        if object_value
        else (root / "objects" / "001_bottle" if root else None)
    )
    if embodiment is None or bottle is None:
        raise FileNotFoundError(
            "Set LITCHISIM_ROBOTWIN_ASSETS to the extracted RoboTwin dataset root, "
            "or set both LITCHISIM_ROBOTWIN_EMBODIMENT_ASSETS and "
            "LITCHISIM_ROBOTWIN_OBJECT_ASSETS. Official source: "
            f"{ASSET_DATASET_URL}"
        )
    return RoboTwinAssets(embodiment.resolve(), bottle.resolve()).validate()
