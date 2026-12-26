"""Author the closed shovel collider; manifold3d is an offline authoring dependency."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml

from demos.household.shovel_snow.shovel import ShovelSpec, _rim, _ribs, _sheet, _tube, visual_parts


def main():
    root = Path(__file__).resolve().parents[4]
    spec = ShovelSpec(**yaml.safe_load((root / "configs/shovel_snow.yaml").read_text())["shovel"])
    parts = [_sheet(spec.profile(), spec.blade_width, spec.thickness),
             _rim(spec, 1.0), _rim(spec, -1.0), _ribs(spec), visual_parts(spec)["wear_strip"],
             _tube(spec.socket, spec.shaft_point(0.35), spec.shaft_radius, 16)]
    solids = [solid for part in parts for solid in part.split(only_watertight=False)]
    mesh = trimesh.boolean.union(solids, engine="manifold")
    if not mesh.is_watertight or mesh.volume <= 0:
        raise ValueError("shovel collider must be a closed positive-volume solid")
    out = root / "data/runtime/shovel_snow/shovel_collider.npz"
    np.savez_compressed(out, vertices=mesh.vertices, faces=mesh.faces,
                        specification=np.asarray(json.dumps(asdict(spec), sort_keys=True)))
    print(out)


if __name__ == "__main__":
    main()
