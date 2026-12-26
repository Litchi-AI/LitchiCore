"""Download the CC0 Poly Haven textures and HDRI of the glue-two-boards look into ``data/runtime/glue_two_boards/``.

    python -m demos.industrial.glue_two_boards.tools.fetch_assets

The files are committed (Git LFS) afterwards; this script records where they came from (see SOURCES.md there).
"""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/runtime/glue_two_boards"
TEXTURES = {"plywood": ("diff", "rough", "nor_gl"),   # bench top and vise jaws
            "coated_pine": ("diff", "nor_gl")}         # boards (normal map; albedo from build_labels.py), shavings
HDRI = "carpentry_shop_01"
MAPS = {"diff": "Diffuse", "rough": "Rough", "nor_gl": "nor_gl"}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "litchisim-assets"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for tid, maps in TEXTURES.items():
        files = json.loads(_get(f"https://api.polyhaven.com/files/{tid}"))
        for short in maps:
            entry = files[MAPS[short]]["2k"]
            fmt = "jpg" if "jpg" in entry else "png"
            path = OUT / "textures" / tid / f"{tid}_{short}_2k.{fmt}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_get(entry[fmt]["url"]))
            print(path.relative_to(ROOT), flush=True)
    files = json.loads(_get(f"https://api.polyhaven.com/files/{HDRI}"))
    path = OUT / "hdri" / f"{HDRI}_2k.hdr"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_get(files["hdri"]["2k"]["hdr"]["url"]))
    print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
