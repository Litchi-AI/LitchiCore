"""Download the CC0 Poly Haven sources of the shovel-snow yard into this directory.

    python data/runtime/shovel_snow/set/fetch_polyhaven.py

Writes ``textures/<id>/<id>_<map>_<res>.jpg`` (diff, nor_gl, rough) through
``https://api.polyhaven.com/files/<id>``. The files are committed as Git LFS objects; see SOURCES.md.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXTURES = {"concrete_pavers": "2k"}
MAPS = {"diff": "Diffuse", "nor_gl": "nor_gl", "rough": "Rough"}


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "litchisim-assets"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    for asset, res in TEXTURES.items():
        files = json.loads(_get(f"https://api.polyhaven.com/files/{asset}"))
        for key, name in MAPS.items():
            out = HERE / "textures" / asset / f"{asset}_{key}_{res}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(_get(files[name][res]["jpg"]["url"]))
            print("wrote", out)


if __name__ == "__main__":
    main()
