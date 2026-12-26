# LitchiSim data

`data/runtime/` is the home of all versioned demo artwork, including shared
robots and workcell geometry, task meshes, textures, character packs and
optional source art. Git records an LFS pointer at each payload path. Fetching
a demo materializes the files that its simulation and renderer open.

| Tracked path | Purpose |
| --- | --- |
| `runtime/<pack>/` | LFS geometry, textures and numerical inputs, with readable provenance records and notices |
| `asset_manifest.json` | The asset CLI's per-demo dependency groups, runtime and optional source roles, byte sizes and SHA-256 hashes |
| `catalog.yaml` | Source identity, availability and redistribution terms for the banana and trash-bag authoring inputs |

## Fetch and verify a pack

```bash
uv run --locked litchisim demo assets tea --fetch
uv run --locked litchisim demo assets tea --verify
```

Add `--source` to include optional authoring assets. Use `--verify` to check
SHA-256 hashes and detect missing files or unmaterialized LFS pointers.
The [portable scene loader](../src/litchisim/assets/portable_scene.py) reads the
metric scene format used by the banana, lychee, tea and granular-bag demos.

The Blender `shaker_steel` material uses four textures in
[`cocktail-shaker-open/textures`](runtime/cocktail-shaker-open/textures).
To use this material independently, run
`git lfs pull --include="LitchiSim/data/runtime/cocktail-shaker-open/textures/**" --exclude=""`
from the repository root.

## Licensing

The [Apache License, Version 2.0](../LICENSE) covers original project material,
including the commissioned banana scenes and their derivatives. For third-party
material, retain the applicable license and source record with each asset.

| Component | License or source record |
| --- | --- |
| Robot models | License and provenance files in the corresponding [robot pack](runtime/robots) |
| Potted Plant 02 leaf textures | [CC0 photographs and derivative crops](runtime/plants/potted_plant_02/SOURCE.md) |
| Terry hand towel | [CC0 pile photographs and derived material maps](runtime/textiles/terry_hand_towel/SOURCE.md) |
| Bottle-opening model | [Source license and adaptation](runtime/bottle_opening/innerscene/LICENSE.md) |
| Sharpa hand and optional local scissors motion | [ARCTIC redistribution restriction and Sharpa model notice](runtime/sharpa_scissors/NOTICE.md) |
| Digital-human character and motions | [NVIDIA content notice](runtime/digital_human/NOTICE.md) |
| Trash-bag code and historical motion inputs | [Code credits and separate asset terms](../demos/laboratory/trash_bag/SOURCE.md) |
