# Tomato scene assets

The imported split OBJ meshes and source texture come from
`yxsdev/cherry_tomato_sim` at revision
`43610761c4f667dc24ac6b5f7d66b71ebf72c1a1`, under `working/split_obj`.
The project owner authorized their inclusion in this project. Redistribution
remains governed by the purchased model's license; this record does not change
those terms.

`runtime/metadata.json` records the source OBJ and texture SHA-256 hashes,
assembly rotation, metric scale, individual fruit centers and attachment points.
The demo's [asset importer](../../../demos/food/cherry_tomato_pick/tools/import_assets.py) creates the numeric runtime meshes and
fruit texture from those source files. Both source art and derived runtime
payloads use Git LFS. `data/asset_manifest.json` records their current payload
hashes and distinguishes source files from the default runtime dependencies.

Robot revisions, upstream license files and geometry attribution remain beside
their respective shared robot packs under `data/runtime/robots/`.
