# Shovel collision asset

`shovel_collider.npz` is authored from this repository's procedural shovel geometry by
`python -m demos.household.shovel_snow.tools.build_collider`, using trimesh and
manifold3d 3.5.5 on the authoring machine. It is original project geometry and retains
the repository license. Dimensions and reference products are documented in the demo README.

The manifold union removes interior faces where the 5 mm blade, rims, ribs, wear strip
and lower shaft overlap. It preserves their exterior dimensions. The archive includes
the source specification; runtime loading rejects a mismatched specification.
Manifold3d is needed only to regenerate this asset, not to run or render the demo.
The render-only environment and third-party asset attribution are in [set/SOURCES.md](set/SOURCES.md).
