# Glue two boards assets

Downloaded maps are from Poly Haven, licensed CC0 (https://polyhaven.com/license), fetched by
`demos/industrial/glue_two_boards/tools/fetch_assets.py`:

- https://polyhaven.com/a/plywood — bench top and vise jaws: diffuse, roughness and normal maps, 2K.
- https://polyhaven.com/a/coated_pine — the boards' normal map and the shavings' diffuse map, 2K.
- https://polyhaven.com/a/carpentry_shop_01 — workshop HDRI, 2K.

Authored for this demo with the scripts in `demos/industrial/glue_two_boards/tools/`:

- `textures/coated_pine/planed_pine_diff_2k.jpg` (board albedo): `build_labels.py` desaturates and lifts the CC0
  coated-pine diffuse map while preserving grain and knots.
- `bottle_label.png`: a generic PVA label from `build_labels.py`, lettered in DejaVu Sans (Bitstream Vera/DejaVu
  font license, https://dejavu-fonts.github.io/License.html). It does not reproduce a commercial logo.
- `workshop.usda`: the render-only workshop layer from `build_set.py` (HDRI dome, overhead soft light, decorative
  bar clamps and pine shavings).

The vise, boards and bottle are built in code. Robot assets retain their existing upstream attribution.
