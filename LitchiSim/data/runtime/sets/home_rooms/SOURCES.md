# Home rooms set: sources

Two render-only environment layers:

- `courier_desk.usda`, rebuilt by `build_courier_desk.py`: the home desk of `household/courier_bag`.
- `courier_bag.usda`, rebuilt by `build_courier_bag.py`: the study corner, made for an earlier render of
  `household/courier_bag` and now the room of `household/pick_up_a_sheet_of_paper`.

The rooms, windows, furniture, lamps and small things are procedural. The third-party files are from
[Poly Haven](https://polyhaven.com) under **CC0 1.0**, copied from the backdrops work's `home_rooms` set (downloaded
through `https://api.polyhaven.com/files/<id>` on 2026-11-17).

| Asset | Kind | Resolution | URL | Used for |
| --- | --- | --- | --- | --- |
| oak_veneer_01 | texture | 2k | https://polyhaven.com/a/oak_veneer_01 | `courier_desk`: the sideboard; the paper demo's desk top |
| wood_floor | texture | 2k | https://polyhaven.com/a/wood_floor | floors |
| painted_plaster_wall | texture | 2k | https://polyhaven.com/a/painted_plaster_wall | walls |
| walnut_veneer | texture | 2k | https://polyhaven.com/a/walnut_veneer | `courier_bag`: bookshelf, cabinet; the courier bag's desk top (`demos/household/courier_bag/props.py`) |
| residential_garden | HDRI | 2k | https://polyhaven.com/a/residential_garden | the window view and daylight |
