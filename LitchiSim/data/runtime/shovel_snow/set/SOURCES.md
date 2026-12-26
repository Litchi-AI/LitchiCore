# Shovel-snow front yard: sources

Render-only environment layer for `household/shovel_snow` (`shovel_snow.usdc`), built by `build_set.py` from
`configs/shovel_snow.yaml`:

| File | Role |
| --- | --- |
| `build_set.py` | Stage, materials, fence, plants, mobile base and lights; writes the layer and the sky. |
| `site_snow.py` | Snow on the ground: lawn, shovelled banks, the cover beyond the simulated patch, windrow, boot prints, loose clods. |
| `site_house.py` | House front (siding, door, window, steps, lantern, fittings) and the houses behind it. |
| `parts.py` | Noise, boxes, tubes, height-field grids, snow clods, shrubs and trees. |
| `sky.py` | `hdri/clear_morning.hdr`: clear sky for the configured sun (Preetham, Shirley and Smits 1999) with thin cirrus. |
| `looks.mdl` | Procedural MDL materials, also used for the simulated snow, the shovel and the robot. |

All of these are original project work under the repository licence. The only third-party files are the maps of
[concrete_pavers](https://polyhaven.com/a/concrete_pavers) (2k; colour, normal, roughness) from
[Poly Haven](https://polyhaven.com) under **CC0 1.0**, downloaded by `fetch_polyhaven.py` through
`https://api.polyhaven.com/files/concrete_pavers` on 2026-11-29 and used for the paved walk.

Nothing in this layer is simulated, touches the robot or the tool, or applies a force to the snow.
