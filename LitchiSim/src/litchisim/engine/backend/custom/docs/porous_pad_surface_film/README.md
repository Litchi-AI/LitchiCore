# Liquid and pigment uptake by a porous pad

[`SurfaceFilm`](../../surface_film.py) tracks water and pigment on a
surface and in a porous pad. [Each step](../../surface_film_batch.py)
uses pad pressure and sliding speed to move the film between cells.
The pad then absorbs water and its share of pigment.

Cells under the same part of the pad share its remaining capacity.
A saturated pad can still move liquid across the surface but takes
up none. Total water and pigment across the pad and surface stay
constant in a closed system.
