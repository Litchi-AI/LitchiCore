# Thin film dynamics

The [film driver](../../thin_film_vbd/driver.py) predicts how a thin sheet
moves and folds. [Air drag](../../thin_film_vbd/adaptive.py) opposes each
vertex's motion normal to the sheet. It scales with the area of the
surrounding triangles and vanishes for motion along a flat sheet.

Vertex block descent (VBD) updates the vertices under inertia, gravity,
[elastic forces](../../thin_film_vbd/membrane.py), bending and contact. Edge
springs can soften under compression so the sheet can buckle. Drag and
elasticity both contribute to the same new positions and velocities.
