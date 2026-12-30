# Cuttable elastic sheet

[`ElasticSheet`](../../cuttable_sheet.py) predicts how a sheet deforms
and which material remains after a cut. [Elastic forces](../../sheet_response.py)
resist changes in edge length and bending between triangles. The cutter
clips triangles in their current positions, while removed area is
measured on the undeformed sheet.

New vertices inherit motion from the cut edges. Rebuilding the mesh
preserves existing slits and pinned regions. The mass removed equals
rest area removed times thickness and density.

[SheetBatch](../../sheet_batch.py) advances independent double-precision
CUDA meshes with full element mass. Its [topology operations](../../sheet_topology.py)
subtract arbitrary finite convex sweeps from the current mesh and rebuild
only the affected domains. A straight end clamp is specified in material
coordinates. The scalar host clipping path remains available as a reference.
Run `python -m benchmarks.scissors_batch --geometry --output "$OUT/geometry.json"`
with an explicit Harness output directory for through cuts, closed holes,
mass, component and uncut deflection checks.
