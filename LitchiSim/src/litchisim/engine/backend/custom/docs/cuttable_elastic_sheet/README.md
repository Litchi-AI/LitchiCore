# Cuttable elastic sheet

[`ElasticSheet`](../../cuttable_sheet.py) predicts how a sheet deforms
and which material remains after a cut. [Elastic forces](../../sheet_response.py)
resist changes in edge length and bending between triangles. The cutter
clips triangles in their current positions, while removed area is
measured on the undeformed sheet.

New vertices inherit motion from the cut edges. Rebuilding the mesh
preserves existing slits and pinned regions. The mass removed equals
rest area removed times thickness and density.
