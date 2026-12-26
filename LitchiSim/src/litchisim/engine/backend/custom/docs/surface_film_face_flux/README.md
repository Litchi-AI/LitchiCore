# Liquid transfer across a grid face

[`face_flux`](../../surface_film_batch.py) computes how much liquid
crosses the boundary between two cells in one step. Surface motion
carries the upstream film with it. Spreading moves liquid from the
thicker side to the thinner side at a rate proportional to the depth
gradient and the cube of the mean depth.

The result is a signed thickness in metres. Multiply by cell area to
get volume. Equal depths at rest give zero transfer.
