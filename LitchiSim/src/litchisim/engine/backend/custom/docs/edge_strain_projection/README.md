# Edge strain projection

[`EdgeStrainLimiter`](../../strain.py) sets each edge's length limit as a
multiple of its rest length. [Each pass](../../strain_batch.py) pulls the ends
of overstretched edges together. With one end pinned, the free end takes the
full correction. Equal free masses share the excess equally.

The uniform reference averages corrections from overstretched edges
at each vertex. The mass-aware CUDA path uses the live inverse masses
and divides both corrections by the larger active valence of the two
endpoints. This symmetric relaxation conserves linear momentum across
free edges even for irregular triangulations. Zero inverse mass holds a
node still until a real grip release or a particle birth restores its mass. After the final
pass, the change in position divided by the timestep is added to velocity.
Edges below the limit contribute no correction.
