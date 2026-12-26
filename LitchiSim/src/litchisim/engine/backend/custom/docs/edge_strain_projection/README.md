# Edge strain projection

[`EdgeStrainLimiter`](../../strain.py) sets each edge's length limit as a
multiple of its rest length. [Each pass](../../strain_batch.py) pulls the ends
of overstretched edges together. Two free ends share the excess equally. With
one end pinned, the free end takes the full correction.

Each vertex averages corrections from its overstretched edges. After the final
pass, the change in position divided by the timestep is added to velocity.
Edges below the limit contribute no correction.
