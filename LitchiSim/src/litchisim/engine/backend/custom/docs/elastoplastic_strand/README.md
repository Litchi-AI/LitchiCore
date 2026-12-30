# Implicit axial elasticity of a strand

[`Strand.elastic_step`](../../plastic_strand.py) finds the shape of a
chain of elastic segments. It balances each node's tendency to follow
its predicted motion against the energy of stretching adjacent segments.
The solver fixes gripped nodes and corrects the other positions together,
shortening a correction if it would increase the energy.

[`StrandBatch`](../../strand_batch.py) also handles contact and permanent
stretch. Below yield, releasing tension leaves the rest lengths unchanged.
Above yield, the rest lengths grow.

The noodle demo enables radial compression on both the SciPy reference
and the CUDA solver. A strip of length `L`, projected area `2rL` and
thickness `2r` has an approximate normal stiffness `E L`. Two contacting
strips compress in series. Each adds `1 / (E L dt²)` to the inverse mass
in the contact projection. This limits the displacement near a pin,
where the movable interpolation weights can become arbitrarily small.
The projection uses the length at the start of the substep and the
world's current elastic modulus. This is a local contact approximation.
It does not resolve the cross-section's pressure distribution.
