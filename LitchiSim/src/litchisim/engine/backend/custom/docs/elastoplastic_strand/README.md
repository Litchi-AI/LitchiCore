# Implicit axial elasticity of a strand

[`Strand.elastic_step`](../../plastic_strand.py) finds the shape of a
chain of elastic segments. It balances each node's tendency to follow
its predicted motion against the energy of stretching adjacent segments.
The solver fixes gripped nodes and corrects the other positions together,
shortening a correction if it would increase the energy.

[`StrandBatch`](../../strand_batch.py) also handles contact and permanent
stretch. Below yield, releasing tension leaves the rest lengths unchanged.
Above yield, the rest lengths grow.
