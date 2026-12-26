# Compliant stem attachment and failure

[AttachmentBatch](../../tomato_attachment_failure.py) predicts the force,
moment and irreversible release of independent compliant joints on a
prescribed support. Each CUDA thread owns one child body, one wrench slot
and one load history. The support actuator absorbs the reaction. A freely
moving parent would require a two-way coupling.

The caller supplies two local attachment points in metres, a rest rotation,
a unit pull axis and condensed six-axis stiffness and damping matrices in
the support frame. The relative translation, rotation vector and rates
at the junction give the elastic and viscous response. The restoring
wrench on the child includes the force moment about its centre of mass.

For reaction force `F` on the child and world pull direction `u`, use

```text
t = -dot(F, u)
p = max(0, norm(F + t u) - friction * max(0, -t))
load = hypot(max(0, t), p) / strength_N
```

Compression reduces lateral peeling. A pure moment affects orientation
without directly triggering fracture. Filter the dimensionless load with
an exponential moving average. Accumulate time only while the caller's
enable flag is set and the filtered load is at least one. Losing either
condition clears the timer. At the dwell limit the wrench goes to zero
until reset. The task owns the grasp policy.

The [tomato adapter](../../../../../../../demos/food/cherry_tomato_pick/cluster.py)
uses [a beam and junction in series](../../../../../../../demos/food/cherry_tomato_pick/target_pedicel.py).
Another supported attachment can supply its own geometry, material matrices
and failure parameters. The scalar tensile-only path remains available
for the separate moving-bunch preset.

To check the law independently, prescribe axial extension, compression,
transverse motion and rotation on a fixed base. Compare each wrench with
the matrix response and each load with `tension_peel_load`. Vary compression
at constant shear, interrupt the enable flag before the dwell limit, then
sustain overload on one joint. Check its released wrench, the unchanged
neighbours and a fresh reset.
