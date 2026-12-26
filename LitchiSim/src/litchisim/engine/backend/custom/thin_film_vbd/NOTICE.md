# Thin-film VBD attribution

These extensions were extracted from the LitchiSim trash-bag demo, adapted
from the ALE-R contributors' implementation in `jedward225/ALE-R` with
project-specific permission to reuse it in LitchiSim. The source comparison
and file hashes are recorded in the [provenance manifest](../../../../../../demos/laboratory/trash_bag/sources.json).

The membrane Hessian and spring kernels adapt Newton 1.7 VBD code,
Copyright (c) 2025 The Newton Developers, under the Apache License 2.0.
LitchiSim adjusts normal stiffness and compression and binds specialized
kernels per solver instance. See the [retained license](../../../../../../demos/laboratory/trash_bag/third_party/newton-LICENSE.md)
and [source notes](../../../../../../demos/laboratory/trash_bag/SOURCE.md).
