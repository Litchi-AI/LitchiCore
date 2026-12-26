# Trash-bag source and attribution

The film model, route-B hem construction and VBD extensions adapt the
`demos/trash_bag/` scene from `jedward225/ALE-R`, with credit to the ALE-R
contributors. [`sources.json`](sources.json) pins
the verifiable upstream comparison snapshot and each source file's SHA-256.
It also preserves the initial port's unresolved historical reference;
the comparison snapshot is not presented as the original import commit.

The LitchiSim project maintainer confirmed permission to reuse this
contributed code in LitchiSim. The upstream snapshot has no standalone
license declaration; this records project-specific permission without
assigning a license to the rest of ALE-R.

The historical LitchiHarness shot and external motion caches remain separately attributed and restricted
by the `trash_bag_shot` entry in [`data/catalog.yaml`](../../../data/catalog.yaml).
That entry preserves the original and modified motion-file hashes and the
external shot checksums. Code reuse permission does not change those asset
terms or redistribute the external Blender scene and caches. The native demo uses
the existing tracked pinch plan and generates its own collision and visual
geometry from code.

The membrane/spring extensions adapt Newton 1.7's VBD implementation:
Copyright (c) 2025 The Newton Developers, Apache License 2.0. The original
notice and [license](third_party/newton-LICENSE.md) are retained. LitchiSim
changes the normal Hessian and compressed-spring law and binds specialized
kernels and detection methods to individual instances; installed Newton
source and module globals are not modified.

## The kitchen set

[`data/runtime/trash_bag/set/`](../../../data/runtime/trash_bag/set/) is original
project material: `build_set.py` models the kitchen and `build_textures.py` draws
the film, tape, paint, bin and box maps. `kitchen.usdc` refers to files already in
this repository: the oak veneer, wood floor, plaster and garden sky of
[`home_rooms`](../../../data/runtime/sets/home_rooms/SOURCES.md) (Poly Haven, CC0)
and the pile photographs of the
[terry towel](../../../data/runtime/textiles/terry_hand_towel/SOURCE.md) (CC0).
The arms' base and flange shells are the FR3 visual meshes in
[`dual_fr3_linker_l20`](../../../data/runtime/robots/dual_fr3_linker_l20/).
