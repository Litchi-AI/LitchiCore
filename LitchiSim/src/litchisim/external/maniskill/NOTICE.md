# ManiSkill reference profile attribution

Task formulas, primitive geometry, distributions, observations, controller
mapping and grasp predicates are adapted from ManiSkill contributors' code,
revision `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`, distributed under
[Apache-2.0](LICENSE). The pinned repository has no root NOTICE file.

Source: <https://github.com/haosulab/ManiSkill/tree/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3>.

Adapted source paths:

- `mani_skill/envs/tasks/tabletop/stack_cube.py`
- `mani_skill/envs/tasks/tabletop/peg_insertion_side.py`
- `mani_skill/envs/tasks/tabletop/plug_charger.py`
- `mani_skill/agents/robots/panda/panda.py` and `panda_wristcam.py`
- `mani_skill/agents/controllers/pd_joint_pos.py`
- `mani_skill/utils/scene_builder/table/scene_builder.py`
- `mani_skill/envs/utils/randomization/samplers.py` and `pose.py`
- `mani_skill/utils/registration.py` (`TimeLimitWrapper`)

Project modifications replace SAPIEN/ManiSkill managers with the experimental
LitchiSim physical facade, explicit Gymnasium registration and local Torch
helpers. Action inputs are clipped to declared bounds. Sparse rewards are
float32. Reset sampling uses an environment-owned CPU generator, with the same
geometric distributions but no cross-simulator random-sample parity promise.
Placement exhaustion raises instead of silently placing a cube at zero.
The offline Panda converter preserves collision geometry and authored inertials,
uses source PD gains and independent finger commands, and carries SRDF collision
exclusions into MJCF. Per-link upward forces implement the source robot gravity
compensation intent through the existing facade wrench API. Rendering, source PhysX contact-patch parameters and solver-level trajectory equality are outside this integration's
verified scope. The primitive floor replaces the source infinite plane with a
100-metre square slab below the table. Visual meshes are retained but state-only
construction uses collision geometry; this is not rendering conformance.

The [task registrations](registration.py) list the profiles exposed by this integration.

## Assets are separate from code licensing

The asset preparation command requires explicit NonCommercial use. It copies
only the 24-file whitelist, preserves the source README license statement,
and writes per-file hashes plus attribution in `manifest.json` beside the
assets. The generated MJCF remains subject to the source asset restrictions.
Specific upstream asset origins and redistribution review remain pending.
The local research asset directory is ignored by Git and explicitly excluded
from source distributions; it is outside the wheel's Python module tree.
A public release must not include it until that review is complete. Users
prepare their own permitted local copy and pass `asset_dir` explicitly when
using an installed wheel. No runtime code reads a reference checkout.
