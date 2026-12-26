# RoboTwin integration attribution

Task sampling, primitive geometry, functional points and success predicates
are adapted from RoboTwin, copyright (c) 2025 Tianxing Chen (陈天行), under the
[MIT license](LICENSE), at commit
`30954692d06ba7e89f7a6b76064f4062c488fa81`.

Source: <https://github.com/RoboTwin-Platform/RoboTwin/tree/30954692d06ba7e89f7a6b76064f4062c488fa81>.

Source paths:

- `envs/stack_blocks_two.py`
- `envs/handover_block.py`
- `envs/blocks_ranking_rgb.py`
- `envs/utils/rand_create_actor.py`, `create_actor.py`, and `actor_utils.py`
- `envs/robot/robot.py`
- `envs/_base_task.py`
- `env_cfg/task_config/demo_clean.yml` and `_eval_step_limit.yml`

The package adapts these to an independent Torch-batched Gymnasium environment
using the LitchiSim physical facade. It does not import RoboTwin/SAPIEN,
XPolicyLab, LitChiMimic or the existing LitchiSim RL stack. Pose helpers and the
Torch TimeLimit are shared with the ManiSkill host; the latter's
[Apache-2.0 attribution](../maniskill/NOTICE.md) continues to apply.

## Asset provenance

Official dataset: <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/785feb15aa4a4f532395ad2b1d2be5f28cb561ad>.
The official downloader in the pinned code points to this dataset. The code
revision does not pin the dataset; this integration pins them independently.

- Dataset revision: `785feb15aa4a4f532395ad2b1d2be5f28cb561ad`.
- Archive: `embodiments.zip`, 219,859,313 bytes.
- SHA-256: `6b87d7d55e106d8ff25917e0538eb1e177fc549280e8a742a8cec3cb9f953fc6`.
- Exact local closure: 39 source files, 380,347,728 uncompressed bytes.
- Contents: ALOHA-AgileX config, URDF, SRDF, every referenced visual/collision
  mesh, referenced DAE textures, and the archive's `embodiments/README.md`.
- The dataset card and included README declare MIT. Per-mesh authorship and
  redistribution review remain pending; the local closure stays ignored and
  excluded from public distributions. These are separate from the code license.
- `assets.py` writes hashes for every copied file and the generated
  `aloha_agilex.xml` / `robot.json`; source files are copied unmodified.

The generated MJCF preserves all 54 links, 38 scalar joints (including wheels
and rear arms), authored inertials, collision meshes/primitives and limits.
It converts the source robot drive gains to MJCF position actuators and copies
valid source SRDF exclusions. The SRDF also contains 42 exclusions referencing
absent `box`, `world` or misspelled `lef_camera` bodies. These are recorded in
`robot.json` as `omitted_srdf_exclusions`, not silently renamed or replaced.
Applying valid SRDF planning exclusions to physics is an explicit migration
choice and still requires contact acceptance. Rendering uses a later track;
the generated MJCF displays collision geometry rather than source DAE visuals.

## Scientific boundary and remaining evidence

The selected tasks retain the source clean-scene pre-settling distributions,
geometry and strict success predicates, including source commanded-gripper
openness. This does not claim source API, control-trajectory or score parity.
In particular:

- Source `setup_demo` advances 2,500 physics steps and filters instability;
  this environment resets directly to sampled pre-settling state. No hidden
  global settling can perturb unselected worlds during selected reset.
- Source `load_robot` replaces every link mass with 1 kg; this migration keeps
  authored URDF inertials. Physics throughput therefore compares different
  task profiles unless masses and initialization are explicitly aligned.
- Source `take_action` uses variable-duration TOPP / motion planning; this
  profile holds absolute targets for 15 steps at 250 Hz. The 800/800/1,200
  source action-count horizons are retained but do not imply equal elapsed
  simulation time. Rewards `none` / `sparse`, success termination, state
  observations and selected reset are explicit migration MDP choices.
- Front-arm targets are clipped to the source URDF limits. Gripper commands
  are clipped to [0,1] and mapped to [-0.01,0.045] metres, preserving the
  source's commanded closing extension beyond the physical joint lower bound.
  Both fingers receive the configured affine mimic targets. Source gripper
  target-rate shaping and drive-velocity feedforward are omitted.
- Per-link gravity compensation uses the facade's wrench API. Source
  Coriolis/centrifugal compensation and solver torque equality are not claimed.
- RGB full resets reconfigure size; selected resets preserve built geometry.
  RNG is environment-local; exact NumPy/SAPIEN draw sequences are not promised.
  Rejection raises on exhaustion instead of looping without a bound.
- Expert `play_once`, cuRobo/MPLib, cameras, language-conditioned observations,
  clutter/randomized backgrounds, source data collection, and XPolicyLab
  policy serving are outside this slice. Sparse success does not establish
  that the handover expert's transfer sequence was followed.

See the task notes for [Adjust Bottle](adjust_bottle/README.md) and
[Place Object Basket](place_object_basket/README.md).
