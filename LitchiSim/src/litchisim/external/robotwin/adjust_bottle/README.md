# RoboTwin adjust_bottle

This module is the first RoboTwin-to-LitchiSim migration gate. It runs the
official Aloha embodiment and both official `001_bottle` variants in replicated
Newton/MJWarp worlds, then exposes the task through LitchiSim's manager-based RL
environment and RSL-RL adapter.

## What is preserved

- physics rate: 250 Hz;
- a 14-value absolute qpos action: left arm 6 + gripper 1 + right arm 6 +
  gripper 1;
- per-reset left/right orientation, XY/yaw distributions, and random choice of
  bottle model 13 or 16;
- the official functional-point transform for each model;
- success iff the functional point is left of `-0.15 m` for tag 0 or right of
  `0.15 m` for tag 1, and above `0.9 m`;
- the official 400-action evaluation limit.

The policy consumes a CUDA-resident OVRTX head-camera RGB image together with
joint state, the instructed arm, the task reference/phase, and its previous
residual action. Following the existing Sharpa-scissors motion-tracking design,
the first migration gate trains bounded residuals around the task-local expert
trajectory; Newton still receives the official absolute qpos targets. Object
pose and functional-point state are critic-only. Because upstream defines
`check_success()` but no dense reward, the training environment exposes the
exact sparse `1.0` success / `0.0` otherwise signal. The bounded normalization
for policy actions is a LitchiSim adapter; Newton/MJWarp also cannot be
bit-for-bit equivalent to RoboTwin's SAPIEN/PhysX dynamics.

## Assets

Download and extract the official MIT-licensed RoboTwin2.0 `objects` and
`embodiments` archives from the [interactive Hugging Face dataset
page](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0). Assets remain
external and untracked. Point LitchiSim at either the common dataset root:

```bash
export LITCHISIM_ROBOTWIN_ASSETS=data/runtime/local/robotwin/dataset
```

or the two direct task roots used during local bring-up:

```bash
export LITCHISIM_ROBOTWIN_EMBODIMENT_ASSETS=data/runtime/local/robotwin/dataset/embodiments/aloha-agilex
export LITCHISIM_ROBOTWIN_OBJECT_ASSETS=data/runtime/local/robotwin/dataset/objects/001_bottle
```

Exact revisions and licensing are recorded in [NOTICE.md](NOTICE.md).

## Run

The registration module is lazy with respect to assets, so task discovery does
not require loading meshes. Building an environment validates all required
files.

The first task-migration acceptance gate plans a seed-specific reference,
performs one real sparse-reward PPO update of the OVRTX residual policy, then
writes the trained-policy checkpoint, metrics, and deterministic MP4:

```bash
python -m litchisim.external.robotwin.adjust_bottle.visual_gate \
  --output outputs/litchisim-adjust-bottle-visual-gate
```

The policy RGB remains 96x72 with its configured visual decimation. Final
replay uses a separate native 640x480 OVRTX render target at every policy step;
the policy receives an area-downsampled 96x72 copy while the MP4 receives the
unscaled high-resolution frame. Override the recording target with
`--record-width` and `--record-height` (both are constrained to at least
640x480).

The generic many-environment CLI registration is present for subsequent
randomized reference generation and large-scale training work; the validated
gate in this revision intentionally uses one environment and one seed.

## Current boundary

The live OVRTX adapter is intentionally task-local while the migration is being
validated. It mirrors visible Newton collision geometry into a render-only,
natively cloned Isaac Lab scene and keeps RGB policy tensors on CUDA. A later
cleanup may promote this adapter to the common camera interface after the
trained-policy result and video gate pass.
