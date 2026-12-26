# Tomato modeling integration

The optional `configs/cherry_tomato_pick_deposit.yaml` preset integrates
`orange0131/tomato_pick_sim`, branch `tomato_pick_sim_multiple_yangy`, commit
`8c7497a07fb489141aaeb2b9e454aa4e4110c520`.
The original `configs/cherry_tomato_pick.yaml` keeps its single-fruit press
controller and synchronized episode/v2 recorder in `press_scene.py` and
`press_recording.py`. The deposit preset uses the upstream multirate/v1 schema,
with active target index, per-fruit pose and detached/placed masks. Readers
must inspect the schema before interpreting recorded datasets.

The imported task modules model a dynamic supported bunch, separate selected
fruit bodies, compliant pedicels with irreversible tensile failure, measured
opposing-finger contact gates, continuous `tomato_10` / `tomato_09` harvesting,
and stable placement in a receiving box. Previously harvested fruit stays
physical when the active target changes. The right hand keeps supporting the
same bunch. Placement uses simulator ground truth, not visual perception.
A provisional quasi-static beam material is configured in
`configs/stem_harvesting.yaml`; it is not a measured tissue calibration.

The separation interface is between the green calyx and the red fruit body.
Green calyx geometry stays on the stem side and moves rigidly with the elastic
pedicel tip; after release it stays with the bunch. Each harvested body carries
only its red fruit mesh. The junction uses the authored fruit-surface anchor;
its force law and irreversible tensile-failure gate are shared with this visual
split. With the flexible pedicel disabled, the calyx follows the rigid branch.

The force controller remains active during transport. Target-only opposing
contacts qualify the grasp; total contact force still limits closure and
contributes to the 35 N safety check. Placement requires low velocity and
continuous settling inside the box, including previously deposited fruit.

The sequence is a scripted TCP controller. Multi-fruit mode rejects policy or
joint-demonstration control. This integration does not port OpenPI training,
checkpoints, datasets, batch launchers, or the standalone simulator runtime.
Shared Newton/Warp physics, sensors, recording and the LitchiSim runner remain
owned by this repository. Task modules use the existing categorized demo path.
The runner accepts an optional `should_stop` callback to publish the final
snapshot and end a completed episode before its maximum duration.

## Run and capture

From the `LitchiSim/` directory, with the maintained environment and a compatible GPU:

```bash
uv run --locked litchisim run cherry-tomato-pick-deposit --headless \
  --set recording.output_path=/absolute/run/episode_000001.h5

uv run --locked litchisim run cherry-tomato-pick-deposit --headless \
  --set recording.enabled=false

uv run --locked --group ovrtx --python 3.12 python -m demos.food.cherry_tomato_pick.render_ovrtx \
  --config configs/cherry_tomato_pick_deposit.yaml \
  --out outputs/tomato_deposit/render_001 --capture-only
```

The preset reads its pedicel material parameters from `configs/stem_harvesting.yaml`.
It enables incrementing HDF5 recording when run without the override.
Capture disables RGB-D rasterization and demonstration recording, retaining
camera transforms and task signals. OVRTX exports measured rigid poses and
fixed-topology beam vertices into animated USD; rendering never advances
physics. Tableware and the kitchen are captured from the same scene geometry.
The scene's physical support plane stays collidable when hidden visually.

For a bounded startup preview, add `--duration 0.04 --allow-incomplete` to the
capture command. Its report is explicitly `incomplete` when task verification
fails. Without that flag, failed verification prevents animation export.
Use a fresh output directory for each capture. The locked OVRTX dependency
group uses Python 3.12. Remove `--capture-only` to render in that environment;
`--python /absolute/ovrtx-environment/bin/python` selects a separate renderer. Rendering uses OVRTX spatial denoising by default. Pass `--oidn-library`
to select Open Image Denoise instead.

A complete task requires every selected fruit to detach, be placed and remain
settled inside the selected box, with support retained and safety/IK checks
passing. After detaching a later fruit, the controller finishes its axial
retreat before starting box transport while keeping contact-controlled grip.

Use a fresh output directory for the first recording command to reproduce
seed 42 and its sampled box 0. Expect a terminal `harvest_count` of 2 and an
`accepted` HDF5 quality report. Later episode numbers use different seeds
and must pass the same per-episode checks.

## Attribution

The private source is a standalone extraction of LitchiSim (base revision
`2d75161980a4f2ab6bf9e30dd746aef7046a3d6d` plus subsequent task changes).
This integration imports its task Python modules and deposit/material/reset
configuration. Paths are adapted to `demos/food/cherry_tomato_pick`; the local
OVRTX adapter additionally exports beam deformation and sequence completion.
The source revision and upstream file hashes are retained in
[`upstream-source.json`](upstream-source.json). Kinematic helpers were extracted
upstream from LitchiSim's lemon demo helpers.

No new tomato or robot assets are copied by this integration. Existing purchased
tomato assets and Wuji/Franka licenses and provenance remain in their original
locations. The source has no root license; no redistribution license is inferred
or added by this local integration. See upstream `provenance/README.md` and
`data/runtime/cherry_tomato_pick/ASSET_PROVENANCE.md` for its attribution and
asset permission boundaries.
