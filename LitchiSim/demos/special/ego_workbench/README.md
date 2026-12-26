# Ego Workbench

This shared toolkit prepares clips, runs tool-level practice and compares
recordings. Each physical task has one public demo. For E222 use
[Garment Folding](../garment_folding/README.md#long-sleeves-with-direct-hand-contact).

Tool-level manipulation from short video references. Each task models one contact or
material process using a fixed workcell and a batch of independent CUDA worlds. A
policy controls the tools at 30 Hz. The video is only used when preparing a recipe.
The physics, feedback controller and success tests run without access to the clip.

## Ego and simulation comparisons

[The comparison runner](comparison.py) selects the full robot demos by clip ID.
It dispatches to their simulation and USD export modules. No input video is
needed to simulate. Run from the checkout with the assets for the selected
demo and one visible CUDA device. Set `RUN` to an absolute output path.

```bash
module=demos.special.ego_workbench.comparison
python -m "$module" list
python -m "$module" record E617 "$RUN/tv" --ego
python -m "$module" render E617 "$RUN/tv" --output "$RUN/tv-film" \
  --width 960 --samples 24 --device cuda:0 --ovrtx-python "$OVRTX_PYTHON"
```

The `render` command uses the demo's own lighting, material definitions and
4:3 camera. It reads an existing recording and writes a new directory,
printing the path to the MP4. The recording keeps its native frame order
and timing. No look layer or source video is required. Pass `--ego` when
recording to select the rolling sequence for E486. Other IDs already
select their filmed controller. G006 uses its existing `hands` view.
For E222 use the measured recording to replay a specific cloth trajectory.

To supply a separate USD appearance layer for the same recording, use the
default native export names in the table below.

```bash
python -m "$module" export E617 "$RUN/tv"
python -m "$module" compose E617 --source "$RUN/tv/television.usdc" \
  --looks "$LOOKS" --output "$RUN/tv/comparison.usda"
```

| ID | Task | Native USD |
| --- | --- | --- |
| E222 | [Long-sleeve folding and carry](../garment_folding/README.md#long-sleeves-with-direct-hand-contact) | hands.usdc |
| E617 | [Direct two-hand TV service](../../industrial/tv_service/README.md#direct-two-hand-service) | television.usdc |
| R002 | [Bulb installation](../../household/bulb_installation/README.md) | detail.usdc |
| R005 | [Ice scooping](../../food/ice_scooping/README.md) | detail.usdc |
| N0771 | [Cake piping](../../food/cake_piping/README.md) | detail.usdc |
| E482 | [Lime peeling](../../food/lime_peeling/README.md) | hands.usdc |
| N0644 | [Ingredient rinsing](../../food/ingredient_rinsing/README.md) | detail.usdc |
| N0179 | [Stamp transfer](../../household/stamp_transfer/README.md) | hands.usdc |
| E486 | [Dough shaping with hands](../../food/dough_shaping/README.md) | detail.usdc |
| E144 | [Carton Knot](../../industrial/carton_knot/README.md) · Tie a round cord and lift the cardboard stack | service.usdc |
| N0546 | [Cut and transfer meat](../../food/meat_transfer/README.md) | hands.usdc |
| G006 | [Sand raking](../../household/sand_raking/README.md) | hands.usdc |

For E144, `litchisim run ego-workbench --task E144` delegates to
`litchisim run carton-knot`. Both use the 25 Hz two-arm task and its
[16-action policy interface](../../industrial/carton_knot/README.md#policy-interface).
The former five-action tension proxy and its checkpoints are incompatible
with this controller. E144 is excluded from the 30 Hz proxy training list.

To replay a supplied recording, copy its directory to a fresh working
location and start with `export`. The direct variants use Sharpa Wave assets
registered under `garment-folding` and `tv-service`. See their task guides for
the motion controls and physical limits.

The optional `compose` step accepts a separate directory containing
`<ID>/look.usda` and its dependencies. Use a matching 25 Hz native recording.
The look supplies the camera, lighting, scenery and materials. Some textures
are derived from reference frames and stay with the external inputs. Keep the
relative paths between the entry layer, recording and looks intact. To render
the native timeline add `--render "$RUN/film" --ovrtx-python "$OVRTX_PYTHON"`.
Action-aligned comparison edits can retime or skip frames and are unsuitable
for estimating physical timing.

## Run a scene

Use the project's Python environment from the `LitchiSim/` directory. Set `RUN` to a
fresh, absolute directory under the ignored Harness output tree. Each recording
and training command creates a new directory. Use the separate OVRTX interpreter
for presentation.

```bash
export PYTHONPATH="$PWD:$PWD/src"
mod=demos.special.ego_workbench
python -m demos.special.ego_workbench.run --task R005 --device cuda:0 --num-envs 4096
python -m demos.special.ego_workbench.run --task R005 --record "$RUN/rollout" \
  --render --ovrtx-python "$OVRTX_PYTHON" --fps 15
python -m litchisim.cli.main rl smoke --registration-module "$mod.registration" \
  --task Ego-R005 --device cuda:0 --num-envs 64 --policy random --steps 180
```

Use `python -m demos.special.ego_workbench.run --out DIR --task R005` to
record and render in one pass. Older scripts using `litchisim run ego-workbench`
or `litchisim demo render ego-workbench` still invoke this toolkit. With
`--out` and no task or recipe, the tool selects E222.
The renderer uses `OVRTX_PYTHON` when set.

The runner scores the first terminal event per world. It records the initial
state through the terminal frame of lane zero as `states.npz` and writes
`episode.json`. Playback at 15 fps shows each control tick at half speed.
Use `--no-graph` to compare the same GPU equations in eager mode. The CLI smoke
command exercises the existing RL managers, which also collect host telemetry.
Use the direct vector interface for GPU training or timing.

## Start with a new video

For a new robot environment, use the [Ego scene setup guide](../../MANIPULATION.md#build-the-scene-from-ego-video)
to choose the hand, workcell layout and camera before binding a mechanism.
You can inspect any local clip without a task ID. The `--task` option selects
one of the tool-level mechanisms in this directory.

1. Run the local indexer on a short segment. Inspect the twelve sampled frames
   in `contact.jpg` and the time range and SHA-256 digest in `recipe.json`.
2. Identify the manipulated object, the actuator and the measurable outcome.
   Choose a compatible task below. Supply measured parameters only when known.
   The indexer does not infer metric dimensions, material constants or a robot
   trajectory from image pixels.
3. Check an idle rollout, an impossible action and a successful feedback rollout
   before training. Review contact and release with the recording alongside the
   reference. Preserve the source, annotations and checkpoints outside Git.

From the `LitchiSim/` directory, set `CLIP` to the local video path and `RUN` to a
fresh output directory outside tracked source. Inspect a segment with OpenCV
before selecting a task.

```bash
export PYTHONPATH="$PWD:$PWD/src"
mod=demos.special.ego_workbench
python -m "$mod.from_video" "$CLIP" --start 0 --seconds 6 --output "$RUN/inspect"
```

For a dough rolling clip, the following example binds E486 and runs the
simulation. Replace the example measurements with values for the scene.

```bash
python -m "$mod.from_video" "$CLIP" --start 0 --seconds 6 --output "$RUN/rolling" \
  --task E486 --param radius_m=0.067 --param thickness_m=0.028
python -m demos.special.ego_workbench.run --recipe "$RUN/rolling/recipe.json" \
  --num-envs 512 --record "$RUN/check"
```

The indexer uses OpenCV to decode local video. For batches, pass a JSON array
with one object per trimmed clip containing `id`, relative `preview`, `sha256`
and optional `params`. Duplicate clips can support different task goals.
The default seed is derived from the clip hash. Use `--seed` for paired tests.
The recipe binds the selected mechanism, its physical overrides and the
randomization spread. [parameters.py](parameters.py) lists supported quantities
and ranges. A specified value is fixed across worlds. The other reset channels
are sampled independently, with `--spread 0` giving their midpoint and
`--spread 1` the full modeled interval. The ranges are modeling assumptions.

### Camera calibration and motion

The clip indexer reads RGB. For clips with [EgoDex](https://github.com/apple-aiml-research/ml-egodex)
metadata, use `h5py` offline to inspect `camera/intrinsic` and
`transforms/camera` in the matching HDF5 file. Verify the clip identity,
frame mapping, transform direction, axes and distance units. Keep the
source camera, the fitted scene camera and any presentation crop distinct.

Apply the same image transform to measurements and intrinsics. For a crop
at pixel offset `(x0, y0)` followed by resizing, use the original calibration
matrix `K` and the following pixel-coordinate convention.

```python
import numpy as np


def crop_intrinsics(K, crop, output_size):
    x0, y0, width, height = crop
    sx, sy = output_size[0] / width, output_size[1] / height
    image_map = np.array([[sx, 0, -sx * x0], [0, sy, -sy * y0], [0, 0, 1]])
    return image_map @ K
```

For example, a principal point of `(960, 540)` with crop
`(676, 168, 1168, 876)` and output `(960, 720)` maps to about `(233, 306)`.
Preserve that offset when fitting the scene. Apply any later padding or
rotation to the pixel coordinates as well.

For camera-to-world matrices acting on column vectors, the motion relative
to a reference frame is `inv(T_ref) @ T_t`. Convert the camera basis and
units consistently before composing it with the fitted reference pose.
Use source timestamps to interpolate translation and SciPy `Slerp` for
rotation. Restart at shot cuts. Check the projected motion of fixed points
on the work plane. Keep any framing adjustments separate from the measured
poses. If poses are missing, start with a fixed fit and add motion only
when the landmarks support it.

## Tasks

Coordinates are in metres with Z up. Action channels are normalized to [-1, 1].
XYZ commands are bounded motion inputs. Feed is positive into the workpiece.
The last observation channel is elapsed episode fraction. Observations include
physical state and randomized parameters, so a trained policy requires access
to the corresponding signals.

| ID | Task | Actions in order | Completion criterion |
| --- | --- | --- | --- |
| E222 | Fold shirt | left XYZ, right XYZ, jaw | Release both edges and hold a flat aligned panel for six ticks |
| E482 | Slice citrus | feed X, draw Y, vertical Z | Three separated rounds near 8.5 mm, stable and blade clear |
| E486 | Roll dough | roller Y, downward press | Uniform permanent thickness near 68% and roll raised |
| E617 | Service TV back | probe XY and feed, driver XY and feed, motor | Measure the test point, loosen the fastener, stop and withdraw both tools |
| R002 | Fit bulb | XY, feed, twist | Seat the thread, establish conduction and let rotation settle |
| E607 | Unlock padlock | XY, feed, twist | Align the five pins, turn the cam and let the shackle open |
| R005 | Scoop ice | XYZ, pitch | At least four of six pieces settled in the cup for six ticks |
| E651 | Thin citrus slices | feed X, draw Y, vertical Z | Five stable rounds near 4.2 mm and blade clear |
| N0676 | Unpack yarn | XYZ, jaw | Both balls clear the rim and settle unheld at their respective targets |
| N0644 | Rinse ingredients | nozzle XY, valve | All four residues below threshold, then stop the jet |
| N0771 | Pipe frosting | radial motion, table speed, squeeze | Even coverage with low waste and the nozzle and table stopped |
| N0546 | Slice and transfer meat | feed X, draw Y, vertical Z | Three strips near 15 mm, settled in the basin with the blade clear |

### Model scope

- [Cutting](cut.py) reuses shared impedance and cohesive failure functions.
  The blade has fixed attitude and cuts restrained stock through 16 ligaments.
  A conservative planar contact envelope allows citrus to pitch and meat to
  slide and fall. Tilted detailed meshes can show small gaps. Detached pieces
  cannot be arbitrarily recut.
- [Fabric and yarn](fabric.py) reuse impedance and the batched edge strain
  limiter. The aligned shirt has a constrained crease and an 81-node moving
  panel. The tote has four sprung walls and two finite-mass balls.
  Yarn unwinding and free bag folding are outside these models.
- [Mechanical fixtures](mechanics.py) use shared impedance, compliant stops,
  friction, axial guides and coupled rotation. Lamp response and meter readings
  are reduced electrical models. Cables are visual geometry.
- [Kitchen processes](kitchen.py) use constant-volume plane-strain dough strips,
  a jet footprint with soluble surface mass and a drained mixing tank, and a
  pressure-lag dispenser with 64 rotating deposition cells. The models omit
  detailed free-surface dynamics and full three-dimensional material flow.
- [Ice](ice.py) uses equal spheres with gravity, contact impulses and friction
  against the moving scoop, tray and cup. It neglects angular inertia and melting.

All tasks use tool or gripper proxies. No articulated arm, human hand, image policy
or real-world transfer claim is implicit in these demonstrations.

## Solver scope

The folding task reuses the shared edge strain projection. Its
[cloth update](fabric.py) also predicts motion, relaxes the grid and corrects
velocities. Treat the full update as a candidate until grid layout and gripping can
vary independently. Check sag and recovery on a free patch with prescribed supports.

## Training and integration

```bash
python -m "$mod.train" --task E617 --num-envs 256 --dagger 5 --updates 4 --output "$RUN/training"
python -m demos.special.ego_workbench.run --task E617 --num-envs 4096 \
  --seed 1234 --policy "$RUN/training/policy.pt" --record "$RUN/evaluation"
```

The compact trainer uses feedback demonstrations and dataset aggregation followed
by clipped PPO with a fixed exploration scale and time-limit bootstrapping.
Set `--dagger 0` for PPO without demonstrations. Evaluation reloads the weights
and only calls the actor. The checkpoint contains network weights and observation
normalization, without optimizer state. `training.json` records training losses
and held-out metrics. Report learned-policy success separately from feedback.

```python
from demos.special.ego_workbench.runtime import Env

env = Env("E486", 4096, "cuda:0", seed=17, params={"radius_m": 0.067})
obs = env.reset(seed=42)
for _ in range(env.horizon):
    action = env.expert()  # or policy(obs)
    obs, reward, terminated, truncated, info = env.step(action)
```

The direct vector environment expects CUDA float32 tensors of shape
`[num_envs, action_dim]`. It returns flat observations, progress differences,
action and time costs, and terminal bonuses or penalties. Failure takes precedence
over success. Timeouts are separate. Completed lanes auto-reset on the GPU.
Use `info["final_observation"]` for any time-limit bootstrap. Pass CUDA integer
indices to `reset(env_ids)` for partial resets. Save or restore physical state
via `env.runtime.state_dict()` and `env.runtime.load_state_dict(state)` on the
same task, batch size and parameter distribution.

For a different mechanism, implement a local `Scene(task, num_envs, device)`
with stable tensor storage in `state`, masked `reset(mask, random)`, `step`,
`observe`, `evaluate` and a feedback `expert`. Bind Warp launches to the current
Torch stream. Supply `draw(task, state, geometry)` for offline playback with a
constant object count. Register dimensions and horizon in [config.yaml](config.yaml)
and measured quantities in [parameters.py](parameters.py). Reuse existing
physical mechanisms where applicable. Validate causal controls, conservation or
contact invariants, isolation, transfers, full task outcomes and performance
using the [repository protocol](../../../benchmarks/README.md).
