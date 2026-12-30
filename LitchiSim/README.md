<h1 align="center">
  <a href="demos/food/lychee/README.md">
    <picture>
      <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="gallery/compact-dark.webp">
      <source media="(max-width: 640px)" srcset="gallery/compact.webp">
      <source media="(prefers-color-scheme: dark)" srcset="gallery/cover-dark.webp">
      <img src="gallery/cover.webp" width="100%" alt="LitchiSim — Physics for robotic manipulation. A red lychee at 1.50, 1.71 and 1.92 seconds. The rind splits and peels away from the pale flesh.">
    </picture>
  </a>
</h1>

<p align="center">
  <a href="gallery/README.md"><strong>Gallery</strong></a> &nbsp;·&nbsp;
  <a href="#getting-started">Quickstart</a> &nbsp;·&nbsp;
  <a href="#repository-guide">Docs</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

**LitchiSim** is an open-source robotics simulator built on Newton and Warp. Study contact, deformation and flow in everyday tasks,
from [peeling a lychee](demos/food/lychee/README.md) to [lifting a sheet of paper](#run-your-first-scene).

## Demos

<!-- BEGIN FEATURED DEMOS -->
<table>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="media/demos/pick-up-a-sheet-of-paper.mp4"><img width="448" src="media/demos/pick-up-a-sheet-of-paper.gif" alt="Two fingertips slide the sheet to the desk edge. The thumb and index finger pinch the overhang and lift the paper clear."></a><br>
      <strong><a href="demos/household/pick_up_a_sheet_of_paper/README.md">Pick up a sheet of paper</a></strong><br>
      <sub>Household</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="media/demos/lime-slicing.mp4"><img width="448" src="media/demos/lime-slicing.gif" alt="One arm supports a lime while the other draws a knife through it. The second lime is cut into thinner rounds."></a><br>
      <strong><a href="demos/food/lime_slicing/README.md">Lime Slicing</a></strong><br>
      <sub>Food service</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%" valign="top">
      <a href="media/demos/two-handed-padlock.mp4"><img width="448" src="media/demos/two-handed-padlock.gif" alt="One hand holds a loose padlock while the other guides a key into the cylinder, turns it and opens the shackle."></a><br>
      <strong><a href="demos/industrial/padlock/README.md">Two-handed padlock</a></strong><br>
      <sub>Industrial</sub>
    </td>
    <td align="center" width="50%" valign="top">
      <a href="media/demos/cake-piping.mp4"><img width="448" src="media/demos/cake-piping.gif" alt="One hand squeezes a piping bag as the other nudges the turntable. The cake coasts between pushes."></a><br>
      <strong><a href="demos/food/cake_piping/README.md">Cake piping</a></strong><br>
      <sub>Food service</sub>
    </td>
  </tr>
</table>
<!-- END FEATURED DEMOS -->

<p align="center">
  <strong><a href="gallery/README.md">Explore films →</a></strong>
  &nbsp; &nbsp; <a href="demos/README.md">Browse CLI commands →</a>
</p>

The gallery and CLI index follow the same order. Open `gallery/index.html` locally to slow down a film or copy its run command.

## Getting started

Linux is the primary platform. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Git LFS](https://git-lfs.com/). Most simulations need an NVIDIA GPU and a compatible driver.
The repository pins Python 3.11 for simulation. You can browse the [gallery](gallery/README.md) without a GPU.

```bash
git lfs install
git clone https://github.com/Litchi-AI/LitchiCore.git
cd LitchiCore/LitchiSim
uv sync --locked
```

### Run your first scene

Start with [paper pickup](demos/household/pick_up_a_sheet_of_paper/README.md) on an NVIDIA GPU with CUDA.
The hand slides a sheet to the desk edge, measures the overhang and adjusts its pinch.
Fetch the [scene assets](data/README.md) and run a short check. The first run compiles GPU kernels and builds collision geometry.

```bash
uv run --locked litchisim demo assets pick-up-a-sheet-of-paper --fetch
uv run --locked litchisim run pick-up-a-sheet-of-paper --headless --duration 0.1
```

Run the full lift to check that the lowest point of the sheet clears the desk by at least 2 cm.

```bash
uv run --locked litchisim run pick-up-a-sheet-of-paper --headless
```

The run saves `record.npz` and `simulation.json` under `outputs/pick_up_a_sheet_of_paper/latest/`.
Check `lowest_end_m` for the final clearance. To watch the motion in Rerun, replace `--headless`
with `--frontend rerun --live --set render.view_up=z`.

### Train a CUDA policy

`litchisim run` and `litchisim demo render` keep each demo's native physics
and resolution. Select a policy task explicitly to use a training profile.
CUDA support alone does not change the model or select a coarser mesh.

The [batched policy tasks](src/litchisim/tasks/physical_batches.py) use the
existing headless RL environment and RSL-RL runner. Run from this source tree
with the scene assets and the `rl` extra. For example, to test a short rollout
and two PPO updates on a single GPU, set an output directory and run

```bash
export RUN_DIR=/path/to/run
uv run --locked --extra rl python -m benchmarks.check_policy_batch ShovelSnow --num-envs 64 --steps 0
uv run --locked --extra rl litchisim rl train \
  --registration-module litchisim.tasks.physical_batches \
  --task LitchiSim-ShovelSnow-v0 --device cuda:0 --num-envs 64 \
  --num-steps-per-env 32 --max-iterations 2 --log-root "$RUN_DIR"
```

A complete rollout of the reference controls checks the environment.
To evaluate learned actions, pass `--checkpoint /path/to/model_final.pt`
to the benchmark. The [policy checks](benchmarks/README.md#batched-policy-checks)
explain the action modes, reset behavior and interpretation of results.
Each demo documents the resolution and physical limits of its training profile.

### Render a demo

Render the paper pickup from the full recording above. OVRTX needs an RTX-capable NVIDIA GPU
and a separate Python 3.12 environment. Choose a fresh output directory for each render.

```bash
(
  export UV_PROJECT_ENVIRONMENT=.venv-ovrtx
  uv sync --locked --group ovrtx --python 3.12
  uv run --locked --group ovrtx --python 3.12 litchisim demo render pick-up-a-sheet-of-paper \
    --record outputs/pick_up_a_sheet_of_paper/latest --out outputs/paper/look_001
)
```

Open `outputs/paper/look_001/pick-up-a-sheet-of-paper.mp4` to watch the result.
See the [task guide](demos/household/pick_up_a_sheet_of_paper/README.md#reproduce) for camera and frame options.

## Repository guide

Combine rigid contact, elastic rods, VBD cloth, MPM materials and Warp SPH fluids with scripted control
or trajectory playback. Inspect motion in Rerun, Newton or Genesis, record a headless run or export point clouds.

| I want to… | Start here |
| --- | --- |
| Explore physical interactions | [`litchisim solver search`](src/litchisim/engine/backend/custom/README.md#find-existing-mechanisms) · [Solver identity and reuse](src/litchisim/engine/backend/custom/README.md#solver-identity-and-reuse) · [Physics backends](src/litchisim/engine/backend/) |
| Build a task | [Scene design](demos/MANIPULATION.md) · [Runner](src/litchisim/engine/runner.py) · [Sensor contracts](src/litchisim/sensor/README.md) |
| Record and replay a run | [Architecture](ARCHITECTURE.md) · [Frontends](src/litchisim/engine/frontend/) · [Rendering](src/litchisim/render/) |
| Work with learning environments | [RL runtime](src/litchisim/rl/) · [ManiSkill](src/litchisim/external/maniskill/README.md) · [RoboTwin](src/litchisim/external/robotwin/README.md) |
| Measure solver throughput | [Benchmark protocol](benchmarks/README.md) |

## Contributing

A reproducible bug report, a clearer task guide or a new physical interaction all help.
[Start with the contributor guide](CONTRIBUTING.md) for a first change, review expectations and examples.

## License

LitchiSim's original code, documentation and artwork are licensed under the
[Apache License, Version 2.0](LICENSE).

Third-party code, models, textures and external datasets retain their respective
terms. See the [asset licensing notes](data/README.md#licensing)
and the notices distributed with each component.
