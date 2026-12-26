# Lime Slicing

Two torque-controlled Franka Panda arms share a prep counter. One uses a fixed-width cradle to steady a lime. The other draws a thin asymmetric knife through it. The default controller makes four draw cuts on the first fruit and six on the second. Both fruits start as continuous material fields. The controller can change its path without rebuilding either fruit.

The default task uses two Wuji Hand 2 mechanisms. Each hand has 20 driven joints and holds a free tool by finger pressure against an open palm rest. Each handle is already seated at reset. The two tools can slip or fall. Contact forces and moments act on the tools and reach the arms through the grasp. Use the `hands` camera for the overview and close views. Select `--wrist` or `Env(dex=False)` to reproduce the original rigid mounting.

## Run and inspect

Use the CUDA environment and the attributed Panda assets from the repository. Set `LITCHI_OUTPUT` to an absolute run directory. Each recording needs a fresh subdirectory.

```bash
litchisim demo assets lime-slicing --verify
litchisim run lime-slicing --record "$LITCHI_OUTPUT/episode"
litchisim run lime-slicing --num-envs 4 --record "$LITCHI_OUTPUT/batch"
litchisim demo render lime-slicing --view detail --out "$LITCHI_OUTPUT/film"
python -m demos.food.lime_slicing.verify "$LITCHI_OUTPUT/episode"
```

Use `detail`, `board` or `wide` for the OVRTX camera and `--ovrtx-python` for a separate renderer interpreter. The following probes each run the real controller over one stroke.

```bash
litchisim run lime-slicing --seconds 2.36 --yaw 27.5 --tilt -9.4 --shift 0.0125 \
  --hold 0.052 --depth 0.00015 --peel 0.009 --record "$LITCHI_OUTPUT/diagonal"
litchisim run lime-slicing --seconds 2.36 --depth 0.027 --record "$LITCHI_OUTPUT/shallow"
litchisim run lime-slicing --seconds 2.36 --disable-cut --record "$LITCHI_OUTPUT/intact"
python -m demos.food.lime_slicing.verify "$LITCHI_OUTPUT/diagonal" --expect single
python -m demos.food.lime_slicing.verify "$LITCHI_OUTPUT/shallow" --expect partial
python -m demos.food.lime_slicing.verify "$LITCHI_OUTPUT/intact" --expect intact
```

| Option | Units | Effect |
| --- | --- | --- |
| `--yaw` | degrees | Rotate the draw about board Z |
| `--tilt` | degrees | Incline the blade about the rotated edge and adjust its path |
| `--shift` | m | Translate the commanded cut in board X |
| `--depth`, `--hold` | m | Minimum edge height and pressing height above the board |
| `--peel` | m | Lateral motion while withdrawing the blade |
| `--toughness` | J/m² | Work to cut unit area of pulp. The rind requires 2.8 times as much |
| `--pitch` | m | Material grid spacing, from 0.0008 to 0.0025. The default is 0.0016 |

The angle controls affect the reference trajectory. Joint limits, interference with the other arm, grip and slip still constrain the achievable cut. A short probe can pass its specific check without completing the ten-cut task.

## Mechanics

- Newton's SolverMuJoCo integrates the URDF chains at 500 Hz with gravity, torque limits and rigid contact. Offline inverse kinematics initializes the reference. The GPU controller observes the remaining stock before each approach and holds that correction during the stroke. Each measured tool pose supplies the two ends of the 182 mm edge.
- Each component transforms the previous and current edge into its moving material coordinates. The shared [moving-stock solver](../../../src/litchisim/engine/backend/custom/moving_stock.py) uses the same CUDA distance kernel as `VoxelSweeps` to measure the swept segment. Only material owned by that component can change. The new indentation is limited to relative travel in the cutting direction. The edge removes material only while advancing into it. The effective kerf width defaults to 1.24 grid cells.
- A one-cell process zone spreads fracture work across the approach. The energy increment is toughness times newly affected volume divided by effective process width. The opposing edge force acts along relative travel and satisfies the discrete work identity. Its moment uses the same contact point on both sides. Blade flanks, board, cradle and other pieces provide compliant normal and frictional contact. With cutting disabled the intact field supports a blunt edge load.
- The tools receive the opposite fruit forces and moments about their centres of mass through `xfrc_applied` before the next joint integration. These signals isolate fruit contact. Gravity and blade-board collisions enter the separate rigid dynamics. The simulator stops a lane on overload, excessive penetration of an intact stock, forbidden rigid contact, or a material fault.
- The shared CUDA `VoxelComponents` tests six-face connectivity. A partial incision stays connected. Detached descendants inherit the parent's velocity field. The GPU updates their centres of mass and inertia from material coordinates. Pulp displaced by the kerf retains its inertial mass through nearby material in the same parent. A fragment can be cut again. No trajectory index, elapsed time or target count triggers a split.
- The fragment model integrates translation, angular momentum and three corotated Kelvin–Voigt normal strains at 2 kHz. Elastic contact permits finite indentation. This reduced model omits full tetrahedral deformation, local tearing away from the edge and fluid loss. Tiny fragments below about 0.35 g and unresolved debris can leave the mass budget. Each fruit has room for ten live components. Exceeding capacity invalidates the lane. Resolution controls the minimum representable ligament, chip and gap.
- The two trimmed stocks start on the board. The fixed cradle, surface properties and material constants approximate a citrus preparation task. They require calibration before comparison with physical force sensors. Only the blade and cradle pads interact directly with the fruit. The board collider is rectangular. Bowls, scale, cups and fittings are visual context.

## Solver scope

The [station](drive.py) uses one moving-stock model for cutting, fracture and
fragment contact. The shared sweep-distance kernel supplies geometry to that
update. Using it alone does not exercise the full `VoxelSweeps` cutting model.

## Batched control

```python
import torch
from demos.food.lime_slicing.env import Env

env = Env(2, device="cuda:0")
obs = env.reset()
action = torch.zeros_like(env.action_space)
action[1, 0] = 0.1
obs, reward, done, timeout, info = env.step(action)
```

For the articulated hands, `env.step(action, grip=closure, fingers=offsets)` also accepts two optional CUDA float32 tensors. Each row of `closure` contains two values from zero (open) to one (preloaded grip). Each row of `offsets` contains 40 per-joint angle corrections in radians, clipped to ±0.35, in left then right hand order. Defaults are closed hands with zero corrections. In `q` and `v` each arm's seven joints are followed by its 20 finger joints. The final two blocks encode the free tools. The four `hand_load` values sum the contact force magnitudes in newtons at the left fingers, right fingers, left palm and right palm. Success requires both grasps to remain loaded during the settling window.

Each CUDA float32 row contains 14 normalized joint velocities in `[-1, 1]`. The servo integrates the reference within joint limits. A call advances 40 ms. Omit the action for the built-in controller. Reset the whole batch before switching modes. Clone live tensors before retaining observations.

- `q`, `v`, `u`, `act`, `p` and `tool` expose joint and tool states. `w` contains two world-frame fruit wrenches at the terminal link centres of mass. Each row contains force in N followed by moment in N·m. `probe` separates edge, bevel and holder loads at the tool sites.
- `phi` is positive inside retained material. `owner` indexes flattened component storage across the batch, with negative IDs for air. `pos`, `rot` (xyzw), `center`, `vel`, `spin`, `strain` and `mass` describe each component. An unused slot has zero mass. `counts` holds eroded cells, components and discarded crumb cells. `work` holds fracture energy, force integrated over relative displacement, and effective cut area.
- Reward uses progress toward usable pieces, approach and load penalties, plus a success bonus. Success requires five and seven separate pieces of at least 3 g, their centres on the board, low linear and angular speeds, both tools clear and legal motion for five consecutive observations. Read `info["success"]` for each lane. A protective stop terminates that lane. The recorder continues through the fixed horizon to allow review.
- Each fruit has one CUDA field shared by its fragments. A surface list tracks exposed samples. Changed fruits pass through a bounded six-face connectivity workspace on the device. Higher resolution still increases the field size and the number of surface samples. Size the batch for available CUDA memory.

## Verification

`episode.json` and `metrics.npz` summarize all lanes. `states.npz` records lane zero. Its 500 Hz `trace` stores three site wrenches followed by the knife and press link wrenches. The 25 Hz geometry comes from the stored fields and actual component transforms. Marching cubes, texture mapping and camera motion run offline.

The independent verifier rebuilds connected components with SciPy, checks ownership and monotonic loss, fits the first cut in material coordinates and reconstructs the pre-integration tool frames. It checks the force and moment transfer, work balance, mass budget and surface bounds. It estimates indentation by sampling mesh vertices against the board and other pieces' fields. The audit allows less than 2.5 mm of compliant indentation and 0.75 mm of blade-board penetration. Recorded frames cannot exclude events between samples. Parallel floating-point contact accumulation can change the final stack.
