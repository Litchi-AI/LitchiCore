# Lime Peeling

Two torque-controlled Franka Panda arms use Wuji Hand 2 hands at a prep counter. The knife makes a shallow vertical draw down one side of an upright lime. Three fingertips press the trimmed upper pole, turn the fruit by friction and lift to reset the wrist. Successive draws pare the green skin away in separate strips. A second trimmed fruit stays beside the work area.

## Run

Use a CUDA device with the Panda and Wuji assets and a fresh recording directory.

```bash
litchisim run lime-peeling --record "$LITCHI_OUTPUT/peel"
python -m demos.food.lime_peeling.verify "$LITCHI_OUTPUT/peel"
litchisim run lime-peeling --view hands --out "$LITCHI_OUTPUT/close"
litchisim run lime-peeling --view ego --width 960 --height 720 --out "$LITCHI_OUTPUT/overhead"
litchisim run lime-peeling --num-envs 64
```

Render the full episode at the native 25 fps with the default `hands` camera. Use a fresh directory. This command simulates a new episode and renders `hands/demo.mp4` inside it.

```bash
litchisim demo render lime-peeling --out "$LITCHI_OUTPUT/film" --width 1920 --height 1080
```

To replay the saved `--record` states with the same renderer, run this from the repository root. The cut surfaces, blade and fingers follow the recorded samples. The prep counter, ceramic juicer, lights and procedural maps are render-only.

```bash
python - <<'PYTHON'
import os
from pathlib import Path
import numpy as np
from demos.food.lime_peeling.visual import shoot

root = Path(os.environ["LITCHI_OUTPUT"])
with np.load(root / "peel" / "states.npz") as archive:
    shoot(dict(archive), root / "replay", python=os.getenv("OVRTX_PYTHON"),
          width=1920, height=1080)
PYTHON
```

For a 64-sample replay, add `spp=64, frames=indices, segment=(first, last)` to the call above. Set `indices` to the full list of recording indices and use inclusive, zero-based positions in that list for each range. Start with a fresh output directory and reuse it with the same recording, list, view and resolution to share the stage and maps. OVRTX 0.4 can fail to converge during the nearly stationary tail. If this happens, restart the renderer at the first missing frame with a shorter range, keeping the same sampling settings.

The `ego` camera uses the board rim, handle slot and centres of the two fruit as landmarks for the 4:3 view. The spare starts at the front left. The knife and wrist are angled 14 degrees in the board plane. Between draws the press target advances 9 mm to the right and 2.5 mm toward the front edge. The controller corrects the wrist targets using the observed slip relative to that path. The fruit moves under fingertip, blade and board contact. All views retain the same seven draws.

The `board` camera is near overhead. Use `hands` to see the peels come off, `detail` for a low angle or `wide` for both arms. The separate [Lime Slicing](../lime_slicing/README.md) task still cuts two fruits into rounds.

| Control | Units | Meaning |
| --- | --- | --- |
| `--turn` | degrees | Wrist excursion during each loaded regrasp. Slip reduces the rotation of the actual fruit. |
| `--radius` | m | Blade offset from the estimated centre. A smaller offset removes more pulp. |
| `--hold` | m | Unloaded fingertip reference height. Increase to reduce the press. |
| `--depth` | m | Edge height at the bottom of the draw. |
| `--toughness` | J/m² | Base fracture work. The outer 2.6 mm layer needs 2.8 times this work. |
| `--pitch` | m | Material spacing. Changing resolution affects thin cuts and contact. |

Check the role of each contact with `--turn 0`, `--hold 0.057`, `--depth 0.065` or `--disable-cut`. Each condition should prevent completion. The last leaves blunt edge pressure and overload protection active.

## Mechanics

The episode starts with a loose knife seated in the left robot hand, a loose upright lime with both ends trimmed and the right fingers above the board. Only the knife has a tool handle. The index, middle and ring fingers bear directly on the top face. Their 19 mm distal capsules tilt toward the loaded side of each pad, with the same axes for rigid and fruit contacts. The stiffer fruit setting and higher wrist target reduce local indentation. The compliance model does not resolve a separate dimple under each fingertip. Their actual contact forces transmit the turning moment. The reference lifts the fingers between turns and varies the direction of the knife withdrawal to distribute the offcuts. Its horizontal correction observes the remaining stock during approach. There is no external fruit drive or grasp constraint.

The workcell reuses the [citrus station](../lime_slicing/drive.py), [moving-stock solver](../../../src/litchisim/engine/backend/custom/moving_stock.py), articulated hand controller and blade feedback. Newton's SolverMuJoCo integrates joints, motors and the free knife at 500 Hz. The swept blade in each moving component's material frame determines where the field opens and the fracture work charges the knife. Six-neighbour connectivity decides when a peel separates. Surface contacts and fragment dynamics use eight substeps per rigid tick. The blade flanks, board, detached strips and all five distal finger capsules interact with the stock. Each finger receives the opposite force and moment about its own centre of mass. Contact between thick peels includes normal damping and a rolling moment limited by pressure over a 3.0 mm lever. Equal and opposite moments resist relative spin.

Both stocks start as continuous ellipsoidal fields with flat poles. Measurements use an outer 1.6 mm band for the green layer and a 23 × 23 × 31 mm ellipsoid of principal radii for the protected core. The fruit model tracks rigid motion and three compliant normal modes per fragment. Cuts displace material into neighbours, so resolved peel ownership and the inertial mass budget are separate measurements. Tiny fragments below about 0.35 g can leave the budget. Each stock has ten component slots. This approximation omits bending of the strips, juice flow, local tearing away from the blade and fruit contact with proximal finger links. Geometry, friction and tissue parameters are estimates. The fruit sections and skin pores use procedural surface maps.

## Solver scope

The [environment](env.py) uses the same moving-stock prediction for cutting,
fracture and fragment contact as the slicing task. Shallow blade passes and
fingertip placement change the loading. Peel separation follows from that same
update.

## Policy interface

```python
from demos.food.lime_peeling.env import Env

env = Env(8, device="cuda:0")
obs = env.reset()
for _ in range(env.horizon):
    obs, reward, terminated, truncated, info = env.step()
```

Omit the action for the reference controller. Pass a CUDA float32 tensor with shape `(N, 14)` for two blocks of normalized joint velocities in knife then pressing arm order. Optional `grip` and `fingers` have shapes `(N, 2)` and `(N, 40)` for closure fractions and finger offsets in radians. The reference pressing posture uses closure one. Mask completed lanes, clone live observations before retaining them and reset the full batch at episode boundaries. Observations arrive every 40 ms.

- `q`, `v`, `u` and `act` hold the robot and free-knife states, applied controls and arm references. `tool` and `p` report the knife and press frames. `w` reports direct material wrenches on the knife and press base. The press base receives no direct material load. `finger_wrench` contains the five actual distal loads and `fingertips` their summed sample magnitudes in N. `probe` separates edge, flank and combined fingertip loads at the task frames. Moments are in N·m.
- `phi`, `owner`, `mass`, `pos`, `rot`, `vel`, `spin`, `strain`, `center`, `counts` and `work` follow the slicing task. `angles` stores current yaw and accumulated signed yaw in radians under at least two loaded fingertips.
- Reward uses changes in removed and recovered skin, protected core, loaded rotation, force and legality, with a bonus on success. Success requires at least 95% green layer removal, 76% recovered on separate pieces, 97% core retention, six offcuts of at least 3 g each and 4.7 radians of loaded rotation. The spare fruit must remain uncut. Both tools must clear the fruit with the knife still grasped. All pieces must settle on the board below 25 mm/s and 1 rad/s for five observations. A protective stop also terminates the lane.

The offline verifier checks every recorded frame of lane zero. It rebuilds connectivity, compares measured tip and blade reactions with contact loads, checks mass, work and surface clearances, and tests the seven ordered splits and the fruit rotation between cuts. Use it with the default full episode. Sampling at 25 Hz can miss contacts between recorded frames. The CUDA guards run at the servo rate.
