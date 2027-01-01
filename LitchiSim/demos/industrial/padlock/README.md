# Two-handed padlock

Two Franka Panda arms with Wuji Hand 2 hands open a loose red padlock. The right thumb, index and middle fingers lift the case while the left thumb and index finger pinch a separate key by its bow. The key enters the **bottom face opposite the shackle**. Turning it retracts the bolt. The shackle springs open and the hand returns the plug before withdrawing the key.

The case is 50 mm wide, 42 mm high and 26 mm deep, excluding the shackle. The hands present it on its side so the shackle points left in the comparison view. The motion and proportions are based on the red padlock in EgoDex `test/lock_unlock_key/11.mp4`. These dimensions are visual estimates. The demo runs without the reference footage.

## Run and inspect

Use an indexed CUDA device, the Panda and Wuji runtime assets and fresh output paths. The recording stores the first world's trajectory at 25 Hz and aggregate counters for the batch. Its throughput figure counts 1 ms world steps after the first 40-tick control interval and excludes rendering.

```bash
litchisim run padlock --num-envs 16 --record "$LITCHI_OUTPUT/lock"
python -m demos.industrial.padlock.verify "$LITCHI_OUTPUT/lock"
litchisim run padlock --view follow --out "$LITCHI_OUTPUT/follow"
litchisim run padlock --view ego --out "$LITCHI_OUTPUT/hands"
litchisim run padlock --view grip --out "$LITCHI_OUTPUT/thumb"
litchisim run padlock --view key --out "$LITCHI_OUTPUT/pins"
litchisim run padlock --view key --wrong-key --out "$LITCHI_OUTPUT/third-cut"
litchisim run padlock --view mechanism --out "$LITCHI_OUTPUT/cutaway"
```

The OVRTX `follow` view moves from the keyway to the shackle during the turn. The fixed `ego` view keeps both hands in frame and preserves their relative scale. The `grip` view reveals the opposing thumb. The default `service` view faces the keyway while the key enters, then moves round to the open side before the shackle springs. Use `wide` for both arms. The `key` and `mechanism` sections follow the moving case. The five pin stacks run from the shoulder at the left to the tip at the right. Watch the split between each silver key pin and its copper driver as the blade advances. The sections use recorded poses and pin displacements. The sections are schematic and the coils illustrate spring compression.

The scene is a hardware workbench. Only the `key` section leaves it out. The `mechanism` section keeps the bench but hides the arms and uses neutral studio light. The bench, wall and tools are visual only and take no part in the simulation. Material maps are generated from fixed seeds during export, which adds one to two minutes. They are saved in `<view>_maps/` beside the USD stage and referenced by relative path, so move the output folder as a whole.

## Physics and scope

The case and key each have an independent free joint. At reset the fingers surround the objects and the tip is about 100 mm outside the keyway. Both grasps depend on normal forces and friction. Opening either hand lets its object drop. The 8.4 s episode covers the lift, alignment, insertion, turn and withdrawal. Table pickup and relocking are outside its scope.

The reference uses offline inverse kinematics and bounded motor efforts for 54 robot joints. At 1 kHz, feedback from lateral tip error and seating load adjusts the left arm targets. The controller has access to the simulated object poses. Newton's SolverMuJoCo integrates the robots, free objects and passive mechanism on CUDA. Four walls transmit torque to the plug through blade contact. The eccentric pushes the bolt away from the shackle tooth and the spring raises the shackle.

A shared piecewise-linear cut profile drives both the blade mesh and five quasi-static spring followers. At the keyway, the solver projects the tip into the moving plug frame and applies equal and opposite axial loads to the key and case at the tip. A mismatch above 0.125 mm resists positive plug rotation after a small amount of play. The shackle slides on a single axis relative to the case. The 24 mm stroke leaves about 13 mm of clearance under the short leg. Dimensions, spring rates, friction and preload are modeled estimates. Finger contacts use fitted rounded patches and same-hand collisions are filtered.

The offline verifier checks free joints, actuator assignments, contact pairs, separation between digits, fingertip mesh offsets, pin displacement and the order of the load-bearing stages. It checks that the bore is centered on the bottom face, its axis follows the lift axis and the case center rises at least 45 mm by seating. It also requires opposed contact at every recorded frame and a cleared keyway at the end. Events shorter than a video frame may appear only in the 1 kHz counters. Use the verifier on a successful demonstration. A failed trial should raise an error.

## Solver scope

The [pin load calculation](mortise.py) is a candidate tied to the lock and key
coordinate layout. Isolate the key profile, misalignment and spring properties, then
compare predicted resistance and torque across profiles.

## Batched control

```python
from demos.industrial.padlock.env import Env

env = Env(num_envs=8, device="cuda:0")
obs = env.reset()
for _ in range(env.horizon):
    obs, reward, terminated, truncated, info = env.step()
```

Call `step(action, fingers=offsets)` for policy control. Actions are float32 CUDA tensors of shape `(N, 16)`. The first 14 entries are normalized joint velocities in left then right arm order. Entries 14 and 15 are hand closure fractions. Optional `(N, 40)` finger offsets in radians are clipped to ±0.35 and then to joint limits. Omitting the action selects the reference, which also accepts finger corrections. Supplying actions bypasses the reference alignment and load feedback.

The reward measures changes in progress with a bonus at five consecutive settled observations. Success requires all eight physical events, legal motions, both grasps, over 10 mm of shackle clearance and a key withdrawn more than 60 mm from the seated position. Mask finished worlds and reset the whole batch at the episode boundary. Observations are borrowed device views. Clone any values kept across steps.

| Observation | Meaning in the handheld task |
| --- | --- |
| `q`, `v` | 71 positions and 69 velocities. Two blocks of seven arm and twenty finger coordinates, then the free case, plug angle, bolt retraction, shackle lift and free key. Each free body uses seven positions with scalar-first quaternion and six velocities. |
| `target`, `grip`, `u`, `reaction` | Arm position and velocity references, closure fractions, actuator commands and generalized constraint forces. |
| `load` | Contact magnitudes in N for unexpected pairs, thumb/key, index/key, key/lock, thumb/case, opposing fingers/case, cam/bolt and bolt/tooth. The last three channels are reserved for the bench and read zero here. |
| `pins`, `cut_error` | Five follower lifts from tip to shoulder and extra depth of the third cut in metres. Pin samples correspond to the start of the last 1 ms solve. |
| `feedback` | Maximum pin mismatch in m, axial force in N and rotational stop torque in N·m. |
| `through` | Tip X error, signed insertion relative to the seat, tip Z error and key roll in the plug frame, followed by clearance of the shackle toe and world height of the case origin. Distances are in metres and angles in radians. |
| `events` | Eight flags for initial grasps, insertion, seating, loaded cam, opening, withdrawal with the plug returned, loss of key contact and final separation. The other entries track peak angle, lift, throw, shackle speed, case origin height and keyway load. |
| `peak`, `stop`, `invalid` | Eleven contact peaks, maximum penetration, arm speed ratio, joint limit excess and torque ratio, plus separate overload and solver flags. |

## Failure controls

Each command changes one condition. None should open the lock successfully.

```bash
litchisim run padlock --wrong-key
litchisim run padlock --seat -0.006
litchisim run padlock --turn 0
litchisim run padlock --hold 0
litchisim run padlock --pinch 0
```

`--wrong-key` deepens the third cut by 1 mm. In `config.yaml`, `seat` commands overtravel in metres, `turn` and `tilt` set wrist angles in radians and `hold` and `pinch` scale right and left hand closure. Unexpected contact (1), fingertip overload (2) or excessive resisting torque (3) stops the reach. The passive bodies remain free to respond and the recorder continues to the end.

## Bench transfer

```bash
litchisim run padlock --bench --record "$LITCHI_OUTPUT/transfer"
python -m demos.industrial.padlock.verify "$LITCHI_OUTPUT/transfer"
litchisim run padlock --bench --view service --out "$LITCHI_OUTPUT/relock"
```

The separate `--bench` or `Env(bench=True)` episode mounts the case upright and constrains the key to slide and turn with the plug. The tip starts about 4.4 mm inside the guide. The right hand holds a longer strip with a handle. The left hand turns the key and opens the shackle. The right hand shifts the strip by 38 mm to the middle hole. The left index finger pushes the shackle shut. The right hand proof-loads the catch and releases the strip. Completion requires more than 2 N of bore load for at least 40 consecutive ticks and five settled observations clear of the desk and hands.

In this mode `q` and `v` after the robots contain plug angle, signed insertion, bolt retraction, shackle lift and the free strip. Load channels 3–5 measure index/shackle, digits/wood and palm/wood. Channels 8–10 report strip contact with the shackle, housing or right fingers, and desk. `through` measures the three bore distances, crossing height, normal alignment and middle-hole clearance. The final two event entries track consecutive proof ticks and peak pull load.

Use `--bench --shift 0.019`, `--bench --pull 0` or `--bench --release 0` to test transfer failures. The `push`, `shift` and `pull` settings are in metres. `hold` scales closure after opening and `release` scales the final opening and withdrawal. Pulling against the locked shackle before release triggers stop code 4.
