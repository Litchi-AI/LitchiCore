# Garment Folding

Two torque-controlled Franka Panda arms tuck the sleeves of a striped shirt, turn the hem over a free white insert and carry the folded garment into a marked area. This is a simulation of one workcell inspired by a human demonstration. The built-in controller uses offline inverse kinematics and closed-loop joint servos. It does not depend on a private video or a trained policy.

The default task uses two Wuji Hand 2 mechanisms. Each hand has 20 driven joints and holds a free tool by finger pressure against an open palm rest. Each handle is already seated at reset. The two tools can slip or fall. Contact forces and moments act on the tools and reach the arms through the grasp. Use the `hands` camera for the overview and close views. Select `--wrist` or `Env(dex=False)` to reproduce the original rigid mounting. The insert-free preset retains its original mounting.

## Run

Use the repository's CUDA simulation environment with the Franka assets and a fresh output directory. Set `LITCHI_OUTPUT` to an absolute run path. Rendering uses the standard OVRTX worker.

```bash
litchisim demo assets garment-folding --verify
litchisim run garment-folding --record "$LITCHI_OUTPUT/nominal" --verify
litchisim run garment-folding --fold-only --record "$LITCHI_OUTPUT/plain"
litchisim run garment-folding --fine --record "$LITCHI_OUTPUT/fine"
litchisim run garment-folding --disable-grip --record "$LITCHI_OUTPUT/control"
litchisim demo render garment-folding --view detail --out "$LITCHI_OUTPUT/film"
```

A default run exits with a failure if any world misses the task. Add `--verify`
to `--record` or `--out` to check the first world's recorded geometry and save
`verification.json`. This additional check requires libigl with CGAL support.
Omit `--verify` to run the simulation without the offline mesh checks.

Choose `wide`, `detail` or `profile` (overhead). Use `--ovrtx-python` for a separate rendering interpreter. Adjust the pickup and transfer heights in metres with `--pickup` and `--lift`. The `--fine` preset halves cell spacing, advances VBD at 2 kHz with eight iterations, and retains the default insert task heights of 21 mm at pickup and 250 mm in transit. Use `--fold-only` or `Env(insert=False)` for the original 16-action, insert-free task. The same preset is available through `Env(fine=True)`. Explicit height arguments override the preset. Treat any change in resolution, grasp or material as a new experiment requiring verification. Contact stiffness scales with the represented area, but grasp retention, inter-layer contact and clearance remain resolution dependent.

## Long sleeves with direct hand contact

The [long-sleeve variant](long_sleeve/run.py) uses two 22-axis Sharpa Wave
hands. The arms pinch the cuffs, tuck the elbows and turn the hem over the insert.
They grasp the folded garment again, carry it to the left and smooth the hem.
Select a single visible CUDA device and use a fresh recording directory.

```bash
litchisim demo assets garment-folding --verify
python -m demos.special.garment_folding.long_sleeve.run --record "$LITCHI_OUTPUT/shirt"
python -m demos.special.garment_folding.long_sleeve.visual "$LITCHI_OUTPUT/shirt"
python -m demos.special.garment_folding.long_sleeve.visual "$LITCHI_OUTPUT/shirt" --view ego --render "$LITCHI_OUTPUT/shirt-film" --device cuda:0 --ovrtx-python "$OVRTX_PYTHON"
python -m demos.special.garment_folding.long_sleeve.run --open-transfer --record "$LITCHI_OUTPUT/open"
```

The contact model reuses the Newton VBD garment with tapered sleeves, a free
insert and fingertip collision proxies. The arm servo runs at 500 Hz with four
cloth substeps per tick. Opposing pads transmit limited shear to approximate
wrinkles finer than the mesh. This approximation allows local penetration.
At released phase boundaries the next trajectory starts from measured joint
and particle positions and velocities. Collision caches are rebuilt. A loaded
handoff stops the run. The open-hand control stops after the carry attempt.

Use `--resume-fold PATH/TO/states.npz` with a compatible long-sleeve recording
to restore the released state at 15 seconds and run the carry and smoothing
phases again. The measured prefix is retained in the output. Cloth contacts
are sensitive to numerical differences across devices. A fresh episode can
miss the hem or lose the insert. For frame-exact playback, export the original
recording directly without running the controller again.

For E222, choose one of these optional paths within the same task.

```bash
python -m demos.special.garment_folding.long_sleeve.run --technique aligned --resume-fold "$LITCHI_OUTPUT/shirt/states.npz" --record "$LITCHI_OUTPUT/aligned"
python -m demos.special.garment_folding.long_sleeve.run --technique staggered --record "$LITCHI_OUTPUT/sleeves"
```

`aligned` offsets the two pickup points, brings the hands closer during
placement and draws both corners toward a common edge after frame 580.
The transfer and smoothing commands share one servo timeline. At frame
580 the motion changes phase while the existing contact state continues.
Omit `--resume-fold` to solve from the initial pose. Inspect both contacts,
the lowest vertex of the shirt and insert throughout transfer, and the
released width. The two grip locations are in `carry_grasps_m`.

`staggered` is a fold-only diagnostic. The near cuff moves first. Each hand
tucks its elbow section before both hands turn the hem. The same VBD solver
uses a softer jersey preset throughout (membrane stiffness 255, bending
stiffness 0.000006, density 0.19 kg/m², soft contact friction 0.75).
Frame 270 is an unloaded handoff. The recording ends at frame 388 and
reports no transfer statistics. Keep it separate from carry recordings
made with different cloth settings.

Use `--carry-grasp X Y` to adjust the transfer grip in metres. Both hands
reach the same X at opposite lateral offsets. The default is 0.144, 0.155.
To re-run only the smoothing phase, pass `--resume-carry PATH/TO/states.npz`.
This preserves the recorded transfer through frame 599. Check the episode
metadata for the restart point, both-hand contact during lift and signed
horizontal displacement of the garment and insert. The final smoothing stroke
draws the hem across the far edge of the insert. The recorded
`insert_coverage_last_10_min` is the lowest fraction of insert vertices
with fabric above and below during the final ten frames. Full coverage alone
does not establish a successful fold. Also inspect the sleeve envelope,
the hem and shoulder separation, placement and release.

The 25 Hz recording contains the initial pose. The default USD exporter writes
`hands.usdc`. The `ego` view writes `ego.usdc` and uses the 4:3 overhead track
in `long_sleeve/camera.csv`. Frame numbers refer to the original 25 Hz clock.
The camera follows the packet towards the left packaging area. Stripes
use unbent cutting coordinates so the print follows the long sleeves.
The boxes, folded stock and paper stack are static scenery. The oak top
and mint receiving area share the physical table plane. The garment and
loose insert retain their recorded positions. Use `--render` to create
`demo.mp4` with the OVRTX interpreter specified by `--ovrtx-python`.

For a widescreen replay of the same E222 recording, request 16:9 on the
ordinary `ego` render path. This places the camera at the open end of the
laundry table and follows the transfer. Other aspect ratios keep the
comparison track. The calibrated `--station` workflow below remains 4:3.

```bash
python -m demos.special.garment_folding.long_sleeve.visual "$LITCHI_OUTPUT/shirt" \
    --view ego --width 1920 --height 1080 --samples 48 --device cuda:0 \
    --render "$LITCHI_OUTPUT/laundry"
```

The default `hands` view keeps its overhead camera, tabletop rule and marked
receiving area. Use the same replay command without `--view`, `--width` or
`--height` for a 960 × 720 hands movie. Both standard views generate the
knit, paper, oak and housing maps in the export folder from local coordinates.
No additional asset groups are needed. Keep these maps with the USD and
light layer. Reuse the same `states.npz` for frame comparisons, including
any grip loss.

Height above the table measures lift of the complete packet.
Check sleeve containment, release and contact clearance separately before
treating a carry as a successful fold.

### Calibrated E222 comparison

For the early smoothing pass, add `--early-smooth` to a closed-hand run.
With `--resume-carry` it keeps observations 0 through 555, checks that
the pads have released, and simulates 556 through 738. The hands approach
the hem from their first withdrawal. Use the original recording to reproduce
a selected take. Re-solving from the same state can change the folds.

The calibrated view uses a local copy of the complete 739-frame E222 take
at 960 × 720 and 25 fps. Install the OpenCV dependency for the extraction
step. Set `E222_CLIP` to the source video and use fresh output directories.

```bash
python -m demos.special.garment_folding.long_sleeve.reconstruct \
    "$E222_CLIP" "$LITCHI_OUTPUT/e222-surfaces"
python -m demos.special.garment_folding.long_sleeve.visual "$LITCHI_OUTPUT/shirt" \
    --view ego --station "$LITCHI_OUTPUT/e222-surfaces" \
    --render "$LITCHI_OUTPUT/e222-film" --width 960 --height 720 \
    --device cuda:0 --samples 32 --ovrtx-python "$OVRTX_PYTHON"
```

The table edge, folded sample, carton and exposed lower sleeves give
fixed landmarks for estimating zoom and translation. `framing.csv` maps
pixels in the frame 24 reference to each sampled frame as
`pixel * zoom + offset`. The USD camera applies the interpolated focal
length and aperture offsets before rendering. The view assumes the original
4:3 crop and 25 Hz frame numbers.

The extractor samples the receiving area and static props at frame 24.
Frames 480 and 501 expose the lower shirt after the upper one has moved.
Each traced object has a local texture on its own mesh. The stationary
surfaces are visual approximations around the solver's table plane.
The active long sleeves use a procedural print in rest coordinates.
Robot links, cloth and insert follow the recording. The clip ends with a
release on the receiving surface. The controller does not bag the shirt.
Keep the video, surface maps and exported stages together in private
output storage. The standard views run without these files.

## What moves

- The assembly reuses `panda_contact.assemble` and the repository's attributed Panda URDF. The two 7-axis chains retain joint frames, masses, diagonal inertias, limits and collision meshes. The hands hold cantilevered textile heads with selectable distal needles. Each motor receives a bounded torque. A controller reference never sets the simulated joint angles during an episode.
- Newton's SolverMuJoCo steps the arm dynamics at 500 Hz. Newton VBD advances the garment twice per servo tick, with gravity, in-plane strain, area change, bending, self-contact and frictional contact with the table and tool soles. Contact surfaces follow the measured flanges. The accumulated point forces and moments feed back to the arms on the next servo tick. CUDA graphs and the existing `CudaMjStep` backend keep stepping on the GPU.
- The two cut panels have different neck depths. Seam triangles connect the shoulders and sides. The neck, cuffs and hem remain open. Every vertex carries mass. A distributed model of opposing textile needles engages only inside the advancing stroke, with table clearance, compliance, force saturation, pull-out and retraction. No garment point is pinned to the world or moved by writing its position.
- The material parameters are estimates. The needle model resolves patch traction rather than individual yarns, needle puncture or tearing. Only the working ends of the tools couple to cloth. External arm links and the table participate in rigid collision checks. The insert is an independent elastic sheet. It is held between layers by friction and contact and is excluded from needle engagement. The background stack is set dressing. The task starts with one isolated shirt. It omits separating garments from a stack, placing an insert and the operator's separate smoothing passes.

## Solver scope

The [needle traction](drive.py) applies a local tool load to engaged cloth nodes.
Plate commands, node layout and release conditions belong to this boundary. Check
slip and disengagement in the garment task.

## CUDA batches

`BatchedClothVBD` uses Newton 1.7's triangle and bending solve, contact laws, separation planes and reaction forces. Each active vertex gathers its incident edge and face contacts after collision detection. A CUDA warp sorts each incident list before the sweeps so that concurrent insertion order cannot change the sums. The lists hold up to 512 edge terms and 256 vertex–triangle terms per vertex. A conservative motion bound skips plane tests only when every candidate has sufficient clearance. The displacement cap remains active. Other reductions, including rigid grasp contacts and tool feedback, can still change the exact folds and where needles pull out.

Use `--num-envs` or `Env(num_envs=...)` for independent worlds. Each world keeps its own particles, needle anchors, tools and arm state in local coordinates on CUDA. A CUDA graph loops over groups of at most 64 worlds, sharing temporary detector and solve buffers. This bounds scratch memory and 32-bit indices. The last group may include inactive slots. The mesh, timestep and solver iterations stay fixed across batch sizes.

A full rigid-soft buffer or an overflow in a self-contact list invalidates the corresponding simulation through `info["legal"]`. In `episode.json`, `cloth_tile_worlds` is the group size and `cloth_overflow` reports a per-world self-contact fault. A value of 1 identifies detector capacity, 2 identifies incident-list capacity and 0 means no such fault was observed. Reset clears these flags.

## Control and review

```python
import torch
from demos.special.garment_folding.env import Env

env = Env(num_envs=2, device="cuda:0")
obs = env.reset()
action = torch.zeros_like(env.action_space)
action[1, 0] = 0.1
obs, reward, done, timeout, info = env.step(action)
```

For the articulated hands, `env.step(action, grip=closure, fingers=offsets)` also accepts two optional CUDA float32 tensors. Each row of `closure` contains two values from zero (open) to one (preloaded grip). Each row of `offsets` contains 40 per-joint angle corrections in radians, clipped to ±0.35, in left then right hand order. Defaults are closed hands with zero corrections. In `q` and `v` each arm's seven joints are followed by its 20 finger joints. The final two blocks encode the free tools. The four `hand_load` values sum the contact force magnitudes in newtons at the left fingers, right fingers, left palm and right palm. Success requires both grasps to remain loaded during the settling window.

Each call advances 40 ms. The first 14 float32 inputs are signed joint reference velocities normalized to the URDF speed limits. Inputs 14–15 set needle extension in [0, 1]. In the default task a seventeenth input above 0.5 selects only the distal needle zone. Commands are independent per world. Omit the action for the built-in controller. Start a new episode when changing controllers. Reset operates on the full batch. Observations include joint angles, velocities, torques, head poses, wrenches, engagement counts and cloth positions and velocities. Clone borrowed tensors before retaining them across calls.

Reward is the change in a geometric score plus a stable-placement bonus. Stage checks track the sleeve envelope, the separation of hem and shoulder centroids, full-garment clearance and release inside the receiving area. At least 95% of the insert vertices must have fabric above and below along gravity. Both insert and shirt have to clear the table during transfer. The geometric goal must hold for ten consecutive observations. See `Env.potential` and `Env.step` for the exact regions and thresholds. These are simulation criteria. The online success flag alone cannot validate mesh integrity or establish physical transfer.

`episode.json` and `metrics.npz` report all lanes. `states.npz` and the rendered movie use lane zero. For an independent offline inspection of that lane, use an environment containing libigl with CGAL support (tested with 2.6.1).

```bash
python -m demos.special.garment_folding.verify "$LITCHI_OUTPUT/nominal"
```

The verifier checks every recorded frame for triangle intersections, rigid contacts, sole and table overlap, and tool pose consistency. It independently tests final insert coverage. It reports strain and loads and returns a failing status on an incomplete task or failed recorded checks. It cannot exclude crossings between samples or validate the material parameters. Keep the diagnostics with each recording, especially for finer meshes. The renderer derives the tool-contact pose from the pre-integration joint and free-body coordinates for the last servo tick. It does not adjust the cloth to improve appearance.
