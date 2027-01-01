# Repot a houseplant

Transfer a potted plant together with the soil held by its roots, then draw fresh soil around it by hand.

The RHS shows removal and seating in a larger pot, followed by filling the space around the roots. These actions are the basis of the task. Watering, root pruning and subsequent plant growth are outside this episode. [RHS video, Houseplant 101 episode seven](https://www.rhs.org.uk/plants/types/houseplants/houseplant-101/episode-seven) · [RHS illustrated guide, steps 1–4](https://www.rhs.org.uk/container-gardening/how-to-repot-a-plant)

## Run

```sh
litchisim run repot-a-houseplant --headless
litchisim run repot-a-houseplant --headless --set plant.pour_offset_m=0.17
litchisim run repot-a-houseplant --headless --set plant.pinch_half_gap_m=0.026
litchisim demo render repot-a-houseplant --out outputs/repot-review
```

One Wuji2 hand supports the plant at its crown while the other uses its index finger to rake loose mix. Source compost consists of separate irregular aggregates inside a tapered nursery pot. Many aggregates touch the roots without a bond. Others are connected to individual branching roots by finite-strength fibers. The destination is a wider free-standing planter with a bed and bank of loose compost. Its walls, bottom and rim match the visible shell.

The task measures the number of source aggregates moving upward with the plant, those remaining below the lifting height, and how many land inside the destination. It checks backfill displaced by the fingers and the released plant's tilt, position and stability. An aggregate is counted exactly once in final source accounting. The separate free-fall counter requires a descending, unbonded aggregate with no loaded contacts during lift or carry. Being left behind at lift and detaching in midair are distinct observations.

MuJoCo Warp resolves hand, pot, root and granular contacts. Each native step calls `custom.fiber_batch.tensile_bond` with the same axial spring and damping law as `custom.fibers` and the shared `fracture_shell` damage function. The grain receives the tension and its root attachment receives the opposite force and moment. Two round collision lobes approximate each visible aggregate. The model represents coarse potting mix and a short transfer. It does not simulate water flow or root growth.

`plant.pinch_half_gap_m` varies finger closure. `plant.pour_offset_m` is the existing configuration key for the lateral backfill offset, now applied to the fingers. `plant.root_bond_scale` changes the extensions at which root attachments yield. The solved scene's bench reuses the meat-cutting demo's wood texture.

Each wrist goal is converted into seven bounded motor torques with gravity compensation. The two Panda arms carry independently actuated hands. The task uses the repository's Wuji Hand 2 beta2 assets at their original scale with 20 actuated finger joints per hand. Use `litchisim demo assets repot-a-houseplant --fetch` for the checkout's asset workflow. The native contact adapter records solved poses for OVRTX.

The articulated leaf blades use two photographed albedos with midribs and veins from the CC0 Potted Plant 02 atlas. The asset manifest includes both maps. [Photograph and processing credit](../../../data/runtime/plants/potted_plant_02/SOURCE.md)

## Film

`litchisim demo render` solves the scene once, records it as `bundle` in the output folder and path-traces a 1080p film at the recorded 25 frames per second. A new solve settles the loose grains differently, so replay a recorded take to change only the picture:

```sh
litchisim demo render repot-a-houseplant --bundle outputs/repot-review/bundle --out outputs/repot-look
litchisim demo render repot-a-houseplant --bundle outputs/repot-review/bundle --out outputs/repot-reference --reference-camera
```

[`surfaces.py`](surfaces.py) binds procedural finishes to the recorded meshes, and [`bench.py`](bench.py) adds the shelf, lights and camera. Points, faces and poses stay as solved. The film cuts between three fixed views: the lift and carry, the raking finger from the front right, and the released plant. `--reference-camera` keeps the camera of the solved scene and closes the room behind its wider view. All scenery stands behind the reach of the arms and takes no part in contact.

Each run needs a new or empty `--out` and stops otherwise, so a film never picks up frames of an earlier take, size or range. Nothing is deleted afterwards. The traced frames stay in `render/rgb` at twice the film's width and height, almost 2 GB for the full film, and `--png` also keeps the film frames in `frames`. Kept frames serve inspection or a new encode, and match only the bundle, code and options they were traced with. To render again, replay the kept `bundle` into another folder.

## Solver scope

The [tensile bond](../../../src/litchisim/engine/backend/custom/fiber_batch.py)
predicts a force pair from relative motion, rest length, stiffness and damage
history. Check a single bond in slack, tension and after rupture. The bond uses the
shared Warp opening law [`_damage_value`](../../../src/litchisim/engine/backend/custom/fracture_shell.py).
Root layout and pot contacts belong to the scene.

## CUDA execution

`RepotBatch` uses `backend.cuda_hand.HandSequence` for both Wuji2
controllers. Each environment retains 275 free clods and 83 initial
root bonds. The sweep starts 2 mm farther along the lateral axis and
1.5 mm lower than the original CPU controller, with the same 28 mm
sweep distance. The number of clods displaced and the final tilt still
depend on the contact ordering and the exact backfill placement.
The GPU solver uses the larger of 56 and the model's configured
iteration limit for conjugate gradient contact solves. The dense pile
can reach this limit. Report iteration flags separately from contact
storage failures. The rake and carry checks sample the contact forces
used for integration before updating the body transforms.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures plant` to verify that a missed
rake affects only the intended world. The test also resets the batch
25 times, verifies the initial state and checks each 12-step replay.
Unordered grain contacts can change body poses, so replay checks
translation and rotation separately.

## Initial grasp

The hands start at the workpiece. Contact with the crown and the
root-soil bonds transmit the load. The shelf, pots and plants behind
the bench are scenery.
