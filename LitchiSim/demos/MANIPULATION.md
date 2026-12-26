# Building a real-world manipulation demo

Start with a reference of a person completing one recognizable task. Identify what each hand touches, when an object changes support and what happens after release. Record the reference and the assumptions that affect the result in the task README. Use the [demo catalog](README.md) for layout and entry points and the [contributor guide](../AGENTS.md) for render review and publication.

## One entry per task

Search `litchisim demo list`, the [catalog](README.md) and the
[Ego clip map](special/ego_workbench/comparison.py) before creating a
directory. Match the manipulated object, intended action and final test
even when names or clip IDs differ. Reuse the existing task for another
reference, camera, asset, solver, gripper, training setup or iteration.
A separate entry needs a distinct manipulation goal and success test.

For example, E222 belongs to [Garment Folding](special/garment_folding/README.md).
The long-sleeve controller, tool practice and Ego comparison all serve that
task. Indexers, workbenches and comparison runners must remain utilities.
Keep a single public CLI ID, asset manifest entry and gallery card. Where a
legacy command is needed, forward it without a second listing.

Before review, check the CLI and the generated index for one entry per
task. Run `python gallery/build.py --check` to verify that each mapped Ego
scene has exactly one owning demo and the film commands use the right owner.

## Build the scene from Ego video

Start with a single clip. Use the [local clip indexer](special/ego_workbench/README.md#start-with-a-new-video)
to find the main events, then inspect full-resolution frames around each
change of support. Check the scene with simple geometry before tuning contact
or building detailed assets.

### Establish the action and scale

- Mark the approach, first contact, transfer, release and settled result in
  source time. Include an unobstructed frame of the work surface. Track which
  hand touches which part, what moves together and what supports the load.
  Split the reference at cuts and keep the original timestamps.
- Sketch the work plane, its axes, the start and destination footprints and
  the space the load sweeps through. Set scale from a known length on that
  plane or a calibrated measurement. With only monocular RGB, keep relative
  dimensions and label the chosen scale as an estimate. Record uncertain
  mass, friction and stiffness separately from observable geometry.
- Build simple solids at that scale. Place the actual arm bases, wrist mounts
  and chosen hands. Check reach, approach direction, pad clearance and the
  release path at both ends. For a long-sleeve fold, trace both cuffs and the
  hem, include the free insert and reserve room for the folded stack to move.
  For a two-hand TV carry, leave both edges accessible and the panel free to
  lift, turn and settle on the pad. A hinge would change the load path.

### Fit the camera against fixed landmarks

Use the intended image crop and aspect ratio from the first preview. Mark
features spread across the work area, such as a tray rim, table edge and
drain. Reserve another edge or a later frame to judge the fit.

| Available input | How to place the first camera |
| --- | --- |
| RGB with intrinsics and poses | [Correct the intrinsics for cropping and resizing](special/ego_workbench/README.md#camera-calibration-and-motion). Align one clear view to the simulated work plane. Apply measured camera motion relative to that frame within the same shot. |
| RGB without poses | Start with a fixed view. Fit stationary features together, such as the ink pad, stamp box and paper for stamping, or the chopping block and receiving bowl for cutting. Use bounded `scipy.optimize.least_squares` to refine tilt, roll and distance. Keep calibrated intrinsics fixed after crop correction. Fit field of view only when unknown. |

Inspect a low-cost render with flat materials at each marked event. Compare
centres, axis angles, apparent size and margins in the same pixel coordinates.
If the whole layout drifts, check crop, camera axes and timing first. If a
single object disagrees, check its dimensions and placement. Once the scene
lines up, check the gripper's approach from a second angle. A correct outline
can still hide a gap between a fingertip and the part.

### Build appearance in object coordinates

The surface sampling technique draws on [TRACE / TI-0.1](https://research.tutorintelligence.com/ti0-1).
The steps below use OpenCV and OpenUSD without a learned reconstruction model.

1. Pick a clean frame, often after the hand withdraws. For a flat board, use
   four corresponding corners with OpenCV `getPerspectiveTransform` and
   `warpPerspective` to rectify the surface into a texture. Correct visible
   wide-angle curvature first. Mask hands, tools, cast shadows and glare.
   Fill missing areas from a second view or nearby clean material. This
   planar mapping applies only to the selected surface.
2. Attach the texture to local UVs. Keep wood grain fixed to the board and
   orient sleeve stripes along the cut panels so they follow the cloth as it
   folds. Estimate base colour from several diffuse patches. Tune light
   direction, softness and exposure separately from surface roughness.
3. Use sRGB for colour and raw data for roughness and tangent-space normals.
   A reusable fabric detail source is `Fabric_Cotton_White_normal.jpg` from
   [NVIDIA PhysicalAI SimReady Materials v0.2.0](https://github.com/NVIDIA-Omniverse/PhysicalAI-SimReady-Materials/releases/tag/v0.2.0)
   (MIT-0). Set the weave scale in physical units. Track the source, version,
   license, checksum and channels used. Keep private footage and derived maps
   outside Git. Use procedural patterns or cleared assets for redistribution.

### Check the first scene before tuning

Run a short contact sequence with the proposed collision geometry. Check
that the intended fingers take the load, that the object clears the support
and that it settles after release. For a press or stamp, check tool contact
and the resulting mark instead. If the mechanism fails, revisit the first
missed contact or support transition.

For visual diagnosis, keep the same recorded states. Compare camera and
set layout first, then lighting and materials. In OpenUSD, author camera and
material overrides in a stronger layer over the native recording. Use
`/World/ReleaseCamera` in OVRTX when the scene provides it. Recheck
rigid transforms and deforming vertices when changing the look. Any change
to a grasp, collider, support or controller needs a fresh simulation. Keep
action-aligned edits separate from native timing and physical measurements.

## Hands, tools and materials

Use the articulated hand at its documented scale, with finite finger and wrist effort. Give it the tools, supports, clearances and approach space available to the person in the reference. A commanded wrist can stand in for the arm. Describe that boundary and let finger contact grasp, carry or release the object.

Trace the load from its initial support to its destination. In [hand-truck transport](warehouse/move_boxes_by_hand_truck/README.md), the hands first lift the cartons from the floor. After stacking, both hands draw back the upper handle, steady the raised toe and then push. Gripping a fixture below the load or prescribing the cart's motion would change the task.

Choose materials for the behavior they need to exhibit. In [repotting](household/repot_a_houseplant/README.md), roots retain some soil while loose material falls and settles. Reuse registered textures and scene elements at their physical scale. Align visible and collision surfaces. Put new versioned artwork under [data/runtime](../data/README.md), register its consumers and keep its source and license beside the files.

## Choose the mechanism

Identify the physical response you need and search the current checkout using
[Solver identity and reuse](../src/litchisim/engine/backend/custom/README.md#solver-identity-and-reuse).
Trace a working demo from its default configuration to the code that produces
that response. Compare the quantities it evolves, units, forces, timestep,
boundary conditions and known limits with this task.

Reuse the native contact solver for load transfer and compose the physical
mechanisms that cover the rest. For any missing response, apply the
[three solver checks](../src/litchisim/engine/backend/custom/README.md#choose-the-unit-to-count).
Describe the physical inputs and output, a transferable use and an isolated
check. Keep local loads, state switches and boundary conditions with the
scene. Group internal corrections with the model they serve. A task can
combine several solvers without introducing a new one.
Record the default path and the boundary between shared physics, native
engine features and task logic in the demo README's `Solver scope` section.

## Verify the behavior

1. Run the documented default through the public runner. Measure the working contacts, how the load changes hands or supports, and the state after release. For repeated actions such as [flipping three pancakes](food/flip_a_pancake/README.md), check each item and its final support.
2. Vary the starting pose or material and exercise a meaningful failure. An open grasp should lose the load. In the truck example, disabling the pull tests whether the toe rises, and disabling the forward effort tests whether the raised truck travels. Repeat timestep-sensitive checks at a smaller step.
3. Render the solved trajectory with OVRTX. Watch the approach, contact and release at normal speed. Use a second view when a hand or payload hides the mechanism. Compare visible clearances, tilt and displacement with measured values.
4. Keep regression scripts, measurements and trial media in the local test or Harness output locations. Put stable controls and limitations in the task README. The approved gallery preview follows the [media conventions](../AGENTS.md#demo-review-and-presentation).

## Review visual clarity

With Gemini configured in local OpenCode, share unlabeled render frames from the approach, contact and result. First ask what action is visible, which parts move or stay fixed, and what is hard to see. Then give the reference action and ask which material, lighting or camera change would help a viewer follow it. Check suggestions against the human reference and measured motion. After a change, watch the complete replay and repeat the blind reading with fresh frames. Keep the feedback and decisions in the Harness run notes.
