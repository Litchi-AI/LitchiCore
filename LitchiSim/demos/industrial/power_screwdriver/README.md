# Screwdriver

Run the task with the existing CLI key `power-screwdriver`. The FR3 arm
and left Sharpa Wave hand hold a flat-blade screwdriver above an M20
slotted head. The arm lowers the tool, the fingers and wrist turn it
together, and the fingers open for each return stroke. The task ends
with the underside of the screw head bearing on the plate.

## Physical model and controls

[manual.py](manual.py) builds a MuJoCo scene with seven arm and 22 hand
joints. Reset uses an IK solution and a preloaded grasp. The hand holds
the driver with the tip clear of the head. The initial screw threads
are engaged in a fixed nut. During insertion a Cartesian controller uses
the simulated tool and screw poses to align the flat blade. As the arm
descends, lateral control shifts from the handle center to the tip.
The controller transitions to axial pressure and cyclic wrist and finger
targets. The only commanded loads are bounded robot joint torques.
The hand uses the robot model inertias. Arm inertias are estimated from
collision geometry.

The 125 g driver is one free body. The tip has a 16 mm wide edge, a
2.5 mm thick land and a tapered transition to a round shaft. The screw has
a 2.72 mm wide, 4.6 mm deep slot with both ends open. Two convex flanks,
a slight edge break and a separate planar floor match the visual profile.
Frictional contacts support the tool during release. Axial movement
along the slot, separation and angular slip remain possible. The two
paint marks belong to the handle and screw respectively.

A passive thread equality couples feed and rotation at 2.5 mm per turn.
Dry friction represents drag. The shank collides with the nut bore as a
smooth journal. Lateral displacement and tilt remain dynamic. Once plate
reaction reaches 1 N for 6 ms, the hand holds its current target while
the simulation continues. The model tests seating, with ideal pose
feedback, a pre-grasped driver and engaged threads. It omits perception
noise, thread pickup, individual thread flank geometry and measured
tightening preload.

## Solver scope

The [drive](manual.py) uses Newton's SolverMuJoCo on CUDA for bit contact
and the passive pitch constraint. A thin disk continues the round screw
head to the floor of the slot. Its upper face supports the flat blade
while the two open flanks transmit torque. The fingers open wider on the
return stroke to clear the handle while the wrist resets.
The controller drives only the robot joints.

## Verification and replay

```bash
uv run litchisim run power-screwdriver --headless
uv run python -m demos.industrial.power_screwdriver.render_ovrtx \
  --out "$LITCHI_OUTPUT/slot_capture" --every 20 --capture-only
```

For a full 1920x1080 presentation, use a fresh output directory. The
default film switches between the grip, tool, and slot on the original
timeline. It uses spatial denoising and a render-only workshop layer.
Replay a complete recording without advancing MuJoCo again:

```bash
litchisim demo render power-screwdriver --replay "$LITCHI_OUTPUT/slot_capture" \
  --out "$LITCHI_OUTPUT/slot_film"
```

The film is written to `film/demo.mp4`. Omit `--replay` to capture and
verify before rendering. A failed verifier still raises during capture.
An explicit replay of its saved bundle warns about the failed result
and does not change it. Use `--python` for a separate OVRTX interpreter.
The original `--view closeup`, `--view grip`, `--view overview` and
`--view both` modes retain their recorded cameras. For a preview,
`--frames 0 36:42` renders inclusive source ranges with PNGs under
`film/<first>/rgb/`. Skip up to three preceding warm-up frames when
assembling ranges. The default capture stride of 10 stores 50 fps
transforms. Use `--every 20` as above for a 25 fps recording. Replay
uses the recorded rate. Both capture strides retain the same
500 Hz task observations. `insertion_m` measures the shallowest point
of the leading edge below the opening, positive inside the slot.
`slot_axial_m` measures displacement along the slot. `slot_wall_Nm` and
`slot_floor_Nm` are separate contact moments on the screw about its axis.
Clockwise turns have negative sign in the raw observations.

The verifier checks initial clearance, blade engagement, slot wall
transmission, grip and release, alignment, passive loads and thread
residual. Success requires at least five turns and 13 mm of feed, a
loaded head and a visible rim gap within 0.2 mm. Figure and controller
settings live in the [configuration](../../../configs/power_screwdriver.yaml).
To test controls separately, set `manual.grip_enabled` false to open
after insertion, `manual.finger_roll_fraction` to zero to suppress finger
roll, or `manual.wrist_sweep_rad` to zero to suppress wrist rotation.
A control that leaves the screw unseated intentionally fails the task
verifier. Double `sim.substeps` to halve the native time step.
