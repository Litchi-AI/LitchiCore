# Move boxes by hand truck

Two loose cartons start on the floor beside an upright two-wheel hand truck. The hands lift the 2.7 kg carton by its sides and set it on the steel toe plate, then stack the 1.6 kg carton on top. Both hands take the rubber upper handle and draw it back until the loaded toe lifts. Once the load is stable on both wheels, the hands push forward, ease to a stop, and lower the toe. They unload the lighter carton first and set each carton separately on the delivery floor.

The truck has an ordinary loop handle. The carton sizes allow a person to stack them individually. [Moving Connections hand-truck demonstration](https://www.youtube.com/watch?v=V_XGp4aH-c8) · [Magliner horizontal loop handle](https://www.magliner.com/horizontal-loop-handle-301000)

## Run

```sh
litchisim run move-boxes-by-hand-truck --headless
litchisim demo render move-boxes-by-hand-truck --out outputs/hand-truck-review
```

## Rendering

The default film uses the measured 25 Hz poses, an aisle set, and a separate
camera for the lift, grip and rolling views. OVRTX renders at 1920 × 1080 with
48 samples per pixel and per-frame OptiX denoising. The render step uses OpenCV
(from the repository's vision extra) for the procedural surface maps. The
background racks, dock door, lights and finishes exist only in the render
layer. Crease and tread maps change the shading of the rigid surfaces.

A fresh render saves the native bundle and measurements in the output
directory. To review the same action again without running the solver, use
the saved bundle. For example, to check the original evaluation camera on
three source frames, run

```sh
litchisim demo render move-boxes-by-hand-truck --bundle outputs/hand-truck-review/bundle --recorded-camera --frames 71,395,502 --out outputs/hand-truck-check
```

Use `--start` and `--end` for an inclusive range and `--png` for lossless
frames. A subsequent render with `--prepared` pointing to the first render
directory reuses its USD animation, camera and material maps. Keep the bundle
and its assets in place. Use the recorded camera for alternate controls or
timing, as the default cuts are timed for the original task.

## Control and measurements

Two floor carriages move on opposite linear guides. Each carries a Franka Panda with seven torque-controlled joints and a Wuji Hand 2. The hand mount attaches to link 8 through a 14 mm flange adapter. The adapter rotates each palm inward, so both hands can press against a carton and turn over the handle. The shared `PandaHand` assembles the URDF links and the articulated fingers. The task solves inverse kinematics for the initial posture. During motion, a wrist Jacobian maps the requested contact wrench to bounded motor torques. Each carriage has a single force-limited drive. The arm and carriage masses participate in the Newton solve.

Both cartons and the truck are free bodies. Gravity, contacts, passive bearings and tire friction determine their motion. The two carriages are constrained to straight rails, and the rigid carton walls and rubber grip use compliant contacts. This model omits chassis steering and cardboard deformation. `ContactSequence` supplies contact measurements and stage transitions. The carton artwork comes from `demos/warehouse/put_wall/`. Fetch both robot assets with `litchisim demo assets move-boxes-by-hand-truck --fetch`.

- **Pull back.** The wrists ramp up rearward pressure on the handle. As the frame rotates, they follow the grip, slow the backward roll and steady the load. The next stage requires both hands on the bar, both wheels on the floor, the two cartons stacked on the toe, and a continuous 0.48 s of low pitch and axle speeds with the toe raised.
- **Push forward.** A smooth 0.90 m wrist trajectory advances according to the signed horizontal hand force on the rubber grip and the adjoining tops of the uprights. The controller filters that reaction over 55 ms, slows the trajectory as force approaches `truck.push_force_limit_n` and eases to a stop. The configuration value is a target for feedback. The report gives the measured peak.
- **Set down.** The hands lower the toe until it contacts the floor, open their fingers, then unload when the upright truck rests on both tires and the plate.

The report measures the vertical force on each unsupported carton from the solved hand contacts. It reports the peak joint torques and wrist tracking errors, and checks for arm or carriage collisions and excessive penetration into the handle. It also records rearward handle and axle displacement, pull and push impulses, stabilized tilt, minimum front-edge clearance, two-hand contact time, transport distance and individual wheel rotations. Acceptance requires four unsupported carries and releases, loaded toe contact during transport, and both delivered cartons at rest.

For comparison, run with `--set truck.pull_force_n=0` to hold the loaded truck upright or `--set truck.push_force_limit_n=0` to hold the truck balanced before the forward leg. Set `render.camera.follow_truck=false` for a fixed view.

## Solver scope

In the [scene](scene.py), Newton's SolverMuJoCo solves the wheel joints and contacts among the
truck, cartons, hands and floor. The hand trajectories and checks on load travel
are specific to this task. All motion uses native dynamics.
