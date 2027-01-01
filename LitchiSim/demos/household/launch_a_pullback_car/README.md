# Launch a pullback car

The operator grasps a four-wheeled toy on a level table, rolls it backwards, and lets it run forward. The manufacturer's illustrated **Pull Back and Release** activity shows the hand on the body, the wheels on the surface and the change in direction. The car here has its own dimensions, spring and gearing. [VTech Parent's Guide, p. 7](https://www.vtechkids.com/assets/data/products/%7B3C5F5914-5F71-4412-88F9-FBE57708995E%7D/manuals/80-528400_Press_%26_Pull_Racer_Parents_Guide.pdf) · [Mag's Toys demonstration](https://www.youtube.com/watch?v=XOpRuB0pl8Q)

```sh
litchisim run launch-a-pullback-car --headless
litchisim run launch-a-pullback-car --headless --set car.spring_nm_rad=0
litchisim demo render launch-a-pullback-car --out outputs/pullback-car
```

A seven-joint Panda carries the Wuji2 right hand on a fixed flange adapter. The shared `PandaHand` controller maps wrist pose errors to bounded joint torques with the arm Jacobian. The arm uses the registered Panda URDF inertias and collision meshes. The hand closes around a free chassis. Both passive axles turn against the existing oak tabletop material. Reverse motion of the rear axle winds a torsional spring. During the forward run its generalized torque equals the spring torque times the transmission ratio. The two gear ratios approximate a changeover gear train. The internal gear teeth and tyre deformation are unresolved.

The report records backward displacement, tyre contact time, opposed grasp time, winding, spring energy at release and forward travel after the last hand contact. The minimum accepted pull is 10 cm and the required unassisted travel is 18 cm. Set `car.pull_m=0` to omit the winding stroke. Set `car.spring_nm_rad=0` to retain the stroke and remove the stored energy. `car.start_offset_m` shifts the initial car sideways in metres. The report also gives the maximum arm torque and wrist tracking error. Payload forces pass through the tyres, grasp or axles.

## Film

`litchisim demo render` runs the simulation once and films the solved poses in a playroom set: taped track, paper ruler, low window sun. [film.py](film.py) replays the recorded triangles and poses unchanged, one per frame. The set, the procedural maps and the lights are render-only and stay clear of the car and the robot. Add `--width 1920 --height 1080` for the full-size film. `--bundle DIR` films an existing record, and `--frames FIRST LAST` limits the range; pictures already in `--out` are kept. `--original` renders the recorded camera and materials, the view to compare with footage of a real toy.

## Solver scope

The [spring transmission](scene.py) is a candidate embedded in the car controller.
Isolate wheel rotation, stored wind and gear ratio from the driving sequence, then
check the returned torque and work over a wind and release cycle.
