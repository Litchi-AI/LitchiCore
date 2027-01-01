# Tabletop basketball

[Watch the demonstration](../../../media/demos/tabletop-basketball.mp4)

A Franka FR3 presses the red tab with the index finger of a Sharpa Wave hand. Sliding off the edge lets the spring unload. The challenge is to put a free ball through the basket and let it roll back down the inclined court. A shorter stroke can bounce off the front of the rim. The second arm stays parked.

## Reference and reconstruction

[The tabletop game demonstration by 白米饭团熊爱](https://www.bilibili.com/video/BV1UbUZzEEHa/) shows a short banked court and a small ball launcher. The opening shot shows the overall layout. The public preview around 5 s shows a fingertip on the outer end of the paddle, a ball in the seat and a single hoop. Around 11 s a ball is at the basket. Later views show a multiple-basket variant. [A cardboard build by 脑洞作战部](https://www.bilibili.com/video/BV1C64y1Q7GH/) also shows a cup, lever and return slope. Only the public storyboard frames were available. They guide the layout, support and contact choices. The precise release timing and hidden spring geometry are inferred.

World +x runs downhill from the backboard to the finger. The estimated ball diameter is 42 mm. The ring centre is 229 mm above the desk and the court falls 146 mm per metre. The cabinet rests on four feet. One loose ball starts in the seat for each trial. Loading between trials is outside the demonstration. The paint, curved seams, court graphics and synthesized impact sounds are original. The oak scan and the ambient light map come from [Measure a board](../../industrial/measure_board/README.md). [The games room](room.py) and [the other finishes](finishes.py) are drawn by this package. The room is set dressing and takes no part in the physics. No footage or sound from the reference is included.

## Solver scope

[The default configuration](../../../configs/tabletop_basketball.yaml) runs a 54 mm stroke through [the offline simulation](simulation.py) with Newton's SolverMuJoCo on CUDA at 6000 Hz. [The controller](motion.py) uses the [insole FR3 and hand assembly](../../industrial/insole_trimming/geometry.py), a finger posture based on [Drive a nail](../../industrial/drive_nail/motion.py) and the [bead-sweeping effort limits](../../household/bead_sweeping/motion.py). Only the robot receives joint commands. Gravity, contact, friction and a passive travel limit govern the hinged paddle. The cabinet and ball both have free joints.

[The leaf spring](scene.py) uses [SupportedBeam](../../../src/litchisim/engine/backend/custom/beam.py) as in [Flip three pancakes](../../food/flip_a_pancake/bending.py). A symmetric simply supported strip under a centre force gives the compliance of two cantilevers. Each carries half the load. With centre compliance C, tip stiffness is 1/(2C). At every step, depression is the positive part of preload plus L sin(angle). The derivative of its quadratic stored energy supplies the restoring torque. The hinge and stop exchange reactions with the free base. No launch impulse is prescribed. The leaf has a single displacement mode and no separate inertia. Thickness, modulus, damping, contact stiffness and friction are estimates.

[The net](net.py) uses the [fiber network forces](../../../src/litchisim/engine/backend/custom/fibers.py) used for [marker unbundling](../../household/marker_unbundling/scene.py). Ten points attach to the rim and fifty knots translate in the cabinet frame. The model evaluates axial elasticity and damping on 130 edges. One-dimensional MuJoCo flex elements supply two-way contact with the ball. A compiler warning about missing native flex elasticity is expected because the material law runs externally. The net neglects knot friction, cord self-contact and local fibre buckling. The ball is a rigid sphere with compliant contact. Small decorative details are visual. Both shared models are reused unchanged.

## Run and check

Use Python 3.11 with `LitchiSim/` and `LitchiSim/src/` on PYTHONPATH, the registered assets, MuJoCo, Warp, NumPy, SciPy and PyYAML. Use a fresh recording path for each command.

```sh
python -m litchisim.cli.main demo assets tabletop-basketball --verify
python -m litchisim.cli.main run tabletop-basketball --headless --record "$LITCHI_OUTPUT/shot"
python -m litchisim.cli.main run tabletop-basketball --series --headless --record "$LITCHI_OUTPUT/series"
python -m litchisim.cli.main run tabletop-basketball --hover --headless --record "$LITCHI_OUTPUT/hover"
python -m litchisim.cli.main run tabletop-basketball --modulus-gpa 136 --headless --record "$LITCHI_OUTPUT/soft"
python -m litchisim.cli.main run tabletop-basketball --series --renderer-python "$OVRTX_PYTHON" --record "$LITCHI_OUTPUT/movie"
```

The travel in millimetres is the commanded descent of the fingertip reference from a height of 130 mm. Each stroke begins from a fresh state. The series uses 48, 52 and 54 mm. [The film](film.py) slows the middle shot through finger release, flight and net contact. The outer shots play in real time. It runs at 30 fps and every frame averages four consecutive recorded states, which span 0.5 ms. No state is interpolated. Textures are written to the recording directory. Calling `film()` again with the same directory, record, settings and package code renders only the missing frames. Any other call starts its own cache. Every call works in a new subdirectory and no earlier file is deleted, so the raw samples stay on disk until you remove them. Use a new directory after changing the renderer, a shared module or the robot assets, because the cache does not track those. Rendering uses OpenUSD, trimesh, pycollada, Pillow, imageio-ffmpeg and OVRTX. [The audio](sound.py) follows contact forces and lever deceleration.

[Evaluation](evaluation.py) records a valid trial separately from a made basket. The CLI returns zero for valid motion, including a cleanly simulated miss. A score requires a downward crossing through the clear rim aperture followed by net contact and passage below the net before floor contact. A normal stroke must have finger release before ball departure, free flight under gravity, return to the front tray and settling. A hover must leave the ball in the seat. The report also checks joint speeds, penetration and cabinet motion.

The JSON reports and NPZ files store the input settings, poses, velocities and forces. The eight contact channels are button, cup floor, cup lip, rim, backboard, court, front stop and net. Times are in seconds and the force channels are normal loads in newtons.
