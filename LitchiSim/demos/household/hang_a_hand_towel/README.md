# Hang a hand towel

Take a small terry hand towel by its upper portion, carry the free end past a round rail, lower the held portion behind it, then open the hands in succession. The front panel stays longer. In the reference film a person puts a towel over a bare bathroom rail and arranges a second towel beside it. The Spruce illustrates the long and short panels in “Use a Towel Bar”. [Human demonstration](https://mixkit.co/free-stock-video/hand-of-a-man-placing-towels-on-a-clothes-rack-35928/) · [The Spruce’s towel-bar instructions](https://www.thespruce.com/how-to-hang-bathroom-towels-5323763)

```sh
litchisim run hang-a-hand-towel --headless
litchisim run hang-a-hand-towel --headless --set towel.feed_behind_m=0
litchisim demo render hang-a-hand-towel --out outputs/towel
```

The 240 × 432 mm towel weighs 52 g. Before the first frame, the two Wuji hands pinch it, draw slightly together and let the loose fabric hang under gravity. The same native MuJoCo flex and finger contacts operate during preparation and playback. All 275 fabric vertices can move. The shell resists stretching and bending, collides with itself, and transfers weight through the fingers and rail. The native capsule checks the round rail against the flex contact nodes along its span. Pressure is resolved at those nodes. At a tight bend a straight chord connecting adjacent nodes can intersect the cylinder. The thinner structural layer sets the bending response independently of the loft of the pile. Mass- and stiffness-proportional damping approximate losses during a dry, low-speed drape. The coefficients are effective values. Individual yarns, airflow and wet fabric are outside the model. [MuJoCo’s drape example](https://github.com/google-deepmind/mujoco/blob/main/model/flex/drape.xml)

The renderer interpolates the solved mesh in material coordinates and updates both faces’ normals at every captured frame. Seven subdivisions per physical edge reconstruct the pile around the measured round bar. At contact the render surface follows the cylinder between nodes and its inner pile compresses. This sub-grid curvature affects appearance only. Grip, weight transfer, slip and completion are measured on the native flex. A rounded hem, a flatter woven border and photographic colour and normal maps distinguish the pile from the stitched edge. The PBR maps follow the fabric as it folds. The scene reuses the shared ceramic tile material, contact sequencing, dexterous hands and native OVRTX capture. [Terry material and licence](../../../data/runtime/textiles/terry_hand_towel/SOURCE.md)

Success requires two opposed pinches at the start of release and sustained support after withdrawal. At a horizontal cut 22 mm below the rail, at least 70% of the sampled strips across the width must cross on opposite sides. Both hems must hang at least 50 mm below the rail on average, without touching the floor. The report includes free-hem bow and recent speed so the shape and settling can be compared independently of task success. A zero feed leaves the towel in front and lets it fall. `towel.rail_offset_m` shifts the fixture fore or aft in metres.

## Solver scope

The [scene](scene.py) uses Newton's SolverMuJoCo on CUDA for the flexible shell and rigid contacts.
Interpolation of the visible towel surface follows the solved mesh and contributes
no separate physical response.
