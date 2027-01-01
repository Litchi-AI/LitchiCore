# Make pop-up toast

Lower a slice into a countertop toaster, let the rack take its weight and press the handle with an index finger. The carriage stays down after the hand withdraws. Its return spring lifts the bread above the rim when the cycle ends.

```sh
litchisim run make-pop-up-toast --headless
litchisim demo render make-pop-up-toast --out outputs/pop-up-toast
```

The [loading film](https://www.pexels.com/video/a-person-toasting-breads-7931712/) shows hand placement at 1–4 s and the lever stroke at 4–5 s. The [return close-up](https://www.pexels.com/video/close-up-of-bread-popping-out-of-a-toaster-4571347/) shows the slices rise between 4 and 5 s. The demo represents one slice. The loading hand starts with its pads in contact, as the bread arrives already held in the reference.

A free rigid slice rests on a passive sliding carriage inside an open two-slot housing. Two torque-controlled Panda arms carry articulated Wuji2 hands. The left hand releases the slice onto the rack and the right depresses the connected lever. Both use the same `PandaHand` Jacobian feedback and fixed wrist adapter as the pullback car. A bounded internal detent holds the depressed carriage for a compressed dwell. When it opens, the spring and gravity determine the return, flight and settling. The slice uses an original crust profile and crumb surface. Crust color stays fixed during the short mechanical cycle. Measurements track the rack load path, physical lever stroke, released-finger dwell, slice rise and final support. A shallow `toaster.press_m` leaves the latch unengaged.

The [OVRTX film](render_ovrtx.py) replays the recorded poses in a breakfast corner. [breakfast.py](breakfast.py) adds the counter, wall, props, lights and a closer camera move as a separate layer. [finishes.py](finishes.py) generates the crumb, crust, steel and wood maps into the output directory. Neither changes the recorded geometry or motion. Pass `--recorded-camera` for the evaluation view, which starts with both bases visible and moves in for the press and release. Pass `--bundle` to render an existing recording.

## Solver scope

The [latch](scene.py) switches a spring load using time and carriage position. These
are appliance-specific event and load rules. Check the release conditions in the
task and leave the latch out of independent solver counts.
