# Zip-tie rod bundling

## Default prethreaded pull

The Panda follows the wrist path in `cinch.motion`. The fourth column
interpolates the finger joints. The solver determines advance and seating
from the skin contacts and available traction at each step.

| Time | Action |
| --- | --- |
| 0.00–0.32 s | Show the assembled arm, open hand and exposed tail. |
| 0.32–2.05 s | Descend behind the tip and approach along the strip. |
| 2.05–2.92 s | Oppose the two pads and build grip. |
| 2.92–5.03 s | Withdraw the wrist while following the descending lock. |
| 5.03–5.40 s | Hold under load. |
| 5.40–5.89 s | Open the grip, allowing the pawl to carry the tension. |
| 5.89–7.00 s | Clear the strip and raise the hand. |

## Earlier two-arm zip-tie timeline

Five rods are fixed at both ends. A flexible strap starts as a shallow arc near
the tabletop, below the rods. Driver A lifts the lock side; driver B brings the free
end over the rods, through the lock and into a pull. The Panda poses visualize
these prescribed drivers; their fingers do not solve the grasp contacts.

| Phase | Time | Driver action |
| --- | --- | --- |
| Initial view | 0.00–1.00 s | Show the rod fixtures and initially open strap. |
| A approaches the lock | 0.70–2.50 s | Approach and establish the lock-side endpoint constraint. |
| A lifts and positions the lock | 2.50–5.60 s | Rotate the lock and bring it beside the rods. |
| B approaches the free end | 5.60–7.20 s | Establish the tail-side endpoint constraint. |
| Wrap over the rods | 7.20–10.20 s | Move the tail above the workpiece. |
| Align the tail | 10.20–13.20 s | Approach the lock's entry funnel. |
| Thread the lock | 13.20–16.20 s | Feed through the idealized aperture. Capture is measured from geometry. |
| Pull and position the lock | 16.20–22.80 s | Pull the tail while moving the lock closer to the rods. |
| Hold | 22.80–27.00 s | Continue integration and check that the threaded loop remains around all rods. |

In the earlier `mode: physics` / `physics.motion_model: gripper_driven` route,
free strap nodes use fixed rest lengths, bending/plastic-memory constraints,
damping, scaled gravity and rod/block/table contact projections. Frame-motion
clamping, target-curve bend mixing and whole-tail target pinning are disabled.
A swept point/capsule guard limits rod crossings during constraint updates.
The slot and ratchet are local constraints; individual teeth are not modeled.

The OVRTX recorder exports these solver nodes directly. The legacy storyboard
export remains a separate authored presentation route. Neither phase names nor
Panda visualization establish robot manipulation success; see the model
boundaries and measured geometric checks in [README.md](README.md).
