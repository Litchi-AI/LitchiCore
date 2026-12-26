# Ballistic jet transport

[`advect`](../../slender_jet.py) follows small volumes of liquid in
free flight. Gravity changes each section's velocity and position. As
it crosses the receiver opening from above, the intersection point
determines whether it entered. A section inside counts as captured when
it reaches the liquid level. One outside counts as lost when it reaches
the floor. With no overflow, the emitted volume equals the volume in
flight plus the captured and lost volumes.
