# Capillary dropper balance

[`CapillaryHydraulics.step`](../../hydraulics.py) predicts how much
liquid a dropper draws in or expels as its bulb changes volume.
The [volume balance](../../capillary_batch.py) combines gas pressure,
liquid column height and pressure outside the tip. It solves for the
liquid volume whose change matches flow through the tube.

A submerged tip allows flow in either direction. In air, liquid leaves
only when the excess pressure overcomes surface tension. The pendant
drop can detach when its weight reaches the capillary holding force.
