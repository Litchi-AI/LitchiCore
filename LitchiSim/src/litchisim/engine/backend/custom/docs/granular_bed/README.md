# Dry granular bed redistribution

[`GranularBed`](../../granular_bed.py) predicts how a tool pushes a
shallow bed of grains and what force the tool feels. Each grid cell
stores material depth. Penetration and velocity determine the normal
load and sliding friction. The tool pushes material outward, with more
moving in the direction of slip.

Where a slope exceeds the angle of repose, material moves downhill to
neighbouring cells. Each transfer subtracts and adds the same amount,
so the total volume in a closed bed stays constant.
