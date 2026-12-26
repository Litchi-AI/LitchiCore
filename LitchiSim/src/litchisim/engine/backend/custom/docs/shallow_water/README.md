# Shallow water on a moving bed

[`step`](../../shallow_water.py) predicts water depth and flow over a
moving bed. Differences in surface height and the bed's effective
acceleration drive flow between cells. Only water above the higher
of the two bed elevations can cross their boundary.

Outgoing transfers are limited to the water available in each cell.
A level surface stays still under vertical gravity, even over a step.
With sealed sides and no sources, sloshing conserves total volume.
