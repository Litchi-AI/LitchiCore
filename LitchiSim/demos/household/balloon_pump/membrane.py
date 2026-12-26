"""Reduced-order slack unfolding, followed by elastic balloon expansion."""
import numpy as np

from litchisim.sensor.pneumatic import surface_volume_m3
from litchisim.engine.backend.custom.pneumatic import SlackMembraneCompliance as FoldedMembrane



def folded_vertices(local_vertices, faces, center, volume, reference_volume,
                    deflated_fraction=0.0004):
    """Hang a small empty latex pouch below its pinned mouth and inflate it.

    Volume controls both unfolding and envelope size. Empty latex has a short,
    narrow, nearly touching pair of walls; flattening a full-size balloon is
    insufficient. Gravity is represented by a downward shape basis, not a
    shell/gravity solve. The pressure model still determines enclosed volume.
    """
    points = np.asarray(local_vertices, dtype=float).copy()
    z_min = float(points[:, 2].min())
    height = (points[:, 2] - z_min) / np.ptp(points[:, 2])
    points[:, 2] -= z_min
    ratio = float(volume / reference_volume)
    if ratio < 1:
        deployment = float(np.clip((ratio-deflated_fraction) / (1-deflated_fraction), 0, 1))
        expansion = deployment**0.4
        width_scale = 0.20 + 0.80 * expansion
        length_scale = 1/3 + 2/3 * expansion
        thickness_scale = ratio / (width_scale * length_scale)
        neck = np.clip(height / 0.22, 0, 1)
        neck = neck * neck * (3 - 2 * neck)
        taper = 1 - (1-expansion) * 0.65 * (1-neck)
        rx = float(np.max(np.abs(points[:, 0])))
        fold = np.sin(12 * height + 4 * points[:, 0] / rx) * height
        points[:, 0] *= width_scale * taper
        points[:, 1] = thickness_scale * points[:, 1] * taper + (1-expansion)**2 * 0.0003 * fold
        points[:, 2] *= length_scale
        # A slight sideways droop in the empty tip breaks the rigid symmetry.
        points[:, 0] += (1-expansion) * 0.002 * height**2
    else:
        points *= ratio ** (1/3)
    # Rotate 180 degrees about X: the mouth is the uppermost vertex and the
    # body hangs below it, with outward triangle winding preserved.
    points[:, 1:] *= -1
    # Piecewise-linear triangles approximate the nonlinear shears. Correct
    # their enclosed volume explicitly, keeping the pinned neck unchanged.
    points[:, 1] *= volume / surface_volume_m3(points, faces)
    return np.asarray(points + center + [0, 0, z_min], dtype=np.float32)
