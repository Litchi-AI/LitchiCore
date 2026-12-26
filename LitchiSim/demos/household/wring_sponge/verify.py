"""Measure support transfer, recovery and water delivery from the recording."""

import numpy as np

from .motion import OFFSET
from .scene import BOWL, PICK, N, R
from .simulate import FLOW_HZ, FPS


def evaluate(d):
    trace = d["trace"]
    t, vol, internal, held, pressure, thumb, others, base = trace[:, :8].T
    airborne, catch, miss, change, drawn, displaced, immersion = d["ledger"].T
    error = np.abs(internal + held + airborne + miss + change)
    entering = np.flatnonzero(immersion > 0.0)
    pickup = (t < 2.7 + OFFSET) & (t >= 1.8)
    dry = internal[0] + held[0] == 0.0
    delta = np.diff(drawn, prepend=0.0)
    uptake_ok = (delta >= -1.0e-15).all() and (delta[immersion == 0.0] <= 1.0e-15).all()
    soaked = bool(
        dry and uptake_ok and drawn[pickup].max() > 0.0001 and immersion.max() > 0.25
    )
    retained = d["load"].sum(axis=(1, 2, 3))
    storage = np.abs(internal[:: FLOW_HZ // FPS] - retained).max()
    xy = d["xyz"].mean(axis=1)
    transit = (t >= 1.8) & (t < 6.4 + OFFSET)
    first = (t >= 2.7 + OFFSET) & (t < 4.2 + OFFSET)
    second = (t >= 4.4 + OFFSET) & (t < 5.62 + OFFSET)
    j = round((4.32 + OFFSET) * FLOW_HZ)
    k = round(OFFSET * FPS)
    drips = float(catch[round((2.68 + OFFSET) * FLOW_HZ)] * 1e6)
    a = float(catch[j] * 1e6) - drips
    b = float((catch[-1] - catch[j]) * 1e6)
    p = d["xyz"].reshape(-1, *N, 3)
    width = 1000 * (
        2 * R + np.linalg.norm(p[:, -1, 3:5, 1] - p[:, 0, 3:5, 1], axis=-1).mean(axis=1)
    )
    above_bowl = np.linalg.norm(
        xy[k + round(2.65 * FPS) : k + round(5.6 * FPS), :2] - BOWL[:2], axis=1
    )
    restored = np.linalg.norm(xy[-1] - PICK)
    releases = np.flatnonzero(d["tips"][:, :, 6].sum(1) > 0)
    lifted = (
        base[transit].max() < 0.01
        and np.minimum(thumb[transit], others[transit]).min() > 0.1
        and xy[:, 2].max() > 0.16
        and above_bowl.max() < 0.06
    )
    returned = (
        base[-25:].mean() > 0.24
        and (thumb[-25:] + others[-25:]).max() < 0.01
        and restored < 0.022
        and vol[-1] > 0.96
    )
    delivers = a > 2.0 and b > 0.5 and b < a
    balance = (
        error.max() < 1e-11
        and abs(catch - drawn - change).max() < 1e-11
        and uptake_ok
        and storage < 1.0e-11
        and np.min(d["load"]) >= 0.0
    )
    contained = (miss[-1] + airborne[-1]) < 1.0e-11
    intact = (
        d["min_J"] > 0.07 and d["max_indent"] < 0.0015 and not len(d["other_contacts"])
    )
    young, friction = d["material"].transpose(2, 0, 1)
    grip_mu, speed, shear = d["grip"].T
    # Compare acquisition and the last portion of the lift before wringing.
    loaded = (t >= OFFSET + 1.55) & (t < OFFSET + 2.68)
    contacts = loaded & (thumb > 0.1) & (others > 0.1)
    result = {
        "dry_young_pa": float(young[0].mean()),
        "min_mean_young_pa": float(young.mean(axis=1).min()),
        "dry_friction": float(friction[0].mean()),
        "min_local_friction": float(friction.min()),
        "lift_contact_mu": float(grip_mu[contacts].mean()) if contacts.any() else None,
        "lift_contact_travel_mm": float(speed[loaded].sum() * 1000 / FLOW_HZ),
        "peak_total_shear_n": float(shear.max()),
        "success": bool(
            lifted
            and soaked
            and returned
            and delivers
            and balance
            and contained
            and intact
        ),
        "lifted": bool(lifted),
        "released": bool(lifted and returned),
        "balance_ok": bool(balance),
        "contained": bool(contained),
        "initial_ml": float((internal[0] + held[0]) * 1e6),
        "initial_pool_ml": float(d["pool_initial"] * 1e6),
        "soaked": soaked,
        "first_immersion_s": float(t[entering[0]]) if len(entering) else None,
        "last_immersion_s": float(t[entering[-1]]) if len(entering) else None,
        "peak_immersion_fraction": float(immersion.max()),
        "peak_displaced_ml": float(displaced.max() * 1e6),
        "absorbed_ml": float(drawn[-1] * 1e6),
        "drips_before_wring_ml": drips,
        "first_ml": a,
        "second_ml": b,
        "delivered_ml": float(catch[-1] * 1e6),
        "spilled_ml": float(miss[-1] * 1e6),
        "in_flight_ml": float(airborne[-1] * 1e6),
        "surface_ml": float(held[-1] * 1e6),
        "remaining_ml": float(internal[-1] * 1e6),
        "pool_change_ml": float(change[-1] * 1.0e6),
        "balance_error_ml": float(error.max() * 1.0e6),
        "first_release_s": float(t[releases[0]]) if releases.size else None,
        "last_release_s": float(t[releases[-1]]) if releases.size else None,
        "volume_ratios": [
            float(vol[first].min()),
            float(vol[j]),
            float(vol[second].min()),
            float(vol[-1]),
        ],
        "middle_width_mm": [
            float(width[0]),
            float(width[k + 70 : k + 99].min()),
            float(width[k + 108]),
            float(width[k + 110 : k + 137].min()),
            float(width[-1]),
        ],
        "minimum_volume_ratio_per_tet": float(d["min_J"]),
        "peak_pressure_pa": float(pressure.max()),
        "peak_normal_N": [float(thumb.max()), float(others.max())],
        "peak_torque_Nm": [float(d["arm_peak"]), float(d["hand_peak"])],
        "peak_hand_overlap_mm": float(1000 * d["max_indent"]),
        "peak_height_mm": float(xy[:, 2].max() * 1000),
        "return_error_mm": float(restored * 1000),
        "other_contacts": d["other_contacts"].tolist(),
    }
    return result
