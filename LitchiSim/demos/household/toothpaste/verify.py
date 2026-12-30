"""Check pickup, pressure, mass transfer and separation in the brush frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .paste import BORE_LENGTH, EXIT, OFFSET, WEIGHT, YIELD
from .scene import HOLE, TIP, M


def components(x, radius):
    """Particle connectivity at a fixed spatial scale, for reporting only."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    edges = cKDTree(x).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(edges)), tuple(edges.T)), shape=(len(x), len(x)))
    _, labels = connected_components(graph, directed=False)
    return labels


def largest_group(x, radius):
    if not len(x):
        return 0.0
    return float(np.bincount(components(x, radius)).max() / len(x))


def flight(particles, ids, wrench, first):
    """Fit the released mass centre in world coordinates before touchdown."""
    window = slice(first + 1, first + 9)
    xyz = particles[window, ids].astype(float)
    if len(xyz) < 8 or not len(ids):
        return None
    # Use the same IDs for every sample, excluding earlier splatter.
    free = (xyz[:, :, 2] > 0.006).all(axis=0)
    if free.mean() < 0.88 or np.linalg.norm(wrench[window, :3], axis=1).max() > 1e-5:
        return None
    centre = xyz[:, free].mean(axis=1)
    return 2 * np.polyfit(np.arange(len(centre)) / 100, centre, 2)[0]


def evaluate(a):
    """Measure where the same particles go. This observer supplies no forces."""
    state = a["qpos"]
    start = int(a["material_start"])
    f = a["flow"]
    loads = a["loads"]
    particles = a["particles"]
    counts = a["count"]
    dv = float(a["particle_volume"])
    brush = Rotation.from_quat(state[start:, 69:73], scalar_first=True)
    head = state[start:, 66:69] + brush.apply(OFFSET)
    tube = Rotation.from_quat(state[start:, 61:65], scalar_first=True)
    tip = state[start:, 58:61] + tube.apply([TIP * M, 0, 0])
    angle = np.arccos(np.clip(brush.as_matrix()[:, 2, 2], -1, 1))

    def masks(i):
        p = particles[i, : counts[i]]
        b = brush[i].inv().apply(p - head[i])
        n = tube[i].inv().apply(p - tip[i])
        inside = (
            (n[:, 0] <= 0)
            & (np.sum(n[:, 1:] ** 2, axis=1) < (0.00275) ** 2)
            & (n[:, 0] > -0.006)
        )
        bed = (
            (np.abs(b[:, 0]) < 0.015)
            & (np.abs(b[:, 1]) < 0.007)
            & (b[:, 2] >= -0.0003)
            & (b[:, 2] < 0.010)
            & ~inside
        )
        counter = (p[:, 2] < 0.006) & ~inside & ~bed
        return b, bed, counter, inside

    _b, bed, counter, inside = masks(-1)
    unit = dv * 1e6
    retained = float(bed.sum() * unit)
    out = float(f[-1, 4] * 1e6)
    stats = masks(700 - start)
    initial_load = stats[1]
    before = unit * initial_load.sum()
    on = initial_load.nonzero()[0]
    delivered = particles[-1, on]
    on_table = float((delivered[:, 2] < 0.006).sum() * unit)
    h = stats[0][initial_load]
    length = float(np.ptp(np.percentile(h[:, 0], [1, 99])) * 1e3) if len(h) else 0.0
    height = float(np.percentile(h[:, 2], 99) * 1e3) if len(h) else 0.0
    force = a["wrench"]
    recoil = -force[700 - start : 718 - start, 2].mean()
    contact = np.flatnonzero(-force[:, 2] > 0.0003)
    active = f[:, 3] > 1e-9
    threshold = 2 * BORE_LENGTH * YIELD / HOLE
    supplied = (counts - counts[0]) * dv
    error = supplied - f[start:, 4]
    if "inlet_storage" in a:
        # Online layers have invariant thickness. The partially advanced
        # next plug stays in the die until its full mass has been supplied.
        pending = a["inlet_storage"]
        layer = round(EXIT / (float(a["dx"]) / 2)**2) * dv
        if pending.shape != counts.shape or not np.all((pending >= 0.) & (pending < layer)):
            raise ValueError("invalid online inlet storage")
        if "upstream_priming" in a:
            priming = a["upstream_priming"]
            live = a["resolved_count"]
            if not (np.all((priming == 0.) | (priming == counts[0] * dv))
                    and np.all(np.diff(priming) <= 0.)
                    and np.all(live >= 0) and np.all(np.diff(live) >= 0)):
                raise ValueError("invalid transition from unyielded bore to native particles")
            np.testing.assert_allclose(live * dv + priming, counts * dv, atol=1.e-15, rtol=0.)
            error = (live * dv + priming - counts[0] * dv) - f[start:, 4]
        error += pending
        if not np.all(np.abs(error) < 1e-12):
            raise ValueError("lost material between the pressure solve and the inlet")
        np.testing.assert_array_equal(a["applied"][1:], a["wrench"][:-1])
    airborne = (~inside & ~bed & ~counter).sum() * unit
    table = float(counter.sum() * unit)
    # Measure continuity on the way out of the tube as well as at 7 s.
    # A strand lifted clear of the head can otherwise land back on it.
    support = -force[555 - start : 610 - start, 2]
    before_drop = particles[700 - start, on]
    intact = largest_group(before_drop, 1.25 * float(a["dx"]))
    # Count overhanging material too, including pieces lost before the
    # wrist challenge. Use the entire component touching the brush once
    # the bore has moved away. Attribute material at the outlet separately.
    sample = 592 - start
    _, deposited, _, bore = masks(sample)
    radius = 1.25 * float(a["dx"])
    labels = components(particles[sample, : counts[sample]], radius)
    brush_groups = np.setdiff1d(labels[deposited], labels[bore])
    deposit = np.flatnonzero(np.isin(labels, brush_groups))
    residue = np.flatnonzero(np.isin(labels, labels[bore]))
    # Measure the material bridge independently of the display surface.
    # Bracket pinch-off to one recording interval using the main mass at
    # each end. A loose speck at the lip is not a load-bearing strand.
    bridge = None
    for i in range(sample, 554 - start, -1):
        pos, near, _, channel = masks(i)
        base = near & (pos[:, 2] < 0.003)
        if not (base.any() and channel.any()):
            continue
        group = components(particles[i, : counts[i]], radius)
        on_head = np.bincount(group[base]).argmax()
        in_tube = np.bincount(group[channel]).argmax()
        if on_head == in_tube:
            break
        offset = brush[i].inv().apply(tip[i] - head[i])
        bridge = {
            "first_separate_s": (start + i) / 100,
            "gap_mm": float(offset[2] * 1e3),
        }
    else:
        bridge = None
    lost = np.count_nonzero(particles[700 - start, deposit, 2] < 0.006)
    carried = np.count_nonzero(particles[-1, deposit, 2] < 0.006)
    drip = np.count_nonzero(particles[-1, residue, 2] < 0.006)
    travel = a["tufts"]
    peak = a["tuft_peak"]
    lateral = np.linalg.norm(travel[:, :, :2], axis=2)
    deflection = float(lateral.max())
    after = float(np.linalg.norm(travel[-1], axis=1).max())
    counter_at_load = float(unit * stats[2].sum())
    tuft_force = a["tuft_forces"]
    checks = {
        "opposed_grasps": loads[120:756, :2].min() > 0.1
        and loads[120:, 2:4].min() > 0.1,
        "both_lifted": loads[190:625, 4:6].max() < 0.001
        and state[190:625, 60].min() > 0.06
        and state[190:, 68].min() > 0.05,
        "clear_approach": f[:335, 4].max() < 1e-11,
        "pressure_driven": active.any()
        and np.all(f[active, 1] + f[active, 2] > threshold)
        and f[:, 0].max() > 0.0006,
        "counter_contact": particles[:, :, 2].min() > -0.00005,
        "tube_returned": loads[-25:, 4].mean() > 0.58
        and loads[-25:, :2].max() < 0.001
        and np.abs(state[-25:, 60] - 0.013).max() < 0.001,
        "balance": abs(error[-1]) < 1e-12
        and error.max() < 1.0e-12
        and np.all(np.diff(counts) >= 0)
        and counts[-1] <= particles.shape[1],
        "clearance": a["peak"] < 0.0006
        and a["clearance"] > 0.0005
        and loads[:, 6].max() < 0.01
        and a["arm_speed"] < 2.5,
        "resolved": np.isfinite(particles).all()
        and np.isfinite(force).all()
        and a["max_correction"] < a["dx"] * 0.5,
        "compliant": deflection > 1e-6
        and peak.max() < 0.0023
        and np.all(np.isfinite(tuft_force))
        and np.max(np.abs(tuft_force)) > 1e-5,
        "continuous_support": support.min() > 1e-4,
        "coherent": intact > 0.99,
        "loaded": 0.24 < before < 0.70
        and length > 13
        and height < 9
        and abs(recoil - before * WEIGHT * 1e-6) < 0.0015,
        "separated": len(contact) > 0
        and f[620:, 3].max() < 1.0e-10
        and np.linalg.norm(head[680 - start] - tip[680 - start]) > 0.05,
        "retained": retained > 0.24
        and retained > 0.90 * before
        and angle[-1] < 0.25
        and table < 0.16 * out,
    }
    ctrl = str(a["control"])
    diagnostic = None
    if ctrl in ("tilt", "shake"):
        off = np.flatnonzero(np.linalg.norm(force[740 - start : -1, :3], axis=1) < 1e-5)
        k = off[0] + 740 - start if len(off) else None
        accel = flight(particles, on, force, k) if k is not None else None
        in_flight = (
            largest_group(particles[k + 5, deposit], 1.25 * float(a["dx"]))
            if k is not None and k + 5 < len(particles)
            else 0.0
        )
        diagnostic = {
            "released": bool(
                checks["loaded"]
                and checks["opposed_grasps"]
                and checks["continuous_support"]
                and checks["coherent"]
                and in_flight > 0.99
                and after < 1.0e-5
                and on_table > 0.88 * before
                and retained < 0.02
                and accel is not None
                and np.linalg.norm(accel - [0, 0, -9.81]) < 0.5
            ),
            "unloaded_s": float((k + start) / 100) if k is not None else None,
            "unloaded_angle_deg": float(np.degrees(angle[k]))
            if k is not None
            else None,
            "airborne_largest_fraction": in_flight,
            "flight_accel_m_s2": accel.tolist() if accel is not None else None,
        }
    elif ctrl == "miss":
        diagnostic = {
            "missed": bool(out > 0.24 and retained < 0.02 and table > 0.7 * out)
        }
    elif ctrl == "no-squeeze":
        diagnostic = {"dry": bool(out == 0 and retained == 0 and table == 0)}
    return {
        "success": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "control": ctrl,
        "diagnostic": diagnostic,
        "out_ml": out,
        "bed_ml": retained,
        "before_test_ml": float(before),
        "loaded_then_landed_ml": on_table,
        "table_ml": table,
        "in_bore_ml": float(unit * inside.sum()),
        "elsewhere_ml": float(airborne),
        "deposited_particles": len(deposit),
        "deposit_at_table_before_challenge": int(lost),
        "deposit_at_table_final": int(carried),
        "outlet_at_table_final": int(drip),
        "pinch_off": bridge,
        "on_counter_at_load_ml": counter_at_load,
        "largest_fraction_at_load": intact,
        "min_withdrawal_support_mn": float(support.min() * 1e3),
        "max_lateral_mm": deflection * 1e3,
        "max_compression_mm": float(-travel[:, :, 2].min() * 1e3),
        "end_tip_excursion_mm": after * 1e3,
        "young_pa": float(a["young_pa"]),
        "cohesion_n_m": float(a["gamma"]),
        "primed_ml": float(unit * counts[0]),
        "flux_error_ml": float(abs(error[-1]) * 1e6),
        "ribbon_mm": length,
        "height_mm": height,
        "wall_travel_mm": float(f[:, 0].max() * 1e3),
        "pressure_kpa": float(f[:, 1].max() / 1e3),
        "flow_ml_s": float(f[:, 3].max() * 1e6),
        "first_load_s": float((contact[0] + start) * 0.01) if len(contact) else None,
        "support_mn": float(recoil * 1000),
        "tip_correction_mm": float(a["max_correction"] * 1000),
        "end_angle_deg": float(np.degrees(angle[-1])),
        "min_clearance_mm": float(a["clearance"] * 1000),
        "depth_mm": float(a["peak"] * 1000),
        "pair": str(a["peak_pair"]),
        "arm_peak_rad_s": float(a["arm_speed"]),
        "hz": int(a["hz"]),
        "shift_m": float(a["shift_m"]),
        "viscosity_pa_s": float(a["viscosity"]),
        "material_hz": int(a["rate"]),
        "cell_mm": float(a["dx"] * 1000),
        "backend": ("CUDA MuJoCo-Warp and online Newton implicit MPM" if "inlet_storage" in a
                    else "Offline host controller with CUDA Newton rigid and implicit MPM"),
        "pending_ml": float(a["inlet_storage"][-1] * 1e6) if "inlet_storage" in a else 0.,
        "upstream_priming_ml": float(a["upstream_priming"][-1] * 1e6) if "upstream_priming" in a else 0.,
        "resolved_particles": int(a["resolved_count"][-1]) if "resolved_count" in a else int(counts[-1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    with np.load(parser.parse_args().record, allow_pickle=False) as a:
        result = evaluate(a)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["success"] else 1)
