"""Run the Newton CUDA simulation and measure the two load paths."""

import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .geometry import build
from .station import DURATION, run
from .verify import contour


class Measurements:
    def __init__(self, m):
        self.n = 0
        self.both = 0
        self.peak_force = np.zeros(4)
        self.peak_depth = 0.0
        self.peak_arm = 0.0
        self.peak_hand = 0.0
        self.max_chip_speed = 0.0
        self.final_table = np.zeros(3)
        self.final_grips = np.zeros(4)
        self.labels = [m.geom(i).name for i in range(m.ngeom)]
        self.arm = np.r_[0:7, 29:36]
        self.hand = np.r_[7:29, 36:58]
        self.metrics = []
        self.peak_hold_depth = 0.0
        self.chip_heights = []
        self.max_tilt = 0.0

    def __call__(self, m, d, t):
        # No tool or workpiece actuator, force control or constraint servo.
        if len(self.labels) != m.ngeom:
            self.labels = [m.geom(j).name for j in range(m.ngeom)]
        if m.nu or m.neq or np.any(d.xfrc_applied) or np.any(d.qfrc_applied[58:]):
            raise RuntimeError("Unexpected external load or actuator")
        if np.any(d.warning.number):
            raise RuntimeError("MuJoCo solver warning")
        self.peak_depth = max(self.peak_depth, -d.contact.dist.min(initial=0))
        self.peak_arm = max(self.peak_arm, abs(d.qfrc_applied[self.arm]).max())
        self.peak_hand = max(self.peak_hand, abs(d.qfrc_applied[self.hand]).max())
        self.n += 1
        if self.n % round(0.01 / m.opt.timestep) != 0:
            return
        self.max_tilt = max(
            self.max_tilt, np.arccos(np.clip(d.xmat[m.body("insole").id, 8], -1, 1))
        )
        f = np.empty(6)
        # left thumb, other left fingers, right handle 0 and right handle 1
        grips = np.zeros(4)
        support = np.zeros(3)
        for i, (u, v) in enumerate(d.contact.geom):
            a, b = self.labels[u], self.labels[v]
            mjcf.contact_force(m, d, i, f)
            if a.startswith(("left", "right")) or b == "table":
                a, b = b, a
            if b.startswith(("left_", "right_")):
                self.peak_hold_depth = max(self.peak_hold_depth, -d.contact.dist[i])
            if a.startswith("foam_") and b.startswith("left_"):
                grips[int("thumb" not in b)] += f[0]
            if a.startswith("grip_") and b.startswith("right_"):
                grips[2 + int(a[-1])] += f[0]
            if a == "table":
                if b.startswith("foam_"):
                    support[2 if int(b.removeprefix("foam_")) >= 5 else 0] += f[0]
                if b.startswith(("grip_", "blade_")):
                    support[1] += f[0]
        self.peak_force = np.maximum(self.peak_force, grips)
        if grips.min() > 0.02 and support[:2].max() < 0.01:
            self.both += 0.01
        if t > DURATION - 0.4:
            self.final_table = np.maximum(self.final_table, support)
            self.final_grips = np.maximum(self.final_grips, grips)
        chips = (m.nq - 73) // 7
        self.chip_heights.append(d.xipos[m.nbody - chips :, 2].copy())
        if chips:
            speed = np.linalg.norm(d.qvel[71:].reshape(-1, 6)[:, :3], axis=1)
            self.max_chip_speed = max(self.max_chip_speed, speed.max())
        self.metrics.append([d.time, *grips, *support])


def simulate(control, strength, shift, dt):
    if not 0.0 < dt <= 0.001 or not np.isclose(0.01 / dt, round(0.01 / dt)):
        raise ValueError("Use an integration step <=1 ms dividing 10 ms")
    if not np.isfinite(strength) or strength <= 0 or not np.isfinite(shift):
        raise ValueError("Use a positive shear strength and finite lateral shift")
    m = build(dt, shift)
    measured = Measurements(m)
    frames, toe = run(
        m, observe=measured, control=control, strength=strength, shift=shift
    )
    times = np.arange(len(frames)) * 0.02
    metrics = np.array(measured.metrics)
    count = len(toe.events)
    events = np.array(toe.events).reshape(-1, 5)
    planes = np.array(toe.planes).reshape(-1, 4)
    heights = np.zeros((len(metrics), count))
    for row, z in enumerate(measured.chip_heights):
        heights[row, : len(z)] = z
    points = toe.points
    path = contour(points, planes)
    summary = {
        "strength_pa": strength,
        "control": control,
        "shift_m": shift,
        "dt": dt,
        "cuts": count,
        "break_times_s": events[:, 0].tolist(),
        "opposed_loads_n": events[:, 2].tolist(),
        "max_opposed_normal_n": toe.peak_load,
        "max_shear_pa": toe.peak_shear,
        "shear_areas_mm2": (events[:, 1] * 1e6).tolist(),
        "offcut_g": events[:, 3].sum() * 1e3,
        "trim_mm": (np.max(toe.initial[:, 0]) - np.max(points[:, 0])) * 1e3,
        **path,
        "robot_depth_10ms_mm": measured.peak_hold_depth * 1000,
        "insole_tilt_deg": np.degrees(measured.max_tilt),
        "peak_grips_n": measured.peak_force.tolist(),
        "both_unsupported_s": measured.both,
        "maximal_penetration_mm": measured.peak_depth * 1000,
        "arm_peak_nm": measured.peak_arm,
        "finger_peak_nm": measured.peak_hand,
        "hinge_max_rad": frames[:, 65].max(),
        "insole_lift_m": frames[:, 68].max() - frames[0, 68],
        "insole_z_at_2s_m": frames[100, 68],
        "shears_lift_m": frames[:, 60].max() - frames[0, 60],
        "chip_falls_m": (heights.max(0) - heights[-1]).tolist(),
        "chip_peak_mps": measured.max_chip_speed,
        "table_after_release_n": measured.final_table.tolist(),
        "grip_after_release_n": measured.final_grips.tolist(),
    }
    record = {
        "qpos": frames,
        "times": times,
        "events": events,
        "planes": planes,
        "strength_pa": strength,
        "metrics": metrics,
        "heights": heights,
        "initial": toe.initial,
        "retained": points,
    }
    for i, (stock, chip) in enumerate(zip(toe.snapshots, toe.chips, strict=True)):
        record[f"stock_{i}"] = stock
        record[f"chip_{i}"] = chip
    return record, summary
