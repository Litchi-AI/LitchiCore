"""Loading fixture, gravity tare and gauges for a simply supported coupon."""
from math import isfinite
from numbers import Integral

import numpy as np

from litchisim.engine.backend.custom.beam import BeamEquilibrium, SupportedBeam


def positive(value, name):
    v = float(value)
    if not isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return v


def nonnegative(value, name):
    v = float(value)
    if not isfinite(v) or v < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return v


class FlexureFixture:
    roll_radius_m = .006
    support_axis_z_m = .046

    def __init__(self, cfg, *, response_device=None):
        b, f = cfg["beam"], cfg["fixture"]
        self.dt = positive(cfg["sim"]["dt"], "dt")
        self.length = positive(b["length_m"], "length_m")
        self.width = positive(b["width_m"], "width_m")
        self.thickness = positive(b["thickness_m"], "thickness_m")
        young = positive(b["young_pa"], "young_pa")
        density = positive(b["density_kg_m3"], "density_kg_m3")
        nu = float(b["poisson_ratio"])
        if not -1 < nu < .5:
            raise ValueError("poisson_ratio must be between -1 and 0.5")
        self.span = positive(f["span_m"], "span_m")
        if self.span > self.length:
            raise ValueError("span_m must fit within the coupon length")
        n = f["elements_in_span"]
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 2 or n % 2:
            raise ValueError("elements_in_span must be an even integer of at least two")
        self.control = f["control"]
        if self.control not in ("force", "displacement"):
            raise ValueError("fixture.control must be force or displacement")
        self.clearance = nonnegative(f["initial_clearance_m"], "initial_clearance_m")
        self.stroke = nonnegative(f["stroke_m"], "stroke_m")
        self.max_load = nonnegative(f["peak_load_n"], "peak_load_n")
        self.start_s = nonnegative(f["hold_before_s"], "hold_before_s")
        self.ramp_s = positive(f["ramp_s"], "ramp_s")
        self.hold_s = nonnegative(f["hold_loaded_s"], "hold_loaded_s")

        overhang = .5 * (self.length - self.span)
        outer = max(1, round(overhang * n / self.span)) if overhang else 0
        left = np.linspace(-self.length/2, -self.span/2, outer + 1)[:-1]
        right = -left[::-1]
        self.x = np.concatenate([left, np.linspace(-self.span/2, self.span/2, n + 1), right])
        self.mid = outer + n//2
        self.supports = (outer, outer + n)
        area = self.width * self.thickness
        self.beam = SupportedBeam(self.x, self.supports,
            bending_rigidity_nm2=young * self.width * self.thickness**3 / 12,
            shear_rigidity_n=(5/6) * (young / (2 * (1 + nu))) * area)
        self.gravity_load = self.beam.uniform_load(density * area * 9.81)
        self.response = self.beam.point_load_response(self.gravity_load, self.mid, device=response_device)
        self.tare = self.response.tare
        self.state = self.tare
        self.depth = self.tare.deflection_m[self.mid] - (self.clearance if self.control == "displacement" else 0.)
        self.nose_force = 0.0
        self.steps = 0
        self.peak_force = self.peak_increment = self.max_imbalance = 0.0

    @property
    def time(self):
        return self.steps * self.dt

    @property
    def axis_z(self):
        return self.support_axis_z_m + self.roll_radius_m + self.thickness/2

    @property
    def nose_z(self):
        return self.axis_z + self.thickness/2 + self.roll_radius_m - self.depth

    def load_fraction(self, time_s):
        t = time_s - self.start_s
        up = min(max(t / self.ramp_s, 0.), 1.)
        down = min(max((t - self.ramp_s - self.hold_s) / self.ramp_s, 0.), 1.)
        return up**2 * (3 - 2*up) - down**2 * (3 - 2*down)

    def step(self):
        self.steps += 1
        fraction = self.load_fraction(self.time)
        free_depth = self.tare.deflection_m[self.mid]
        if self.control == "force":
            self.nose_force = float(self.max_load * fraction)
            self.state = self.response.at_force(self.nose_force)
            self.depth = float(self.state.deflection_m[self.mid])
        else:
            self.depth = float(free_depth - self.clearance + self.stroke * fraction)
            self.state = self.response.at_depth(self.depth, unilateral=True)
            self.nose_force = self.state.constraint_force_n
        self.peak_force = max(self.peak_force, self.nose_force)
        self.peak_increment = max(self.peak_increment, self.state.deflection_m[self.mid] - free_depth)
        imbalance = self.state.support_reactions_n.sum() - self.gravity_load.sum() - self.nose_force
        self.max_imbalance = max(self.max_imbalance, abs(imbalance))

    def measurements(self):
        mid = self.state.deflection_m[self.mid]
        baseline = self.tare.deflection_m[self.mid]
        left, right = self.state.support_reactions_n
        return {"time_s": self.time, "weight_n": float(self.gravity_load.sum()),
                "tare_deflection_m": float(baseline), "midspan_deflection_m": float(mid),
                "midspan_increment_m": float(mid-baseline), "nose_force_n": self.nose_force,
                "nose_clearance_m": float(mid-self.depth), "in_contact": self.nose_force > 0,
                "left_reaction_n": float(left), "right_reaction_n": float(right),
                "peak_nose_force_n": self.peak_force, "peak_increment_m": float(self.peak_increment),
                "max_force_balance_error_n": float(self.max_imbalance)}


class FlexureBatch:
    """All sections and gauges for independent strokes or loads, driven by the same clock."""

    def __init__(self, fixture, amplitudes, *, device):
        self.fixture = fixture
        self.steps = 0
        self.dt = fixture.dt
        depth = fixture.control == "displacement"
        offset = float(fixture.tare.deflection_m[fixture.mid] - fixture.clearance) if depth else 0.0
        self.solver = fixture.response.batch(amplitudes, device=device, displacement=depth, offset=offset)

    def step(self):
        self.steps += 1
        self.solver.step(self.fixture.load_fraction(self.steps * self.dt))

    def reset(self):
        self.steps = 0
        self.solver.reset()

    def read(self):
        """Explicit synchronization for reporting only."""
        return self.solver.state.numpy()

    def snapshot_first(self):
        """Copy just world zero for the ordinary single-coupon viewer."""
        w = self.fixture
        n = len(w.x)
        row = self.solver.state[0:1].numpy()[0]
        w.steps = self.steps
        w.depth, w.nose_force, w.peak_force, w.peak_increment, w.max_imbalance = row[-5:].tolist()
        w.state = BeamEquilibrium(
            row[:n],
            row[n : 2 * n],
            row[2 * n : 2 * n + 2],
            w.nose_force if w.control == "displacement" else 0.0,
        )

    def verify(self):
        result = self.read()
        if not np.isfinite(result).all() or np.max(result[:, -1]) > 1.0e-7 * max(
            1.0, np.max(result[:, -3])
        ):
            raise RuntimeError("invalid batched beam state or unbalanced support forces")
        self.snapshot_first()
        return self.fixture.measurements()
