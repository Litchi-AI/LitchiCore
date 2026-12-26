"""Feedback-driven stages for rigid activities using Newton contact loads."""
from math import isfinite

import mujoco

from litchisim.engine.backend import host_mjcf as mjcf


def interpolate(start, end, elapsed, duration):
    """Ease a tool from one pose to another, with zero end velocities."""
    u = min(max(elapsed / duration, 0.), 1.)
    return start + (end - start) * (u * u * (3. - 2. * u))


def jerk_limited(start, end, elapsed, duration):
    """Rest-to-rest constant-jerk S-curve scaled in distance and time (normalized jerk 32)."""
    t = min(max(elapsed/duration, 0.), 1.)
    blend = (32./6.) * (t**3 - 2.*max(t-.25,0.)**3 + 2.*max(t-.75,0.)**3)
    return start + (end-start)*blend


def bounded(value, name, lower, upper):
    value = float(value)
    if not isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be in [{lower}, {upper}]")
    return value


class ContactSequence:
    """Refresh solved poses and loaded contact pairs together at each public tick."""

    def __init__(self, spec):
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mjcf.kinematics(self.model, self.data)
        self.stage = 0
        self.entered = [0.]
        self.loads = {}
        self.geom_names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.flex_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, i) for i in range(self.model.nflex)]

    @property
    def age(self):
        return self.data.time - self.entered[-1]

    def advance(self):
        self.stage += 1
        self.entered.append(float(self.data.time))

    def touches(self, first, second):
        return self.loads.get(tuple(sorted((first, second))), 0.) > 1.e-5

    def after_solve(self):
        """Optionally sample the native contact forces used for this integration step."""

    def step(self):
        self.command()
        # Contacts and force rows must refer to the same pose. Only copy
        # intermediate impulses to the host when the fixture samples them.
        if type(self).after_solve is ContactSequence.after_solve:
            mjcf.advance(self.model, self.data, refresh=True)
        else:
            mjcf.advance(self.model, self.data)
            self.after_solve()
            mjcf.evaluate(self.model, self.data)
        self.loads.clear()
        for c in self.data.contact:
            if c.efc_address < 0:
                continue
            # All scenes using this adapter specify an elliptic friction cone.
            force = self.data.efc_force[c.efc_address]
            if force > 1.e-5:
                first = self.geom_names[c.geom1] if c.geom1 >= 0 else self.flex_names[c.flex[0]]
                second = self.geom_names[c.geom2] if c.geom2 >= 0 else self.flex_names[c.flex[1]]
                key = tuple(sorted((first, second)))
                self.loads[key] = self.loads.get(key, 0.) + float(force)
        self.observe()

    def report(self):
        return {"time_s": float(self.data.time), "stage": self.stage,
                **{f"stage_{i}_s": t for i, t in enumerate(self.entered)}}
