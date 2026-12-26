"""Read resolved contacts at the native integration rate, including sub-frame hits."""
from __future__ import annotations

from collections import deque

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf


class ImpactMonitor:
    def __init__(self, model, data, controller):
        self.m, self.d, self.arm = model, data, controller
        self.dt = model.opt.timestep
        self.face, self.cap, self.handle = (model.geom(n).id for n in ("face", "cap", "handle"))
        self.hammer = model.body("hammer").id
        self.jaws = {model.geom(s + k).id: b for s, b in (("left", 1), ("right", 2))
                     for k in ("pad", "lower", "upper")}
        self.contact = np.zeros(6)
        self.events = []
        self.pulses = []
        self.window = deque(maxlen=round(.001/self.dt))
        self.peak = self.force = self.peak_1ms = self.work = 0.
        self.last_hit = -1.
        self.lift = self.max_lift = self.max_overlap = 0.
        self.jaw_sides = self.bilateral_steps = 0
        self.first_grip = self.lift_time = None
        self.max_speed = np.zeros(9)
        self.initial_z = self.previous_z = self.face_position()[2]
        self.prestrike_depth = 0.

    def face_position(self):
        return self.d.xpos[self.hammer] + self.d.xmat[self.hammer].reshape(3, 3) @ self.arm.local

    def record(self, t, advance_before):
        d = self.d
        xyz = self.face_position()
        vz = (self.previous_z - xyz[2])/self.dt
        self.previous_z = xyz[2]
        self.lift = xyz[2] - self.initial_z
        self.max_lift = max(self.lift, self.max_lift)
        self.max_speed = np.maximum(self.max_speed, np.abs(d.qvel[:9]))
        sides = 0
        force = 0.
        for i, pair in enumerate(d.contact):
            a, b = pair.geom1, pair.geom2
            if a == self.handle or b == self.handle:
                other = b if a == self.handle else a
                if pair.efc_address >= 0 and d.efc_force[pair.efc_address] > 1.e-3:
                    sides |= self.jaws.get(other, 0)
            elif (a == self.cap and b == self.face) or (b == self.cap and a == self.face):
                mjcf.contact_force(self.m, d, i, self.contact)
                # The frame's rows are normal and tangents, directed geom1 -> geom2.
                force += (1 if a == self.cap else -1) * (pair.frame[2::3] @ self.contact[:3])
                self.max_overlap = max(self.max_overlap, -float(pair.dist))
        self.jaw_sides = sides.bit_count()
        if sides == 3:
            if self.first_grip is None:
                self.first_grip = t
            self.bilateral_steps += 1
        if self.lift_time is None and self.lift > .010:
            self.lift_time = t
        if t < self.arm.start:
            self.prestrike_depth = float(d.qpos[-1])
        self.force = max(0., float(force))
        self.window.append(self.force)
        self.peak = max(self.peak, self.force)
        # Isolate the nail's dry friction from the impulse at the cap.
        # Equality rows precede the only dry friction row in this model.
        row = d.ne
        if (d.nf != 1 or d.efc_id[row] != self.m.nv-1
                or d.efc_type[row] != mj.mjtConstraint.mjCNSTR_FRICTION_DOF):
            raise RuntimeError("expected one dry friction constraint on the nail")
        self.work -= float(d.efc_force[row]*(d.qpos[-1]-advance_before))
        if self.force > 1.:
            if t-self.last_hit > .060:
                self.events.append(dict(time_s=t, speed_m_s=float(vz),
                    offset_m=float(np.linalg.norm(xyz[:2]-self.arm.centre[:2])),
                    advance_before_m=advance_before, impulse_Ns=0., peak_N=0., peak_1ms_N=0.,
                    contact_s=0., jaws=self.jaw_sides))
            self.last_hit = t
            self.pulses.append([t, self.force, float(d.qpos[-1])])
            event = self.events[-1]
            event["peak_N"] = max(event["peak_N"], self.force)
            event["impulse_Ns"] += self.force*self.dt
            event["contact_s"] += self.dt
        if self.events:
            hit = self.events[-1]
            if t-hit["time_s"] < .040:
                if self.force <= 1.:
                    self.pulses.append([t, self.force, float(d.qpos[-1])])
                hit["peak_1ms_N"] = max(hit["peak_1ms_N"], sum(self.window)/len(self.window))
                self.peak_1ms = max(self.peak_1ms, hit["peak_1ms_N"])
            if t-hit["time_s"] <= .020:
                hit["advance_20ms_m"] = float(d.qpos[-1]) - hit["advance_before_m"]
            hit["advance_after_m"] = float(d.qpos[-1])

    def scalars(self):
        event = self.events[-1] if self.events else {}
        advance = float(self.d.qpos[-1])
        return dict(impact_count=len(self.events), impact_speed_mps=event.get("speed_m_s", 0.),
                    impact_xy_error_m=event.get("offset_m", 0.), hammer_lift_m=self.lift,
                    gripping_sides=self.jaw_sides, nail_penetration_m=self.arm.task["nail_start_m"]+advance,
                    nail_advance_m=advance, contact_force_N=self.force, peak_contact_force_N=self.peak,
                    peak_contact_1ms_N=self.peak_1ms, last_blow_peak_N=event.get("peak_N", 0.),
                    last_blow_impulse_Ns=event.get("impulse_Ns", 0.), wood_resistance_N=self.m.dof_frictionloss[-1],
                    resistance_work_J=self.work, maximum_contact_overlap_m=self.max_overlap)
