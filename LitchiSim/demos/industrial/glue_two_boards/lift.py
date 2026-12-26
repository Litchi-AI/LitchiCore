"""Release the vise and test the seated wet film with a short, contact-driven lift."""
from typing import NamedTuple

import numpy as np
import warp as wp

from .cell import Cell


class LiftSample(NamedTuple):
    time_s: float
    lower_mm: float
    upper_mm: float
    clearance_mm: float
    film_up_N: float
    contact_support_N: float
    hand_lower_contacts: int
    upper_grip_N: float


class Lift:
    def __init__(self, seated, film):
        self.cfg = seated.cfg["lift"]
        self.film = film
        self.cell = cell = Cell(seated.cfg, release_vise=True)
        # Build and calibrate once, using a setup pose. At release
        # activate() transfers measured joints and the last command.
        cell.target[:] = seated.target
        cell.set_press_gain(1.)
        cell.bind()
        cell.gpu.observe(frame=True)
        self.lower = cell.model.body("lower_board").id
        self.bodies = [self.lower, cell.board]
        self.jaw = cell.model.body("moving_jaw").mocapid[0]
        self.time = 0.
        self.film_force = np.zeros(3)
        self.samples = []
        self.initial_z = np.array([cell.data.xpos[b, 2] for b in self.bodies])
        self.dt = cell.dt
        self.mass = cell.model.body_mass[self.bodies].copy()
        # Preserve the grasp's friction reserve as it takes the second board's
        # weight. The dry control receives the identical finger command.
        self.load_ratio = self.mass[0]/self.mass[1]
        from .device_motion import Controller
        self.controller = Controller(self, lifting=True)
        self.controller.prepare_transfer(seated)
        self.inertia = [np.diag(cell.model.body_inertia[b]) for b in self.bodies]
        self.glue = self.pair = None

    def bind_glue(self, glue):
        """Move the native colliders with both boards and the retracting jaw."""
        from .device_lift import PairSolver

        self.glue = glue
        self.pair = PairSolver(self.film.solver)
        data = self.pair.inputs[0]
        data["ma"], data["mb"] = self.mass
        data["ia"], data["ib"] = (np.diag(i) for i in self.inertia)
        data["dt"] = self.dt
        data["opening"] = self.cfg["opening_pressure_pa"]
        self.pair.pairs.assign(self.pair.inputs)
        self.cell.gpu.film = self.film
        self.cell.gpu.pair = self.pair
        dev = self.cell.gpu.device
        self.lower_mass = wp.array([self.mass[0]], dtype=float, device=dev)
        self.lower_inv_i = wp.array(np.linalg.inv(self.inertia[0])[None], dtype=wp.mat33, device=dev)
        from .device_coupling import Coupling
        self.coupling = Coupling(self.cell, self.glue, self.film)

    def activate(self, seated, ledger):
        self.controller.activate(seated)
        # This height belongs only to the recorded lift diagnostic.
        self.initial_z[1] = seated.data.xpos[seated.board, 2]
        if self.glue is not None:
            wp.copy(self.glue.collider_mass, self.lower_mass, count=1)
            wp.copy(self.glue.collider_inv_i, self.lower_inv_i, count=1)
            wp.copy(self.coupling.data.ledger, ledger)

    @property
    def duration(self):
        return sum(self.cfg[key] for key in ("release_s", "rise_s", "hold_s"))

    def step_frame(self, frame_dt):
        cell = self.cell
        n = round(frame_dt/self.dt)
        if n != self.controller.n:
            raise ValueError("lift must follow the workcell frame rate")
        self.controller.begin(self.time)
        for _ in range(n // cell.gpu.block):
            if self.glue is not None:
                self.coupling.step(self.time)
            cell.gpu.advance_block()
            for _ in range(cell.gpu.block):
                self.time += self.dt
        metrics = cell.gpu.observe(frame=True)
        cell.data.mocap_pos[self.jaw] = cell.gpu.data.mocap_pos.numpy()[0, self.jaw]
        if self.glue is not None:
            self.coupling.observe()
        support = float(metrics[6])/n
        fingers_on_lower = int(metrics[7])
        finger_load = float(metrics[8])/n
        film_up = float(metrics[9])/n
        heights = (cell.data.xpos[self.bodies, 2]-self.initial_z)*1000
        half = self.film.ha
        vertical_extent = np.abs(cell.data.xmat[self.lower].reshape(3, 3)[2])@half
        vise = cell.cfg["scene"]["vise"]
        clearance = cell.data.xpos[self.lower, 2]-vertical_extent-vise["base_z"]-vise["jaw_height"]
        self.samples.append(LiftSample(self.time, *heights, clearance*1000, film_up, support,
                                      fingers_on_lower, finger_load))

    def report(self):
        hold_start = self.cfg["release_s"] + self.cfg["rise_s"]
        hold = [s for s in self.samples if s.time_s > hold_start+1e-7]
        if not hold:
            return {}
        return dict(upper_lift_mm=float(hold[-1].upper_mm), lower_lift_mm=float(hold[-1].lower_mm),
                    min_hold_clearance_mm=float(min(s.clearance_mm for s in hold)),
                    hold_s=len(hold)/self.cell.cfg["render"]["fps"],
                    hold_film_up_N=float(np.mean([s.film_up_N for s in hold])),
                    max_hold_contact_support_N=float(max(s.contact_support_N for s in hold)),
                    hand_lower_contacts=sum(s.hand_lower_contacts for s in self.samples),
                    min_hold_grip_N=float(min(s.upper_grip_N for s in hold)))

    def verify(self, dry, balance_error_ml):
        wet, control = self.report(), dry.report()
        target_mm = self.cfg["height_m"]*1000
        if not np.isfinite(self.samples).all() or not np.isfinite(dry.samples).all():
            raise RuntimeError("nonfinite lift record")
        weight = self.mass[0]*9.81
        if (min(wet["lower_lift_mm"], wet["upper_lift_mm"], control["upper_lift_mm"]) < .8*target_mm
                or abs(wet["upper_lift_mm"]-wet["lower_lift_mm"]) > 2.
                or wet["min_hold_clearance_mm"] < 3. or wet["min_hold_grip_N"] <= 0.
                or wet["max_hold_contact_support_N"] > .05*weight
                or abs(wet["hold_film_up_N"]-weight) > .2*weight
                or wet["hand_lower_contacts"] or control["hand_lower_contacts"]
                or max(abs(s.lower_mm) for s in dry.samples) > 1.
                or self.cell.peak_arm_speed_ratio > 1. or balance_error_ml > 1e-6):
            raise RuntimeError(f"lift verification failed: wet={wet}, dry={control}, volume error={balance_error_ml}")
