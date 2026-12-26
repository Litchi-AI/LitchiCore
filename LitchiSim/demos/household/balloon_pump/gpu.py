"""CUDA pressure feedback and membrane state for the reciprocating pump."""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.pneumatic_batch import (
    Membrane, equilibrium_volume, gas_exchange, membrane_pressure, membrane_spec,
)

F = wp.float64


@wp.struct
class ChamberState:
    mol: F
    volume: F
    target: F
    pressure: F
    fraction: F
    injected: F
    peak_pressure: F
    peak_volume: F
    invalid: int


@wp.kernel
def _pump(
    p: Membrane, states: wp.array(dtype=ChamberState), efficiency: wp.array(dtype=F),
    cycle: wp.array2d(dtype=F), tick: int, displacement: F, gauge: F,
    initial: F, response: F, contact: bool, measured: wp.array(dtype=F),
):
    i = wp.tid()
    s = states[i]
    fraction = cycle[tick, 0]
    if contact:
        fraction = measured[i]
    retention = cycle[tick, 1]
    contract = cycle[tick, 2]
    back = wp.clamp(F(1.0) - (s.pressure - p.ambient) / gauge, F(0.0), F(1.0))
    added = displacement * efficiency[i] * wp.max(F(0.0), fraction - s.fraction) * back
    s.mol = gas_exchange(s.mol, s.volume, added, p.ambient, p.gas_rt, retention)
    eq = equilibrium_volume(p, s.mol)
    if eq <= F(0.0) or not wp.isfinite(eq) or s.mol <= F(0.0):
        s.invalid = 1
        states[i] = s
        return
    s.target = (F(1.0) - contract) * eq + contract * initial
    if s.target <= p.reference:
        s.volume = s.target
    else:
        baseline = wp.max(s.volume, p.reference)
        s.volume = baseline + response * (s.target - baseline)
    if cycle[tick, 3] > F(0.0):
        s.mol = (p.ambient + membrane_pressure(p, s.volume)) * s.volume / p.gas_rt
    s.pressure = s.mol * p.gas_rt / s.volume
    s.fraction = fraction
    s.injected += added
    s.peak_pressure = wp.max(s.peak_pressure, s.pressure - p.ambient)
    s.peak_volume = wp.max(s.peak_volume, s.volume)
    if not wp.isfinite(s.pressure) or s.volume <= F(0.0):
        s.invalid = 2
    states[i] = s


class PumpRun:
    def __init__(self, chamber, membrane, hose, robot, controls, dt, displacement, gauge,
                 vent_time, vent_tau, response_tau, *, contact=False):
        self.hose = hose
        self.p = membrane_spec(chamber, membrane)
        self.controls = controls
        self.robot = robot
        self.device = hose.device
        self.displacement = displacement
        self.gauge = gauge
        self.response = 1.0 - math.exp(-dt / response_tau)
        self.initial = chamber.volume_m3
        n = hose.num_envs
        self.contact = contact
        # The reference fixture supplies precomputed FK positions. The contact
        # fixture instead measures the piston displacement in each world.
        if contact:
            fraction = np.zeros(len(controls))
            self.measured = robot.measured
        else:
            fraction = np.array([robot.update(f) for f in controls])
            robot.update(controls[0])
            self.measured = wp.zeros(n, dtype=F, device=self.device)
        t = dt * np.arange(len(controls))
        retention = np.where(t >= vent_time, math.exp(-dt / vent_tau), 1.0)
        # The contact variant applies one increment of passive venting each
        # tick. Keep the original cumulative vent command for the FK fixture.
        contraction = 1 - retention if contact else 1 - np.exp(-np.maximum(0, t - vent_time) / vent_tau)
        table = np.column_stack((fraction, retention, contraction, t >= vent_time))
        self.cycle = wp.array(table, dtype=F, device=self.device)
        self.efficiency = wp.ones(n, dtype=F, device=self.device)
        seed = ChamberState()
        seed.mol = chamber.gas_amount_mol
        seed.volume = seed.target = seed.peak_volume = self.initial
        seed.pressure = chamber.pressure_pa
        seed.fraction = fraction[0]
        self.seed = seed
        self.states = wp.full(n, value=seed, dtype=ChamberState, device=self.device)
        self.steps = 0
        if contact:
            robot.connect(self.states, self.p.ambient)

    def step(self):
        if self.steps + 1 >= len(self.controls):
            raise RuntimeError("pump motion exhausted")
        self.hose.step()
        if self.contact:
            self.robot.advance()
        self.steps += 1
        wp.launch(_pump, len(self.states), inputs=[
            self.p, self.states, self.efficiency, self.cycle, self.steps, self.displacement,
            self.gauge, self.initial, self.response, self.contact, self.measured,
        ], device=self.device)

    def reset(self):
        self.steps = 0
        self.states.fill_(self.seed)
        self.hose.reset()
        if self.contact:
            self.robot.reset()

    def validate(self, limits, complete):
        a = self.states.numpy()
        if a["invalid"].any() or not np.isfinite(a["pressure"]).all():
            raise RuntimeError("invalid chamber state or maximum balloon stretch exceeded")
        if complete:
            good = (
                (a["peak_volume"] >= self.p.reference)
                & (a["peak_pressure"] >= limits.get("minimum_gauge_pressure_pa", 800.0))
                & (a["peak_volume"] >= self.initial * limits.get("minimum_inflated_volume_ratio", 1.2))
                & (a["volume"] <= self.initial * limits.get("maximum_vented_volume_ratio", 1.12))
                & (np.abs(a["pressure"] - self.p.ambient) <= limits.get("maximum_final_gauge_pressure_pa", 300.0))
                & (a["peak_volume"] <= self.p.reference * limits.get("maximum_stretch_ratio", 1.8)**3)
            )
            if not good.all():
                raise AssertionError(f"inflate/hold/vent failed in {int((~good).sum())}/{len(a)} worlds")
        return a
