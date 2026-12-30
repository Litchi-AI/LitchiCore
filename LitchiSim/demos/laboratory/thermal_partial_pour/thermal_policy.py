"""Shared policy contract for thermal pouring at two resolutions."""

from pathlib import Path

import torch
import yaml


def configuration():
    cfg = yaml.safe_load((Path(__file__).parents[3] / "configs/thermal_partial_pour_stirred.yaml").read_text())
    # More time under power, same glass, initial fill, heat equation and acceptance.
    cfg["sim"]["duration"] = 36.6
    cfg["stirrer"]["stop_s"] = 35.2
    return cfg


class ThermalPolicy:
    action_dim, obs_dim, dt = 2, 11, 1. / 60.

    def __init__(self, num_envs, device):
        self.cfg = configuration()
        self.cfg["sim"].update(device=str(device), num_envs=num_envs)
        self.device = str(device)
        self.n = num_envs
        self.horizon = round(self.cfg["sim"]["duration"] / self.dt)
        self.grade = self.cfg["task"]["acceptance"]
        self.target = self.grade["target_temperature_c"]
        self.held = torch.zeros(num_envs, device=device, dtype=torch.int32)

    def nominal_actions(self):
        return torch.zeros_like(self.u)

    def observe(self):
        return torch.stack((self.tick / self.horizon, self.tilt, self.src / self.s0, self.dose / self.d0,
                            self.flight / self.s0, self.spill / self.s0, (self.mean - self.target) / 40.,
                            (self.low - self.target) / 40., (self.high - self.target) / 40.,
                            self.u[:, 0], self.u[:, 1]), dim=1).float()

    def progress(self):
        mean = (self.mean - self.target).abs()
        worst = torch.maximum(self.high - self.target, self.target - self.low)
        return (-mean / 10. - worst / 20. - self.spill / .01).float()

    def outcome(self, old, bad, secure):
        g = self.grade
        good = ((self.src >= self.s0 * g["min_source_remaining_fraction"])
                & (self.retained >= self.d0 * g["min_destination_retained_fraction"])
                & (self.dose >= g["min_received_mass_kg"]) & (self.spill <= g["max_spilled_mass_kg"])
                & ((self.mean - self.target).abs() <= g["mean_tolerance_c"])
                & (self.high <= self.target + g["max_local_error_c"])
                & (self.low >= self.target - g["max_local_error_c"]))
        self.held.add_(1).masked_fill_(~good, 0)
        end = self.tick >= self.horizon
        passed = end & secure & ~bad & (self.held >= round(g["hold_seconds"] / self.dt) + 1)
        failed = bad | (end & ~passed)
        reward = self.progress() - old - .0001 * self.u.square().mean(1)
        return reward + 2. * passed - failed.float(), passed, failed
