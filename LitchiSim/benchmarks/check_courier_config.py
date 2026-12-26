"""Verify the courier material preset, CLI overrides and animation mesh without CUDA."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import yaml
from demos.household.courier_bag.bag import BagSpec
from demos.household.courier_bag.tools.physics_anim import shot_config
from litchisim.engine.runner import _apply_overrides, _parse_args


def check():
    path = Path("configs/courier_bag.yaml")
    base = yaml.safe_load(path.read_text(encoding="utf8"))
    anim = {"fps": 24, "joints": range(265)}

    def resolve(cfg):
        before = deepcopy(cfg)
        shot = shot_config(cfg, anim)
        assert before == cfg and shot_config(shot, anim) == shot
        return BagSpec.from_config(shot)

    with patch.dict("os.environ", {}, clear=True):
        spec = resolve(base)
        assert (spec.tie_peak_n, spec.tie_energy_j, spec.iterations, spec.fine_m) == (5., .015, 32, .005)
        reference = BagSpec.from_config(base, animation=True)
        legacy = deepcopy(base)
        del legacy["shot"]
        assert reference == BagSpec.from_config(legacy)
        assert (reference.tie_peak_n, reference.iterations, reference.fine_m) == (2.5, 4, .00125)
        for peak in (1., 2.5, 9.):
            cfg = deepcopy(base)
            args = _parse_args(["--set", f"tie.tie_peak_n={peak}", "--set", "solver.iterations=12"],
                               default_config=path)
            _apply_overrides(cfg, args)
            actual = resolve(cfg)
            assert (actual.tie_peak_n, actual.tie_energy_j, actual.iterations) == (peak, .015, 12)
        cfg = deepcopy(base)
        cfg["bag"]["fine_m"] = .004
        cfg["shirt"]["shirt_young_pa"] = 18000.
        cfg["film"]["bending_damping_s"] = .04
        cfg["tie"].update(tie_peak_n=4., tie_energy_j=.014)
        cfg["contact"]["stand_box"] = []
        with patch.dict("os.environ", {"A3_TIE_PEAK": "7", "A5_ITERS": "18"}):
            actual = resolve(cfg)
            assert actual.fine_m == .004 and actual.shirt_young_pa == 18000.
            assert actual.bending_damping_s == .04 and actual.stand_box == ()
            assert actual.tie_peak_n == 4. and actual.tie_energy_j == .014 and actual.iterations == 18
            assert BagSpec.from_config(cfg, animation=True).fine_m == reference.fine_m
        # Exercise every published default. Changing a preset must never
        # displace an explicit value in the same section.
        explicit = deepcopy(base)
        for section, values in base["shot"]["defaults"].items():
            explicit[section].update(values)
        for section, values in explicit["shot"]["defaults"].items():
            for key in values:
                values[key] = None
        assert resolve(explicit) == spec

        cfg["tie"]["tie_peak_n"] = 0.
        try:
            resolve(cfg)
        except ValueError as exc:
            assert "Tie" in str(exc)
        else:
            raise AssertionError("Zero peak force must be rejected")
    print("PASS courier defaults, explicit overrides and animation mesh isolation")


if __name__ == "__main__":
    check()
