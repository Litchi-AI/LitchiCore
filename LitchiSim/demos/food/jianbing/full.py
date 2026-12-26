"""Run a common physical plate history through three serving shots."""

import json
from pathlib import Path

import numpy as np

from .garnish import sprinkle
from .kitchen_run import play


def score(folder):
    folder = Path(folder)

    def read(name):
        file = folder / (name + ".json")
        return json.loads(file.read_text("utf8")) if file.exists() else {}

    base = read("base")
    egg = read("egg")
    green = read("green")
    stages = [s for s in (base, egg) if s]
    below = np.load(folder / "base_end.npz")
    mask = below["h"] > 0.00025
    xx, yy = np.indices(mask.shape) - (len(mask) - 1) / 2
    coverage = float(mask[np.hypot(xx, yy) * 0.36 / len(mask) < 0.095].mean())
    set_time = (
        None
        if base["set_90_s"] is None
        else round(base["set_90_s"] - base["first_deposit_s"], 3)
    )
    checks = {
        "held_and_clear": all(
            min(s["grasp_fractions"]) > 0.98
            and not s["contacts"]
            and s["peak_contact_depth_mm"] < 0.30
            and max(s["pot_shift_mm"], s["plate_shift_mm"]) < 1.0
            for s in stages
        ),
        "finite_transfer": all(
            s["balance_error_ml"] < 0.001 and s["missed_ml"] + s["spilled_ml"] < 0.3
            for s in stages
        ),
        "batter": base["landed_ml"] > 75.0
        and base["footprint_cm2"] > 395.0
        and coverage > 0.98
        and base["peak_film_N"] > 0.01,
        "thermal_set": set_time is not None and base["set_mass_fraction"] >= 0.9,
        "egg": egg.get("landed_ml", 0) > 28.0 and egg.get("footprint_cm2", 0) > 225.0,
        "seasoning": bool(
            green
            and not green["contacts"]
            and min(green["grasp_fractions"]) > 0.98
            and green["peak_contact_depth_mm"] < 0.30
            and green["egg_volume_error_ml"] < 0.001
            and green["contact_impulse_Ns"] > 0.0
            and abs(green["load_N"] - 0.00981 * green["mass_g"]) < 0.002
            and min(green["on_by_kind"]) > 0
            and green["on_crepe"] >= green["pieces"] * 0.9
            and green["in_spoon"][0] == green["pieces"]
        ),
    }
    if egg:
        top = np.load(folder / "egg_end.npz")["h"]
        fraction = float(top[mask].sum() / max(1.0e-10, top.sum()))
        egg["fraction_over_crepe"] = fraction
        checks["egg"] = checks["egg"] and fraction > 0.91
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "seconds_to_set": set_time,
        "central_190mm_coverage": coverage,
        "base": base,
        "egg": egg,
        "seasoning": green,
    }


def make_meal(folder, cfg, control):
    folder = Path(folder)
    folder.mkdir(parents=True)
    config = {k: v for k, v in cfg.items() if k != "ml"}
    bed, first = play(folder, control=control, **config)
    if (
        first["set_mass_fraction"] >= 0.9
        and first["landed_ml"] > 0
        and not first["contacts"]
    ):
        # Off-camera utensil change. Carry the hot substrate into the next take.
        play(folder, shot="egg", previous=bed, settle=12.8, **config)
        sprinkle(
            folder,
            hz=config["hz"],
            rate=config["rate"],
            diffusivity=config["diffusivity"],
            control="level" if control == "no-sprinkle" else "default",
        )
    summary = score(folder)
    msg = json.dumps(summary, indent=2, allow_nan=False)
    (folder / "simulation.json").write_text(msg + "\n", encoding="utf8")
    print(msg)
    return summary
