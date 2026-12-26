"""Map measured quantities to the corresponding reset channels in each mechanism."""
import torch


def _stock(thickness, height):
    return {"slice_m": (2, .91*thickness, 1.09*thickness),
            "stock_height_m": (1, .92*height, 1.08*height),
            "friction": (4, .31, .49)}


# (channel, lower endpoint, upper endpoint). Unspecified channels remain randomized.
PARAMETERS = {
    "E222": {"panel_node_kg": (0, .00063, .00082), "friction": (1, .30, .50),
             "offset_m": (2, -.024, .024)},
    "E482": _stock(.0085, .040),
    "E486": {"thickness_m": (0, .025, .028), "radius_m": (1, .064, .069),
             "modulus_pa": (2, 39000., 45000.)},
    "E617": {"pitch_m": (4, .00082, .00098), "source_v": (6, 2.87, 3.33)},
    "R002": {"pitch_m": (4, .00350, .00370), "clearance_m": (5, .00143, .00197)},
    "E607": {"depth_m": (4, .0215, .0225), "clearance_m": (5, .00073, .00097)},
    "R005": {"friction": (14, .10, .37)},
    "E651": _stock(.0042, .040),
    "N0676": {"red_radius_m": (1, .042, .046), "ivory_radius_m": (2, .042, .046),
              "friction": (15, .38, .54)},
    "N0644": {"flow_ml_per_tick": (14, 4.7, 5.5), "film_ml": (15, 13., 15.)},
    "N0771": {"radius_m": (0, .078, .087), "viscosity_scale": (1, .96, 1.04)},
    "N0546": _stock(.015, .016),
}


def channels(task, params):
    result = {}
    for name, value in params.items():
        if name not in PARAMETERS[task]:
            raise ValueError(f"Unknown {task} parameter {name!r}. Available: {list(PARAMETERS[task])}")
        i, lo, hi = PARAMETERS[task][name]
        if not lo <= value <= hi:
            raise ValueError(f"Expected {name} in [{lo:g}, {hi:g}]")
        result[i] = (value-lo)/(hi-lo)
    return result


def overrides(task, params, device):
    if not params:
        return None
    mapped = channels(task, params)
    values = torch.tensor([mapped.get(i, -1.) for i in range(16)], device=device)
    return values >= 0, values
