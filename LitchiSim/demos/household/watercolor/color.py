"""Two finite, conservative transfers with the shared CUDA surface film.

The wet brush receives from a single moist pan. The paper then receives from
the mobile film in the brush. Surface poses and pressure come from the solved
tuft contacts. The two passes share a perfectly mixed brush reservoir at lift.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from litchisim.engine.backend.custom.surface_film import SurfaceFilm
from litchisim.engine.backend.custom.surface_film_batch import PadInputs

from .scene import WELLS, M

DX = 0.00035
CONCENTRATION = 35.0  # kg/m^3 in a wet wash
DEVICE = "cuda:0"


def film(cells, receiver, depth, density, uptake, capacity, scrub):
    bounds = np.array([-0.5, 0.5]) * cells * DX
    nx, ny = map(int, receiver)
    settings = {
        "resolution_m": DX,
        "x_m": bounds,
        "y_m": bounds,
        "viscosity_Pa_s": 0.065,
        "density_kg_m3": 1050,
        "pigment_kg_m3": density,
        "pressure_scale_Pa": 1700.0,
        "uptake_s_inv": uptake,
        "scrub_m_inv": scrub,
        "entrainment": 0.0,
    }
    pad = {
        "nx": nx,
        "ny": ny,
        "width_m": nx * DX,
        "length_m": ny * DX,
        "initial_water_m3": 0.0,
        "capacity_m3": capacity,
    }
    src = SurfaceFilm(settings, pad, initial_depth=depth)
    return src.batch(1, device=DEVICE), src


def pressure(xy, load, origin, shape, sigma=1.43):
    # Spread each bundle load over a finite radius on the receiving surface.
    ij = np.floor((xy - origin) / DX).astype(int)
    field = np.zeros(shape)
    valid = np.all((ij >= 0) & (ij < shape), axis=1)
    np.add.at(field, tuple(ij[valid].T), load[valid])
    return gaussian_filter(field, sigma=sigma, truncate=2.6)


def step(batch, dt, center, load, velocity):
    x = PadInputs.from_numpy(
        [[*center, 0]],
        np.eye(3)[None],
        load.reshape(1, -1),
        [[*velocity, 0]],
        device=DEVICE,
    )
    batch.step(dt, x)


def color(data):
    hz = int(data["film_hz"])
    force = data["loads"]
    xy = data["pos"]
    slip = data["slip"]
    surface = data["surface"]
    pans = np.unique(surface[surface >= 0])
    if len(pans) > 1:
        raise ValueError("Only a single-colour test is supported")
    pan = int(pans[0]) if len(pans) else -1
    paper = np.flatnonzero(surface == -1)
    pickup = np.flatnonzero(surface >= 0)
    if len(pickup) and len(paper) and pickup[-1] >= paper[0]:
        raise ValueError("Expected one dip followed by the swatch")
    water = pigment = error = 0.0
    gain = np.zeros(len(force))
    if len(pickup):
        depth = 0.0 if str(data["control"]) == "dry" else 0.00022
        shape = np.array([38, 38])
        batch, src = film(
            50,
            shape,
            lambda x, y: depth * (x * x + y * y < 0.00822**2),
            CONCENTRATION,
            8.0,
            35.0e-9,
            15.0,
        )
        for i in range(pickup[0], pickup[-1] + 1):
            if surface[i] != pan:
                continue
            relative = xy[i] - WELLS[pan, :2] * M
            center = (relative * force[i, :, None]).sum(0) / force[i].sum()
            field = pressure(relative, force[i], center - shape * 0.5 * DX, shape)
            step(batch, 1 / hz, center, field, slip[i])
            gain[i] = batch.fields.dirt_load.numpy().sum()
        error = max(error, float(batch.validate()[0, 1]))
        loaded = batch.read_environment(0)
        water = loaded["load"].sum()
        pigment = loaded["dirt_load"].sum()
        error = max(
            error, abs(src.initial_dirt - loaded["pigment"].sum() * src.area - pigment)
        )
    if len(paper):
        active = xy[paper][force[paper] > 0]
        # Sparse crop of the paper in its own local coordinates.
        low = np.floor(active.min(0) / DX) - 6
        high = np.ceil(active.max(0) / DX) + 6
        shape = (high - low).astype(int)
        origin = low * DX
    else:
        shape = np.array([4, 4])
        origin = np.zeros(2)
    images = []
    frames = []
    paper_mass = np.zeros(len(force))
    remaining = pigment
    passed = 0.0
    if len(paper) and water > 0:
        # A pre-wetted bundle redistributes mobile wash among the hairs.
        def mobile(x, y):
            profile = np.exp(-(x * x + y * y) / (2 * 0.0033**2))
            return profile * (water / (DX**2 * profile.sum()))

        batch, src = film(
            36,
            shape,
            mobile,
            pigment / water,
            1.08,
            shape.prod() * DX**2 * 0.000082,
            26.0,
        )
        for i in range(paper[0], paper[-1] + 1):
            center = (force[i] @ xy[i]) / force[i].sum() if surface[i] == -1 else origin
            field = pressure(xy[i], force[i], origin, shape)
            step(batch, 1 / hz, origin + 0.5 * shape * DX - center, field, -slip[i])
            # Include the final material step of each contact so the 100 Hz
            # samples never report a late mass change after the brush lifts.
            lift = i == paper[-1] or (surface[i] == -1 and surface[i + 1] != -1)
            if i % (hz // 100) == 0 or lift:
                sample = batch.fields.dirt_load.numpy().reshape(tuple(shape))
                images.append((sample.T / DX**2).astype(np.float32))
                frames.append(i / hz)
                paper_mass[i] = sample.sum()
        error = max(error, float(batch.validate()[0, 1]))
        result = batch.read_environment(0)
        remaining = result["pigment"].sum() * src.area
        passed = result["dirt_load"].sum()
        error = max(error, abs(pigment - remaining - passed))
    if not images:
        images = [np.zeros(tuple(shape[::-1]), np.float32)]
        frames = [0.0]
    held = np.maximum.accumulate(gain) - np.maximum.accumulate(paper_mass)
    return {
        "images": np.array(images),
        "frames": np.array(frames),
        "origin": origin,
        "dx": DX,
        "pan": pan,
        "water_m3": water,
        "loaded_kg": pigment,
        "paper_kg": passed,
        "remaining_kg": remaining,
        "mass_error_kg": error,
        "held_kg": held,
    }
