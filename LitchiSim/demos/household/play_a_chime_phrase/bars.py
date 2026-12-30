"""Free-free metal bars seated near their first bending-mode nodes."""

import mujoco
import numpy as np
from litchisim.engine.backend.custom.beam import BeamModes, free_bending_modes, free_bending_modes_batch

WIDTH, THICKNESS = 0.024, 0.0032
DENSITY, YOUNG, POISSON = 7850.0, 200e9, 0.29
AREA, MOMENT = WIDTH * THICKNESS, WIDTH * THICKNESS**3 / 12.0
PITCHES = 1046.5023 * 2.0 ** (np.array([0, 2, 4, 5, 7, 9, 11, 12]) / 12.0)
NODES = np.linspace(-0.5, 0.5, 25)


def modes(length, *, device=None):
    """Prepare one CPU bar or a CUDA batch of bars with independent lengths."""
    parameters = dict(
        bending_rigidity_nm2=YOUNG * MOMENT,
        shear_rigidity_n=(5 / 6) * YOUNG / (2 * (1 + POISSON)) * AREA,
        line_mass_kg_m=DENSITY * AREA,
        rotary_inertia_kg_m=DENSITY * MOMENT,
        count=3,
    )
    if device is None:
        return free_bending_modes(length * NODES, **parameters)
    lengths = np.asarray(length, dtype=float)
    return free_bending_modes_batch(lengths[..., None] * NODES, device=device, **parameters)


def tuned_bars(*, device=None):
    """Tune the bar lengths, then prepare their shapes for the host fixture."""
    lengths = np.sqrt(
        (4.730**2 / (2 * np.pi * PITCHES)) * np.sqrt(YOUNG * MOMENT / (DENSITY * AREA))
    )
    if device is None:
        fundamental = np.array([modes(length).frequencies_hz[0] for length in lengths])
        lengths *= np.sqrt(fundamental / PITCHES)
        return [(length, modes(length)) for length in lengths]

    # MuJoCo needs the final lengths during model construction. Measurements
    # interpolate the transverse shapes on the host after simulation.
    fundamental = modes(lengths, device=device).frequencies_hz[:, 0].cpu().numpy()
    lengths *= np.sqrt(fundamental / PITCHES)
    batch = modes(lengths, device=device)
    frequencies = batch.frequencies_hz.cpu().numpy()
    shapes = batch.transverse_shapes.cpu().numpy()
    return [(length, BeamModes(f, q)) for length, f, q in zip(lengths, frequencies, shapes, strict=True)]


def make_bars(spec, *, device=None):
    frame = spec.body("instrument")
    bars = tuned_bars(device=device)
    for i, (length, _) in enumerate(bars):
        x = (i - 3.5) * 0.034
        for sign in (-1, 1):
            y = sign * 0.277 * length
            frame.add_geom(
                name=f"felt_{i}_{sign}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[x, y, 0.0295],
                size=[0.006, 0.0055, 0],
                mass=0.001,
                rgba=[0.15, 0.17, 0.16, 1],
                contype=0,
                conaffinity=0,
            )
        bar = frame.add_body(name=f"bar_{i}", pos=[x, 0, 0.0366])
        bar.add_joint(
            name=f"seat_{i}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            stiffness=6500,
            damping=2.4,
            range=[-0.0025, 0.0025],
        )
        bar.add_geom(
            name=f"key_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[WIDTH / 2, length / 2, THICKNESS / 2],
            mass=DENSITY * AREA * length,
            rgba=[0.79, 0.60, 0.23, 1],
        )
        for sign in (-1, 1):
            bar.add_geom(
                name=f"grommet_{i}_{sign}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, sign * 0.277 * length, 0.0019],
                size=[0.0021, 0.00042, 0],
                mass=0,
                rgba=[0.21, 0.24, 0.24, 1],
                contype=0,
                conaffinity=0,
            )
    return bars
