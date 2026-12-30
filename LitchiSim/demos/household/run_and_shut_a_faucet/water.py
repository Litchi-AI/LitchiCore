"""Render the continuous aerated stream at the parcel positions measured in flight."""

import numpy as np

from litchisim.engine.frontend import HeadlessFrontend

from demos.food.press_a_pot_of_coffee.appearance import glass

from .basin import DRAIN_Z, NOZZLE


def show_water(setup, world):
    register, snapshot = setup.register, setup.snapshot
    n, m = 72, 32
    ang = np.arange(m) * 2 * np.pi / m
    i = np.arange(n - 1)[:, None] * m + np.arange(m)
    j = i - i % m + (i % m + 1) % m
    faces = np.vstack(
        (
            np.c_[i.ravel(), (i + m).ravel(), j.ravel()],
            np.c_[j.ravel(), (i + m).ravel(), (j + m).ravel()],
        )
    )

    def geometry():
        hidden = np.broadcast_to(NOZZLE, (n, m, 3)).copy()
        if len(world.jet.points) < 2:
            return hidden.reshape(-1, 3)
        line = next(iter(world.jet.centerlines()), None)
        if line is None:
            return hidden.reshape(-1, 3)
        xyz, radii = line
        depth = np.linspace(xyz[0, 2], max(xyz[-1, 2], DRAIN_Z), n)
        r = np.interp(-depth, -0.5 * (xyz[:-1, 2] + xyz[1:, 2]), radii)
        # Fine longitudinal ridges describe the aerator, without discontinuities between parcels.
        a = ang[None, :]
        travel = np.maximum(0.0, NOZZLE[2] - depth)
        speed = max(0.05, world.rate / (np.pi * world.jet.outlet_radius**2))
        age = (np.sqrt(speed**2 + 2 * 9.81 * travel) - speed) / 9.81
        phase = 2 * np.pi * 8 * (world.data.time - age[:, None])
        rad = r[:, None] * (
            1.0
            + 0.04 * np.cos(9 * a + 21.0 * travel[:, None])
            + 0.035 * np.sin(3 * a + phase)
        )
        return np.stack(
            np.broadcast_arrays(
                NOZZLE[0] + rad * np.cos(a), NOZZLE[1] + rad * np.sin(a), depth[:, None]
            ),
            axis=-1,
        ).reshape(-1, 3)

    def add(fe):
        register(fe)
        initial = np.tile([0.0, 0.0, 0.0], (n * m, 1))
        for k in range(n):
            initial[k * m : (k + 1) * m] = (
                np.c_[
                    0.006 * np.cos(ang),
                    0.006 * np.sin(ang),
                    np.full(m, -0.2 * k / (n - 1)),
                ]
                + NOZZLE
            )
        fe.add_deformable_mesh(
            "running_water", initial, faces, color=(0.84, 0.90, 0.89), solid=True
        )
        fe.add_deformable_mesh(
            "aerated_core", initial, faces, color=(0.94, 0.94, 0.90), solid=True
        )
        if hasattr(fe, "set_source_metadata"):
            fe.set_source_metadata(
                "running_water", {"pbr": glass(1.333, (0.998, 0.999, 1.0), 0.0, 0.025)}
            )
            fe.set_source_metadata(
                "aerated_core", {"pbr": {"roughness": 0.68, "opacity": 0.91}}
            )

    def update(fe, t):
        if isinstance(fe, HeadlessFrontend):
            return
        snapshot(fe, t)
        skin = geometry()
        core = skin.copy()
        excess = np.clip(world.rate / world.max_rate if world.max_rate else 0.0, 0, 1)
        core[:, :2] = NOZZLE[:2] + (0.14 + 0.73 * excess) * (core[:, :2] - NOZZLE[:2])
        for name, verts in (("running_water", skin), ("aerated_core", core)):
            fe.update_mesh(name, verts)
            fe.update_pose(name, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    setup.register, setup.snapshot = add, update
    return setup
