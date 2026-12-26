"""Reduced compliant disk. Radial strips and the free center exchange forces in MuJoCo."""

import mujoco
import numpy as np

from litchisim.engine.backend.custom.beam import SupportedBeam
from litchisim.engine.backend.mujoco_contacts import bounded


SECTORS = 8
ROOT = 0.027
PAD = 0.046
RADIUS = 0.067
PAD_MASS = 0.0036


def angular_stiffness(params):
    """Static condensation of a radial Timoshenko strip into a rotational spring.

    A simply supported beam under its middle point load is two cantilevers by
    symmetry. Each takes half the load. Keep the transverse compliance at the
    pad centre when replacing a cantilever with a finite-angle spring hinge.
    """
    young = bounded(params["young_pa"], "pancake.young_pa", 2000.0, 100000.0)
    thickness = 0.011
    width = 2 * np.pi * PAD / SECTORS
    length = PAD - ROOT
    beam = SupportedBeam(
        np.linspace(-length, length, 13),
        (0, 12),
        bending_rigidity_nm2=young * width * thickness**3 / 12,
        shear_rigidity_n=(5 / 6) * young / (2 * (1 + 0.32)) * width * thickness,
    )
    return 0.5 * length**2 / beam.point_load_response(np.zeros(13), 6).compliance


def add_rim(spec, suffix, index, stiffness, damping_ratio):
    """One sector per contact region. The center, unlike the rim, stays planar."""
    center = spec.body("cake" + suffix)
    bit = 1 << (1 + index)
    names = []
    for i in range(SECTORS):
        theta = 2 * np.pi * i / SECTORS
        name = f"rim{suffix}_{i}"
        names.append(name)
        part = center.add_body(
            name=name,
            pos=[ROOT * np.cos(theta), ROOT * np.sin(theta), 0],
            quat=[np.cos(theta / 2), 0, 0, np.sin(theta / 2)],
        )
        length = PAD - ROOT
        radial = RADIUS - PAD
        half_height = 0.00625
        inertia = PAD_MASS * (length**2 + (radial**2 + half_height**2) / 5)
        part.add_joint(
            name="bend_" + name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
            limited=True,
            range=[-42.0, 42.0],
            stiffness=stiffness,
            damping=2 * damping_ratio * np.sqrt(stiffness * inertia),
        )
        # Only suppress internal contacts in a single continuous cake.
        part.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            pos=[length, 0, 0],
            size=[radial, 0.024, half_height],
            mass=PAD_MASS,
            contype=bit,
            conaffinity=15 ^ bit,
            rgba=[0, 0, 0, 0],
        )
    return names
