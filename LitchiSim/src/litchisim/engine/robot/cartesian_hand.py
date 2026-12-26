"""Bounded Cartesian stages with a position-driven gimbal at each ram."""

import mujoco
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.dexterous_hand import DexterousHand


class CartesianHand(DexterousHand):
    slide_damping = (210.0, 195.0, 180.0)

    def __init__(self, *args, workcell, **kwargs):
        self.bay, self.height, self.post, self.table, self.bounds = workcell
        super().__init__(*args, **kwargs)

    def _carriers(self, spec):
        self.socket = 0.034 * self.basis[:, 2]
        x, y, z = self.origin + self.socket
        label = self.prefix + "slide_"
        dark = (0.072, 0.106, 0.11)
        green = (0.082, 0.278, 0.242)
        metal = (0.64, 0.68, 0.67)
        bay, height, end, table = self.bay, self.height, self.post, self.table
        fixed = spec.worldbody
        track = fixed.add_body(name=label + "stage", pos=[x, bay, height])
        carriage = track.add_body(name=label + "saddle", pos=[0.0, y - bay, 0.0])
        shaft = carriage.add_body(name=label + "ram", pos=[0.0, 0.0, z - height])
        arm = shaft.add_body(name=label + "gimbal")

        def part(body, key, pos, size, color, mass=0.0, kind="box"):
            body.add_geom(
                name=label + key,
                pos=pos,
                type=getattr(mujoco.mjtGeom, "mjGEOM_" + kind.upper()),
                size=size,
                rgba=(*color, 1.0),
                mass=mass,
                contype=0,
                conaffinity=0,
            )

        part(fixed, "base", [end, bay, table + 0.007], [0.046, 0.052, 0.007], dark)
        part(
            fixed,
            "upright",
            [end, bay, (table + height) * 0.5],
            [0.02, 0.019, (height - table) * 0.5],
            metal,
        )
        part(fixed, "cap", [end, bay, height], [0.027, 0.026, 0.024], dark)
        # Parallel X beams offset vertically to clear the moving Y saddle.
        part(
            fixed,
            "beam",
            [end * 0.31, bay, height + 0.084],
            [0.322, 0.012, 0.016],
            metal,
        )
        part(fixed, "column", [end, bay, height + 0.044], [0.018, 0.019, 0.046], dark)
        part(track, "runner", [0.04, 0.0, 0.084], [0.052, 0.021, 0.024], green, 0.086)
        part(track, "link", [0.04, 0.0, 0.040], [0.013, 0.015, 0.038], dark, 0.042)
        part(track, "guide", [0.04, 0, 0], [0.009, 0.172, 0.015], metal, 0.112)
        part(carriage, "slide", [0.03, 0.0, 0], [0.025, 0.021, 0.021], dark, 0.042)
        part(carriage, "casing", [0.0, 0.0, 0], [0.025, 0.024, 0.043], green, 0.053)
        for i, dz in enumerate((-0.043, 0.043)):
            part(
                carriage,
                "bearing" + str(i),
                [0.0, 0.0, dz],
                [0.02, 0.006, 0.0],
                dark,
                kind="cylinder",
            )
        part(
            shaft,
            "shaft",
            [0.0, 0.0, 0.189],
            [0.010, 0.173, 0.0],
            metal,
            0.085,
            "cylinder",
        )
        part(
            shaft,
            "stop",
            [0.0, 0.0, 0.362],
            [0.014, 0.006, 0.0],
            green,
            kind="cylinder",
        )
        part(
            shaft,
            "chuck",
            [0.0, 0.0, 0.022],
            [0.022, 0.012, 0.0],
            green,
            0.024,
            "cylinder",
        )
        part(arm, "ball", [0.0, 0.0, 0.0], [0.019, 0.0, 0.0], dark, 0.022, "sphere")
        for key, offset, radius, color in [
            ("flange", 0.85, 0.028, green),
            ("hub", 0.49, 0.016, metal),
        ]:
            arm.add_geom(
                name=label + key,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=-offset * self.socket,
                size=[radius, 0.007, 0.0],
                quat=Rotation.from_matrix(self.basis).as_quat(scalar_first=True),
                mass=0.011,
                rgba=(*color, 1.0),
                contype=0,
                conaffinity=0,
            )
        return [track, carriage, shaft, arm, arm, arm]

    def _mount(self, spec):
        frame = super()._mount(spec)
        frame.pos = -self.socket
        for i, (lo, hi) in enumerate(self.bounds):
            axis = spec.joint(self.prefix + "arm_" + "xyz"[i])
            axis.limited = True
            axis.range = [
                lo - self.origin[i] - self.socket[i],
                hi - self.origin[i] - self.socket[i],
            ]
        return frame
