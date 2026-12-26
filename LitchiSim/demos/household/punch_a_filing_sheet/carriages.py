"""Bench-mounted Cartesian arms for the feed and press hands."""

import mujoco
from scipy.spatial.transform import Rotation

from litchisim.engine.robot.dexterous_hand import DexterousHand

ALUMINUM = (0.72, 0.76, 0.77)
DARK = (0.095, 0.125, 0.14)
BLUE = (0.12, 0.39, 0.52)


class BenchHand(DexterousHand):
    """Moving X rail, Y saddle and vertical ram supporting a compliant wrist."""

    slide_damping = (265.0, 212.0, 184.0)

    def _carriers(self, spec):
        # Place the gimbal centre behind the manufacturer mounting plane.
        self.socket = 0.039 * self.basis[:, 2]
        x, y, z = self.origin + self.socket
        feed = self.side == "left"
        name = self.prefix + "table_"
        bay = -0.196 if feed else -0.030
        span = 0.111 if feed else 0.055
        sign = 1 if feed else -1
        post = sign * 0.392
        height = 0.391
        fixed = spec.worldbody
        rail = fixed.add_body(name=name + "rail", pos=[x, bay, height])
        carriage = rail.add_body(name=name + "head", pos=[0.0, y - bay, 0.0])
        ram = carriage.add_body(name=name + "ram", pos=[0.0, 0.0, z - height])
        wrist = ram.add_body(name=name + "gimbal")

        def part(body, label, pos, size, color, mass=0.0, kind="box", collision=False):
            shape = getattr(mujoco.mjtGeom, "mjGEOM_" + kind.upper())
            body.add_geom(
                name=name + label,
                pos=pos,
                type=shape,
                size=size,
                mass=mass,
                rgba=(*color, 1.0),
                contype=4 if collision else 0,
                conaffinity=1 if collision else 0,
            )

        part(fixed, "foot", [post, bay, 0.009], [0.071, 0.064, 0.009], DARK)
        part(
            fixed, "mast", [post, bay, height / 2], [0.029, 0.033, height / 2], ALUMINUM
        )
        part(
            fixed,
            "web",
            [post, bay - 0.034, height / 2],
            [0.014, 0.002, height / 2],
            DARK,
        )
        part(fixed, "column", [post, bay, height], [0.054, 0.040, 0.044], BLUE)
        # Hollow X beam passes through the fixed column block.
        part(rail, "beam", [sign * 0.286, 0, 0], [0.225, 0.018, 0.020], ALUMINUM, 0.41)
        part(rail, "drive", [sign * 0.517, 0, 0], [0.025, 0.023, 0.026], DARK, 0.12)
        part(
            rail,
            "crossbeam",
            [sign * 0.051, 0, 0],
            [0.014, span, 0.022],
            ALUMINUM,
            0.23,
        )
        part(rail, "guide", [sign * 0.036, 0, 0], [0.003, span, 0.009], DARK)
        part(
            carriage, "runner", [sign * 0.050, 0.0, 0.024], [0.019, 0.022, 0.005], DARK
        )
        part(
            carriage,
            "saddle",
            [sign * 0.005, 0.0, 0.0],
            [0.029, 0.024, 0.047],
            BLUE,
            0.19,
        )
        for i, dz in enumerate((-0.046, 0.046)):
            part(
                carriage,
                f"bearing{i}",
                [0.0, 0.0, dz],
                [0.023, 0.007, 0.0],
                DARK,
                kind="cylinder",
            )
        part(
            ram,
            "rod",
            [0.0, 0.0, 0.196],
            [0.013, 0.176, 0.0],
            ALUMINUM,
            0.14,
            "cylinder",
            True,
        )
        part(ram, "end", [0.0, 0.0, 0.372], [0.017, 0.006, 0.0], DARK, kind="cylinder")
        part(
            ram,
            "knuckle",
            [0.0, 0.0, 0.022],
            [0.026, 0.014, 0.0],
            BLUE,
            0.045,
            "cylinder",
        )
        part(wrist, "ball", [0.0, 0.0, 0.0], [0.023, 0.0, 0.0], DARK, 0.044, "sphere")
        wrist.add_geom(
            name=name + "flange",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=-0.82 * self.socket,
            size=[0.029, 0.007, 0.0],
            mass=0.040,
            quat=Rotation.from_matrix(self.basis).as_quat(scalar_first=True),
            rgba=(*BLUE, 1.0),
            contype=0,
            conaffinity=0,
        )
        wrist.add_geom(
            name=name + "adapter",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=-0.45 * self.socket,
            size=[0.016, 0.009, 0.0],
            mass=0.027,
            quat=Rotation.from_matrix(self.basis).as_quat(scalar_first=True),
            rgba=(*ALUMINUM, 1.0),
            contype=0,
            conaffinity=0,
        )
        return [rail, carriage, ram, wrist, wrist, wrist]

    def _mount(self, spec):
        frame = super()._mount(spec)
        frame.pos = -self.socket
        limits = (
            ([0.02, 0.204], [-0.288, -0.105])
            if self.side == "left"
            else ([-0.148, 0.082], [-0.062, 0.001])
        )
        for i, axis in enumerate("xyz"):
            joint = spec.joint(self.prefix + "arm_" + axis)
            joint.limited = True
            lo, hi = limits[i] if i < 2 else (0.120, 0.332)
            joint.range = [
                lo - self.origin[i] - self.socket[i],
                hi - self.origin[i] - self.socket[i],
            ]
        return frame
