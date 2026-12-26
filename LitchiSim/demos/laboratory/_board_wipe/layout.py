"""Every size, place and parameter of one board wipe (metres, kilograms, seconds), read from its config.

Physics world: z up, z = 0 the floor; the writing face is the plane y = 0, x to the right seen from the
room, x = 0 the board's middle. ``world.room_side`` is the room's side of the face: +1 (the chalk wipe,
y > 0) or -1 (the marker wipe, y < 0). Face coordinates are the fields': (u, v) = (0, 0) at
``world.face_origin``, u = +x and v = +z. Rendering always has the room at y < 0, so a +1 world is drawn
with y flipped (``ld``, ``to_stage``): the physics stays exactly the one the wipe was calibrated in.
Everything under ``render`` and ``look`` is in that render frame.
"""

import math

import numpy as np


def qmul(a, b):
    """Quaternion product a b (xyzw)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _ranges(spec):
    return {k: tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v for k, v in spec.items()}


class Layout:
    """The config's geometry as the constants the wipe's modules read (``L.BOARD``, ``L.FELT`` ...)."""

    def __init__(self, cfg):
        sim, world = cfg["sim"], cfg["world"]
        self.MEDIUM = str(cfg["medium"])
        if self.MEDIUM not in ("chalk", "marker"):
            raise ValueError(f"board_wipe medium must be chalk or marker, got {self.MEDIUM!r}")
        self.SEED = int(cfg.get("seed", 0))
        self.SIDE = int(world["room_side"])
        if self.SIDE not in (1, -1):
            raise ValueError("world.room_side must be +1 or -1")
        self.PHYSICS_HZ, self.CONTROL_HZ = int(sim["physics_hz"]), int(sim["control_hz"])
        self.FPS = int(cfg["render"]["fps"])
        if self.PHYSICS_HZ % self.CONTROL_HZ or self.CONTROL_HZ % self.FPS:
            raise ValueError("sim.physics_hz must be a multiple of sim.control_hz, and that of render.fps")
        self.BOARD = _ranges(cfg["board"])
        self.FRAME = _ranges(cfg["frame"])
        self.TRAY = _ranges(cfg["tray"])
        self.ROOM = _ranges(cfg["room"])
        self.PODIUM = _ranges(cfg["podium"]) if cfg.get("podium") else None
        self.ERASER = dict(cfg["eraser"])
        felt = cfg["felt"]
        self.FELT = dict(felt, solref=tuple(felt["solref"]), solimp=tuple(felt["solimp"]))
        self.FIELD = _ranges(cfg["field"])
        self.WIPE_AREA = _ranges(cfg["wipe_area"])
        self.ERASE_BLOCK = _ranges(cfg["erase_block"]) if cfg.get("erase_block") else None
        self.GRIP = _ranges(cfg["grip"])
        self.GAINS = dict(cfg["gains"])
        self.HARD = {"solref": tuple(cfg["contact"]["solref"]), "gap": float(cfg["contact"]["gap"])}
        self.PIECES = dict(cfg["pieces"])  # chalk sticks or capped markers lying in the tray
        self.FACE_ORIGIN = np.asarray(world["face_origin"], float)
        self.NORMAL = np.array([0.0, float(self.SIDE), 0.0])
        # The gripper gantry's base frame: -+90 deg about world x, so its z slide is the board normal and at
        # yaw 0 the eraser's long side is vertical. The palm stays near its base frame's identity, far from
        # the zyx wrist's pitch singularity, and the press is carried by the z slide alone.
        self.BASE_QUAT = (-self.SIDE * math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4))
        look = cfg["look"]
        self.ARM = _ranges(look["arm"])
        self.ERASER_LOOK = dict(look["eraser"])

    # ------------------------------------------------------------------ frames
    def ld(self, x, y, z):
        """A physics-world point in the render frame."""
        return np.array([x, -self.SIDE * y, z], float)

    def to_stage(self, pose):
        """A world pose (xyz + xyzw) as a render-frame (position, Rotation). A +1 world's (u, v, normal) is
        left-handed, so the y flip reflects the eraser; it is mirror-symmetric, so a reflection about its own
        x keeps the rotation proper."""
        from scipy.spatial.transform import Rotation

        pose = np.asarray(pose, float)
        if self.SIDE < 0:
            return pose[:3].copy(), Rotation.from_quat(pose[3:])
        flip, mirror = np.diag([1.0, -1.0, 1.0]), np.diag([-1.0, 1.0, 1.0])
        return flip @ pose[:3], Rotation.from_matrix(flip @ Rotation.from_quat(pose[3:]).as_matrix() @ mirror)

    def board_frame(self):
        """(origin, u, v, normal) of the writing face in the world."""
        return self.FACE_ORIGIN.copy(), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), self.NORMAL.copy()

    def board_point(self, u, v, height=0.0):
        origin, eu, ev, n = self.board_frame()
        return origin + u * eu + v * ev + height * n

    def grid(self, window=None):
        """Pixel grid of a field window: row 0 is the top, v = v_max - (row + 1/2) res, and column c is at
        u = u_min + (c + 1/2) res."""
        window = self.FIELD if window is None else window
        res = window["res"]
        (u0, u1), (v0, v1) = window["u"], window["v"]
        return dict(res=res, rows=round((v1 - v0) / res), cols=round((u1 - u0) / res), u_min=u0, v_max=v1)

    def area(self, rect):
        """(rows, cols) slices of the field window inside a face rectangle {u: (lo, hi), v: (lo, hi)}."""
        g = self.grid()
        (u0, u1), (v0, v1) = rect["u"], rect["v"]
        rows = slice(max(round((g["v_max"] - v1) / g["res"]), 0), round((g["v_max"] - v0) / g["res"]))
        return rows, slice(max(round((u0 - g["u_min"]) / g["res"]), 0), round((u1 - g["u_min"]) / g["res"]))

    def window_rect(self, window=None):
        """A field window on the face in world x, z: dict(x0, z0, width, height)."""
        window = self.FIELD if window is None else window
        (u0, u1), (v0, v1) = window["u"], window["v"]
        return dict(x0=float(self.FACE_ORIGIN[0] + u0), z0=float(self.FACE_ORIGIN[2] + v0), width=u1 - u0, height=v1 - v0)

    # ------------------------------------------------------------------ eraser and felt
    def felt_cells(self):
        """(n, 2) cell centres (x, y) in the eraser frame, row-major: cell = a * ny + b, a along x."""
        nx, ny = self.FELT["nx"], self.FELT["ny"]
        dx, dy = self.ERASER["felt_width"] / nx, self.ERASER["felt_length"] / ny
        a, b = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        return np.stack([-self.ERASER["felt_width"] / 2 + (a.ravel() + 0.5) * dx,
                         -self.ERASER["felt_length"] / 2 + (b.ravel() + 0.5) * dy], axis=1)

    def felt_spec(self):
        return dict(nx=self.FELT["nx"], ny=self.FELT["ny"], width=self.ERASER["felt_width"],
                    length=self.ERASER["felt_length"])

    def palm_quat(self, yaw, tilt_x=0.0, tilt_y=0.0):
        """World palm quaternion (xyzw) for a yaw about the board normal (the palm's z), then small tilts
        about the palm's x (the closing axis: shifts the press along the felt's long side) and y."""
        q = qmul(self.BASE_QUAT, (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))
        if tilt_x or tilt_y:
            q = qmul(qmul(q, (math.sin(tilt_x / 2), 0.0, 0.0, math.cos(tilt_x / 2))),
                     (0.0, math.sin(tilt_y / 2), 0.0, math.cos(tilt_y / 2)))
        return q

    def eraser_pose(self, u, v, yaw, height):
        """Eraser body pose (position, quaternion) with its felt face ``height`` off the board."""
        return self.board_point(u, v, height), self.palm_quat(yaw)

    def hand(self, start_u, start_v, start_yaw, start_height):
        """gripper.Hand options holding the eraser whose felt face is ``start_height`` off the board."""
        palm = self.board_point(start_u, start_v, start_height + self.GRIP["palm_offset"])
        return dict(
            start_position=palm.tolist(), start_quaternion=self.palm_quat(start_yaw).tolist(),
            base_position=palm.tolist(), base_quaternion=list(self.BASE_QUAT), start_width=self.GRIP["start_gap"],
            finger_length=self.GRIP["finger_length"], pad_z=list(self.GRIP["pad_z"]),
            friction=self.GRIP["pad_friction"], grip_force=self.GRIP["grip_force"], **self.GAINS,
        )
