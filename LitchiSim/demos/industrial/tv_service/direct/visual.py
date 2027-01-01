"""Export recorded rigid poses and the moving service camera to USD."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, UsdGeom
from scipy.interpolate import PchipInterpolator

from demos.household.bulb_installation import visual
from litchisim.engine.robot import sharpa_wave as wave
from litchisim.render.ovrtx.equidistant import EquidistantLens
from litchisim.render.ovrtx.workshop import (
    BLACK,
    DARK,
    STEEL,
    WHITE,
    Workshop,
    matrix,
)

from .model import BASE, DOCK, HANDLE, HOLE, build

HEAD_CAMERA = EquidistantLens(focal=225, overscan=120)
WIDE_GATE = 432


def _tool_pitch(t):
    """Follow the low grip in the shallower wide gate. Times are 25 Hz camera keys."""
    def ease(u):
        u = min(1.0, max(0.0, u))
        return u * u * (3.0 - 2.0 * u)

    if 176 <= t < 215:
        return -9.0 * ease((215 - t) / 13)
    if 256 < t < 325:
        return -12.0 * ease((t - 256) / 16) * ease((325 - t) / 33)
    return 0.0


class Bench(Workshop):
    def cylinder(self, p, r, h, c, finish="metal"):
        self.disk(p, r, h, c, finish)

    def geo(self, v, f, color, finish, parent, smooth=False):
        mesh = super().geo(v, f, color, finish, parent, smooth)
        if finish in self.decals:
            from demos.food.lime_slicing.citrus import bind
            from .finishes import coordinates

            bind(mesh, self.decals[finish], coordinates(finish, v, f))
        return mesh

    def geometry(self, m, art, view="service"):
        self.decals = {}
        ego = view == "ego"
        # This official visual helper attaches each mesh to its corresponding MuJoCo rigid body.
        self.count = 500
        self.links = visual.robots(self.s, m, self, art, bases=BASE)
        self.parent = "/World"
        for a, (x, y, _) in enumerate(BASE):
            for theta in np.arange(8) * np.pi / 4:
                self.disk(
                    [x + 0.088 * np.cos(theta), y + 0.088 * np.sin(theta), 0.016],
                    0.004,
                    0.003,
                    STEEL,
                    n=6,
                )
        self.box([0.0, 0.764, 0.25], [1.8, 0.04, 0.035], DARK)
        for x in (-0.865, -0.44, 0.44, 0.865):
            self.box([x, 0.76, 0.26], [0.024, 0.033, 0.52])
        if view != "ego":
            for i in range(7):
                p = np.array([-0.66 + 0.066 * i, 0.621, 0.045])
                self.box(
                    p,
                    [0.062, 0.158, 0.082],
                    (0.4, 0.16, 0.033) if i in (1, 5) else DARK,
                )
                self.box(p + [0.0, -0.08, 0.009], [0.046, 0.002, 0.024], WHITE)
                self.box(p + [0.0, -0.088, -0.014], [0.027, 0.018, 0.005], BLACK)
            for j in range(5):
                self.disk(
                    [0.53 + 0.037 * j, 0.54, 0.089],
                    0.013,
                    0.109,
                    (0.6, 0.22, 0.03) if j in (1, 3) else BLACK,
                    "rubber",
                )
            self.box([0.606, 0.544, 0.035], [0.243, 0.085, 0.07], DARK)
        # Both rack rails and all functional surfaces derive from the same MJCF colliders.
        from litchisim.render.ovrtx.hand_pair import shape

        burnished = (0.267, 0.294, 0.318)
        charcoal = (0.024, 0.028, 0.033)
        grip = (0.035, 0.039, 0.047)
        red = (0.423, 0.029, 0.015)
        orange = (0.83, 0.299, 0.033)
        if ego:
            burnished = (0.46, 0.493, 0.52)
            charcoal = (0.05, 0.065, 0.072)
            grip = (0.063, 0.083, 0.091)
            red = (0.56, 0.062, 0.015)
        for sign in (-1, 1):
            shape(self.mesh, m, m.geom("rack" + str(sign)).id, "/World", charcoal)
            self.box(
                [DOCK[0], DOCK[1] + sign * 0.024, 0.011],
                [0.0845, 0.0265, 0.006],
                (0.25, 0.121, 0.051),
            )
            self.box(
                [DOCK[0], DOCK[1] + sign * 0.024, 0.0012], [0.091, 0.033, 0.0024], DARK
            )
            for x in (-0.031, 0.031):
                self.disk(
                    [DOCK[0] + x, DOCK[1] + 0.024 * sign, 0.0741],
                    0.0028,
                    0.00035,
                    burnished,
                    n=6,
                )
        self.group(m, "work")
        # Left plate is already secured and remains fixed to the cover. The right screw is passive and moves.
        for x in (-0.108,):
            self.disk([x, -0.124, 0.018], 0.0088, 0.0004, STEEL)
            self.disk([x, -0.124, 0.01865], 0.0061, 0.0012, (0.32, 0.36, 0.40))
            self.disk([x, -0.124, 0.0193], 0.0037, 0.00026, DARK, n=6)
        for i in range(3):
            self.box([0.16 + 0.02 * i, 0.031, 0.033], [0.016, 0.008, 0.001], STEEL)
        self.group(m, "screw")
        self.disk([0.0, 0.0, -0.009], 0.00284, 0.018, burnished)
        spiral = np.linspace(0, np.pi * 23, 310)
        self.wire(
            np.c_[
                0.00304 * np.cos(spiral),
                0.00304 * np.sin(spiral),
                0.0015 * spiral / (2 * np.pi) - 0.01735,
            ],
            0.00037,
            burnished,
        )
        for name in ("bed", "slot-1", "slot1"):
            shape(
                self.mesh,
                m,
                m.geom(name).id,
                self.parent,
                STEEL if name != "bed" else DARK,
            )
        self.disk([0.0032, 0.00335, 0.00301], 0.00092, 0.00004, orange, "")
        self.group(m, "driver")
        for name, hue in [
            ("collar", charcoal),
            ("motor", grip),
            ("chuck", burnished),
            ("keel", charcoal),
            ("backstrap", grip),
            ("handle", grip),
        ]:
            finish = "metal"
            if name in ("motor", "backstrap", "handle"):
                finish = "grip" if ego else "rubber"
            shape(self.mesh, m, m.geom(name).id, self.parent, hue, finish)
        # Body markings, two red ferrules, mould lines and a small charging indicator.
        for h in [0.061, 0.085]:
            self.disk([0.0, 0.0, h], 0.01917, 0.004, red, "")
        for j in range(5):
            self.disk([0.0, 0.0, 0.066 + j * 0.003], 0.0193, 0.0013, charcoal, "rubber")
        for j in (-1.0, 1.0):
            self.box([-0.009, j * 0.0471, HANDLE], [0.049, 0.0006, 0.019], charcoal)
            self.box(
                [-0.014, j * 0.0476, HANDLE], [0.026, 0.00033, 0.007],
                red, "drive" if ego else "metal",
            )
            for i in range(3):
                self.box(
                    [0.001 + i * 0.0032, j * 0.0476, HANDLE],
                    [0.0017, 0.00031, 0.0045],
                    burnished,
                )
        self.disk([0.0, 0.0, 0.0463], 0.00815, 0.0012, red, "")
        self.group(m, "spindle")
        for name in ("bit", "shank"):
            shape(self.mesh, m, m.geom(name).id, self.parent, (0.93, 0.89, 0.81) if ego else STEEL)
        self.disk([0.0, 0.0, 0.024], 0.0033, 0.006, charcoal)
        self.box([0.0033, 0.0, 0.024], [0.00034, 0.0007, 0.005], orange, "")
        if view == "ego":
            from .setting import dress

            dress(self, m)
            self.flush()
            return
        # A detailed appearance layer can replace these simple display and support meshes.
        self.parent = "/World/SupportGeometry"
        UsdGeom.Scope.Define(self.s, self.parent)
        shape(
            self.mesh,
            m,
            m.geom("desk").id,
            self.parent,
            (0.066, 0.075, 0.079),
            "rubber",
        )
        shape(
            self.mesh, m, m.geom("mat").id, self.parent, (0.068, 0.136, 0.202), "rubber"
        )
        self.parent = "/World/work/DisplayGeometry"
        UsdGeom.Scope.Define(self.s, self.parent)
        for name in ("display", "rear_step", "rear", "cover", "bracket"):
            shape(
                self.mesh,
                m,
                m.geom(name).id,
                self.parent,
                DARK if name != "bracket" else STEEL,
                "rubber",
            )
        self.box(
            [0.0, 0.0, -0.0125], [0.556, 0.319, 0.00028], (0.037, 0.066, 0.124), "satin"
        )
        self.box([0.0, -0.164, -0.0126], [0.039, 0.003, 0.0003], WHITE)
        self.box([0.254, -0.164, -0.0126], [0.006, 0.0022, 0.0003], red)
        for i in range(21):
            for x in (-0.174, 0.174):
                self.box(
                    [x + (i - 10) * 0.005, 0.115, 0.0321],
                    [0.002, 0.036, 0.00025],
                    BLACK,
                    "rubber",
                )
        self.flush()

    def animate(self, m, q, v, view="service", indices=None, *, overscan=False):
        d = mj.MjData(m)
        targets = []
        for i in range(len(q)):
            d.qpos[:] = q[i]
            d.qvel[:] = v[i]
            mj.mj_kinematics(m, d)
            if view == "ego":
                t = indices[i] if indices is not None else i
                body = "driver" if 120 <= t < 176 else "work"
                point = d.body(body).xpos.copy()
                if 176 <= t < 320:
                    weight = min(1.0, (320 - t) / 36)
                    point += d.body(body).xmat.reshape(3, 3) @ (weight * HOLE)
                targets.append(point)
            for link, op in self.links.items():
                op.Set(matrix(d.xmat[link], d.xpos[link]), i)
        if view == "ego":
            from litchisim.render.ovrtx.ego_camera import ego_camera

            ego_camera(
                self.s, __file__, 4 / 3, range(len(q)) if indices is None else indices
            )
            if overscan:
                HEAD_CAMERA.apply(self.s)
                camera = UsdGeom.Camera.Get(self.s, "/World/ReleaseCamera")
                # USD lens units are tenths of a metre here. This gives f/4.1.
                camera.CreateFStopAttr(410.0)
                focus = camera.CreateFocusDistanceAttr()
                transform = camera.GetPrim().GetAttribute("xformOp:transform")
                for i, target in enumerate(targets):
                    pose = transform.Get(i)
                    if self.s.GetTimeCodesPerSecond() == 30:
                        tilt = _tool_pitch(indices[i])
                        if tilt:
                            rotation = Gf.Rotation(Gf.Vec3d.XAxis(), float(tilt))
                            pose = Gf.Matrix4d().SetRotate(rotation) * pose
                            transform.Set(pose, i)
                    pose = np.array(pose)
                    focus.Set(float((pose[3, :3] - target) @ pose[2, :3]), i)
        else:
            self.service_camera(len(q))
        self.s.SetDefaultPrim(self.s.GetPrimAtPath("/World"))
        self.s.GetRootLayer().Save()

    def service_camera(self, frames):
        cam = UsdGeom.Camera.Define(self.s, "/World/ReleaseCamera")
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.002, 50.0))
        cam.CreateHorizontalApertureAttr(32.0)
        cam.CreateVerticalApertureAttr(24.0)
        xop = cam.AddTransformOp(opSuffix="compare")
        for i in range(frames):
            x, f = shot(i / 25.0)
            xop.Set(x, i)
            cam.GetFocalLengthAttr().Set(float(f), i)


def shot(t):
    key = np.array(
        [
            [0.0, -0.076, -0.662, 0.616, -0.017, 0.106, 0.198, 1.025, -2.5],
            [1.0, -0.084, -0.624, 0.631, -0.014, 0.121, 0.192, 0.982, -1.8],
            [1.95, -0.118, -0.625, 0.711, -0.016, 0.085, 0.257, 1.03, -0.6],
            [2.65, -0.151, -0.676, 0.725, 0.002, 0.031, 0.228, 1.07, 1.4],
            [3.65, -0.155, -0.671, 0.714, 0.008, -0.005, 0.142, 1.073, 2.9],
            [4.48, -0.101, -0.685, 0.736, 0.009, -0.025, 0.119, 1.122, 3.1],
            [4.8, -0.041, -0.714, 0.718, 0.062, -0.06, 0.125, 1.17, 2.7],
            [5.26, 0.091, -0.744, 0.675, 0.232, -0.152, 0.144, 0.96, 2.3],
            [5.91, 0.179, -0.756, 0.525, 0.369, -0.259, 0.155, 0.654, 0.5],
            [6.5, 0.168, -0.749, 0.509, 0.397, -0.285, 0.162, 0.61, -2.0],
            [6.96, 0.128, -0.732, 0.564, 0.368, -0.269, 0.231, 0.642, -7.0],
            [7.38, 0.052, -0.721, 0.568, 0.26, -0.238, 0.24, 0.67, -12.0],
            [7.9, -0.023, -0.612, 0.464, 0.12, -0.185, 0.207, 0.527, -19.0],
            [8.38, -0.053, -0.536, 0.356, 0.121, -0.186, 0.172, 0.408, -29.0],
            [9.03, -0.066, -0.508, 0.311, 0.118, -0.185, 0.154, 0.35, -35.0],
            [9.66, -0.047, -0.495, 0.317, 0.117, -0.18, 0.149, 0.342, -37.0],
            [10.15, -0.041, -0.542, 0.371, 0.126, -0.184, 0.176, 0.414, -31.0],
            [10.6, -0.013, -0.636, 0.493, 0.15, -0.191, 0.217, 0.553, -18.0],
            [11.0, 0.071, -0.691, 0.534, 0.256, -0.239, 0.245, 0.656, -11.0],
            [11.43, 0.128, -0.735, 0.546, 0.374, -0.271, 0.219, 0.651, -5.0],
            [11.93, 0.168, -0.749, 0.515, 0.397, -0.285, 0.161, 0.643, -1.0],
            [12.48, 0.171, -0.751, 0.531, 0.367, -0.248, 0.153, 0.681, 1.0],
            [13.05, 0.109, -0.711, 0.648, 0.241, -0.154, 0.139, 0.937, 2.8],
            [13.58, -0.023, -0.675, 0.709, 0.052, -0.043, 0.112, 1.181, 3.1],
            [14.43, -0.132, -0.653, 0.716, 0.004, -0.012, 0.119, 1.068, 3.3],
            [15.44, -0.142, -0.661, 0.719, 0.001, 0.019, 0.207, 1.064, 1.8],
            [16.44, -0.106, -0.625, 0.714, -0.021, 0.087, 0.256, 1.048, -0.6],
            [17.47, -0.079, -0.629, 0.648, -0.022, 0.119, 0.205, 1.018, -2.05],
            [18.4, -0.077, -0.654, 0.622, -0.016, 0.113, 0.194, 1.024, -2.7],
        ]
    )
    a = PchipInterpolator(key[:, 0], key[:, 1:])(t)
    eye, aim, w, roll = a[:3], a[3:6], a[6], a[7]
    m = np.array(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    m[:3, :3] = wave.rz(np.deg2rad(roll)) @ m[:3, :3]
    return Gf.Matrix4d(m), 32.0 * np.linalg.norm(aim - eye) / w


def export(folder, view="service", *, output=None, overscan=False):
    """Export the original 25 Hz service or calibrated comparison timeline."""
    return _export(folder, view, output, overscan, wide=False)


def _export(folder, view, output, overscan, *, wide, indices=None):
    output = folder if output is None else Path(output)
    ep = json.loads((folder / "episode.json").read_text())
    m, art, _, _ = build(1.0 / ep["hz"], ep["mass"], friction=ep["friction"])
    if wide:
        # Read the nearest recorded tick, never interpolate a robot or tool pose.
        count = round((ep["ticks"] - 1) * 30 / ep["hz"])
        frames = np.arange(count) if indices is None else np.asarray(indices)
        ticks = np.rint(frames * ep["hz"] / 30).astype(int)
        times = ticks * 25 / ep["hz"]
        for cut in (120, 176):
            times[(times > cut - 1) & (times < cut)] = cut - 1
        with np.load(folder / "ticks.npz") as r:
            q, v = r["q"][ticks], r["v"][ticks]
    else:
        times = None
        with np.load(folder / "states.npz") as r:
            q, v = r["q"], r["v"]
    obj = Bench(output / "television.usdc", len(q))
    if wide:
        obj.s.SetFramesPerSecond(30)
        obj.s.SetTimeCodesPerSecond(30)
    obj.geometry(m, art, view)
    obj.animate(m, q, v, view, times, overscan=overscan)
    if wide:
        camera = UsdGeom.Camera.Get(obj.s, "/World/ReleaseCamera")
        camera.GetHorizontalApertureAttr().Set(32.0 * WIDE_GATE / 400)
        camera.GetVerticalApertureAttr().Set(18.0 * WIDE_GATE / 400)
        obj.s.GetRootLayer().Save()
    return len(q)


def _develop_wide(output, width, height):
    """Take the centred 16:9 window of the calibrated sensor from lossless rays."""
    from imageio_ffmpeg import get_ffmpeg_exe

    movie = output / "movie" / "demo.mp4"
    movie.parent.mkdir(exist_ok=True)
    sensor_height = WIDE_GATE * height / width
    projection = (
        "v360=input=flat:output=fisheye:interp=lanczos"
        f":ih_fov={math.degrees(2 * math.atan(WIDE_GATE / (2 * HEAD_CAMERA.overscan)))}"
        f":iv_fov={math.degrees(2 * math.atan(sensor_height / (2 * HEAD_CAMERA.overscan)))}"
        f":h_fov={math.degrees(WIDE_GATE / HEAD_CAMERA.focal)}"
        f":v_fov={math.degrees(sensor_height / HEAD_CAMERA.focal)}:w={width}:h={height}"
    )
    subprocess.run([
        get_ffmpeg_exe(), "-loglevel", "error", "-nostdin", "-y", "-framerate", "30",
        "-i", str(output / "overscan" / "rgb" / "%06d.png"), "-vf", projection,
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "8",
        "-crf", "16", "-g", "30", "-movflags", "+faststart", str(movie),
    ], check=True)
    return movie


def shoot(
    record,
    output,
    *,
    python,
    view="ego",
    spp=24,
    width=1088,
    height=816,
    device="cuda:0",
):
    """Keep generated maps, lighting and stage separate from the recording."""
    from litchisim.render.ovrtx.stage import render_usd

    ego = view == "ego"
    wide = ego and width * 9 == height * 16
    if not wide and width * 3 != height * 4:
        raise ValueError("Use 4:3 for native replay or 16:9 for the 30 Hz ego film")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if wide:
        frames = _export(Path(record), view, output, overscan=True, wide=True)
        capture_width = math.ceil(HEAD_CAMERA.capture_width(width) / 32) * 32
        resolution = (capture_width, capture_width * 9 // 16)
    else:
        frames = export(Path(record), view, output=output, overscan=ego)
        capture_width = ((width * 7 // 4 + 7) // 8) * 8 if ego else width
        resolution = (capture_width, capture_width * 3 // 4)
    movie = render_usd(
        output / "television.usdc",
        output / ("overscan" if ego else "movie"),
        start=0,
        end=frames - 1,
        fps=30 if wide else 25,
        resolution=resolution,
        samples=spp,
        max_bounces=8,
        denoise=True,
        texture_streaming=not ego,
        path_tracing_caches=not ego,
        write_png=wide,
        device=device,
        studio_lights=not ego,
        environment=output / "lights.usda" if ego else None,
        python=python,
    )
    if wide:
        return _develop_wide(output, width, height)
    if ego:
        return HEAD_CAMERA.develop(movie, output / "movie" / "demo.mp4", width, height)
    return movie


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--view", choices=("service", "ego"), default="service")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=1088)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--ovrtx-python", type=Path)
    parser.add_argument(
        "--wide", action="store_true", help="16:9 ego replay from recorded ticks at 30 fps"
    )
    parser.add_argument("--output", type=Path, help="Output directory (defaults to the recording)")
    args = parser.parse_args()
    if args.wide and (args.view != "ego" or args.width % 32 or not args.render):
        parser.error("--wide needs --view ego --render and a width divisible by 32")
    output = args.output or args.record
    if args.width < 8 or args.width % 8:
        parser.error("--width must be a positive multiple of 8 for a 4:3 video")
    if args.render:
        print(
            shoot(
                args.record,
                output,
                view=args.view,
                width=args.width,
                height=args.width * 9 // 16 if args.wide else args.width * 3 // 4,
                spp=args.samples,
                device=args.device,
                python=args.ovrtx_python,
            )
        )
    else:
        output.mkdir(parents=True, exist_ok=True)
        export(args.record, args.view, output=output)
