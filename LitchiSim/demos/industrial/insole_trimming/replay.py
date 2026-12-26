"""Render saved joint states with the manufacturer's robot meshes in OVRTX."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.hand_pair import shape
from litchisim.render.ovrtx.workshop import Workshop, matrix

CERAMIC = (0.74, 0.77, 0.78)
CARBON = (0.031, 0.044, 0.052)
RUBBER = (0.054, 0.077, 0.102)
STEEL = (0.50, 0.56, 0.59)
DATA = Path(__file__).resolve().parents[3] / "data/runtime"


def wood(scene, mesh, color, uv):
    """Local face-corner UVs stay constant while the material moves."""
    from PIL import Image

    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv.reshape(-1, 2), "f")))
    mat = scene.coat(color, "rubber")
    root = mat.GetPath()
    surface = UsdShade.Shader.Get(scene.s, root.AppendChild("surface"))
    reader = UsdShade.Shader.Define(scene.s, root.AppendChild("UV"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    # Synthesize a small, seamless material tile without copying private RGB.
    rng = np.random.default_rng(129)
    y, x = np.mgrid[:512, :512] / 512.0
    fibres = y + 0.006 * np.sin(x * 2 * np.pi) + 0.003 * np.sin(4 * np.pi * (x + y))
    height = (
        0.56 * np.sin(118 * np.pi * fibres)
        + 0.3 * np.sin(254 * np.pi * fibres)
        + 0.14 * np.sin(388 * np.pi * fibres)
    )
    light = (
        0.82
        + 0.076 * height
        + 0.041 * np.cos(28 * np.pi * fibres)
        + 0.03 * rng.standard_normal(x.shape)
    )
    linear = light[..., None] * color
    rgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
    )
    file = Path(scene.s.GetRootLayer().realPath).with_name("wood_diffuseColor.png")
    Image.fromarray((255 * rgb.clip(0, 1)).astype("uint8")).save(file)
    source = UsdShade.Shader.Define(scene.s, root.AppendChild("diffuseColor"))
    source.CreateIdAttr("UsdUVTexture")
    source.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + file.name)
    source.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for axis in "ST":
        source.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
    source.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    surface.GetInput("diffuseColor").ConnectToSource(source.ConnectableAPI(), "rgb")


def surface(m, i):
    """Get the actual mesh in body coordinates, undoing MJCF inertial alignment."""
    mesh = m.geom_dataid[i]
    start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
    xyz = m.mesh_vert[start : start + count]
    start, count = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
    faces = m.mesh_face[start : start + count]
    r = Rotation.from_quat(m.geom_quat[i, [1, 2, 3, 0]])
    return r.apply(xyz) + m.geom_pos[i], faces


def fr3_links(scene, m):
    directory = DATA / "robots/dual_fr3_linker_l20/meshes/fr3v2/visual"
    for j in range(8):
        design = trimesh.load(directory / f"link{j}.dae", force="scene", process=False)
        for node in design.graph.nodes_geometry:
            transform, key = design.graph[node]
            part = design.geometry[key]
            vertices = trimesh.transform_points(part.vertices, transform)
            shade = np.mean(part.visual.material.main_color[:3])
            color = CARBON if shade < 100 else STEEL if shade < 210 else CERAMIC
            for side in ("left", "right"):
                parent = scene.anchor(m.body(f"{side}_fr3v2_link{j}").id)
                scene.mesh(vertices, part.faces, color, parent=parent, smooth=True)


class Replay(Workshop):
    """Apply forward kinematics only to recorded states. The renderer has no controller."""

    def __init__(self, path, model, poses, fps, *, worktop):
        super().__init__(path, len(poses))
        self.m = model
        self.poses = poses
        self.fps = float(fps)
        self.s.SetDefaultPrim(self.s.GetPrimAtPath("/World"))
        self.s.SetFramesPerSecond(self.fps)
        self.s.SetTimeCodesPerSecond(self.fps)
        g = model.geom("table")
        center = g.pos
        size = 2 * g.size
        self.box([0, 0, -0.82], [50, 50, 0.04], (0.23, 0.23, 0.21), "rubber")
        for x in (-1, 1):
            for y in (-1, 1):
                corner = center[:2] + np.array([x, y]) * (g.size[:2] - 0.069)
                bottom = center[2] - g.size[2]
                self.box(
                    [*corner, (bottom - 0.80) / 2],
                    [0.067, 0.067, 0.80 + bottom],
                    CARBON,
                )
        bench = trimesh.creation.box(extents=size)
        mesh = self.geo(
            bench.vertices + center, bench.faces, worktop, "rubber", "/World"
        )
        uv = bench.vertices[bench.faces][..., :2]
        wood(self, mesh, worktop, uv / [0.69, 0.33])
        for h in (0.002, 0.007):
            self.box(
                center + [0, 0, size[2] / 2 - h - 0.002],
                size * [1, 1, 0] + [0.0006, 0.0006, 0.003],
                (0.39, 0.25, 0.136),
                "rubber",
            )

    def anchor(self, body):
        name = f"/World/Link{body}"
        if body not in self.links:
            self.links[body] = UsdGeom.Xform.Define(self.s, name).AddTransformOp()
        return name

    def robots(self):
        m = self.m
        fr3_links(self, m)
        for i in range(m.ngeom):
            bid = m.geom_bodyid[i]
            name = m.body(bid).name
            if not name.startswith(("left_", "right_")):
                continue
            if m.geom_contype[i] or m.geom_conaffinity[i] or m.geom_rgba[i, 3] < 0.1:
                continue
            parent = self.anchor(bid)
            if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
                shape(self.mesh, m, i, parent, STEEL)
                continue
            v, f = surface(m, i)
            label = m.mesh(m.geom_dataid[i]).name
            if "elastomer" in label or "sensor" in name:
                self.mesh(v, f, RUBBER, "rubber", parent, smooth=True)
            else:
                dark = any(
                    t in label + name
                    for t in (
                        "flange",
                        "_VL",
                        "MP_visual",
                        "mount",
                        "link0",
                        "link7",
                        "_abd",
                    )
                )
                self.mesh(v, f, CARBON if dark else CERAMIC, parent=parent, smooth=True)

    def camera(
        self, eye, focus, angle, *, aspect=1.6, name="ReleaseCamera", up=(0, 0, 1)
    ):
        cam = UsdGeom.Camera.Define(self.s, f"/World/{name}")
        cam.CreateVerticalApertureAttr(24.0)
        cam.CreateHorizontalApertureAttr(24.0 * aspect)
        cam.CreateFocalLengthAttr(12.0 / np.tan(np.deg2rad(angle / 2)))
        cam.CreateClippingRangeAttr((0.002, 20.0))
        op = cam.AddTransformOp()
        for i, (p, q) in enumerate(
            zip(np.atleast_2d(eye), np.atleast_2d(focus), strict=True)
        ):
            mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p), Gf.Vec3d(*q), Gf.Vec3d(*up))
            op.Set(mat.GetInverse(), i)

    def save(self):
        self.flush()
        d = mj.MjData(self.m)
        for i, q in enumerate(self.poses):
            d.qpos[:] = q
            mj.mj_kinematics(self.m, d)
            for body, op in self.links.items():
                op.Set(matrix(d.xmat[body], d.xpos[body]), i)
        self.s.GetRootLayer().Save()


def render(
    path,
    out,
    count,
    fps,
    *,
    view="ReleaseCamera",
    python=None,
    resolution=(1152, 720),
    samples=12,
):
    import imageio_ffmpeg

    from litchisim.render.ovrtx.stage import render_usd

    return render_usd(
        Path(path).resolve(),
        Path(out).resolve(),
        start=0,
        end=count - 1,
        fps=fps,
        resolution=resolution,
        samples=samples,
        denoise=True,
        camera_name=view,
        python=python,
        write_png=False,
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()),
        light_scale=0.89,
    )


def paired(wide, contact, out):
    """Show both cameras at native timing without drawing on either view."""
    import subprocess

    import imageio_ffmpeg

    out.mkdir(exist_ok=False)
    dst = out / "demo.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-i",
            str(wide),
            "-i",
            str(contact),
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
    )
    return dst
