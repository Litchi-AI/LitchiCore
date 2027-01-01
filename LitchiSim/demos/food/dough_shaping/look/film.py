"""Author the rolling sequence as USD, render it and print the frames."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from pxr import Sdf, UsdGeom, UsdShade, Vt
from scipy.ndimage import gaussian_filter

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.render.finish import LUMA, encode_frames, encoded, linear
from litchisim.render.ovrtx.solids import smoothstep
from litchisim.render.ovrtx.stage import render_usd

from ..arms import FPS
from ..rolling import RADIUS, build
from ..skin import Boundary
from . import kitchen, robots

LEAD = 4  # recorded frames rendered first and dropped while the renderer settles
F_NUMBER = 8.0
# Key every pose this many frames early. A request that rounds to either side of a key makes the
# renderer rebuild the geometry on each submission, so that frame would never converge.
EARLY = 1e-4


def author(file, r, indices, view, aspect):
    """Write the set, the recorded action and the camera. Lights go to ``<stem>_lights.usda``."""
    from ..visual import camera, normals, points

    file = Path(file).resolve()
    lights = file.with_name(file.stem + "_lights.usda")
    scene = kitchen.build(file, lights, len(indices), FPS)
    stage = scene.stage
    camera(stage, "ego" if view == "detail" else view, aspect, indices, True)

    m, (visual, art), _ = build(float(r["dt"]), float(r["yaw"]))
    links = robots.add_links(scene, m, visual, art)
    robots.add_mounts(scene)
    pin, spin = robots.add_pin(scene, m)
    tools = pin, robots.add_cleaver(scene, m)

    skin = Boundary(r["initial"], r["bonds"], r["field"][0] > 0.0)
    dough = UsdGeom.Mesh.Define(stage, "/World/Dough")
    dough.CreateSubdivisionSchemeAttr("none")
    dough.CreateDoubleSidedAttr(True)
    dough.SetNormalsInterpolation("vertex")
    dough.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(skin.faces.ravel()))
    dough.CreateFaceVertexCountsAttr(Vt.IntArray(len(skin.faces), 3))
    st = UsdGeom.PrimvarsAPI(dough).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(skin.uv, "f")))
    UsdShade.MaterialBindingAPI.Apply(dough.GetPrim()).Bind(scene.finishes["dough"][0])
    xyz, nml = dough.CreatePointsAttr(), dough.CreateNormalsAttr()

    lens = UsdGeom.Camera(stage.GetPrimAtPath("/World/ReleaseCamera"))
    lens.CreateFStopAttr(100.0 * F_NUMBER)  # USD lens lengths are tenths of a metre here
    focus = lens.CreateFocusDistanceAttr()
    pan = lens.GetOrderedXformOps()[0]
    views = [pan.Get(i) for i in range(len(indices))]
    pan.GetAttr().Clear()
    d = mj.MjData(m)
    for i, k in enumerate(indices):
        key = i - EARLY
        if not (r["field"][k] > 0.0).all():
            raise ValueError("The rolling film expects an intact sheet")
        d.qpos[:] = r["q"][k] - r["v"][k] * m.opt.timestep
        mjcf.kinematics(m, d)
        for j, op in links.items():
            op.Set(robots.pose(d.xmat[j].reshape(3, 3), d.xpos[j]), key)
        for j, op in enumerate(tools):
            op.Set(robots.pose(r["rot"][k, j], r["p"][k, j]), key)
        spin.Set(float(np.rad2deg(r["spin"][k, 0])), key)
        v = skin.points(r["x"][k])
        xyz.Set(points(v), key)
        nml.Set(points(normals(v, skin.faces)), key)
        pan.Set(views[i], key)
        eye = np.array(views[i])
        contact = r["p"][k, 0] - (0.0, 0.0, RADIUS)
        focus.Set(float((eye[3, :3] - contact) @ eye[2, :3]), key)
    scene.save()
    return lights


def develop(path, seed):
    """Lens and print: slight halation and vignette, a gentle curve and fine luminance grain."""
    light = linear(np.asarray(Image.open(path).convert("RGB"), np.float32) / 255)
    h, w = light.shape[:2]
    glow = [gaussian_filter(np.maximum(c - 0.72, 0), 0.010 * h) for c in np.moveaxis(light, 2, 0)]
    y, x = np.mgrid[0:h, 0:w]
    corner = 4 * ((x / w - 0.5) ** 2 + (y / h - 0.5) ** 2 * (h / w) ** 2)
    light = (light + np.dstack(glow) * (0.26, 0.17, 0.12)) * (1 - 0.13 * corner)[..., None]
    out = encoded(light)
    out = out + 0.18 * (smoothstep(out) - out)
    grey = (out @ LUMA)[..., None]
    grain = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), 0.55 * h / 1080)
    grain = grain[..., None] / grain.std() * 0.006
    out = out + grain * (0.35 + 1.3 * np.sqrt(np.clip(grey * (1 - grey), 0, 1)))
    return np.round(255 * np.clip(out, 0, 1)).astype(np.uint8)


def lead_in(indices, count):
    """Recorded frames next to the first one, ending on its neighbour, so nothing repeats."""
    first = indices[0]
    if first >= LEAD:
        return list(range(first - LEAD, first))
    return [min(first + k, count - 1) for k in range(LEAD, 0, -1)]


def shoot(r, output, *, python, view, frames, spp, width, height, device):
    """Film the chosen recorded frames into ``output/<view>/demo.mp4``."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    count = len(r["x"])
    indices = list(range(count)) if frames is None else list(frames)
    lead = lead_in(indices, count)
    source = output / f"{view}.usdc"
    lights = author(source, r, lead + indices, view, width / height)
    movie = render_usd(
        source,
        output / view,
        start=0,
        end=len(lead) + len(indices) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=6,
        path_tracing_caches=False,
        texture_streaming=False,
        environment=lights,
        studio_lights=False,
        python=Path(python) if python else None,
        device=device,
        write_png=True,
    )
    raw = sorted((output / view / "rgb").glob("*.png"))
    for path in raw[: len(lead)]:
        path.unlink()
    prints = []
    for k, path in zip(indices, raw[len(lead) :]):
        Image.fromarray(develop(path, k)).save(path)
        prints.append(path)
    encode_frames((np.asarray(Image.open(p)) for p in prints), movie, FPS)
    return movie
