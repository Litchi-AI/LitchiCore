"""Author a silent USD view of the robot, bottle and coupled fluid."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from litchisim.render.ovrtx.stage import render_usd


def create(stage_file, poses, width, height, fps, detail, points, arm, cfg, view_track=None):
    stage = Usd.Stage.CreateNew(str(stage_file))
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(scene.GetPrim())
    obj = UsdGeom.Xform.Define(stage, "/World/Bottle")
    pos = obj.AddTranslateOp()
    rot = obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    for j, row in enumerate(poses):
        pos.Set(Gf.Vec3d(*map(float, row[:3])), j)
        rot.Set(Gf.Quatd(float(row[6]), Gf.Vec3d(*map(float, row[3:6]))), j)
    surface = Sdf.ValueTypeNames

    def mesh(name, data, color, rough=0.45, metal=0.0, tex=False, uv=None):
        item = UsdGeom.Mesh.Define(stage, "/World/" + name)
        item.CreatePointsAttr(data.v.astype("f"))
        item.CreateFaceVertexIndicesAttr(data.f.astype("i").ravel())
        item.CreateFaceVertexCountsAttr(np.full(len(data.f), data.f.shape[-1], dtype="i"))
        item.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        item.CreateNormalsAttr(data.n.astype("f"))
        item.SetNormalsInterpolation("vertex")
        item.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(data.v.astype("f")))
        path = "/World/Looks/" + name.replace("/", "_")
        mat = UsdShade.Material.Define(stage, path)
        surf = UsdShade.Shader.Define(stage, path + "/Surface")
        surf.CreateIdAttr("UsdPreviewSurface")
        diffuse = surf.CreateInput("diffuseColor", surface.Color3f)
        diffuse.Set(Gf.Vec3f(*color))
        surf.CreateInput("roughness", surface.Float).Set(rough)
        surf.CreateInput("metallic", surface.Float).Set(metal)
        if tex:
            prim = UsdGeom.PrimvarsAPI(item).CreatePrimvar("st", surface.TexCoord2fArray, "vertex")
            prim.Set(
                np.ascontiguousarray(
                    uv if uv is not None else data.v[:, [1, 0]] * [0.568, 0.401] + [0.5, 0.5],
                    dtype="f",
                )
            )
            reader = UsdShade.Shader.Define(stage, path + "/ST")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", surface.Token).Set("st")
            tx = UsdShade.Shader.Define(stage, path + "/Tex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", surface.Asset).Set(str(Path(tex).resolve()))
            tx.CreateInput("sourceColorSpace", surface.Token).Set("sRGB")
            tx.CreateInput("st", surface.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            diffuse.ConnectToSource(tx.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(mat)
        return item

    from .optics import add_water, bottle

    bottle(stage, mesh, cfg.get("thick", False))
    volumes = add_water(stage, points, 160.0e-6, step=cfg.get("step", 1.20))
    np.save(stage_file.with_suffix(".volumes.npy"), volumes)
    from .workshop import environment, robot

    robot(stage, mesh, arm, cfg)
    environment(stage, mesh)
    camera = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.01, 24.0))
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(36.0 * height / width)
    camera.CreateFocalLengthAttr(53.0)
    op = camera.AddTransformOp()
    center = poses[:, :3] + 0.12 * Rotation.from_quat(poses[:, 3:7]).as_matrix()[:, :, 2]
    mid = gaussian_filter1d(center, 3.4, axis=0, mode="nearest")
    if len(poses) < 12:
        mid = center
    if view_track is not None:
        mid = view_track
    for j, (row, track) in enumerate(zip(poses, mid)):
        if detail:
            target = track * np.array([0.757, 0.93, 0.96]) + np.array([0.095, 0.0, 0.028])
            eye = target + np.array([-0.282, -0.854, 0.153])
        else:
            target = np.array([0.28, 0.045, 0.371])
            eye = np.array([-0.691, -2.37, 1.03])
        mat = Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*target.tolist()), Gf.Vec3d(0, 0, 1)
        )
        op.Set(mat.GetInverse(), j)
    stage.GetRootLayer().Save()


def frame_ids():
    """Wide shot at real time, then a tracking replay slowed around release."""
    return (
        np.arange(0, 697, 3),
        np.r_[np.arange(60, 294, 2), np.arange(294, 510), np.arange(510, 690, 3)],
    )


def film(take, renderer_python, *, width=1152, samples=24):
    """Render directly from the measured trajectory, partitioning the large USD meshes."""
    import json
    import subprocess

    take = Path(take).absolute()
    out = take / "film"
    out.mkdir()
    w, h = width, width * 3 // 4
    cfg = json.loads((take / "measurements.json").read_text())
    cfg["thick"] = True
    with np.load(take / "results.npz") as data:
        if int(data["rate"]) != 180:
            raise ValueError("Expected a 180 Hz bottle trace")
        q, points, arm = data["trace"], data["points"], data["arm"]
    clips = []
    volumes = {}
    for detail, ids in enumerate(frame_ids()):
        # Filter once before dividing the shot to avoid jumps at the cuts.
        poses = q[ids]
        center = poses[:, :3] + 0.12 * Rotation.from_quat(poses[:, 3:7]).as_matrix()[:, :, 2]
        track = gaussian_filter1d(center, 3.4, axis=0, mode="nearest")
        for offset in range(0, len(ids), 131 if detail else len(ids)):
            sl = slice(offset, offset + 131 if detail else None)
            indices = ids[sl]
            name = f"shot{detail}_{offset}"
            folder = out / name
            src = folder.with_suffix(".usdc")
            create(src, q[indices], w, h, 60, detail, points[indices], arm[indices], cfg, track[sl])
            np.save(src.with_suffix(".ids.npy"), indices)
            ml = np.load(src.with_suffix(".volumes.npy"))
            if len(ml) != len(indices) or not np.all(np.abs(ml - 160.0) < 0.65):
                raise ValueError("Optical water volume differs from the measured fill")
            for i, x in zip(indices, ml):
                if abs(volumes.setdefault(int(i), float(x)) - x) >= 0.001:
                    raise ValueError("Inconsistent surface at a shared frame")
            render_usd(
                src,
                folder,
                start=0,
                end=len(indices) - 1,
                fps=60,
                resolution=(w, h),
                samples=samples,
                denoise=True,
                light_scale=1.19,
                max_bounces=13,
                device="cuda:0",
                python=renderer_python,
                path_tracing_caches=False,
            )
            meta = json.loads((folder / "manifest.json").read_text())
            if not meta["all_frames_converged"] or meta["frames"] != len(indices) or meta["fps"] != 60:
                raise RuntimeError(f"Incomplete render for {name}")
            clips.append(f"file {name}/demo.mp4\nduration {len(indices) / 60:.6f}\n")
    index = out / "clips.ffconcat"
    index.write_text("ffconcat version 1.0\n" + "".join(clips))
    video = out / "flip-a-water-bottle.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(index),
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(video),
        ],
        check=True,
    )
    return video


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument("--renderer-python", type=Path, required=True)
    args = parser.parse_args()
    print(film(args.take, args.renderer_python))
