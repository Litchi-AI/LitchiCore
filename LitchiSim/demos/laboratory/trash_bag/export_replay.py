"""Write a self-contained USD replay from the Newton film and the robots' recorded joints.

One time code is one film frame (``shot.VIDEO_FPS``). The kitchen around the shot is the render-only layer of
``render.ovrtx.environment``.
"""

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from litchisim.render.ovrtx.film import film_camera, matrix, new_stage, omni_surface, set_points, write_mesh
from litchisim.render.ovrtx.solids import creased, smoothstep, unit

from . import look, shot
from .bag import BagSpec, bag_grid
from .drawstring import KNOTS
from .hem import RouteB
from .scene import ROOT

TEXTURES = ROOT / "data/runtime/trash_bag/set/textures"
ARM_SHELLS = ROOT / "data/runtime/robots/dual_fr3_linker_l20/meshes/fr3v2/visual"
WHITE, GREY = "ShellWhite", "JointGrey"
FINISH = {"Ceramic": WHITE, "Graphite": GREY, "Pad": "Elastomer"}

MATERIALS = {                       # OmniSurface parameters
    # both faces of the film reflect, hence its high index
    "Film": dict(
        thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=0.50,
        diffuse_reflection_weight=0.90, diffuse_reflection_color=(0.70, 0.715, 0.72),
        subsurface_transmission_color=(0.90, 0.915, 0.91), subsurface_scattering_color=(0.90, 0.915, 0.91),
        specular_reflection_weight=1.0, specular_reflection_ior=1.8, specular_reflection_roughness=1.0,
        coat_weight=1.0, coat_roughness=0.06, geometry_normal_image=TEXTURES / "film_normal.png", geometry_normal_strength=2.2),
    "Tape": dict(
        thin_walled=True, enable_diffuse_transmission=True, subsurface_weight=0.22,
        diffuse_reflection_weight=0.95, diffuse_reflection_color=(0.38, 0.034, 0.034),
        subsurface_transmission_color=(0.50, 0.045, 0.040), subsurface_scattering_color=(0.50, 0.045, 0.040),
        specular_reflection_weight=1.0, specular_reflection_roughness=0.24, geometry_normal_image=TEXTURES / "tape_normal.png"),
    "Bin": dict(
        diffuse_reflection_weight=0.95, diffuse_reflection_color_image=TEXTURES / "bin_tone.png",
        specular_reflection_roughness=1.0, geometry_normal_image=TEXTURES / "bin_normal.png"),
    # no gloss: the sun that reaches the far wall would show as a white sheet beside the bag
    "BinInside": dict(
        diffuse_reflection_weight=1.0, diffuse_reflection_color=(0.010, 0.0103, 0.011), specular_reflection_weight=0.0),
    WHITE: dict(
        diffuse_reflection_weight=0.95, diffuse_reflection_color_image=TEXTURES / "shell_tone.png",
        specular_reflection_roughness=1.0, coat_weight=0.35, coat_roughness=0.10),
    GREY: dict(
        diffuse_reflection_weight=0.95, diffuse_reflection_color=(0.045, 0.047, 0.050), specular_reflection_roughness=1.0),
    "Elastomer": dict(
        diffuse_reflection_weight=0.95, diffuse_reflection_color=(0.030, 0.030, 0.032), specular_reflection_roughness=0.62),
    "Paper": dict(
        diffuse_reflection_weight=0.95, diffuse_reflection_color=(0.78, 0.77, 0.73), specular_reflection_weight=0.4,
        specular_reflection_roughness=0.6),
}


# Preview-surface authoring, shared with household/plastic_bag.
def _material(stage, name, color, roughness):
    from pxr import Gf, Sdf, UsdShade

    path = f"/World/Looks/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _mesh(stage, path, triangles, material):
    from pxr import UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(triangles, np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _sample(mesh, points, time, normals=None):
    from pxr import Vt

    points = np.ascontiguousarray(points, np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points), time)
    extent = np.stack([points.min(0), points.max(0)])
    mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(extent), time)
    if normals is not None:
        mesh.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, np.float32)), time)


def arm_motion(plan, path, frames, fps):
    """Body transforms (frames, bodies, 4, 4) and the two pinches (frames, 2, 3) at every film frame."""
    arms = plan["arms"]
    model, data = arms["model"], mj.MjData(arms["model"])
    recorded = arms.get("measurements", {}).get("film_qpos")
    if recorded is None:                                    # prescribed joints: the position loop is fed linearly
        at = np.arange(frames) * shot.FPS / fps
        qpos, pinches = (np.stack([np.interp(at, np.arange(len(values)), x)
                                    for x in values.reshape(len(values), -1).T], 1)
                         for values in (arms["joints"], path))
        pinches = pinches.reshape(frames, 2, 3)
    else:
        qpos = recorded[:frames]
    transforms = np.tile(np.eye(4), (frames, model.nbody, 1, 1))
    for pose, joints in zip(transforms, qpos):
        data.qpos[:] = joints
        mj.mj_kinematics(model, data)
        pose[:, :3, :3], pose[:, :3, 3] = data.xmat.reshape(-1, 3, 3), data.xpos
    if recorded is not None:
        pinches = transforms[:, [model.body(name).id for name in KNOTS]][..., :3, 3]
    return transforms, pinches


def robot_parts(plan):
    """(body, vertices, faces, finish); the base and the wrist get their visual shells (the workcell loads hulls)."""
    arms, parts = plan["arms"], []
    names = [arms["model"].body(i).name for i in range(arms["model"].nbody)]
    for part in arms["parts"]:
        name = names[part.body]
        if name.endswith(("panda_link0", "panda_link7")) or part.finish == "Knot":
            continue
        # the forearm's label, cut out of the shell along its triangles, is left in the shell's white
        parts.append((part.body, part.vertices, part.faces, WHITE if name.endswith("panda_link5") else FINISH[part.finish]))
    for link in ("link0", "link7"):
        scene = trimesh.load(ARM_SHELLS / f"{link}.dae")
        for node in scene.graph.nodes_geometry:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy().apply_transform(transform)
            finish = WHITE if np.mean(mesh.visual.material.main_color[:3]) > 107 else GREY
            parts += [(body, mesh.vertices, mesh.faces, finish)
                      for body, name in enumerate(names) if name.endswith(f"panda_{link}")]
    return unlettered(parts)


def unlettered(parts):
    """Paint the maker's lettering (small light pieces lying on a dark cover) in the cover's colour."""
    covers = {}
    for body, vertices, faces, finish in parts:
        if finish == GREY:
            covers.setdefault(body, []).append(vertices[np.unique(faces)])
    covers = {body: cKDTree(np.concatenate(points)) for body, points in covers.items()}
    result = []
    for body, vertices, faces, finish in parts:
        if finish != WHITE or body not in covers:
            result.append((body, vertices, faces, finish))
            continue
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        mesh.merge_vertices(digits_vertex=6)
        mesh.update_faces(mesh.area_faces > 5e-15)                      # a CAD sliver is not a letter
        letters = np.zeros(len(mesh.faces), bool)
        for piece in trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1):
            x = mesh.vertices[np.unique(mesh.faces[piece])]
            letters[piece] = np.ptp(x, axis=0).max() < 0.045 and np.median(covers[body].query(x)[0]) < 0.004
        result += [(body, mesh.vertices, mesh.faces[pick], paint) for pick, paint in ((~letters, WHITE), (letters, GREY))
                   if pick.any()]
    return result


def edited_camera(cfg, frames):
    """Eye, target, focus point, lens [mm] and f-number per film frame: ``render.cut`` lists (first frame, camera)."""
    rows = []
    for frame in range(frames):
        camera = cfg["cameras"][[name for first, name in cfg["cut"] if first <= frame][-1]]
        first, last = camera["move"]
        blend = shot.mj((frame - first) / (last - first))
        pose = [(1 - blend) * np.array(camera["from"][key]) + blend * np.array(camera["to"][key])
                for key in ("position", "look_at", "focus")]
        rows.append((*pose, camera["focal_mm"], camera["f_stop"]))
    return [np.array(column) for column in zip(*rows)]


def write_replay(geometry, plan, record, output, cfg, device):
    """Export the simulated film, the drawstring, the bin and the workcell poses."""
    fps, film, grab = int(record["film_fps"]), record["film"], cfg["hem"]["grab_frame"]
    frames, route = len(film), RouteB(plan)
    stage = new_stage(output, frames=frames, fps=fps)
    film_camera(stage, "/World/ReleaseCamera", *edited_camera(cfg["render"], frames))
    looks = {name: omni_surface(stage, f"/World/Looks/{name}", **inputs) for name, inputs in MATERIALS.items()}

    def still(name, part, finish, tile=1.0):
        return write_mesh(stage, f"/World/{name}", *part, looks[finish], tile=tile)

    path = record.get("knot_xyz")
    if path is None:  # Legacy prescribed-grip records predate knot samples.
        path = np.array([[route.endpoint(side, f, grab) for side in "LR"] for f in plan["frames"]])
    transforms, pinches = arm_motion(plan, path, frames, fps)
    robots = [(still(f"Robot_{i}", creased(vertices, faces, 32.0), finish, 0.32).AddTransformOp(), body)
              for i, (body, vertices, faces, finish) in enumerate(robot_parts(plan))]
    for name, part in zip(("Bin", "BinInside"), look.round_bin(geometry["TB_bin@1:v"], geometry["TB_bin@1:t"])):
        still(name, part, name)
    contents = [still(name, creased(geometry[f"{name}@1:v"], geometry[f"{name}@1:t"]), "Paper").AddTranslateOp()
                for name in shot.CONTENTS[1:]]
    folds = [[still(f"{name}_{side}", part, "Tape", 0.03).AddTransformOp()
              for name, part in (("Fold", look.pinched_fold()), ("Loop", look.loop_end(i)))] for i, side in enumerate("LR")]

    # per film frame: the lift of the contents, and each leg's share of the drawstring outside the hem
    at = np.arange(frames) * shot.FPS / fps
    rise = np.interp(at, np.arange(len(record["contents_dz"])), record["contents_dz"])
    if "measurements" in plan["arms"]:
        states = route.solve_states(plan["frames"], grab)
        in_hem = np.array([[route.geometry(side, states[f]["lam"], route.pinch(side, f), states[f]["lift"])["H"]
                            for side in "LR"] for f in plan["frames"]])
        lengths = .5 * (shot.STRING_L0 - in_hem)
    elif "leg_rest_m" in record:
        lengths = np.repeat(record["leg_rest_m"][:, None], 2, axis=1)
    else:
        # For older replays, estimate the enclosed length from the recorded
        # string row outside each notch. This only affects the drawn tape.
        ring = record["base"][:, np.isclose(record["h"], shot.H_STR)]
        segments = np.linalg.norm(np.roll(ring, -1, axis=1) - ring, axis=2).reshape(len(ring), 2, -1)
        arc = np.linspace(-.5 * shot.BAG_W, .5 * shot.BAG_W, segments.shape[2] + 1)
        notch = np.diff(np.clip(arc, -route.lip_half, route.lip_half)) / np.diff(arc)
        lengths = .5 * np.maximum(0., shot.STRING_L0 - segments @ (1. - notch))
    legs = np.stack([np.interp(at, np.arange(len(lengths)), leg) for leg in lengths.T], 1)

    spec = BagSpec.from_config(cfg)
    solids = [(geometry[f"{name}@1:v"] - np.array(shot.BIN_C), geometry[f"{name}@1:t"], name != "TB_bin")
              for name in shot.SOLIDS]
    bag = look.Film(film, fps, bag_grid(spec.cell_m, spec.rim_cell_m), solids, rise, cfg["render_mesh"], device)
    film_uv = bag.corners / [look.WIDTH, shot.BAG_H]
    tape_uv = (bag.corners - [0, look.TAPE_ROWS[0]]) / [0.24, look.TAPE_WIDTH]
    layers = [(name, finish, uv[pick], side, *np.unique(bag.triangles[pick], return_inverse=True))
              for name, finish, uv, pick, side in (("Film", "Film", film_uv, slice(None), 1.0),
                                                   ("FilmHem", "Film", film_uv, bag.hem, -1.0),
                                                   ("HemTape", "Tape", tape_uv, bag.tape, 0.0))]
    gap = look.LAYER * smoothstep((bag.h - shot.HEM_FROM) / 0.002)[:, None]
    tapes = {(i, side): look.Tape(seed=10 * i + side + 1) for i in range(2) for side in (-1, 1)}
    moving = {}

    def draw(name, frame, v, f, n, uv, finish):
        if name not in moving:
            moving[name] = write_mesh(stage, f"/World/{name}", v, f, n, uv, looks[finish])
        set_points(moving[name], v, n, frame)

    for frame, (points, normals) in enumerate(bag):
        for op, body in robots:
            op.Set(matrix(transforms[frame, body]), frame)
        for op in contents:
            op.Set((0.0, 0.0, float(rise[frame])), frame)
        for name, finish, uv, side, used, local in layers:
            draw(name, frame, (points + side * gap * normals)[used], local.reshape(-1, 3), normals[used], uv, finish)
        for i, knot in enumerate(pinches[frame]):
            ends = {side: points[bag.ends[i, side]] for side in (-1, 1)}
            apart = unit(ends[1].mean(0) - ends[-1].mean(0))
            for side, end in ends.items():
                part = tapes[i, side].part(end, -side * apart, knot, legs[frame, i], np.array([0, 0, -0.6]) + 0.8 * side * apart)
                draw(f"Tape_{'LR'[i]}_{'AB'[side > 0]}", frame, *part, "Tape")
            pull = unit(knot - (ends[1].mean(0) + ends[-1].mean(0)) / 2)
            y = unit(np.cross([0.0, 0.0, 1.0], pull))
            pose = np.eye(4)
            pose[:3] = np.column_stack([pull, y, np.cross(pull, y), knot])
            for op in folds[i]:
                op.Set(matrix(pose), frame)
    stage.GetRootLayer().Save()
    return fps, frames
