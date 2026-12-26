"""A timber worktop with a built-in ceramic hob, tiled wall and a second burner."""
import mujoco
import numpy as np
import trimesh

from demos.food.cherry_tomato_pick.indoor_environment import kitchen_visuals


def ceramic_tiles():
    rng = np.random.default_rng(114)
    height, width = 448, 1536
    y, x = np.mgrid[:height, :width]
    row = y // 64
    offset = (row % 2) * 64
    col = (x + offset) // 128
    field = rng.normal(0, 2.5, (8, 14))[row, col]
    edge = np.minimum.reduce([y % 64, 63 - y % 64, (x + offset) % 128, 127 - (x + offset) % 128])
    colors = np.array([187., 202., 194.]) + (field + .8 * np.cos(x/23) + .8 * np.sin(y/11))[..., None]
    colors += np.where(edge == 2, 9., 0.)[..., None]
    colors[edge < 2] = [133, 140, 133]
    return np.uint8(np.clip(colors, 0, 255))


def kitchen(spec):
    world = spec.worldbody
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    def prop(name, kind, pos, size, color, **kwargs):
        return world.add_geom(name=name, type=kind, pos=pos, size=size, rgba=[*color, 1.],
                              contype=0, conaffinity=0, mass=0., **kwargs)

    for i, x in enumerate((-.60, -.23, .14, .51)):
        prop(f"drawer_{i}", box, [x,-.327,-.065], [.181,.012,.069], [.25,.36,.32])
        prop(f"drawer_pull_{i}", box, [x,-.344,-.044], [.069,.007,.004], [.40,.34,.25])
    # Reuse the tomato kitchen's full-size sink and tap at the same counter height.
    room = kitchen_visuals({"indoor_environment": {"enabled": True, "floor_z_m": -.876}})
    for part in room:
        name = part.name.split("/")[-1]
        if not name.startswith(("sink_", "faucet_")):
            continue
        vertices = part.vertices + np.array([1.36, -1.60, 0.])
        mesh = spec.add_mesh(name=name, uservert=vertices.ravel(), userface=part.indices.ravel())
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                       rgba=[*part.color, 1.], contype=0, conaffinity=0, mass=0.)

    # Cast markings on a flush glass hob are below the pan and never support it.
    for i, radius in enumerate((.094, .100)):
        ring = trimesh.creation.annulus(r_min=radius-.00075, r_max=radius+.00075, height=.00065, sections=64)
        mesh = spec.add_mesh(name=f"zone_{i}", uservert=ring.vertices.ravel(), userface=ring.faces.ravel())
        world.add_geom(name=mesh.name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                       pos=[-.590,.228,.0352], rgba=[.48,.52,.49,1.], mass=0., contype=0, conaffinity=0)
    steel = [.47,.51,.49]
    prop("saucepan_body",cyl,[-.590,.228,.084],[.081,.045,0.],steel)
    prop("saucepan_lid_rim",cyl,[-.590,.228,.130],[.085,.003,0.], [.57,.59,.55])
    prop("saucepan_lid",mujoco.mjtGeom.mjGEOM_ELLIPSOID,[-.590,.228,.133],[.079,.079,.012],steel)
    prop("lid_knob",cyl,[-.590,.228,.151],[.014,.009,0.],[.14,.16,.15])
    prop("saucepan_handle",box,[-.703,.228,.109],[.058,.010,.007],[.15,.16,.15])
    for i,x in enumerate((.295,.357)):
        prop(f"mill_foot_{i}",cyl,[x,.218,.035],[.023,.011,0.],[.37,.27,.17])
        prop(f"mill_body_{i}",mujoco.mjtGeom.mjGEOM_ELLIPSOID,[x,.218,.083],
             [.021,.021,.049],[.49,.34,.21] if i==0 else [.78,.76,.66])
        prop(f"mill_head_{i}",mujoco.mjtGeom.mjGEOM_SPHERE,[x,.218,.133],[.024,0.,0.],
             [.47,.32,.19] if i==0 else [.73,.71,.62])
    prop("control_strip",box,[.309,-.218,.035],[.117,.020,.0006],[.115,.13,.13])
    for i,x in enumerate((.252,.309,.366)):
        prop(f"hob_dial_{i}",cyl,[x,-.217,.042],[.014,.006,0.],[.28,.30,.29])
        prop(f"dial_mark_{i}",box,[x,-.225,.0484],[.0008,.004,.00045],[.85,.83,.73])

class CartesianWrist:
    """Covers for the existing XYZ wrist stage and its rotary endpoint.

    The drives and their reflected armatures are in DexterousHand. These
    covers follow the measured translations and wrist orientation, without
    adding a second set of masses or contacts to the six-axis mechanism.
    """

    def __init__(self, holder):
        self.holder = holder
        self.parts = []

    def register(self, frontend):
        white = (.69, .72, .72)
        steel = (.35, .42, .45)
        rubber = (.045, .055, .060)
        teal = (.045, .32, .30)

        def shell(name, group, mesh, offset, color):
            name = "gantry_" + name
            mesh.apply_translation(offset)
            frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
            frontend.set_source_metadata(
                name, {"pbr": {"metallic": .82 if color == steel else .04, "roughness": .32}}
            )
            self.parts.append((name, group))

        def bearing(name, x, radius, length, color):
            mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=40)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
            shell(name, "ram", mesh, [x, 0, 0], color)

        def rod(name, x, z, radius, length, color):
            mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=40)
            shell(name, "ram", mesh, [x, 0, z], color)

        # The palm mount and motor share the intersection of the three
        # rotational axes. The outer motor and ram are in the sliding frame.
        shell("flange", "wrist", trimesh.creation.cylinder(radius=.0255, height=.007), [0, 0, .003], rubber)
        shell("joint", "wrist", trimesh.creation.icosphere(subdivisions=3, radius=.024), [0, 0, .003], steel)
        bearing("shaft", -.025, .014, .024, steel)
        bearing("ring", -.037, .024, .009, rubber)
        bearing("drive", -.064, .029, .046, white)
        bearing("seal", -.088, .028, .004, teal)
        bearing("cap", -.092, .024, .005, rubber)
        rod("collar", -.065, .031, .021, .017, steel)
        rod("boot", -.065, .042, .019, .008, rubber)
        rod("z_axis", -.065, .33, .013, .58, steel)
        rod("sleeve", -.065, .126, .017, .16, white)
        rod("band", -.065, .207, .0175, .008, teal)
        shell("carriage", "xy", trimesh.creation.box([.070, .070, .090]), [-.065, 0, .63], white)
        shell("crossbar", "x", trimesh.creation.box([.045, .8, .06]), [-.115, 0, .63], steel)
        for sign in (-1, 1):
            shell(f"rail_{1 + sign}", "fixed", trimesh.creation.box([.5, .042, .054]),
                  [-.4, sign * .38, .68], rubber)

    def update(self, frontend):
        from scipy.spatial.transform import Rotation

        p = self.holder.xpos
        q = Rotation.from_matrix(self.holder.xmat.reshape(3, 3)).as_quat()
        origin = {"wrist": p, "ram": p, "xy": [*p[:2], 0.], "x": [p[0], 0., 0.], "fixed": np.zeros(3)}
        for name, group in self.parts:
            frontend.update_pose(name, np.asarray(origin[group]), q if group == "wrist" else np.array([0., 0., 0., 1.]))
