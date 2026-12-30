"""Whole-skin banana peeling under contact-acquired robot loads."""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.assets.portable_scene import PortableScene, surface_normals
from . import prep_station
from .pith_layer import flesh_interface, surface_fit
from litchisim.engine.backend.custom.fracture_shell import DeviceFractureShell, FractureShellMaterial
from litchisim.engine.runner import DemoSetup
from .pedicel_reading import PedicelReading
from .peel_batch import PeelBatch
from .peel_geometry import pedicel_frame, pedicel_ratios
from .bend_back import install_bend_back
from .peel_geometry import CORE, SKIN, edge_graph, fiber_tangents, whole_skin, coarsen_skin

ROOT = Path(__file__).resolve().parents[3]
RIG = "SHARPA_WAVE_RIG"
PADS = ("SHARPA__visual__left_thumb_DP__left_thumb_DP__geom_2",
        "SHARPA__visual__left_index_DP__left_index_elastomer_visual")


def hold_grasp(scene, start):
    palm = (RIG, "left_hand_C_MC")
    position, quat = scene.control(*palm, start)
    inverse = Rotation.from_quat(quat).inv()
    for name, obj in scene.objects.items():
        if (obj.get("rig") != RIG or not name.startswith("SHARPA__visual__left_")
                or name.startswith("SHARPA__visual__left_hand_C_MC__")):
            continue
        point, rotation = scene.prescribed_pose(name, start)
        def pose(t, point=point, rotation=rotation):
            center, q = scene.control(*palm, t)
            delta = Rotation.from_quat(q) * inverse
            return center + delta.apply(point-position), (delta * Rotation.from_quat(rotation)).as_quat()
        scene.pose_overrides[name] = pose


class BananaPeeling:
    def __init__(self, cfg):
        robot = cfg.get("robot", {})
        grip = cfg["grip"]
        self.robot = None
        dynamic = robot.get("dynamic", False)
        if dynamic and (cfg.get("stationary_grip") or grip.get("virtual_pads") or grip.get("pad_track") is not None):
            raise ValueError("disable robot.dynamic for stationary or custom pad tracks")
        if dynamic:
            from .upright import UP, Upright

            cfg = deepcopy(cfg)
            cfg["sim"]["duration"] = min(cfg["sim"]["duration"], robot["duration_s"])
            cfg["grip"]["escape_m"] = robot["escape_m"]
            cfg["material"]["pedicel"].update(
                cross_fiber_strength_ratio=robot["pedicel_strength_ratio"],
                cross_fiber_energy_ratio=robot["pedicel_energy_ratio"])
        self.cfg = cfg
        self.scene = scene = PortableScene(ROOT/"data/runtime/banana/scene.npz")
        self.start = float(cfg["control_start_time_s"])
        grip = cfg["grip"]
        keyframes = grip.get("bend_back_joints_deg")
        if keyframes is not None and grip.get("pad_track") is None and not grip.get("virtual_pads", False):
            install_bend_back(scene, self.start, keyframes, RIG)
        else:
            hold_grasp(scene, self.start)
        self.camera_rotation = scene.arrays["camera"][0, :3, :3]
        if "orbit_deg" in cfg["render"]:
            azimuth, elevation = np.deg2rad(cfg["render"]["orbit_deg"])
            outward = np.array([np.cos(azimuth)*np.cos(elevation), np.sin(azimuth)*np.cos(elevation), np.sin(elevation)])
            # Keep the fruit's long (world X) axis horizontal except in an end-on view.
            reference = np.array([1., 0., 0.]) if abs(outward[0]) < .999 else np.array([0., 1., 0.])
            right = reference - reference.dot(outward)*outward
            right /= np.linalg.norm(right)
            self.camera_rotation = np.column_stack((right, np.cross(outward, right), outward))
        v, faces, self.uv, flesh = whole_skin(scene)
        self.visual_vertices, self.visual_faces = v, faces
        levels = cfg["sim"]["coarsen_levels"]
        if type(levels) != int or levels not in (0, 1, 2):
            raise ValueError("the native banana asset supports zero, one or two subdivision reductions")
        for _ in range(levels):
            v, faces = coarsen_skin(v, faces)
        self.vertices, self.faces = v, faces
        self.binding = None
        core, core_faces = scene.mesh(CORE)
        core_faces = core_faces[flesh]
        flesh_ids = np.unique(core_faces)
        self.core = core[flesh_ids]
        self.origin = self.core.mean(0).astype(float)
        self.core_faces = np.searchsorted(flesh_ids, core_faces)
        self.core_uv = scene.arrays[scene.objects[CORE]["prefix"]+"_uv"][flesh]
        self.material = scene.meta["materials"][scene.objects[SKIN]["materials"][0]]
        self.texture = np.asarray(Image.open(scene.path.parent/self.material["texture"]).convert("RGB"))
        m = cfg["material"]
        distances = cKDTree(self.core).query(v)[0]
        self.pith_offsets = None
        shell_options = {}
        if "pith" in m:
            layer = m["pith"]
            thickness = m["shell"]["thickness_m"]
            offsets, clearance, fitted_weight, extra_mass = flesh_interface(
                self.visual_vertices, surface_normals(self.visual_vertices, self.visual_faces),
                self.core, self.core_faces, layer, thickness)
            # Subdivision reduction retains a subset of source positions.
            vertex_ids = cKDTree(self.visual_vertices).query(v)[1]
            if not np.allclose(self.visual_vertices[vertex_ids], v, rtol=0., atol=1.e-8):
                raise ValueError("expected shell vertices on the source peel")
            self.pith_offsets = offsets[self.visual_faces]
            weights = fitted_weight[vertex_ids]
            shell_options = dict(core_clearance_m=clearance[vertex_ids], added_areal_mass_kg_m2=extra_mass[vertex_ids])
        else:
            weights = np.clip(1.-distances/m["adhesion_range_m"], 0., 1.)
        # The stalk projects beyond the flesh. Grade its effective reinforcement
        # continuously with distance; every interface still has finite toughness.
        stem = np.clip(distances/m["stalk_transition_m"], 0., 1.)
        reinforcement = 1.+(m["stalk_reinforcement"]-1.)*stem*stem*(3.-2.*stem)
        cross_strength = m["cross_fiber_strength_ratio"]
        cross_work = m["cross_fiber_energy_ratio"]
        if "pedicel" in m:
            neck_origin, neck_axis = pedicel_frame(self.visual_vertices, self.core)
            stations = (v-neck_origin) @ neck_axis
            cross_strength, cross_work = pedicel_ratios(stations, m["pedicel"], cross_strength, cross_work)
        if "body_tissue" in m:
            tissue = m["body_tissue"]
            start, end = tissue["transition_depths_m"]
            if not (np.isfinite([start, end]).all() and 0 <= start < end):
                raise ValueError("expected increasing finite tissue transition depths")
            axis = np.linalg.svd(self.core-self.core.mean(0), full_matrices=False)[2][0]
            if axis @ pedicel_frame(self.visual_vertices, self.core)[1] < 0:
                axis = -axis
            depth = (self.core @ axis).max() - v @ axis
            fraction = np.clip((depth-start)/(end-start), 0., 1.)
            fraction *= fraction*(3.-2.*fraction)
            shell_options["material_scales"] = {
                name: 1. + (factor-1.)*fraction for name, factor in tissue["scales"].items()
            }
        self.bond_area = weights[faces].ravel()
        g, sim = cfg["grip"], cfg["sim"]
        self.dt = float(sim["dt"])
        tree = cKDTree(self.visual_vertices)
        # Acquire effective support pads only where the supporting hand touches the fruit.
        support = []
        for name, obj in scene.objects.items():
            if not dynamic and obj.get("rig") == RIG+".001" and ("elastomer" in name or "thumb_DP__geom_2" in name):
                points = scene.transform(name, scene.mesh(name)[0], self.start)
                if tree.query(points)[0].min() <= g["support_contact_band_m"]:
                    support.append(name)
        self.pads = (*PADS, *support)
        fibers = fiber_tangents(v, faces)
        if "velocity_damping_s_inv" in cfg["sim"]:
            shell_options["velocity_damping_s_inv"] = cfg["sim"]["velocity_damping_s_inv"]
        if dynamic:
            # Small core motions are measured in a co-moving frame. Gravity
            # points down the initial vertical axis. Support is handled in MuJoCo.
            shell_options["gravity"] = -9.81 * UP
        self.solver = DeviceFractureShell(v-self.origin, faces, device=sim.get("device", cfg["device"]), dt=self.dt,
            num_envs=sim.get("num_envs", 1),
            substeps=sim["substeps"], iterations=sim["iterations"],
            material=FractureShellMaterial(**m["shell"]), fiber_directions=fibers,
            cross_fiber_strength_ratio=cross_strength,
            cross_fiber_energy_ratio=cross_work,
            center=(0.,0.,0.), flesh_radii=np.ptp(self.core, axis=0)/2,
            reinforcement=reinforcement, fiber_stretch_ratio=m["fiber_stretch_ratio"], interface_shear_ratio=m["interface_shear_ratio"],
            couple_edge_samples=True, core_mesh=(self.core-self.origin, self.core_faces), bond_weights=weights,
            foundation_modulus_pa=m["flesh_modulus_pa"], adhesion_stiffness_pa_m=m["adhesion_stiffness_pa_m"],
            interface_openings_m=m["interface_openings_m"], tool_count=len(self.pads), tool_radius_m=g["radius_m"],
            floor_z_m=float(scene.mesh("Plane")[0][:, 2].max()-self.origin[2]), preload_n=g["preload_n"],
            grip_stiffness_n_m=g["stiffness_n_m"], escape_distance_m=g["escape_m"], **shell_options)
        self.neck_reading = None
        if "pedicel" in m:
            self.neck_reading = PedicelReading(v, faces, self.core, self.solver.topology, fibers,
                                               neck_origin, neck_axis, m["pedicel"])
        self.physical_steps = 0
        self.pinch_path = []
        self.previous_motion = None
        self.minimum_grip_speed = None
        self.peak_flap_speed = None
        self.peak_flap_slit = 0.
        self.bond_area *= np.repeat(self.solver.topology["areas"]/3, 3)
        # Fit each pad sphere to the measured surface nearest the skin at grasp time.
        self.pad_local = []
        nodes = cKDTree(v)
        for name in self.pads:
            points = scene.transform(name, scene.mesh(name)[0], self.start)
            distance, ids = tree.query(points)
            patch = np.argsort(distance)[:24]
            contact = self.visual_vertices[ids[patch]].mean(0)
            axis = points.mean(0)-contact
            inset = g["inset_m"] if name in PADS else g["support_inset_m"]
            center = contact + axis/np.linalg.norm(axis) * (g["radius_m"]-inset)
            # Resolve the sub-cell offset between the source pad and the reduced
            # collision surface. Membership still comes from the live contact solve.
            gap, closest = nodes.query(center)
            nominal = g["radius_m"]-.0002
            if gap > nominal:
                center += (v[closest]-center)*(1.-nominal/gap)
            p, q = scene.pose(name, self.start)
            self.pad_local.append(Rotation.from_quat(q).inv().apply(center-p))
        # The horizontal demo can use a lighter pinch than the live pad
        # limit. Dynamic and virtual tools keep their own pressure input.
        force = g["preload_n"]
        if not dynamic and not g.get("virtual_pads") and g.get("pad_track") is None:
            nominal = float(g.get("prescribed_preload_n", force))
            if not np.isfinite(nominal) or nominal < 0.0:
                raise ValueError("prescribed_preload_n must be finite and nonnegative")
            force = min(nominal, force)
        self.solver.preload.assign([force]*len(PADS)+[g["support_preload_n"]]*len(support))
        self.track = g.get("pad_track")
        if self.track is not None:
            self.track_times = np.asarray([row["t"] for row in self.track], dtype=float)
            self.track_points = np.asarray([row["centers_m"] for row in self.track], dtype=float)
            self.track_phases = np.asarray([row["phases"] for row in self.track])
            count = len(self.track_times)
            if (not count or self.track_times[0] != 0 or not np.isfinite(self.track_times).all()
                    or np.any(np.diff(self.track_times) <= 0) or self.track_points.shape != (count,2,3)
                    or not np.isfinite(self.track_points).all() or self.track_phases.shape != (count,2)
                    or not np.isin(self.track_phases,[0,1,2,3]).all()):
                raise ValueError("pad_track requires increasing times from zero and two pad commands per sample")
        self.virtual_pads = self.track is not None or g.get("virtual_pads", False)
        self.time = 0.
        self.custom_control = self.virtual_pads
        self.solver.tool.assign([self.scene.transform(name, pt, self.start)-self.origin
                                 for name, pt in zip(self.pads, self.pad_local)])

        # Material coordinates for reporting only. No mask enters the solver.
        pinch = self.solver.tool.numpy()[:len(PADS)].mean(axis=0) + self.origin
        along = dijkstra(edge_graph(v, faces), directed=False, indices=nodes.query(pinch)[1])
        self.distal_corners = (along > .62*along.max())[faces].ravel()

        if self.track is not None:
            initial = self.solver.tool.numpy()
            initial[:2] = self.track_points[0]-self.origin
            self.solver.tool.assign(initial)

        self.batch = PeelBatch(self)
        if dynamic:
            self.robot = Upright(self)
            self.custom_control = True

    def reset(self):
        self.batch.reset()
        if self.robot is not None:
            self.robot.reset()
        self.time = 0.0
        self.physical_steps = 0
        self.custom_control = self.virtual_pads or self.robot is not None

    def drive_time(self, t):
        grip = self.cfg["grip"]
        elapsed = min(t*grip["playback_rate"], grip["source_pull_s"])
        return self.start + (0. if self.cfg.get("stationary_grip", False) else elapsed)

    def commands(self, now, inputs):
        """Sample the prescribed motion at setup or handle an explicit input."""
        drive = self.drive_time(now)
        positions, rotations = [], []
        for name, local in zip(self.pads, self.pad_local):
            p, q = self.scene.pose(name, drive)
            positions.append(p+Rotation.from_quat(q).apply(local))
            rotations.append(q)
        phase = 1 if now <= self.cfg["grip"]["capture_s"] else 2
        if now >= self.cfg["grip"]["release_time_s"]:
            phase = 3
        if self.track is not None:
            i = min(np.searchsorted(self.track_times,now,side="right")-1,len(self.track_times)-1)
            j = min(i+1,len(self.track_times)-1)
            alpha = (now-self.track_times[i])/(self.track_times[j]-self.track_times[i]) if i!=j else 0.
            inputs = {"pad_positions_m": (1.-alpha)*self.track_points[i]+alpha*self.track_points[j],
                      "pad_phases": self.track_phases[i], "pad_rotations_xyzw": [[0,0,0,1]]*2, **inputs}
        # A controller can drive either pad anywhere on the still-intact skin.
        output = []
        support = 1 if now <= self.cfg["grip"]["capture_s"] else 2
        phases = [phase] * len(PADS) + [support] * (len(self.pads) - len(PADS))
        for key, default in (("pad_positions_m", positions), ("pad_rotations_xyzw", rotations),
                             ("pad_phases", phases)):
            value = np.asarray(default)
            if key in inputs:
                command = np.asarray(inputs[key])
                if command.shape != value[:len(PADS)].shape:
                    raise ValueError(f"two peeling pad commands required for {key}")
                value = np.concatenate((command, value[len(PADS):]))
            if value.shape != np.shape(default) or not np.isfinite(value).all():
                raise ValueError(f"invalid {key}")
            if key == "pad_phases" and not np.isin(value, [0, 1, 2, 3]).all():
                raise ValueError("invalid pad phase")
            if key == "pad_positions_m":
                value = value-self.origin
            elif key == "pad_rotations_xyzw":
                norm = np.linalg.norm(value, axis=1, keepdims=True)
                if np.any(norm < 1.e-8):
                    raise ValueError("zero pad quaternion")
                value = value/norm
            output.append(value)
        p, q = self.scene.pose(CORE, drive)
        pose = np.r_[p+Rotation.from_quat(q).apply(self.origin)-self.origin, q]
        return (*output, pose)

    def step(self, t, inputs):
        del t
        if self.physical_steps >= len(self.batch.times):
            raise IndexError("step exceeds the configured peeling duration")
        overrides = None
        if self.robot is not None:
            if any(name.startswith("pad_") and name != "pad_preload_n" for name in inputs):
                raise ValueError("disable robot.dynamic and set grip.virtual_pads for direct pad commands")
        elif "motor_torque_nm" in inputs:
            raise ValueError("motor torque commands require robot.dynamic")
        elif any(k in inputs for k in ("pad_positions_m", "pad_rotations_xyzw", "pad_phases")):
            overrides = self.batch.pad_targets(inputs)
            if overrides is None:
                overrides = self.commands(self.time + self.dt, inputs)
            self.custom_control = True
        self.batch.step(self.physical_steps, overrides, self.robot, self.time, inputs)
        self.time += self.dt
        self.physical_steps += 1

    def verify(self):
        return self.batch.verify(self)

    def _ensure_binding(self):
        from litchisim.assets.fracture_surface import FaceLocalRenderBinding
        if self.binding is None:
            self.binding = FaceLocalRenderBinding(self.vertices, self.faces, self.visual_vertices, self.visual_faces)

    def _peel_surfaces(self):
        self._ensure_binding()
        points = self.solver.q.numpy()+self.origin
        broken = self.solver.damage.numpy().reshape(-1,2).min(axis=1) >= 1.-1e-6
        half = .5*self.solver.material.thickness_m
        if self.pith_offsets is None:
            points, normal = self.binding.evaluate(points, broken)
            inner = points-half*normal
        else:
            points, normal, inner = self.binding.evaluate(points, broken, rest_offsets=self.pith_offsets)
        outer = points+half*normal
        return outer, normal, inner

    def register(self, frontend):
        exclude = {CORE, SKIN}
        if self.virtual_pads:
            import trimesh
            # Show the actual load tools in custom trajectories. The source arm
            # does not solve IK for arbitrary operator-supplied poses.
            exclude.update(n for n,o in self.scene.objects.items()
                           if o.get("rig")==RIG or (n.startswith("Link-") and n.endswith(".001")))
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=self.cfg["grip"]["radius_m"])
            for i in range(2):
                frontend.add_mesh(f"peeling_pad_{i}",sphere.vertices,sphere.faces,color=(.23,.29,.32),solid=True)
        self.prep_objects = []
        if self.robot is not None:
            from .upright import BASES

            exclude.update(self.scene.objects)
            self.robot.register(frontend)
            self.prep_objects = prep_station.register(frontend, bases=BASES)
        elif self.cfg["render"].get("prep_station", False) and not self.virtual_pads:
            exclude.update(prep_station.FURNITURE)
            self.prep_objects = prep_station.register(frontend)
        self.scene.register(frontend, exclude=exclude)
        self._ensure_binding()
        front = self.visual_vertices[self.visual_faces].reshape(-1,3)
        indices = np.arange(len(front), dtype=np.int32).reshape(-1,3)
        frontend.add_mesh("banana_flesh", self.core[self.core_faces].reshape(-1,3),
            np.arange(self.core_faces.size).reshape(-1,3), texcoords=self.core_uv.reshape(-1,2),
            albedo_texture=self.texture, solid=True)
        frontend.add_deformable_mesh("banana_skin", front, indices, texcoords=self.uv.reshape(-1,2),
                                     albedo_texture=self.texture, solid=True)
        frontend.add_deformable_mesh("banana_inner_skin", front, indices[:, ::-1].copy(),
                                     color=(.90,.78,.49), solid=True)
        wall_rest = np.repeat(front[self.binding.wall_pairs[:,0]], 6, axis=0)
        frontend.add_deformable_mesh("banana_torn_edges", wall_rest,
            np.arange(len(wall_rest)).reshape(-1,3), color=(.84,.70,.42), solid=True)

    def snapshot(self, frontend, t):
        drive = self.drive_time(t)
        self.scene.snapshot(frontend, drive)
        if self.virtual_pads:
            for i,p in enumerate(self.solver.tool.numpy()[:2]):
                frontend.update_pose(f"peeling_pad_{i}",p+self.origin,[0.,0.,0.,1.])
        frontend.update_pose("banana_flesh", *self.scene.pose(CORE, drive))
        outer, normal, inner = self._peel_surfaces()
        frontend.update_mesh("banana_skin", outer, normals=normal)
        inner_normals = normal if self.pith_offsets is None else self.binding.layer_normals(inner, normal)
        frontend.update_mesh("banana_inner_skin", inner, normals=-inner_normals)
        frontend.update_mesh("banana_torn_edges", self.binding.walls_between(outer, inner))
        for part in ("banana_skin", "banana_inner_skin", "banana_torn_edges"):
            frontend.update_pose(part, np.zeros(3), np.array([0., 0., 0., 1.]))
        for part in self.prep_objects:
            frontend.update_pose(part, np.zeros(3), np.array([0., 0., 0., 1.]))
        if self.robot is not None:
            self.robot.snapshot(frontend, self.origin, t)
        elif self.prep_objects:
            frontend.update_camera_pose("source", *prep_station.camera(t))
        elif self.cfg["render"].get("auto_frame", True):
            core = self.scene.transform(CORE, self.core, drive)
            pads = self.solver.tool.numpy()+self.origin
            cloud = np.vstack([core,pads[self.solver.phase.numpy() != 3]])
            center = (cloud.min(0)+cloud.max(0))/2
            rot = self.camera_rotation
            local = (cloud-center) @ rot
            c = self.scene.meta["camera"]
            tan_x = c["horizontal_aperture"]/(2*c["lens"])
            width,height = c["resolution"]
            distance = np.max(local[:,2])+1.35*max(abs(local[:,0]).max()/tan_x,
                                                    abs(local[:,1]).max()/(tan_x*height/width))
            frontend.update_camera_pose("source", center+rot[:,2]*distance, Rotation.from_matrix(rot).as_quat())

    def surface_inputs(self):
        """Freeze a single recorded surface for the offline geometric checks."""
        outer, _, inner = self._peel_surfaces()
        topology = self.solver.topology
        corners = topology["corners"].astype(float) + self.origin
        direction = np.linalg.svd(self.core-self.core.mean(axis=0), full_matrices=False)[2][0]
        _, stalk_axis = pedicel_frame(self.visual_vertices, self.core)
        if direction @ stalk_axis < 0:
            direction = -direction
        tip = (self.core @ direction).max()
        body = (tip - corners @ direction) > .010
        area = np.repeat(topology["areas"]/3., 3)
        weights = self.solver.bond_weight.numpy()
        intact = self.solver.interface_damage.numpy() < 1.-1.e-6
        full = weights >= .95
        # A triangle qualifies only if its three supporting material corners
        # were bonded and none has completely failed. Use rest area for coverage.
        face_mask = (body & (weights > 0.) & intact).reshape(-1,3).all(axis=1)
        ids = face_mask[self.binding.owner]
        report = dict(body_full_bond_area_fraction=float(area[body & full].sum()/area[body].sum()),
                      body_attached_area_fraction=float(area[body & (weights > 0.) & intact].sum()/area[body].sum()))
        pose, quat = self.scene.pose(CORE, self.drive_time(self.time))
        walls = self.binding.walls_between(outer, inner)
        reference = self.visual_vertices[self.visual_faces[ids]]
        return (self.core, self.core_faces, direction, pose, quat, outer, inner, walls, ids, reference, report)

    def flesh_fit(self):
        """Measure inner triangles against the actual flesh in its current frame."""
        return surface_fit(*self.surface_inputs())

    def verify_world(self, measured_surface=None):
        r = self.solver.reading()
        detached = self.solver.interface_damage.numpy() >= 1.-1e-6
        broken = self.solver.damage.numpy().reshape(-1,2).min(axis=1) >= 1.-1e-6
        topology = self.solver.topology
        pairs = topology["pairs"]
        points = self.solver.q.numpy()
        openings = np.linalg.norm(points[pairs[:,1]]-points[pairs[:,0]], axis=1).reshape(-1,2).mean(axis=1)
        r["maximum_open_crack_m"] = float(openings[broken].max(initial=0.))
        r["physics"] = "fiber-reinforced cohesive XPBD shell (Warp)"
        r["source_sha256"] = self.scene.meta["source"]["sha256"]
        r["detached_bond_area_fraction"] = float(self.bond_area[detached].sum()/self.bond_area.sum())
        # Compare against rest geometry in the flesh's current rigid frame.
        rest = self.scene.transform(CORE, topology["corners"]+self.origin, self.drive_time(self.time))
        triangles = (points+self.origin).reshape(-1, 3, 3)
        reference = rest.reshape(-1, 3, 3)
        displacement = np.linalg.norm(triangles-reference, axis=2)
        if self.neck_reading is not None:
            self.neck_reading.observe(broken, self.time)
            r.update(self.neck_reading.reading(broken, displacement.ravel()))
        distal = self.distal_corners
        r["distal_detached_bond_fraction"] = float(self.bond_area[detached & distal].sum()/self.bond_area[distal].sum())
        r["distal_p95_displacement_m"] = float(np.quantile(displacement.ravel()[distal], .95))
        normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        rest_normal = np.cross(reference[:, 1]-reference[:, 0], reference[:, 2]-reference[:, 0])
        bonded = self.bond_area.reshape(-1, 3).mean(axis=1) > 1.e-10
        folded = bonded & ((normal*rest_normal).sum(axis=1) < 0) & (displacement.mean(axis=1) > .008)
        r["folded_skin_area_fraction"] = float(topology["areas"][folded].sum()/topology["areas"].sum())
        corner_area = np.repeat(topology["areas"]/3, 3)
        released = detached & (self.bond_area > 0.)
        released_area = corner_area[released].sum()
        r["folded_share_of_released_skin"] = float(
            corner_area[released & np.repeat(folded, 3)].sum()/max(released_area, 1.e-15))
        g = self.cfg["grip"]
        r["complete"] = self.time >= g["source_pull_s"]/g["playback_rate"]-self.dt/2
        if self.pith_offsets is not None:
            r.update(self.flesh_fit() if measured_surface is None else measured_surface)
        if self.robot is None and "motion" in self.cfg.get("verification", {}):
            r["minimum_midstroke_grip_speed_m_s"] = self.minimum_grip_speed
            r["peak_lifted_flap_rms_speed_m_s"] = self.peak_flap_speed
            if "maximum_flap_slit_m" in self.cfg["verification"]["motion"]:
                r["peak_flap_slit_m"] = self.peak_flap_slit
        if self.pinch_path:
            times, heights, depths = np.asarray(self.pinch_path).T
            crest = heights.argmax()
            r["grip_turn_down_s"] = float(times[crest])
            r["grip_backdraw_m"] = float(depths[0] - depths[:crest+1].min())
            r["grip_downstroke_descent_m"] = float(heights[crest] - heights[-1])
            r["grip_downstroke_axial_advance_m"] = float(depths[-1] - depths[crest])
        if not r["finite"]:
            raise RuntimeError("nonfinite banana shell")
        if r["complete"] and not self.custom_control and not self.cfg.get("stationary_grip",False):
            limits = self.cfg["verification"]
            if "motion" in limits:
                motion = limits["motion"]
                if (self.minimum_grip_speed is None or self.minimum_grip_speed < motion["minimum_grip_speed_m_s"]
                        or self.peak_flap_speed is None or self.peak_flap_speed > motion["maximum_flap_rms_speed_m_s"]):
                    raise RuntimeError(f"expected a continuing pull with bounded flap recoil: {r}")
                if self.peak_flap_slit > motion.get("maximum_flap_slit_m", float("inf")):
                    raise RuntimeError(f"expected an intact moving peel flap: {r}")
                if "downstroke" in motion:
                    stroke = motion["downstroke"]
                    neck_break = r.get("neck_first_cross_break_s")
                    if (neck_break is None or not self.pinch_path or neck_break >= r["grip_turn_down_s"]
                            or r["grip_backdraw_m"] < stroke["minimum_backdraw_m"]
                            or r["grip_downstroke_descent_m"] < stroke["minimum_descent_m"]
                            or r["grip_downstroke_axial_advance_m"] < stroke["minimum_axial_advance_m"]):
                        raise RuntimeError(f"expected a backdraw followed by a downward peel after neck rupture: {r}")
            if "flesh_fit" in limits:
                fit = limits["flesh_fit"]
                if (r["body_full_bond_area_fraction"] < fit["minimum_full_bond_area_fraction"]
                        or r["body_attached_area_fraction"] < fit["minimum_attached_body_area_fraction"]
                        or r["exposed_flesh_area_fraction"] < fit.get("minimum_exposed_flesh_fraction",0.)
                        or r["largest_exposed_patch_fraction"] < fit.get("minimum_largest_exposed_patch_fraction",0.)
                        or r["attached_inner_gap_p95_m"] is None
                        or r["attached_inner_gap_p95_m"] > fit["maximum_attached_gap_m"]
                        or r["attached_inner_penetration_p95_m"] > fit["maximum_attached_penetration_m"]
                        or r["attached_peel_thickness_median_m"] < fit["minimum_attached_thickness_m"]):
                    raise RuntimeError(f"expected a broad exposed patch and close contact under the bonded peel: {r}")
            if "pedicel" in limits:
                neck = limits["pedicel"]
                if (r["neck_first_cross_break_s"] is None or r["body_first_long_break_s"] is None
                        or r["neck_first_cross_break_s"] >= r["body_first_long_break_s"]
                        or r["neck_arc_before_body_fraction"] < neck["minimum_arc_before_body"]
                        or r["neck_connected_crack_arc_fraction"] < neck["minimum_connected_arc"]
                        or r["body_longitudinal_crack_fraction"] < neck["minimum_longitudinal_fraction"]
                        or r["body_longitudinal_reach_m"] < neck["minimum_longitudinal_reach_m"]
                        or r["moving_bands_at_25mm"] != 1
                        or r["moving_width_at_25mm_m"] < neck.get("minimum_strip_width_m",0.)
                        or r["moving_width_at_25mm_m"] > neck["maximum_strip_width_m"]):
                    raise RuntimeError(f"expected partial neck rupture followed by a single longitudinal strip: {r}")
            if "maximum_distal_bond_loss" in limits and (
                    r["components"] != 1
                    or r["distal_detached_bond_fraction"] > limits["maximum_distal_bond_loss"]
                    or r["distal_p95_displacement_m"] > limits["maximum_distal_p95_displacement_m"]
                    or r["folded_skin_area_fraction"] < limits["minimum_folded_skin_fraction"]
                    or r["folded_share_of_released_skin"] < limits.get("minimum_folded_share_of_released_skin", 0.)):
                raise RuntimeError(f"expected a folded flap with an intact supporting end: {r}")
            if (min(r["captured_by_tool"][:len(PADS)]) == 0
                    or r["maximum_triangle_edge_ratio"] > limits["maximum_triangle_stretch"]
                    or r["broken_length_m"] < limits["minimum_crack_length_m"]
                    or r["maximum_open_crack_m"] < limits["minimum_open_crack_m"]
                    or r["detached_bond_area_fraction"] < limits["minimum_detached_area"]):
                raise RuntimeError(f"banana did not tear under the pad load: {r}")
        return r


def build(cfg):
    task = BananaPeeling(cfg)
    return DemoSetup(dt=task.dt, duration=float(task.cfg["sim"]["duration"]), every=cfg["render"]["every"],
                     step=task.step, register=task.register, snapshot=task.snapshot, verify=task.verify,
                     # A dynamic reset must restore both backends and their controller.
                     runtime_backend=task if task.robot is not None else task.solver)
