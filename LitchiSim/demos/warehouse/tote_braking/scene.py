"""Gravity-fed tote approaching a passive magnetic brake and contact bumper."""

from pathlib import Path

import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom.eddy_current import LinearEddyBrake
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.mujoco_fixture import fixture_setup, positive
from litchisim.engine.robot.panda_release import prepare


@wp.kernel
def _record_contact(
    nacon: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=int),
    nose: int,
    stop: int,
    tick: wp.array(dtype=int),
    speed: wp.array(dtype=wp.float64),
    first: wp.array(dtype=int),
    dock: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i < nacon[0]:
        a, b = geom[i][0], geom[i][1]
        if (a == nose and b == stop) or (a == stop and b == nose):
            e = world[i]
            if wp.atomic_cas(first, e, -1, tick[0]) == -1:
                dock[e] = speed[e]


@wp.kernel
def _tick(value: wp.array(dtype=int)):
    value[0] += 1


def _trim(spec, parcel=True):
    carriage = spec.body("carriage")
    steel = [0.71, 0.78, 0.75, 1.0]
    rim = [0.091, 0.469, 0.456, 1.0]
    ink = [0.033, 0.055, 0.06, 1.0]

    def part(key, p, size, color):
        carriage.add_geom(
            name=key,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=p,
            size=size,
            rgba=color,
            mass=0.0,
            contype=0,
            conaffinity=0,
        )

    for i in range(10):
        x = -0.139 + i * 0.031
        for side in [-1, 1]:
            part(
                f"rib_{int(side > 0)}_{i}",
                [x, 0.136 * side, 0.138],
                [0.002, 0.003, 0.037],
                rim,
            )
    part("front_band", [0.0, -0.135, 0.103], [0.15, 0.003, 0.005], rim)
    if parcel:
        part(
            "waybill",
            [0.034, 0.004, 0.2255],
            [0.035, 0.051, 0.00072],
            [0.93, 0.933, 0.84, 1.0],
        )
        for i in range(13):
            part(
                f"label_bar_{i}",
                [0.009 + 0.004 * i, 0.031, 0.22625],
                [0.0005 if i % 3 else 0.0016, 0.012, 0.00012],
                ink,
            )
        for i in range(6):
            part(
                f"label_field_{i}",
                [0.03, -0.025 + 0.006 * i, 0.22625],
                [0.027 if i % 2 else 0.019, 0.00067, 0.0001],
                ink,
            )
    for j, x in enumerate([-0.105, 0.105]):
        part(f"axle_block_{j}", [x, -0.092, 0.079], [0.029, 0.006, 0.018], steel)


class ToteTrack:
    def __init__(self, cfg):
        spec, self.release = prepare(Path(__file__).with_name("fixture.xml"), cfg)
        spec.geom("tote_base").mass = positive(
            cfg["tote"]["loaded_mass_kg"], "loaded_mass_kg"
        )
        _trim(spec)
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        pole, fin = model.geom("front_pole"), model.geom("conductor")
        self.brake = LinearEddyBrake(
            float(pole.pos[0] - pole.size[0]),
            float(pole.pos[0] + pole.size[0]),
            float(2 * fin.size[0]),
            float(cfg["brake"]["damping_Ns_m"]),
        )
        self.fin_offset = float(fin.pos[0])
        self.nose, self.stop = model.geom("nose").id, model.geom("stop").id
        mjcf.kinematics(model, self.data)
        self.release.plan(model, self.data)
        self.rigid = r = CudaMjStep(
            model,
            self.data,
            device=cfg.get("device", "cuda:0"),
            num_envs=cfg["sim"].get("num_envs", 1),
            contacts=16,
            rows=96,
        )
        self.release.bind(self.rigid)
        self.drag = self.brake.batch(
            r.num_envs, device=r.device, offset_m=self.fin_offset
        )
        self.first = wp.full(r.num_envs, value=-1, dtype=int, device=r.device)
        self.dock = wp.zeros_like(self.drag.speed)
        self.tick = wp.zeros(1, dtype=int, device=r.device)

    def _advance(self):
        r = self.rigid
        d = r.data
        self.release.drive()
        self.drag.apply(d, r.dt, 0, 0)
        r.integrate()
        # Contacts belong to the pre-integration pose. Store the speed used by the brake.
        wp.launch(
            _record_contact,
            d.naconmax,
            inputs=[
                d.nacon,
                d.contact.geom,
                d.contact.worldid,
                self.nose,
                self.stop,
                self.tick,
                self.drag.speed,
                self.first,
                self.dock,
            ],
            device=r.device,
        )
        wp.launch(_tick, 1, inputs=[self.tick], device=r.device)
        r.check_step()

    def step(self):
        self.rigid.step(self._advance)

    def reset(self):
        self.rigid.reset()
        self.release.tick.zero_()
        self.drag.reset()
        self.first.fill_(-1)
        self.dock.zero_()
        self.tick.zero_()

    def observe(self):
        self.rigid.observe(self.data)

    def validate(self):
        self.rigid.validate()
        self.drag.validate()

    def measurements(self):
        tick = int(self.first[:1].numpy()[0])
        return {
            "time_s": float(self.data.time),
            "travel_m": float(self.data.qpos[0]),
            "speed_m_s": float(self.data.qvel[0]),
            "peak_speed_m_s": float(self.drag.peak[:1].numpy()[0]),
            "dock_speed_m_s": float(self.dock[:1].numpy()[0]) if tick >= 0 else None,
            "dock_time_s": tick * self.rigid.dt if tick >= 0 else None,
            "magnetic_loss_J": float(self.drag.work[:1].numpy()[0]),
        }


def build(cfg):
    from .loading import LoadingTrack
    loading = "loading" in cfg
    world = LoadingTrack(cfg) if loading else ToteTrack(cfg)
    from litchisim.render.ovrtx.workcell_scenery import logistics, surround

    finish = {}
    for i in range(world.model.ngeom):
        key = world.model.geom(i).name
        if any(
            s in key
            for s in (
                "rod",
                "rail",
                "boss",
                "shaft",
                "plate",
                "hub",
                "axle",
                "post",
                "pin",
                "pole",
                "fork",
            )
        ):
            finish[key] = {"metallic": 0.52, "roughness": 0.303}
    setup = fixture_setup(
        cfg, world, observe=world.observe, validate=world.validate, materials=finish
    )
    # The one-dimensional carriage constrains the idlers to roll without slip.
    # Show the resulting wheel rotation using a single cast-in hub mark.
    register, snapshot = setup.register, setup.snapshot

    def add(frontend):
        import trimesh

        register(frontend)
        detail = trimesh.creation.box(extents=[0.011, 0.0008, 0.002])
        detail.apply_translation([0.007, -0.002, 0.0])
        for wheel in ("front", "rear"):
            frontend.add_mesh(
                wheel + "_index",
                detail.vertices,
                detail.faces,
                color=(0.17, 0.205, 0.20),
                solid=True,
            )

    def sample(frontend, time):
        snapshot(frontend, time)
        if isinstance(frontend, HeadlessFrontend):
            return
        roll = world.data.qpos[0] / world.model.geom("front_near_roller").size[0]
        spin = Rotation.from_rotvec(np.array([0.0, roll, 0.0]))
        rot = (
            Rotation.from_matrix(world.data.body("carriage").xmat.reshape(3, 3)) * spin
        )
        for wheel in ("front", "rear"):
            p = world.data.geom(wheel + "_near_hub").xpos.copy()
            frontend.update_pose(wheel + "_index", p, rot.as_quat())

    setup.register, setup.snapshot = add, sample
    from litchisim.render.scene_camera import observe_with_camera

    def framing(camera, time):
        if loading:
            if time < 1.0 or 5.0 <= time < 7.02:
                return [-.02,-1.938,1.30],[-.77,.14,.548]
            if time < 5.0:
                return [-.068,-1.026,.957],[-.635,.194,.48]
            if time < 9.19:
                return [.202,-1.022,.862],[-.502,.107,.421]
            return [.29,-2.04,1.27],[-.04,.05,.337]
        if time < 1.09:
            return [0.139, -1.027, 0.717], [-0.487, 0.0, 0.361]
        return camera.eye, camera.target

    return observe_with_camera(
        surround(setup if loading else world.release.setup(setup), logistics), cfg, framing
    )
