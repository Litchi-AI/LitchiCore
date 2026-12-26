"""A robot moves a rubber-bulb dropper between two open laboratory flasks."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import trimesh
import yaml

from litchisim.engine.runner import DemoSetup
from .geometry import (FLASK_PROFILE, box, bulb_mesh, column_mesh, flask_mesh,
                       reservoir_mesh, tube_mesh)
from litchisim.engine.frontend import HeadlessFrontend
from .gpu import DropperRun
from .physics import DropperHydraulics, positive
from .robot import PipetteRobot


IDENTITY = [0., 0., 0., 1.]


def effective_config(cfg, config_path=None):
    """Resolve the historical suction-cup CLI alias without duplicating recipes."""
    cfg = deepcopy(cfg)
    base = cfg.pop('base_config', None)
    if base is None:
        return cfg
    path = Path(base)
    if not path.is_absolute():
        path = (Path(config_path).parent if config_path else Path(__file__).resolve().parents[3] / 'configs') / path
    values = yaml.safe_load(path.read_text())
    def merge(a, b):
        for key, value in b.items():
            if isinstance(value, dict) and isinstance(a.get(key), dict):
                merge(a[key], value)
            else:
                a[key] = value
    merge(values, cfg)
    return values


def smooth(value):
    value = np.clip(value, 0., 1.)
    return float(value**3 * (10 - 15 * value + 6 * value**2))


def squeeze_command(t, task):
    if t < 1.1:
        return task['initial_squeeze'] * smooth((t - .35) / .65)
    if t < 2.5:
        return task['initial_squeeze']
    if t < 4.:
        return task['initial_squeeze'] * (1 - smooth((t - 2.5) / 1.5))
    value = 0.
    for pulse in range(int(task['dispense_pulses'])):
        begin = task['dispense_start_s'] + pulse * task['dispense_interval_s']
        value += task['compression_per_pulse'] * smooth((t - begin) / .24)
    if not 0 <= value <= 1:
        raise ValueError('dispense pulses exceed the bulb compression range')
    return value


class PipetteTask:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = positive(cfg['sim']['dt'], 'sim.dt')
        self.duration = positive(cfg['sim']['duration'], 'sim.duration')
        self.fluid = DropperHydraulics(cfg['fluid'])
        self.source = positive(cfg['scene']['source_volume_m3'], 'source volume')
        self.receiver = positive(cfg['scene']['receiver_volume_m3'], 'receiver volume')
        self.initial_source, self.initial_receiver = self.source, self.receiver
        self.source_pos = np.asarray(cfg['scene']['source_position'], dtype=float)
        self.receiver_pos = np.asarray(cfg['scene']['receiver_position'], dtype=float)
        width = float(np.ptp(bulb_mesh(0., cfg['fluid']).vertices[:, 0]))
        self.robot = PipetteRobot(cfg['robot'], cfg['task']['waypoints'],
                                  cfg['fluid']['tube_length_m'] + .012, width,
                                  1 - cfg['fluid']['maximum_bulb_compression'])
        cfg['fluid']['squeeze_angle_rad'] = self.robot.squeeze_angle
        # Only the prescribed robot command is sampled here. All wetting,
        # aspiration, release and impacts are evaluated by GPU physics.
        count = round(self.duration / self.dt)
        times = np.r_[0.0, np.arange(count) * self.dt + self.dt]
        commands = np.asarray([squeeze_command(t, cfg["task"]) for t in times])
        tips = np.asarray([self.robot.update(t, c) for t, c in zip(times, commands)])
        self.flight = DropperRun(self, tips, commands)
        self.tip = self.robot.update(0.0, 0.0)
        self.time = 0.0
        self.events = []
        self.static = self.static_meshes()

    def static_meshes(self):
        items = []
        def add(name, mesh, color):
            items.append((name, mesh, color))
        add('bench/top', box([.95, .86, .045], [.35, .07, -.0225]), [.61, .668, .641])
        add('bench/front_fascia', box([.95, .025, .035], [.35, -.3475, -.0625]), [.72, .77, .80])
        for x in [-.04, .74]:
            add(f'bench/leg_{x}', box([.045, .65, .62], [x, .07, -.355]), [.35, .41, .46])
        for name, center in [('source', self.source_pos), ('receiver', self.receiver_pos)]:
            add('glass/' + name, flask_mesh().apply_translation(center), [.82, .94, .98])
            add('lab/' + name + '_pad', box([.085, .085, .002], center - [0, 0, .001]), [.045, .065, .08])
            # Graduations are painted on the outer wall, kept clear of the
            # neck to preserve the visible opening and liquid meniscus.
            for i, z in enumerate([.012, .022, .032, .042]):
                r = np.interp(z, FLASK_PROFILE[:, 0], FLASK_PROFILE[:, 1]) + .0014
                add(f'markings/{name}_{i}', box([.008 if i % 2 else .012, .0003, .0006],
                    center + [0, -r, z]), [.88, .93, .93])
        add('lab/reagent_rack', box([.14, .055, .018], [.64, .22, .009]), [.81, .84, .86])
        for i in range(3):
            x = .595 + .045 * i
            vial = trimesh.creation.cylinder(radius=.012, height=.065, sections=48)
            add(f'lab/reagent_{i}', vial.apply_translation([x, .22, .0505]), [.28, .45, .46])
            cap = trimesh.creation.cylinder(radius=.013, height=.012, sections=48)
            add(f'lab/reagent_cap_{i}', cap.apply_translation([x, .22, .089]), [.16, .28, .42])
        return items

    def register(self, frontend):
        self.robot.register(frontend)
        for name, mesh, color in self.static:
            flat = (name.startswith(('bench/', 'markings/')) or name.endswith('_pad')
                    or name in ('lab/back_wall', 'lab/splash_panel', 'lab/reagent_rack'))
            vertices = mesh.vertices[mesh.faces].reshape(-1, 3) if flat else mesh.vertices
            faces = np.arange(len(vertices)).reshape(-1, 3) if flat else mesh.faces
            frontend.add_mesh(name, vertices, faces, color=color, solid=True,
                              normals=(np.asarray(mesh.face_normals).repeat(3, axis=0) if flat else None))
        mesh = tube_mesh(self.cfg['fluid'])
        frontend.add_mesh('glass/dropper', mesh.vertices, mesh.faces, color=(.85, .95, 1.), solid=True)
        for name, mesh, color in [
            ('dropper/bulb', bulb_mesh(0., self.cfg['fluid']), [.035, .13, .23]),
            ('liquid/source', reservoir_mesh(self.source).apply_translation(self.source_pos), [.018, .43, .35]),
            ('liquid/receiver', reservoir_mesh(self.receiver).apply_translation(self.receiver_pos), [.03, .50, .46]),
            ('liquid/column', column_mesh(0., self.cfg['fluid']), [.012, .35, .29]),
        ]:
            frontend.add_deformable_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        sphere = trimesh.creation.icosphere(subdivisions=2)
        sphere.vertices *= ((4 / 3 * math.pi) / sphere.volume)**(1 / 3)
        self.drop_unit_vertices, self.drop_faces = sphere.vertices.copy(), sphere.faces.copy()
        # Fixed identities work with the generic recorder; invisible drops are
        # zero-radius meshes, not permanent fluid hidden in the receiving cup.
        for i in range(self.flight.maximum):
            frontend.add_deformable_mesh(f'liquid/drop_{i:03d}', self.drop_unit_vertices * 0,
                                        self.drop_faces, color=(.012, .40, .33), solid=True)
        frontend.add_deformable_mesh('liquid/pendant', self.drop_unit_vertices * 0,
                                    self.drop_faces, color=(.012, .40, .33), solid=True)

    def step(self, t, inputs):
        self.flight.step()
        self.time = self.flight.steps * self.dt

    def reset(self):
        self.flight.reset()
        self.time = 0.0
        self.events.clear()

    def observe(self):
        f = self.flight
        a, state, self.positions = f.read()
        self.source, self.receiver = float(a["source"]), float(a["receiver"])
        self.received, self.spilled = float(a["received"]), float(a["spilled"])
        self.max_balance_error = float(a["worst"])
        self.minimum_neck_clearance = float(a["gap"])
        self.maximum_loaded = float(state["peak"])
        self.balance = float(a["balance"])
        self.pressure = float(state["pressure"])
        self.fluid.liquid = float(state["liquid"])
        self.fluid.pendant = float(state["pendant"])
        self.fluid.compression = float(f.commands[f.steps] * f.scale[:1].numpy()[0])
        self.tip = f.tips[f.steps]
        self.released = f.released[:1].numpy()[0]
        self.landed = f.landed[:1].numpy()[0]
        self.emitted = int(a["emitted"])

    def snapshot(self, frontend, time):
        if isinstance(frontend, HeadlessFrontend):
            return
        self.observe()
        self.robot.update(self.time, self.fluid.compression)
        self.robot.snapshot(frontend)
        frontend.update_pose("glass/dropper", self.tip, IDENTITY)
        for name, mesh in [
            ("dropper/bulb", bulb_mesh(self.fluid.compression, self.cfg["fluid"]).apply_translation(self.tip)),
            ("liquid/source", reservoir_mesh(self.source).apply_translation(self.source_pos)),
            ("liquid/receiver", reservoir_mesh(self.receiver).apply_translation(self.receiver_pos)),
            ("liquid/column", column_mesh(self.fluid.liquid, self.cfg["fluid"]).apply_translation(self.tip)),
        ]:
            frontend.update_dynamic_mesh(name, mesh.vertices, mesh.faces)
        drop_radius = (3 * self.fluid.detachment_volume / (4 * math.pi)) ** (1 / 3)
        for i in range(self.flight.maximum):
            flying = self.released[i] > 0 and self.landed[i] == 0
            vertices = self.drop_unit_vertices * (drop_radius if flying else 0.0)
            if flying:
                vertices += self.positions[i]
            frontend.update_dynamic_mesh(f"liquid/drop_{i:03d}", vertices, self.drop_faces)
        radius = (3 * self.fluid.pendant / (4 * math.pi)) ** (1 / 3)
        vertices = self.drop_unit_vertices * radius * [1 / math.sqrt(1.25), 1 / math.sqrt(1.25), 1.25]
        vertices += self.tip - [0.0, 0.0, radius * 0.8]
        frontend.update_dynamic_mesh("liquid/pendant", vertices, self.drop_faces)
        for name, value in self.observations().items():
            frontend.update_scalar(name, value)

    def observations(self):
        return {
            "pipette/loaded_ul": self.fluid.liquid * 1.0e9,
            "pipette/pendant_ul": self.fluid.pendant * 1.0e9,
            "pipette/gauge_pressure_pa": self.pressure - self.fluid.chamber.ambient_pressure_pa,
            "pipette/bulb_compression": self.fluid.compression,
            "liquid/received_ul": self.received * 1.0e9,
            "liquid/source_ml": self.source * 1.0e6,
            "liquid/receiver_ml": self.receiver * 1.0e6,
            "liquid/spilled_ul": self.spilled * 1.0e9,
            "liquid/balance_error_ul": self.balance * 1.0e9,
            "liquid/detached_drops": self.emitted,
        }

    def verify(self):
        self.observe()
        complete = self.time + self.dt >= float(self.cfg["task"]["waypoints"][-1][0])
        self.flight.validate(self.cfg["verification"], complete)
        # Reconstruct the observed event list in integration order.
        events = []
        volume = self.fluid.detachment_volume
        dest = self.flight.destinations[:1].numpy()[0]
        for i in range(self.emitted):
            tick = int(self.released[i])
            position = self.flight.tips[tick] - [0.0, 0.0, self.flight.setup.offset]
            events.append(
                dict(event="detach", time_s=tick * self.dt, volume_m3=volume, position_m=position.tolist())
            )
            if dest[i]:
                events.append(
                    dict(
                        event="absorb_source" if dest[i] == 1 else "absorb_receiver",
                        time_s=int(self.landed[i]) * self.dt,
                        volume_m3=volume,
                    )
                )
        self.events = sorted(events, key=lambda e: (e["time_s"], e["event"] != "detach"))
        return self.observations()


def build(cfg, config_path=None):
    cfg = effective_config(cfg, config_path)
    if cfg.get("paired"):
        from .two_droppers import build as pair
        return pair(cfg)
    task = PipetteTask(cfg)
    setup = DemoSetup(
        dt=task.dt,
        duration=task.duration,
        every=int(cfg["render"].get("every", 8)),
        register=task.register,
        step=task.step,
        snapshot=task.snapshot,
        verify=task.verify,
        runtime_backend=task,
    )
    from litchisim.render.ovrtx.workcell_scenery import surround, laboratory
    return surround(setup, laboratory)
