"""Dexterous humanoid sorting across three separated warehouse stations."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup

from .carton import CARTONS, Carton, make_carton
from .clearance import WorkcellClearance
from .dexterity import CARTON_OFFSET, GRASP_OFFSET
from .gait import Walk, smooth
from .humanoid import DexterousG1
from .parcels import ParcelWorld
from .pouch import Envelope, PACKAGES, make_envelope
from .routing import BarcodeScanner, barcode_bars
from .workcell import (
    BACK, CARRY, FEED, FEED_Z, FRONT, HOME, MATERIALS, PICK_BASE, PITCH, PUT_BASE,
    SCAN_BASE, SCAN_CENTER, SCAN_TOOL, SLOTS, TIER, fixtures,
)


ROOT = Path(__file__).resolve().parents[3]
METRICS = ("sorted_count", "target_slot", "grip_confirmed", "scan_count", "pelvis_y_m")
SCAN_PITCH = -.32
RACK_PITCH = -.14
SPECS = {**PACKAGES, **CARTONS}


@dataclass(frozen=True)
class Package:
    barcode: str
    product: str
    envelope: Envelope | Carton

    @property
    def is_carton(self):
        return isinstance(self.envelope, Carton)

    @property
    def spec(self):
        return SPECS[self.product]

    @property
    def form(self):
        if self.is_carton:
            return "corrugated_carton"
        return "poly_mailer" if self.spec.style == "poly" else "pouch"


@dataclass(frozen=True)
class Motion:
    name: str
    target: tuple
    closed: float
    duration: float
    walk: Walk | None = None
    pitch: float = 0.
    carton_grip: bool | None = None


def _at(base_y, local):
    x, y, z = local
    return (x, base_y + y, z)


class PutWall:
    def __init__(self, cfg):
        sim, task = cfg["sim"], cfg["task"]
        items = task["parcels"]
        if not 1 <= len(items) <= len(FEED):
            raise ValueError("one to four packages are supported in a batch")
        for item in items:
            barcode_bars(item["barcode"])
            if type(item["slot"]) is not int or item["slot"] not in SLOTS:
                raise ValueError(f"invalid cabinet slot {item['slot']!r}")
            if item["product"] not in SPECS:
                raise ValueError(f"unknown package {item['product']!r}")
        routes = {item["barcode"]: item["slot"] for item in items}
        if len(routes) != len(items) or len(set(routes.values())) != len(items):
            raise ValueError("barcodes and destinations must be unique in a batch")
        dwell = float(task["scan_dwell_s"])
        if not np.isfinite(dwell) or not 0 < dwell <= .7:
            raise ValueError("scan dwell must be in (0, .7] seconds")
        order = np.random.default_rng(int(task["seed"])).permutation(len(items))
        self.packages, origins = [], []
        for index, source in enumerate(order):
            item = items[source]
            product = item["product"]
            envelope = (make_carton(CARTONS[product]) if product in CARTONS
                        else make_envelope(PACKAGES[product]))
            package = Package(item["barcode"], product, envelope)
            x, y = FEED[index]
            z = FEED_Z - envelope.points[:, 2].min() + .003
            self.packages.append(package)
            origins.append((package, (x, y, z)))
        path = ROOT / Path(cfg["assets"]["robot"]).expanduser()
        hands = ROOT / Path(cfg["assets"]["hands"]).expanduser()
        self.robot = DexterousG1(path, hands)
        self.base_y = PICK_BASE
        self.robot.stance(self.base_y, 0., [self.base_y] * 2, [0.] * 2)
        self.position = np.asarray(_at(PICK_BASE, HOME))
        self.closed = 0.
        self.pitch = 0.
        self.carton_grip = 0.
        self.robot.solve(self.position, self.closed)
        self.fixtures = fixtures()
        self.parcels = ParcelWorld(
            sim, origins, self.fixtures, self.robot.right.parts, self.robot.tool, self.robot.hand_poses(),
        )
        self.clearance = WorkcellClearance(self.robot.parts, self.fixtures)
        self.clearance.check(self.robot.visual_poses())
        self.dt = self.parcels.dt
        self.scanner = BarcodeScanner(SCAN_CENTER, [.064, .058, .053], dwell, routes)
        self.motion = deque()
        self.stage = None
        self.index = 0
        self.sorted = []
        self.events = []
        self.frame = 0
        self.command = None

    def warmup(self):
        self.parcels.step(self.robot.tool, self.robot.hand_poses())

    def _walk(self, name, start, end, position, closed):
        walk = Walk.between(start, end)
        return Motion(name, position, closed, walk.duration, walk)

    def _pick(self):
        package = self.packages[self.index]
        carton = package.is_carton
        origin, quat = self.parcels.body_pose(self.index)
        x, y, z = origin + Rotation.from_quat(quat).apply(CARTON_OFFSET if carton else GRASP_OFFSET)
        align = (x - .043, y, z) if carton else (x - .019, y, z + .046)
        approach_x = x - (.079 if carton else .050)
        scan_pitch = {"corrugated_carton": 0., "poly_mailer": -.54}.get(package.form, SCAN_PITCH)
        self.command = None
        self.scanner.reset()
        if abs(self.base_y - PICK_BASE) > 1e-6:
            self.motion.append(self._walk("back_to_infeed", self.base_y, PICK_BASE, HOME, 0.))
        self.motion.extend((
            Motion("pick_approach", (approach_x, y, z + .135), 0., .80, carton_grip=carton),
            Motion("pick_align", align, 0., .54),
            Motion("pick_reach", (x, y, z), 0., .61),
            Motion("pinch", (x, y, z), 1., .43),
            Motion("lift", (x + .008, y, .951), 1., .98),
            Motion("lift_settle", (x + .008, y, .951), 1., .23),
            Motion("carry_ready", _at(PICK_BASE, CARRY), 1., .94),
            self._walk("walk_to_reader", PICK_BASE, SCAN_BASE, CARRY, 1.),
            Motion("present", SCAN_TOOL, 1., .88, pitch=scan_pitch),
            Motion("scan", SCAN_TOOL, 1., self.scanner.dwell_s + 1.44, pitch=scan_pitch),
        ))
        self._next()

    def _route(self):
        slot = SLOTS[self.command.slot_id]
        y, floor = slot.y, slot.floor
        # Long parcels must clear the shelf uprights during lateral motion.
        # The box sits farther ahead of the hand because of its wider grip.
        package = self.packages[self.index]
        length = package.spec.length
        front_reach = length + (.014 if package.is_carton else 0.)
        carry_x, approach_x = (.196, .211) if front_reach > .14 else (CARRY[0], .255)
        carry = (carry_x, *CARRY[1:])
        pitch = {"corrugated_carton": 0., "poly_mailer": -.26}.get(package.form, RACK_PITCH)
        lower = (.468, y, floor + (.072 if package.is_carton else .081))
        self.motion.extend((
            Motion("leave_reader", _at(SCAN_BASE, carry), 1., .47),
            self._walk("walk_to_cabinet", SCAN_BASE, PUT_BASE, carry, 1.),
            Motion("rack_front", (approach_x, y, floor + .119), 1., 1.10, pitch=pitch),
            Motion("insert", (.468, y, floor + .119), 1., 1.41, pitch=pitch),
            Motion("lower_into_slot", lower, 1., .65, pitch=pitch),
        ))
        if package.is_carton:
            self.motion.append(Motion("unclamp", lower, .16, .17))
        self.motion.extend((
            Motion("open_hand", (.444, y, floor + .101), 0., .34, pitch=pitch),
            Motion("retract", (.285, y, floor + .097), 0., .64),
            Motion("park", _at(PUT_BASE, HOME), 0., .90),
            Motion("settle", _at(PUT_BASE, HOME), 0., .65),
        ))

    def _next(self):
        self.start, self.start_closed, self.start_pitch = self.position.copy(), self.closed, self.pitch
        self.start_grip = self.carton_grip
        self.stage = self.motion.popleft()
        self.elapsed = 0.

    def _inside(self, index, slot_id):
        slot = SLOTS[slot_id]
        q = self.parcels.points_at(index)
        lo, hi = q.min(axis=0), q.max(axis=0)
        lower = np.array([FRONT - .001, slot.y - PITCH / 2 + .007, slot.floor - .002])
        upper = np.array([BACK - .007, slot.y + PITCH / 2 - .007, slot.floor + TIER - .018])
        speed = self.parcels.speed(index)
        if not np.all((lo >= lower) & (hi <= upper)) or lo[2] > slot.floor + .012 or speed > .025:
            raise RuntimeError(
                f"{self.packages[index].product} missed slot {slot_id}: "
                f"{lo.round(3)} to {hi.round(3)}, speed {speed:.3f} m/s"
            )

    def step(self, _t, _inputs):
        if self.stage is None:
            self._pick()
        self.elapsed += self.dt
        stage = self.stage
        u = min(self.elapsed / stage.duration, 1.)
        weight = smooth(u)
        if stage.walk is not None:
            self.base_y, dz, feet, heights = stage.walk.sample(self.elapsed)
            self.robot.stance(self.base_y, dz, feet, heights)
            self.position = np.asarray(_at(self.base_y, stage.target))
        else:
            self.position = self.start + weight * (np.asarray(stage.target) - self.start)
        self.closed = self.start_closed + weight * (stage.closed - self.start_closed)
        self.pitch = self.start_pitch + weight * (stage.pitch - self.start_pitch)
        if stage.carton_grip is not None:
            self.carton_grip = self.start_grip + weight * (float(stage.carton_grip) - self.start_grip)
        self.robot.solve(self.position, self.closed, self.pitch, self.carton_grip)
        poses = self.robot.visual_poses()
        try:
            self.clearance.check(poses)
        except RuntimeError as exc:
            raise RuntimeError(f"{stage.name}: {exc}") from exc
        begin = len(self.robot.body_parts)
        end = begin + len(self.robot.right.parts)
        self.parcels.step(self.robot.tool, poses[begin:end])
        self.frame += 1
        package = self.packages[self.index]
        if stage.name == "scan" and self.command is None:
            points = self.parcels.points_at(self.index)
            p, n = package.envelope.label_pose(points)
            self.command = self.scanner.observe(
                package.barcode, p, n, self.parcels.held is not None, self.dt,
            )
            if self.command is not None:
                self.events.append((self.frame * self.dt, self.command))
                logger.info("Scanned {} ({}) → slot {}", package.barcode, package.product,
                            self.command.slot_id)
        if self.elapsed + 1e-9 < stage.duration:
            return
        if stage.name == "pinch":
            self.parcels.close(self.index)
        elif stage.name == "scan":
            if self.command is None:
                raise RuntimeError(f"scanner timed out: label={p.round(3)}, normal={n.round(3)}")
            self._route()
        elif stage.name == "unclamp" or (stage.name == "lower_into_slot" and not package.is_carton):
            self.parcels.release(self.index)
        elif stage.name == "settle":
            self._inside(self.index, self.command.slot_id)
            self.sorted.append(self.command.slot_id)
            logger.info("Placed {} in slot {} at {:.2f} s",
                        package.product, self.command.slot_id, self.frame * self.dt)
            self.index += 1
            self.stage = None
            return
        self._next()

    def done(self):
        return len(self.sorted) == len(self.packages)

    def verify(self):
        if not self.done() or len(self.events) != len(self.packages):
            raise RuntimeError(f"put-wall incomplete: {len(self.sorted)}/{len(self.packages)}")
        for i, (_, command) in enumerate(self.events):
            if (command.barcode, command.slot_id) != (self.packages[i].barcode, self.sorted[i]):
                raise RuntimeError("scan and placement sequence disagree")
            self._inside(i, command.slot_id)
        bend = [(p.product, float(b)) for p, b in
                zip(self.packages, self.parcels.max_held_bend, strict=True) if not p.is_carton]
        excursions = np.array([b for _, b in bend])
        if not np.isfinite(excursions).all() or np.any(excursions < .015):
            raise RuntimeError(f"held pouch did not flex under load: {bend} m")
        limits = (("hand/parcel", self.parcels.max_hand_penetration, .0025),
                  ("parcel/fixture", self.parcels.max_fixture_penetration, .0025))
        for pair, measured, limit in limits:
            if measured > limit:
                raise RuntimeError(f"{pair} interpenetration {measured:.4f} m exceeds {limit:.4f} m")
        logger.info("Verified {}/{} packages; arm/station clearance {:.2f} mm; contact penetration {} mm",
                    len(self.sorted), len(self.packages), 1000 * self.clearance.minimum_m,
                    [round(measured * 1000, 2) for _, measured, _ in limits])
        logger.info("Peak held film deflection by SKU (mm): {}",
                    {sku: round(b * 1000., 1) for sku, b in bend})

    def register(self, frontend):
        for part in self.fixtures:
            mesh = trimesh.creation.box(extents=part.size)
            frontend.add_mesh(part.name, mesh.vertices, mesh.faces, solid=True,
                              color=MATERIALS[part.material][0])
            frontend.update_pose(part.name, np.asarray(part.center),
                                 Rotation.from_euler("z", part.yaw).as_quat())
        for name, _, vertices, faces, color in self.robot.parts:
            frontend.add_mesh(f"g1/{name}", vertices, faces, solid=True, color=tuple(color))
        for i, (package, points) in enumerate(zip(self.packages, self.parcels.points(), strict=True)):
            color = package.spec.base.lstrip("#")
            rgb = tuple(int(color[start:start+2], 16) / 255 for start in (0, 2, 4))
            frontend.add_deformable_mesh(f"pouch/{i}", points, package.envelope.faces, color=rgb)
        for name in METRICS:
            frontend.add_scalar(f"task/{name}")

    def snapshot(self, frontend, _t):
        for (name, *_), (pos, quat) in zip(self.robot.parts, self.robot.visual_poses(), strict=True):
            frontend.update_pose(f"g1/{name}", pos, quat)
        for i, points in enumerate(self.parcels.points()):
            frontend.update_mesh(f"pouch/{i}", points)
        values = (len(self.sorted), self.command.slot_id if self.command else 0,
                  int(self.parcels.held is not None), len(self.events), self.base_y)
        for name, value in zip(METRICS, values, strict=True):
            frontend.update_scalar(f"task/{name}", value)


def build(cfg):
    cell = PutWall(cfg)
    sim = cfg["sim"]
    return DemoSetup(
        dt=cell.dt, duration=float(sim["duration"]), every=int(sim["every"]),
        register=cell.register, step=cell.step, snapshot=cell.snapshot,
        verify=cell.verify, should_stop=cell.done, runtime_backend=cell,
        warmup_step=cell.warmup, warmup_seconds=float(sim["warmup"]),
    )
