"""Board wipe: a PD gripper (drawn as a Franka Panda) wipes chalk off a slate or dry-erase marker off a
whiteboard with a felt eraser, the medium's field driven by the felt cells' measured contact forces.

``build(cfg)`` makes the old board and today's writing, the Newton model and the medium's field, and returns
the runner's DemoSetup: one outer step is one control period (the policy's target, then physics_hz /
control_hz ticks); a frame is recorded every control_hz / fps steps. Visual frontends get the look (look.py):
rigid poses, the look arm's IK and the live board and felt albedo maps. The headless frontend gets nothing, so a
headless run times the physics alone.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import warp as wp
from loguru import logger

from litchisim.engine.frontend.headless import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .chalk_board import chalk_board
from .layout import Layout
from .look import Look
from .marker_board import marker_board
from .physics import WipePhysics, piece_specs
from .policy import Wipe, rough_plan

BOARDS = {"chalk": chalk_board, "marker": marker_board}  # the old board and today's writing


def _field(L, cfg, board, device):
    """The medium's online field holding the board at the start of the wipe."""
    params = dict(cfg.get("field_params") or {})
    grid, frame, felt, dt = L.grid(), L.board_frame()[:3], L.felt_spec(), 1.0 / L.PHYSICS_HZ
    if L.MEDIUM == "chalk":
        from .chalk import ChalkField

        field = ChalkField(grid, frame, felt, params, device=device, dt=dt)
        field.make_tooth()
    else:
        from .ink import InkField

        field = InkField(grid, frame, felt, dict(params, mu=L.FELT["friction_board"]), device=device, dt=dt)
    field.set_state(**board)
    field.reset_felt()
    return field


def build(cfg: dict) -> DemoSetup:
    L = Layout(cfg)
    sim = cfg["sim"]
    device = str(sim.get("device", "cuda:0"))
    plan_cfg = dict(cfg["plan"])
    kind, rough = plan_cfg.pop("kind"), plan_cfg.pop("rough", None)
    start = rough_plan(L, kind, rough=rough, **plan_cfg).start()
    physics = WipePhysics(L, sim, L.hand(*start), L.eraser_pose(*start), device=device)
    gains = physics.gripper.gains
    plan = rough_plan(L, kind, k_normal=float(gains["z"][1]), rough=rough, **plan_cfg)
    policy = Wipe(L, plan, float(gains["finger"][1]))
    t0 = time.perf_counter()
    board = BOARDS[L.MEDIUM](L, cfg["text"], seed=L.SEED, device=device)
    field = _field(L, cfg, board, device)
    logger.info("board_wipe: {} board ready in {:.1f} s", L.MEDIUM, time.perf_counter() - t0)
    physics.attach(field, L.FELT["friction_board"], L.FELT["v_eps"])
    start_material = field.material()

    control_dt, every = 1.0 / L.CONTROL_HZ, L.CONTROL_HZ // L.FPS
    frames = int(math.ceil((plan.now() + float(sim.get("tail_s", 0.3))) * L.FPS))
    duration = sim.get("duration")
    steps = frames * every if duration is None else int(round(float(duration) / control_dt))
    ticks_per_frame, dry_every = L.PHYSICS_HZ // L.FPS, field.dry_every
    wiping = next(t for t, name in plan.labels if name.startswith("band")) + 0.5  # the first stroke is under way
    u, _, v, _, _, _, yaw, _ = plan.sample(plan.now() / 2)  # the look arm's working posture: the plan's middle
    look = Look(L, cfg, field, piece_specs(L), L.eraser_pose(u, v, yaw, 0.0))
    palm = physics.gripper.bodies["palm"]
    q0 = physics.body_q()
    grip0 = _grip(q0, palm, physics.eraser)
    run = dict(steps=0, physics_s=0.0, timed_steps=0, frames=0, body_q=q0)
    warm = L.CONTROL_HZ  # the first second compiles kernels and captures the graphs: not timed
    # sim.report: a JSON path for verify's numbers, the board's means at the start and the end, and the wiped
    # area's mean once a second (chalk: the wipe area's coverage; marker: the erase block's films).
    report, key = sim.get("report"), field.WIPED
    means0 = field.means(L) if report else None
    trace = [(0.0, means0[key])] if report else None

    def step(t, inputs):
        del inputs
        t1 = time.perf_counter()
        physics.step(policy(t))
        if dry_every and physics.ticks % ticks_per_frame == 0:
            run["frames"] += 1
            if run["frames"] % dry_every == 0:
                field.dry(dry_every / L.FPS)
        wp.synchronize_device(device)
        if run["steps"] >= warm:
            run["physics_s"] += time.perf_counter() - t1
            run["timed_steps"] += 1
        if run["steps"] % every == 0:  # the runner records this step: its poses (and a finite-state check)
            run["body_q"] = physics.body_q()
        run["steps"] += 1
        if report and run["steps"] % L.CONTROL_HZ == 0:
            trace.append((run["steps"] * control_dt, field.means(L)[key]))

    def register(fe):
        if not isinstance(fe, HeadlessFrontend):
            look.register(fe)

    def snapshot(fe, t):
        if not isinstance(fe, HeadlessFrontend):
            look.snapshot(fe, t, run["body_q"], physics.eraser, physics.pieces)

    def verify():
        q = physics.body_q()
        felt, board_now = field.material()
        drift = float(np.linalg.norm(_grip(q, palm, physics.eraser) - grip0))
        floor = L.TRAY["floor"] - 0.01
        fallen = [name for name, body in physics.pieces.items() if q[body, 2] < floor]
        ratio = run["physics_s"] / max(run["timed_steps"] * control_dt, 1e-9)
        checks = {"eraser held (< 5 mm drift)": drift < 0.005, "pieces in the tray": not fallen}
        if run["steps"] * control_dt > wiping:  # a short smoke run ends before the felt has wiped
            checks["board lost the medium"] = board_now < start_material[1]
            if field.TAKES_UP:
                checks["felt took up the medium"] = felt > start_material[0]
        line = (f"board_wipe {L.MEDIUM}: {run['steps']} steps, grip drift {drift * 1e3:.2f} mm, felt {start_material[0]:.0f}"
                f" -> {felt:.0f}, board {start_material[1]:.0f} -> {board_now:.0f}, physics {ratio:.3f}x video time")
        failed = [name for name, ok in checks.items() if not ok]
        if report:
            Path(report).parent.mkdir(parents=True, exist_ok=True)
            Path(report).write_text(json.dumps(dict(
                medium=L.MEDIUM, steps=run["steps"], video_s=run["steps"] * control_dt, physics_over_video=ratio,
                grip_drift_mm=drift * 1e3, fallen=fallen, felt=[start_material[0], felt],
                board=[start_material[1], board_now], checks=checks, start=means0, end=field.means(L),
                trace=trace), indent=1) + "\n")
        if failed:
            raise RuntimeError(f"FAIL {line}; failed: {', '.join(failed)}")
        logger.info("PASS {}", line)

    return DemoSetup(dt=control_dt, duration=(steps + 0.5) * control_dt, every=every, step=step, register=register,
                     snapshot=snapshot, verify=verify, close=physics.close)


def _grip(body_q, palm, eraser):
    """The eraser's position in the palm's frame."""
    from scipy.spatial.transform import Rotation

    p = body_q[palm]
    return Rotation.from_quat(p[3:]).inv().apply(body_q[eraser, :3] - p[:3])
