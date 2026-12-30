"""Runtime and USD presentation of the robotic tying fixture."""

from __future__ import annotations

import json

import numpy as np
from loguru import logger

from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .audit import enclosed_rods
from .cinch import EXIT, THROAT, Cinch, N
from .station import fixture, flexible, frames, ribbon


def measurements(c, initial, f):
    throat = f.slot - [0.0, THROAT, 0.0]
    near = np.argmin(np.linalg.norm(f.points - throat, axis=1))
    d = f.points[near] - throat
    lengths = np.linalg.norm(np.diff(f.points, axis=0), axis=1)
    rest = np.linalg.norm(np.diff(initial.points, axis=0), axis=1)
    pads = c.robot.pads[f.frame, :6].reshape(2, 3)
    return {
        "thumb_normal_n": float(f.thumb),
        "index_normal_n": float(f.index),
        "grip_traction_n": float(f.traction),
        "grip_limit_n": float(f.capacity),
        "pad_gap_m": float(pads[0, 2] - pads[1, 2]),
        "pad_inset_m": float(np.min(pads[:, 1] - f.points[-1, 1])),
        "pad_width_margin_m": float(0.5 * c.p["width"] - np.max(abs(pads[:, 0]))),
        "pad_exit_clearance_m": float(f.slot[1] - EXIT - np.max(pads[:, 1])),
        "peak_traction_n": float(f.peak_traction),
        "peak_travel_m": float(f.peak_travel),
        "enclosed_rods": int(
            np.count_nonzero(abs(enclosed_rods(f.points, f.rods)) == 1)
        ),
        "tail_progress_m": float(f.travel - THROAT),
        "free_tail_m": float(f.travel - EXIT),
        "tip_sag_m": float(f.slot[2] - f.points[-1, 2]),
        "tail_radial_m": float(np.linalg.norm(d[[0, 2]])),
        "bundle_span_m": float(np.ptp(f.rods[:, c.mid, 1])) + 2 * c.radius,
        "anchor_error_m": float(
            abs(f.rods[:, [0, -1]] - initial.rods[:, [0, -1]]).max()
        ),
        "measured_length_m": float(lengths.sum()),
        "max_element_residual": float(abs(lengths / rest - 1.0).max()),
        "tension_n": float(f.tension),
        "radial_load_n": float(f.radial_force),
        "reaction_balance_error_n": float(f.balance_error),
        "seated_m": max(0.0, float(f.seat)),
    }


def verify_frame(c, initial, frame, *, reference_span=None):
    m = measurements(c, initial, frame)
    if not all(np.isfinite(list(m.values()))) or not np.isfinite(frame.rods).all():
        raise RuntimeError("nonfinite fixture state")
    if reference_span is None:
        reference_span = measurements(c, initial, initial)["bundle_span_m"]
    if not (
        m["enclosed_rods"] == N
        and m["tail_progress_m"] >= 0.014
        and m["tail_radial_m"] < 0.0032
        and m["max_element_residual"] < 0.10
        and m["anchor_error_m"] < 1.0e-6
        and m["radial_load_n"] > 0.0
        and m["reaction_balance_error_n"] < 1.0e-7
        and m["seated_m"] > initial.seat + 0.014
        and m["peak_traction_n"] > m["tension_n"]
        and m["grip_traction_n"] == 0
        and m["thumb_normal_n"] == m["index_normal_n"] == 0
        and m["pad_gap_m"] > 0.015
        and m["bundle_span_m"] < 0.9 * reference_span
        and frame.rods[:, :, 2].min() > 0.060
    ):
        raise RuntimeError(f"cinch failed: {m}")
    return m


def verify_batch(c, initial):
    """Apply the original geometric checks to every world at the observation boundary."""
    reference_span = measurements(c, initial, initial)["bundle_span_m"]
    state = c.state.numpy()
    beams = c.beams.state.numpy()
    failures = 0
    first_error = None
    progress = []
    for world, (row, data) in enumerate(zip(state, beams, strict=True)):
        try:
            if not (np.isfinite(row).all() and np.isfinite(data).all()):
                raise RuntimeError("nonfinite cinch or beam state")
            m = verify_frame(c, initial, c.section(row, data), reference_span=reference_span)
            progress.append(m["tail_progress_m"])
        except RuntimeError as exc:
            failures += 1
            if first_error is None:
                first_error = f"world {world}: {exc}"
    if failures:
        raise RuntimeError(f"cinch failed {failures}/{c.num_envs}, first failure {first_error}")
    result = dict(
        passed=c.num_envs,
        tail_progress_m=[float(np.min(progress)), float(np.median(progress)), float(np.max(progress))],
    )
    logger.info("[verify] cinch geometry and beam balance PASS: {}", m if c.num_envs == 1 else result)
    return result


def build_cinch(cfg):
    c = Cinch(cfg)
    initial = c.observe()
    parts = None

    def register(fe):
        nonlocal parts
        if isinstance(fe, HeadlessFrontend):
            return
        if parts is None:
            parts = list(fixture(c))
        for name, _, color, mesh, _ in parts:
            fe.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        for name, rgb, verts, faces in flexible(c, initial):
            fe.add_deformable_mesh(name, verts, faces, color=rgb)
            fe.update_pose(name, np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
        for key in measurements(c, initial, initial):
            fe.add_scalar("cinch/" + key)

    def step(t, inputs):
        c.step(t + c.dt)

    def snapshot(fe, t):
        if isinstance(fe, HeadlessFrontend):
            return
        f = c.observe()
        transforms = frames(c, f)
        for name, driver, *_ in parts:
            fe.update_pose(name, *transforms[driver])
        for name, _, verts, _ in flexible(c, f):
            fe.update_mesh(name, verts)
        for key, value in measurements(c, initial, f).items():
            fe.update_scalar("cinch/" + key, value)

    def verify():
        now = c.frame * c.dt
        if now + c.dt >= c.end_time:
            return verify_batch(c, initial)
        else:
            logger.info("[verify] partial pull at {} s", now)

    return DemoSetup(
        dt=c.dt,
        duration=c.duration,
        every=cfg["render"]["every"],
        register=register,
        step=step,
        snapshot=snapshot,
        verify=verify,
        runtime_backend=c,
    )


def audit(c, times, states, complete):
    from .curve_kernels import nearest_segments

    rows = []
    for t, f in zip(times, states, strict=True):
        m = measurements(c, states[0], f)
        # Restrict the exhaustive nearest-capsule search to the center span.
        # Other spans lie farther along X than the radius plus half-width.
        lo, hi = c.mid - 2, c.mid + 2
        rods = f.rods[:, lo : hi + 1]
        if min(abs(c.x[[lo, hi]])) < c.radius + 0.5 * c.p["width"]:
            rods = f.rods
        vertices, faces = ribbon(c, f)
        # Check the actual tooth profile at the two FK support points.
        # Contact itself uses the pitch-averaged height on the upper face.
        m["thumb_surface_gap_m"] = m["index_surface_gap_m"] = 0.0
        if min(f.thumb, f.index) > 0:
            sections = vertices.reshape(-1, 4, 3)
            pads = c.robot.pads[f.frame, :6].reshape(2, 3)
            for pad, face, sign, key in [
                (pads[0], sections[:, 2:], 1, "thumb_surface_gap_m"),
                (pads[1], sections[:, :2], -1, "index_surface_gap_m"),
            ]:
                edge = face.mean(axis=1)
                tail = edge[edge[:, 1] < f.slot[1] - EXIT]
                z = np.interp(pad[1], tail[::-1, 1], tail[::-1, 2])
                m[key] = float(sign * (pad[2] - z))
        samples = np.r_[
            vertices, vertices[faces].mean(axis=1), 0.5 * (vertices[4:] + vertices[:-4])
        ]
        centers = np.r_[f.points, 0.5 * (f.points[:-1] + f.points[1:])]
        _, _, d = nearest_segments(
            np.r_[centers, samples],
            rods[:, :-1].reshape(-1, 3),
            rods[:, 1:].reshape(-1, 3),
        )
        rows.append(
            dict(
                time_s=float(t),
                **m,
                ribbon_surface_gap_m=float(d[len(centers) :].min() - c.radius),
                strap_surface_gap_m=float(
                    d[: len(centers)].min() - c.radius - 0.5 * c.p["thickness"]
                ),
            )
        )

    def vals(key):
        return np.array([row[key] for row in rows])

    seat = vals("seated_m")
    travel = vals("tail_progress_m") + THROAT
    checks = {
        "finite": np.isfinite(np.array([list(row.values()) for row in rows])).all(),
        "fixed_rod_anchors": vals("anchor_error_m").max() < 1.0e-6,
        "beam_balance": vals("reaction_balance_error_n").max() < 1.0e-7,
        "sampled_ribbon_surface_nonpenetration": vals("ribbon_surface_gap_m").min()
        >= -1.0e-6,
        "sampled_rod_nonpenetration": vals("strap_surface_gap_m").min() >= -0.0005,
        "strap_segment_length_residual": vals("max_element_residual").max() < 0.10,
        "strap_total_length_residual": abs(
            vals("measured_length_m") / rows[0]["measured_length_m"] - 1.0
        ).max()
        < 0.01,
        "ratchet_holds": np.all(np.diff(seat) >= 0.0)
        and np.all(travel[seat > 0] >= seat[seat > 0] - 1.0e-7),
    }
    traction = vals("grip_traction_n")
    loading = np.diff(travel, prepend=travel[0]) > 1.0e-8
    dual = (vals("thumb_normal_n") > 0) & (vals("index_normal_n") > 0)
    checks.update(
        starts_threaded=travel[0] > EXIT and np.all(vals("enclosed_rods") == N),
        registered_skins=not np.any(
            dual
            & (
                (vals("pad_inset_m") <= 0)
                | (vals("pad_width_margin_m") < 0)
                | (vals("pad_exit_clearance_m") <= 0)
            )
        ),
        skin_matches_ribbon=all(
            np.all((vals(k)[dual] > -0.0004) & (vals(k)[dual] < 0.0001))
            for k in ("thumb_surface_gap_m", "index_surface_gap_m")
        ),
        no_unsupported_advance=np.all(dual[loading])
        and np.all(
            traction[loading] + 1.0e-6
            >= vals("tension_n")[loading] + c.p["pawl_drag_n"]
        ),
        friction_bound=np.all(traction <= vals("grip_limit_n") + 1.0e-8),
        slot_alignment=vals("tail_radial_m").max() < 0.0032,
        no_robot_self_contact=c.robot.max_self_depth < 1.0e-5,
    )
    if complete:
        checks.update(
            dual_grip_before_pull=np.any(loading)
            and np.any(dual[: np.argmax(loading)]),
            clamp_released=not dual[-1]
            and traction[-1] == 0
            and vals("pad_gap_m")[-1] > 0.015,
            ratchet_retains_load=travel[-1] > travel[0] + 0.014
            and abs(travel[-1] - seat[-1]) < 1.0e-7
            and rows[-1]["tension_n"] > 0.0,
            final_loop_encloses_all_rods=rows[-1]["enclosed_rods"] == N,
        )
    return {
        "geometric_checks_passed": bool(all(checks.values())),
        "checks": {k: bool(v) for k, v in checks.items()},
        "rows": rows,
    }


def capture(cfg, out, fps, resolution):
    from .ovrtx_stage import ZipTieStage

    c = Cinch(cfg)
    steps = round(c.duration / c.dt)
    stride = round(1.0 / fps / c.dt)
    if stride < 1 or abs(stride * fps * c.dt - 1.0) > 1.0e-6:
        raise ValueError("capture FPS must divide simulation frequency")
    times = np.arange(steps + 1) * c.dt
    states = [c.observe()]
    for t in times[1:]:
        c.step(t)
        states.append(c.observe())
    complete = times[-1] + 1.0e-8 >= c.end_time
    np.savez_compressed(
        out / "recording.npz",
        times=times,
        robot_q=c.robot.q,
        pad_samples=c.robot.pads,
        thumb_normal=np.array([s.thumb for s in states]),
        index_normal=np.array([s.index for s in states]),
        traction=np.array([s.traction for s in states]),
        capacity=np.array([s.capacity for s in states]),
        rods=np.stack([s.rods for s in states]),
        zip_points=np.stack([s.points for s in states]),
        slot=np.stack([s.slot - [0.0, THROAT, 0.0] for s in states]),
        travel=np.array([s.travel for s in states]),
        tension=np.array([s.tension for s in states]),
        seats=np.array([s.seat for s in states]),
    )
    result = audit(c, times, states, complete)
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["geometric_checks_passed"]:
        raise RuntimeError(f"fixture audit failed: {result['checks']}")
    if complete:
        verify_frame(c, states[0], states[-1])
    stage = ZipTieStage(out / "episode.usdc", fps, resolution, c.p["cameras"])
    parts = list(fixture(c))
    for name, _, color, mesh, metal in parts:
        stage.add(
            name, mesh.vertices, mesh.faces, color, metallic=metal, roughness=0.36
        )
    for name, color, verts, faces in flexible(c, states[0]):
        stage.add(name, verts, faces, color, dynamic=True, roughness=0.42)
    for i, f in enumerate(states[::stride]):
        transforms = frames(c, f)
        for name, driver, *_ in parts:
            if driver != "static" or i == 0:
                stage.pose(name, *transforms[driver], i)
        for name, _, verts, _ in flexible(c, f):
            stage.deform(name, verts, i)
    count = len(states[::stride])
    stage.close(count)
    return {
        "stage": str(stage.path.resolve()),
        "frames": count,
        "fps": fps,
        "resolution": list(resolution),
        "complete_episode": bool(complete),
        "mode": "cinch",
        "geometric_checks": result["checks"],
        "physics": "Panda/Wuji2 FK pad friction, CUDA beam compliance, axial stretch and ratchet",
        "initial": "Prethreaded tie with an exposed tail and open hand",
    }
