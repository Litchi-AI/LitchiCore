"""Check the guided-nail law with a freely moving striker and native impact forces."""

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import warp as wp

from demos.industrial.hammer_nail.board import add_nail, resistance
from litchisim.engine.backend.cuda_mj import CudaMjStep, ImplicitData
from litchisim.engine.backend.custom.nail_batch import NailBatch

DT = 0.00005
INTERVAL = 10


def fixture():
    # A 550 g round-ended punch has free lateral and vertical slides.
    # Only the cap can touch it. Its vertical constraint force is the contact load.
    root = ET.fromstring(f"""<mujoco>
      <option timestep="{DT}" cone="elliptic" integrator="implicitfast" iterations="35"
              tolerance="1e-11" impratio="30"/>
      <worldbody>
        <body name="striker" pos="0 0 .114">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".008" mass=".55" contype="2" conaffinity="8"
                priority="1" solref=".0002 1" solimp=".97 .995 .001"/>
        </body>
      </worldbody>
    </mujoco>""")
    add_nail(root.find("worldbody"), dict(
        task=dict(nail_xy_m=[0., 0.], nail_start_m=.006, nail_length_m=.055, nail_mass_kg=.012),
        board=dict(center_m=[0., 0., .0275], size_m=[.235, .35, .055],
                   entry_resistance_N=480., gradient_N_m=28000.)))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def inputs(n):
    # World zero is the same in every run. The first four lanes also have scalar oracles.
    lane = np.arange(n)
    modes = lane % 4
    a = 480. + (lane // 4) * .01
    g = np.where(modes == 1, 56000., 28000.)
    q = np.zeros((n, 3), dtype=np.float32)
    v = np.zeros_like(q)
    q[modes == 2, 0] = .024  # lateral miss
    v[modes != 3, 1] = -3.  # last lane starts at rest, 2 mm above the head
    return q, v, a, g


def cpu(q, v, a, g, steps):
    m = fixture()
    d = mj.MjData(m)
    d.qpos[:] = q
    d.qvel[:] = v
    board = dict(entry_resistance_N=a, gradient_N_m=g)
    peak = work = 0.
    for i in range(steps):
        prior = d.qpos[2]
        if i % INTERVAL == 0:
            m.dof_frictionloss[2] = resistance(board, prior)
        mj.mj_step(m, d)
        peak = max(peak, d.qfrc_constraint[1])
        work -= d.efc_force[d.ne] * (d.qpos[2] - prior)
    return np.array([d.qpos[2], peak, work])


@wp.kernel(enable_backward=False)
def _peak(force: wp.array2d(dtype=float), peak: wp.array(dtype=float)):
    e = wp.tid()
    peak[e] = wp.max(peak[e], force[e, 1])


def bench(device, n):
    t0 = time.perf_counter()
    m = fixture()
    q, v, a, g = inputs(n)
    r = CudaMjStep(m, ImplicitData(m), device=device, num_envs=n, contacts=4, rows=16,
                   batch_sizes={"dof_frictionloss": n})
    r.initial_q.assign(q)
    r.initial_v.assign(v)
    law = NailBatch(r, a, g, position=2, dof=2, interval=INTERVAL)
    peak = wp.zeros(n, dtype=float, device=r.device)

    def reset():
        law.reset()
        peak.zero_()

    def tick():
        law.prepare()
        r.integrate()
        law.account()
        r.check_step()
        wp.launch(_peak, n, inputs=[r.data.qfrc_constraint, peak], device=r.device)

    def sync():
        wp.synchronize_device(r.device)

    sync()
    setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    reset()
    r.step(tick)
    sync()
    compile_time = time.perf_counter() - t0
    steps = 256
    t0 = time.perf_counter()
    for _ in range(steps-1):
        r.step(tick)
    sync()
    warmup = time.perf_counter() - t0
    reference = np.array([cpu(*args, steps) for args in zip(q[:4], v[:4], a[:4], g[:4])])
    windows = []
    initial = None
    for run in range(6):
        if run:
            reset()
            np.testing.assert_array_equal(r.data.qpos.numpy(), q)
            assert not law.state.work.numpy().any() and not law.state.ticks.numpy().any()
            sync()
            start = time.perf_counter()
            for _ in range(steps):
                r.step(tick)
            sync()
            windows.append(time.perf_counter()-start)
        r.validate()
        law.validate()
        measured = np.column_stack([r.data.qpos.numpy()[:, 2], peak.numpy(), law.state.work.numpy()])
        assert np.isfinite(measured).all()
        assert np.all(law.state.ticks.numpy() == steps)
        if run == 0:
            print("oracle [advance_m, peak_N, work_J]", reference.tolist(), flush=True)
            print("GPU", measured[:4].tolist(), flush=True)
            initial = measured
        else:
            np.testing.assert_allclose(measured, initial, atol=1.e-7, rtol=2.e-4)
        ok = np.arange(n) % 4 < 2
        assert (measured[ok, 0] > .001).all() and (measured[ok, 1:] > 0.).all()
        assert (np.abs(measured[~ok, 0]) < 1.e-6).all() and not measured[~ok, 1].any()
        if n >= 2:
            hard = np.arange(1, n, 4)
            assert np.all(measured[hard-1, 0] > measured[hard, 0])
        np.testing.assert_allclose(measured[:4, 0], reference[:, 0], rtol=.015, atol=1.e-6)
        np.testing.assert_allclose(measured[:4, 1:], reference[:, 1:], rtol=.05, atol=1.e-5)
    # Reorder both the striking body and the material. A shared friction row
    # or stale history from the timed windows changes these independent results.
    order = np.arange(n)[::-1]
    r.initial_q.assign(q[order])
    r.initial_v.assign(v[order])
    law.set_boards(a[order], g[order])
    reset()
    np.testing.assert_allclose(r.model.dof_frictionloss.numpy()[:, 2], a[order])
    for i in range(steps):
        if i == (steps - 1) // INTERVAL * INTERVAL:
            sampled = r.data.qpos.numpy()[:, 2].copy()
        r.step(tick)
    r.validate()
    law.validate()
    np.testing.assert_allclose(r.model.dof_frictionloss.numpy()[:, 2],
                               a[order] + g[order]*np.maximum(sampled, 0.), atol=1.e-4)
    replay = np.column_stack([r.data.qpos.numpy()[:, 2], peak.numpy(), law.state.work.numpy()])
    np.testing.assert_allclose(replay, initial[order], atol=1.e-7, rtol=2.e-4)
    rates = n*steps/np.array(windows)
    return dict(scope="guided striker and nail, no robot", worlds=n, dt_s=DT, steps=steps,
                device=r.device.name, setup_s=setup, compile_s=compile_time, warmup_s=warmup,
                windows_s=windows, env_steps_s=float(np.median(rates)),
                p10_env_steps_s=float(np.percentile(rates, 10)), p90_env_steps_s=float(np.percentile(rates, 90)),
                latency_ms=float(np.median(windows)*1000/steps),
                peak_warp_MiB=wp.get_mempool_used_mem_high(r.device)/2**20,
                cpu_reference=reference.tolist(), gpu_first_four=measured[:4].tolist())


def demo(device, n, control, vary):
    """Run the complete public scene and verify each world after the last native step."""
    import yaml

    from demos.industrial.hammer_nail.scene import build

    path = Path(__file__).resolve().parents[1] / "configs/hammer_nail.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["sim"].update(num_envs=n, device=device)
    if control != "nominal":
        cfg["task"][{"no-strike": "strike_enabled", "no-grip": "grip_enabled"}[control]] = False
    t0 = time.perf_counter()
    setup = build(cfg, config_path=path)
    try:
        world = setup.runtime_backend
        r = world.rigid
        if vary:
            board = cfg["board"]
            world.law.set_boards(board["entry_resistance_N"],
                                 board["gradient_N_m"] * np.linspace(1., 1.02, n))
            world.reset()
        wp.synchronize_device(r.device)
        setup_time = time.perf_counter() - t0
        steps = round(setup.duration / setup.dt)
        t0 = time.perf_counter()
        print("Starting", n, "worlds", control, flush=True)
        for i in range(steps):
            setup.step(i * setup.dt, {})
            if (i+1) % 200 == 0:
                print("Submitted", i+1, "runner steps", flush=True)
        wp.synchronize_device(r.device)
        elapsed = time.perf_counter() - t0
        world.validate()
        obs = world.trace.obs.numpy()
        advance = r.data.qpos.numpy()[:, -1]
        if control == "nominal":
            setup.verify()
        else:
            assert not obs["count"].any() and not obs["peak"].any()
            assert np.max(np.abs(advance)) < .00005
        return dict(scope="full Panda and free hammer episode, including graph capture", worlds=n,
                    control=control, vary_boards=vary, dt_s=setup.dt, steps=steps, device=r.device.name,
                    substeps=cfg["sim"]["substeps"], setup_s=setup_time, episode_s=elapsed,
                    peak_warp_MiB=wp.get_mempool_used_mem_high(r.device)/2**20,
                    min_advance_m=float(advance.min()), max_advance_m=float(advance.max()),
                    max_overlap_m=float(obs["max_overlap"].max()), peak_N=float(obs["peak"].max()),
                    impacts=obs["count"].tolist())
    finally:
        setup.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--demo", action="store_true", help="run a complete hammer-nail episode")
    ap.add_argument("--control", choices=["nominal", "no-grip", "no-strike"], default="nominal")
    ap.add_argument("--vary-boards", action="store_true", help="increase the demo slope by up to 2%")
    args = ap.parse_args()
    if args.num_envs < 1:
        ap.error("--num-envs must be positive")
    if not args.demo and (args.control != "nominal" or args.vary_boards):
        ap.error("--control and --vary-boards require --demo")
    data = (demo(args.device, args.num_envs, args.control, args.vary_boards) if args.demo
            else bench(args.device, args.num_envs))
    result = json.dumps(data, indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.write_text(result + "\n")
