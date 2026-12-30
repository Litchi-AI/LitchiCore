"""Native CUDA regression for physically grasped, policy-driven wax-apple cutting.

Run from the checkout root with the demo's hydrated assets. Supply --controls
for a mixed loaded cut and miss with reset checks. The default times native
backend ticks and validates complete independent cuts without timing readback.
"""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from scipy import ndimage
import torch
import warp as wp
import yaml


@contextmanager
def device_only():
    original = wp.copy

    def device_copy(dest, src, *args, **kwargs):
        if not (src.device == dest.device and src.device.is_cuda):
            raise AssertionError(f"unexpected transfer {src.device} -> {dest.device}")
        return original(dest, src, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(wp, "copy", device_copy))
        for obj, method in ((wp.array, "numpy"), (torch.Tensor, "item"), (torch.Tensor, "cpu"),
                            (torch.Tensor, "numpy"), (wp, "synchronize_device")):
            stack.enter_context(patch.object(obj, method, side_effect=AssertionError(method)))
        yield


def extrema(tensor):
    values = tensor.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise AssertionError("non-finite result")
    return [float(v) for v in np.percentile(values, [0, 50, 100])]


def check_field(b, row):
    # Independent offline 6- and 26-neighbour checks. Neither consulted by the
    # simulation nor used as a starting cut.
    field = b.sweeps.combined[row].numpy().reshape(b.dimensions)
    assert np.isfinite(field).all()
    np.testing.assert_equal(np.count_nonzero(field > 0), b.initial_count-int(b.sweeps.removed.numpy()[row]))
    sizes = []
    for connectivity in (1, 3):
        labels, _ = ndimage.label(field > 0, ndimage.generate_binary_structure(3, connectivity))
        counts = np.bincount(labels.flatten())[1:]
        bulk = counts[counts >= b.minimum]
        if len(bulk) != 2:
            raise AssertionError(f"world {row} still connected ({connectivity}), bulk {bulk}")
        sizes.append(sorted(bulk.tolist()))
    return sizes


def physics(b, report):
    r = b.rigid
    signals = b.read_signals()
    if not all(torch.isfinite(t).all() for t in signals.values()):
        raise AssertionError("non-finite observation")
    report.update(
        solver_iterations_limit=30, peak_iterations=int(r.peak_iterations.numpy().max()),
        overflow=int(r.overflow.numpy().max()), damage=extrema(signals["damage_fraction"]),
        support_thumb_N=extrema(signals["support_forces"][:, 0]),
        knife_palm_N=extrema(signals["knife_forces"][:, -1]),
        min_clearance_m=extrema(signals["minimum_blade_hand_clearance"]),
        projection_coverage=extrema(signals["cut_coverage"]),
        first_gap_m=extrema(wp.to_torch(b.m.first_gap)),
        successful_worlds=int(signals["success"].sum().item()),
        unsuccessful_ids=(signals["success"] == 0).nonzero().flatten().tolist(),
    )
    assert report["overflow"] == 0 and not signals["invalid_physics"].any()
    assert not signals["ik_failure"].any()
    return signals


def controls(env, report):
    b = env.runtime.backend
    n = b.num_envs
    if n < 2:
        raise ValueError("--controls requires at least two worlds")
    ids = torch.tensor([0], device=env.device)
    action = torch.zeros((n, 3), device=env.device)
    # A slightly inward stroke keeps both resulting pieces above the
    # configured bulk threshold despite small differences in the pickup.
    action[::2, 0] = -.0625
    action[::2, 1] = -.65
    action[1::2, 1] = .65
    initial = env.runtime.signal("knife_pos").clone()
    assert not env.runtime.signal("damage_fraction").any()
    assert env.runtime.signal("support_loaded").all() and env.runtime.signal("knife_loaded").all()
    # Inspect actual command, solver and readout boundaries separately from
    # manager reset scheduling. The shared environment uses nonzero for done IDs.
    velocity = torch.zeros_like(action)
    velocity[:, 2] = -.04
    with device_only():
        b.set_knife_velocity(velocity)
        for _ in range(3):
            b.step()
        b.read_signals()
        b.reset(ids)
        b.step()
        b.reset()
    obs, _ = env.reset()
    assert torch.equal(initial, env.runtime.signal("knife_pos"))
    reference = None
    for i in range(env.max_episode_length):
        obs, reward, done, timeout, _ = env.step(action)
        assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(reward).all()
        if i == 2:
            reference = env.runtime.signal("knife_pos").clone()
        if done.any() or timeout.any():
            break
    report.update(policy_steps=i+1, terminal_rewards=reward.tolist(), done=done.tolist(),
                  actor_shape=list(obs["actor"].shape), critic_shape=list(obs["critic"].shape))
    s = physics(b, report)
    assert done[::2].all() and not done[1::2].any() and not timeout.any()
    assert s["success"][::2].all() and not s["success"][1::2].any()
    assert (reward[::2] > 25.).all() and (reward[1::2] < 1.).all()
    assert (s["damage_fraction"][::2] > 0).all() and not s["damage_fraction"][1::2].any()
    assert not s["cut_coverage"][1::2].any()
    assert (s["knife_pos"][1::2, 2] > s["knife_pos"][::2, 2][:n//2] + .04).all()
    assert (wp.to_torch(b.m.first_gap)[::2] <= b.spacing*.5).all()
    report["bulk_sizes_6_26"] = check_field(b, 0)
    # The driver can request more physics ticks within the terminal policy
    # interval. The completed world keeps its actual measurands at fracture.
    b.step()
    after = b.read_signals()
    for name in ("knife_pos", "knife_velocity", "fruit_pos", "knife_forces",
                 "support_forces", "damage_fraction", "success"):
        assert torch.equal(s[name][0], after[name][0]), name

    # A selected reset may not clear any progress in a different world.
    neighbor = {name: value[0].clone() for name, value in s.items()}
    field = wp.to_torch(b.sweeps.combined)[0].clone()
    env.reset(env_ids=ids+1)
    for name, old in neighbor.items():
        assert torch.equal(old, env.runtime.signal(name)[0]), name
    assert torch.equal(field, wp.to_torch(b.sweeps.combined)[0])
    env.reset(env_ids=ids)
    assert torch.equal(initial[0], env.runtime.signal("knife_pos")[0])
    assert torch.equal(wp.to_torch(b.sweeps.body), wp.to_torch(b.sweeps.combined)[0])
    assert not env.runtime.signal("damage_delta")[0] and not env.runtime.signal("separated")[0]
    # Change the neighbouring world, keep the first world's actions unchanged.
    env.reset()
    action[1::2, 1] = -.2
    for _ in range(3):
        env.step(action)
    difference = env.runtime.signal("knife_pos") - reference
    report["replay_drift_m"] = float(torch.linalg.vector_norm(difference[0]).item())
    report["perturbed_world_change_m"] = float(torch.linalg.vector_norm(difference[1]).item())
    assert report["replay_drift_m"] < 1.e-4 and report["perturbed_world_change_m"] > .001
    # Exercise normal training reset scheduling as well as manual reset.
    env.cfg.auto_reset = True
    for _ in range(env.max_episode_length - 3):
        _, reward, done, timeout, _ = env.step(action)
        if done.any() or timeout.any():
            break
    report["auto_reset_frames"] = b.m.frame.numpy().tolist()
    assert done[0] and not done[1] and not timeout.any()
    assert reward[0] > 25. and torch.equal(env.runtime.signal("knife_pos")[0], initial[0])
    assert report["auto_reset_frames"][0] == 0 and report["auto_reset_frames"][1] > 0


def benchmark(env, report):
    b = env.runtime.backend
    n = b.num_envs
    # Per-world commanded velocity perturbations, all at the nominal resolution.
    velocity = torch.zeros((n, 3), dtype=torch.float32, device=env.device)
    velocity[:, 0] = torch.linspace(-.00250, -.00275, n, device=env.device)
    velocity[:, 2] = -.087
    b.set_knife_velocity(velocity)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        b.step()
    torch.cuda.synchronize()
    report["warmup_s"] = time.perf_counter() - start
    windows = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(24):
            b.step()
        torch.cuda.synchronize()
        windows.append(time.perf_counter() - start)
    w = np.asarray(windows)
    report.update(window_steps=24, windows_s=windows, warmup_steps=50,
                  scope="Native scene ticks including contact, control, visibility and fracture")
    # Do not count post-terminal ticks or a contact-free window as a loaded run.
    s = b.read_signals()
    assert (s["damage_fraction"] > 0).all() and not s["separated"].any()
    if n > 1:
        assert (s["knife_pos"][-1, 0] - s["knife_pos"][0, 0]).abs() > 1.e-5
    for _ in range(21):
        for _ in range(4):
            b.step()
        if b.read_signals()["separated"].all():
            break
    s = physics(b, report)
    if not s["success"].all():
        raise AssertionError(f"{len(report['unsuccessful_ids'])} failed worlds")
    report["bulk_sizes_6_26"] = check_field(b, 0)
    report.update(env_steps_s_p10_median_p90=np.percentile(24*n/w, [10, 50, 90]).tolist(),
                  batch_ms=float(np.median(w)*1000/24))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path("configs/wax_apple_cut.yaml").read_text())
    cfg["contact"]["cache_dir"] = str(out.parent/"contact-cache")
    path = out.with_suffix(".yaml")
    path.write_text(yaml.safe_dump(cfg))
    from demos.food.wax_apple_cut import rl_task
    from litchisim.rl import RLEnvironment, RLTaskContext, load_env_cfg
    context = RLTaskContext(device=args.device, num_envs=args.num_envs, config_path=path)
    config = load_env_cfg(rl_task.TASK_ID, context=context)
    config.auto_reset = False
    wp.init()
    d = wp.get_device(args.device)
    if not d.is_cuda:
        raise ValueError("native CUDA required")
    report = dict(worlds=args.num_envs, controls=args.controls, device=d.name, passed=False)
    env = None
    try:
        start = time.perf_counter()
        env = RLEnvironment(config)
        env.reset()
        torch.cuda.synchronize()
        b = env.runtime.backend
        report.update(setup_s=time.perf_counter()-start, physics_dt=b.physics_dt,
                      scratch_batches=len(b.tiles),
                      substeps=b.rigid.steps, grid=b.dimensions, spacing_m=b.spacing)
        if args.controls:
            controls(env, report)
        else:
            benchmark(env, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        report["peak_warp_pool_bytes"] = wp.get_mempool_used_mem_high(d)
        report["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(report, flush=True)
        if env:
            env.close()


if __name__ == "__main__":
    main()
