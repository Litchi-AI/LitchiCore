"""Discover custom mechanisms reachable from registered demos and trace a native step.

Static reachability includes optional imports. A dynamic trace describes
only the observed window and cannot establish GPU residency or throughput.
"""

import argparse
import ast
from collections import defaultdict, Counter
from importlib.util import resolve_name
import inspect
import json
from pathlib import Path
import sys

from litchisim.core.demo_registry import get_demo, list_demos, repository_root

CUSTOM = "litchisim.engine.backend.custom."
ROOT = repository_root()


def modules():
    for base in (ROOT / "src" / "litchisim", ROOT / "demos"):
        for path in sorted(base.rglob("*.py")):
            parts = path.relative_to(base.parent).with_suffix("").parts
            if any(p in ("tools", "tests", "__pycache__") for p in parts):
                continue
            yield ".".join(parts[:-1] if parts[-1] == "__init__" else parts), path


def imports(name, path):
    package = name if path.stem == "__init__" else name.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield item.name
        elif isinstance(node, ast.ImportFrom):
            target = resolve_name("."*node.level + (node.module or ""), package)
            # Resolve pneumatic re-exports by imported symbol. Other sensor
            # clients do not consume the gas solver.
            if target == "litchisim.sensor":
                for item in node.names:
                    if item.name.startswith(("Pneumatic", "PressureAttachment", "IsotropicMembrane")):
                        yield "litchisim.sensor.pneumatic"
            else:
                yield target
            for item in node.names:
                yield target + "." + item.name


def inventory():
    paths = dict(modules())
    graph = {}
    for name, path in paths.items():
        deps = set(imports(name, path)) & paths.keys()
        # Follow explicit imports. Generic package initializers eagerly
        # re-export unrelated sensors and are not evidence of consumption.
        graph[name] = deps

    def reachable(seeds):
        visited = set()
        pending = set(seeds)
        while pending:
            name = pending.pop()
            visited.add(name)
            pending.update(graph.get(name, set()) - visited)
        return sorted(n[len(CUSTOM):] for n in visited if n.startswith(CUSTOM))

    demos = {}
    for demo in list_demos():
        runtime = reachable([demo.module])
        package = reachable(n for n in paths if n.startswith(demo.package + "."))
        if package or runtime:
            demos[demo.name] = dict(entry=demo.module, reachable=runtime,
                                    other_package_imports=sorted(set(package)-set(runtime)))
    result = {}
    for name, path in paths.items():
        if not name.startswith(CUSTOM) or path.stem == "__init__":
            continue
        short = name[len(CUSTOM):]
        result[short] = dict(
            path=path.relative_to(ROOT).as_posix(),
            reachable_from=[key for key, row in demos.items() if short in row["reachable"]],
            other_package_imports=[key for key, row in demos.items() if short in row["other_package_imports"]],
        )
    return dict(demos=demos, modules=result)


def trace(name, start, steps, config, output):
    import warp as wp
    import yaml

    demo = get_demo(name)
    if demo.workflow:
        raise ValueError(f"use the task-owned workflow for {name}")
    path = config or demo.config_path
    cfg = yaml.safe_load(path.read_text())
    sim = cfg.get("sim")
    if isinstance(sim, dict) and ("output" in sim or name == "scissors-cutting"):
        sim["output"] = str(output.parent / (name + "-sim"))
    fn = demo.load_builder()
    try:
        inspect.signature(fn).bind(cfg, path)
    except TypeError:
        args = (cfg,)
    else:
        args = (cfg, path)

    counts = defaultdict(Counter)
    copy_code = wp.copy.__code__

    def audit(frame, event, arg):
        module = frame.f_globals.get("__name__", "")
        key = frame.f_code.co_name
        if event == "call":
            if module.startswith(CUSTOM) and not key.startswith("<"):
                counts["custom_calls"][module[len(CUSTOM):] + "." + key] += 1
            if module.startswith("warp.") and key in (
                "numpy", "list", "synchronize", "synchronize_device", "synchronize_stream"
            ):
                parent = frame.f_back
                caller = parent.f_globals.get("__name__", "")
                counts["warp_host_calls"][f"{caller}:{parent.f_lineno} {key}"] += 1
            if frame.f_code is copy_code:
                src, dest = frame.f_locals["src"].device, frame.f_locals["dest"].device
                direction = f"{src} -> {dest}"
                counts["warp_copy_calls"][direction] += 1
                if src.is_cpu or dest.is_cpu:
                    parent = frame.f_back
                    caller = parent.f_globals.get("__name__", "")
                    counts["warp_host_calls"][f"{caller}:{parent.f_lineno} copy {direction}"] += 1
            if module.startswith("warp.") and key in ("capture_launch", "launch"):
                counts["warp_dispatch"][key] += 1
            if module.startswith("scipy.") and key in ("solve_banded", "spsolve", "least_squares"):
                counts["host_physics"][key] += 1
        elif event == "c_call":
            method = getattr(arg, "__name__", "")
            if method in ("mj_step", "mj_forward", "mj_step1", "mj_step2", "mj_inverse",
                          "mj_jacBody", "mj_kinematics"):
                counts["host_physics"][method] += 1

    setup = fn(*args)
    previous = sys.getprofile()
    try:
        if start+steps > round(setup.duration / setup.dt):
            raise ValueError("trace exceeds the configured episode")
        if setup.warmup_step:
            for _ in range(int(setup.warmup_seconds/setup.dt)):
                setup.warmup_step()
        for k in range(start+steps):
            if setup.should_stop and setup.should_stop():
                raise RuntimeError("scene ended before the trace window")
            if k == start:
                wp.synchronize()
                sys.setprofile(audit)
            setup.step(k*setup.dt, {})
        sys.setprofile(previous)
        wp.synchronize()
        return dict(case=name, start=start, steps=steps, dt=setup.dt,
                    scope="diagnostic window only", counts=counts,
                    modules_loaded=sorted(m[len(CUSTOM):] for m in sys.modules if m.startswith(CUSTOM)))
    finally:
        sys.setprofile(previous)
        setup.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", help="trace one native scene instead of listing static imports")
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.start < 0:
        parser.error("positive steps and nonnegative start required")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = (trace(args.case, args.start, args.steps, args.config, args.output)
              if args.case else inventory())
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
