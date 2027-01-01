"""Prepare portable solver notes and their sources for a file-only handoff."""

from __future__ import annotations

import posixpath
import re
import subprocess
from pathlib import Path

from litchisim.core.demo_registry import repository_root


def _collect(custom: Path, notes: list[dict]) -> dict[Path, bytes]:
    root = repository_root()
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "LICENSE",
            custom.relative_to(root).as_posix(),
            "demos",
            "benchmarks/*.py",
        ],
        cwd=root,
        check=False,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("solver export requires a Git checkout")
    tracked = {root / p for p in result.stdout.decode().split("\0") if p}

    def destination(path: Path) -> Path:
        if path not in tracked or path.resolve() != path or not path.is_file():
            raise ValueError(f"solver export needs a checked-out, tracked file: {path}")
        if path.is_relative_to(custom):
            return Path("custom") / path.relative_to(custom)
        return path.relative_to(root)

    # Include shared helpers and native code, but only the demo and benchmark
    # files linked from notes and notices. The custom guide assumes a full checkout.
    pending = {p for p in tracked if p.is_relative_to(custom)}
    pending.discard(custom / "README.md")
    pending.add(root / "LICENSE")
    pending.update(Path(row["readme"]).absolute() for row in notes)
    files = {}
    while pending:
        src = pending.pop()
        dst = destination(src)
        if dst in files:
            continue
        if src.suffix != ".md":
            files[dst] = src.read_bytes()
            continue

        def rebase(match: re.Match, src=src, dst=dst) -> str:
            label, link = match.groups()
            if ":" in link or link.startswith("#"):
                return match[0]
            path, sep, anchor = link.partition("#")
            target = (src.parent / path).resolve()
            if target.is_relative_to(root / "data"):
                # Attribution includes gallery assets outside this reference.
                return (
                    f"{label} (repository path {target.relative_to(root).as_posix()})"
                )
            relative = posixpath.relpath(
                destination(target).as_posix(), dst.parent.as_posix()
            )
            pending.add(target)
            return f"[{label}]({relative}{sep}{anchor})"

        text = re.sub(
            r"\[([^\]]+)\]\(([^)\s]+)\)", rebase, src.read_text(encoding="utf-8")
        )
        files[dst] = text.encode("utf-8")
    return files


def export_reference(custom: Path, notes: list[dict], output: Path) -> dict:
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"choose a new directory for solver export: {output}")
    # Resolve every link before writing anything, including on sparse checkouts.
    files = _collect(custom, notes)
    index = [
        "# Solver reference",
        "",
        "Search by physical input and expected response. Open the note and check",
        "the linked implementation, units, boundary conditions and limits.",
        "See [all files](FILES.txt) for supporting code. This reference omits",
        "full demo configurations and cannot establish default use.",
        "",
    ]
    for note in notes:
        name = note["id"]
        index.append(
            f"- [{name}](custom/docs/{name}/README.md) **{note['title']}**. {note['summary']}"
        )
    files[Path("README.md")] = ("\n".join(index) + "\n").encode("utf-8")
    files[Path("FILES.txt")] = "".join(
        f"{p.as_posix()}\n" for p in sorted(files)
    ).encode("utf-8")
    library = output / "library"
    output.mkdir(parents=True)
    for path, data in files.items():
        target = library / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    readme = (library / "README.md").as_posix()
    instruction = (
        f"Read {readme} first. Search by physical response, inspect candidate notes "
        "and sources, then decide what can be reused. Identify any missing response."
    )
    (output / "agent.txt").write_text(instruction + "\n", encoding="utf-8")
    return {"readme": readme, "instruction": instruction, "count": len(notes)}
