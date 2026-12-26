"""Explicit, per-demo acquisition of versioned Git LFS scene inputs."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path, PurePosixPath
import subprocess

POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


def manifest(root: Path) -> dict:
    path = root / "data/asset_manifest.json"
    identity=path.stat()
    return _manifest(path,identity.st_mtime_ns,identity.st_size)


@lru_cache(maxsize=16)
def _manifest(path: Path, mtime_ns: int, size: int) -> dict:
    del mtime_ns,size
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "litchisim.assets/v1":
        raise ValueError(f"unsupported asset manifest: {path}")
    for name, item in data["files"].items():
        p = PurePosixPath(name)
        if not name or p.as_posix()!=name or p.is_absolute() or ".." in p.parts or "," in name or any(c in name for c in "*?[]\\\r\n\0"):
            raise ValueError(f"invalid asset path: {name!r}")
        if (len(item["sha256"]) != 64 or any(c not in '0123456789abcdef' for c in item['sha256'])
                or type(item['bytes']) is not int or item["bytes"] < 0 or item['role'] not in {'runtime','source'}):
            raise ValueError(f"invalid asset identity: {name!r}")
    return data


def dependencies(root: Path, demo: str, *, source: bool = False) -> tuple[str, ...]:
    data = manifest(root)
    key = demo.replace("-", "_")
    if key not in data["demos"]:
        raise ValueError(f"asset dependencies are not catalogued for demo {demo!r}")
    demo_packs = data["demos"][key]
    groups = set(demo_packs["groups"])
    if source:
        groups.update(demo_packs.get("source_groups", ()))
    return tuple(sorted(name for name, item in data["files"].items()
                        if item["group"] in groups and (source or item["role"] != "source")))


def status(root: Path, names: tuple[str, ...], *, verify: bool = False) -> list[dict]:
    data = manifest(root)
    result = []
    for name in names:
        item = data["files"][name]
        path = root / name
        state = "missing"
        if path.is_file():
            with path.open("rb") as stream:
                first = stream.read(256)
                state = "pointer" if first.startswith(POINTER_HEADER) else "ready"
                if state == "ready" and path.stat().st_size != item["bytes"]:
                    state = "modified"
                elif state == "ready" and verify:
                    digest = hashlib.sha256(first)
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                    if digest.hexdigest() != item["sha256"]:
                        state = "modified"
        result.append({"path": name, **item, "state": state})
    return result


def fetch(root: Path, names: tuple[str, ...]) -> list[dict]:
    if not names:
        return []
    # LFS filters are relative to the Git root. Manifest paths start at LitchiSim.
    try:
        prefix = subprocess.check_output(
            ["git", "rev-parse", "--show-prefix"], cwd=root, text=True
        ).rstrip("\n")
        # Override the lightweight checkout defaults in bounded batches.
        for offset in range(0, len(names), 64):
            include = ",".join(prefix + name for name in names[offset : offset + 64])
            subprocess.run(
                ["git", "lfs", "pull", "--include=" + include, "--exclude="],
                cwd=root,
                check=True,
            )
    except FileNotFoundError as exc:
        raise ValueError("Git LFS is required; install git-lfs and run git lfs install") from exc
    except subprocess.CalledProcessError as exc:
        raise ValueError("Git LFS asset download failed; check git-lfs installation and remote access") from exc
    records = status(root, names, verify=True)
    bad = [item["path"] for item in records if item["state"] != "ready"]
    if bad:
        raise ValueError("asset validation failed: " + ", ".join(bad))
    return records
