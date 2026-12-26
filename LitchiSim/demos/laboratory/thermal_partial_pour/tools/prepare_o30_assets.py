"""Compose reviewed FR3 assets with the separately supplied O30 hand archive."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from demos.laboratory.thermal_partial_pour.prepare_robot_assets import (
    ARCHIVE_SHA256 as BASE_SHA256,
    _DESCRIPTION_FILES,
)


HAND_ARCHIVE_SHA256 = "222a183290eb8671ec4a5141529627d05a0753d0c7ca7e4079957a60df27c7d1"
HAND_ARCHIVE_ROOT = "bartender-hardcode-main-simulation-assets-robot_assets-o30i"
HAND_PREFIX = "simulation/assets/robot_assets/o30i/"
_DATA_SUFFIXES = {".md", ".txt", ".urdf", ".stl", ".usd", ".usda", ".xml", ".yaml", ".csv"}
_REQUIRED_HAND_FILES = {
    HAND_PREFIX + "UPSTREAM.md", HAND_PREFIX + "LICENSE.upstream.txt",
    *{
        HAND_PREFIX + f"upstream/O30/urdf_0803-{side}/src/linkerhand_O30i_{side}.urdf/"
        f"linkerhand_O30i_{side}-0803.urdf" for side in ("left", "right")
    },
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in value:
        raise ValueError(f"unsafe source path: {value}")
    return path


def prepare_o30_assets(hand_archive: Path, base_source: Path, output: Path) -> Path:
    """Write a new, source-bound assembly without changing either source.

    ``base_source`` is the old prepared directory containing source_manifest.json,
    not its simulation/assets child. All copied base files are verified against
    that manifest. The complete old hand subtree is excluded; every new hand
    file is read from the newly supplied archive. Scripts and launch/build files
    are not copied or executed. The returned root works with BartenderRobot.
    """
    hand_archive, base_source, output = map(Path, (hand_archive, base_source, output))
    with hand_archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != HAND_ARCHIVE_SHA256:
        raise ValueError("hand archive differs from the reviewed O30 input")
    base_source = base_source.resolve()
    manifest_path = base_source / "source_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    base_manifest = json.loads(manifest_bytes)
    if base_manifest.get("archive_sha256") != BASE_SHA256:
        raise ValueError("base manifest is not the reviewed bartender source")

    payload, provenance = {}, {}
    for relative, identity in base_manifest["files"].items():
        path = _relative_path(relative)
        if relative.startswith(HAND_PREFIX):
            continue
        if not (relative.startswith("simulation/assets/") or relative in _DESCRIPTION_FILES):
            raise ValueError(f"base manifest file is outside the reviewed asset paths: {relative}")
        if path.suffix.lower() in {".py", ".sh", ".bash", ".ps1", ".launch"}:
            raise ValueError(f"base file is executable source, not an asset: {relative}")
        source = base_source / path
        if source.is_symlink() or not source.resolve().is_relative_to(base_source):
            raise ValueError(f"base asset escapes source directory: {relative}")
        data = source.read_bytes()
        if len(data) != identity["bytes"] or _sha256(data) != identity["sha256"]:
            raise ValueError(f"base asset differs from its manifest: {relative}")
        payload[relative] = data
        provenance[relative] = "reviewed_base_manifest"

    skipped, seen, new_hand = [], set(), set()
    with tarfile.open(hand_archive, mode="r:*") as archive:
        for member in archive:
            path = _relative_path(member.name)
            if path.parts[0] != HAND_ARCHIVE_ROOT:
                raise ValueError(f"unexpected hand archive root: {member.name}")
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            if path.as_posix() in seen:
                raise ValueError(f"duplicate archive member: {member.name}")
            seen.add(path.as_posix())
            if member.isdir():
                continue
            if not member.isfile() or member.issym() or member.islnk():
                raise ValueError(f"hand asset is not a regular file: {member.name}")
            if not relative.startswith(HAND_PREFIX):
                raise ValueError(f"file outside the hand subtree: {member.name}")
            if path.suffix.lower() not in _DATA_SUFFIXES or path.name == "CMakeLists.txt":
                skipped.append(relative)
                continue
            if relative in payload:
                raise ValueError(f"duplicate asset destination: {relative}")
            payload[relative] = archive.extractfile(member).read()
            provenance[relative] = "supplied_hand_archive"
            new_hand.add(relative)
    if not _REQUIRED_HAND_FILES.issubset(new_hand):
        raise ValueError("hand archive is missing required models or source notices")

    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for relative, data in sorted(payload.items()):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        files[relative] = {"bytes": len(data), "sha256": _sha256(data), "source": provenance[relative]}
    manifest = {
        "schema_version": 1,
        "kind": "composed_bartender_o30_assets",
        "hand_archive": {"name": hand_archive.name, "sha256": digest},
        "base_source": {"archive_sha256": BASE_SHA256, "manifest_sha256": _sha256(manifest_bytes)},
        "hand_upstream_revision": "075cc7d42cc1e756bdcbece0fc069a0779fc5237",
        "authority": "user supplied company GitLab export for local simulation; GitLab revision unavailable",
        "license_review": "ref_docs/BARTENDER_ROBOT_INPUT.md; upstream Apache-2.0 notice retained; package.xml also says BSD; no whole-archive redistribution claim",
        "skipped_non_asset_members": skipped,
        "files": files,
    }
    (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output / "simulation/assets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-archive", type=Path, required=True)
    parser.add_argument("--base-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_o30_assets(args.hand_archive, args.base_source, args.output))


if __name__ == "__main__":
    main()
