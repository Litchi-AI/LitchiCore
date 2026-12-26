"""Materialize only supplied bartender robot/scene assets, never hardware code."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


ARCHIVE_SHA256 = "9a778ef06711a63c713fcc08efadfe8ce62778d64cdc411112d919cd4aff0783"
ARCHIVE_ROOT = "bartender-hardcode-main"
_DESCRIPTION = "hardcode/ros2_ws/src/lychee_fr3_description/"
_DESCRIPTION_FILES = {
    _DESCRIPTION + "package.xml",
    _DESCRIPTION + "config/home_positions.yaml",
    _DESCRIPTION + "robots/lychee_dual_fr3/lychee_dual_fr3.urdf.xacro",
}


def prepare_robot_assets(archive_path: Path, output: Path) -> Path:
    """Copy whitelisted regular data into a new directory with source hashes.

    The workspace reference audit must precede use of this user-supplied input.
    No overwrite, archive-wide extraction, script execution or network request
    occurs. Source notices remain beside their licensed assets.
    """
    archive_path, output = Path(archive_path), Path(output)
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("archive hash differs from the reviewed bartender input")
    with tarfile.open(archive_path) as archive:
        selected = []
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != ARCHIVE_ROOT:
                raise ValueError(f"unsafe archive path: {member.name}")
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            if relative.startswith("simulation/assets/") or relative in _DESCRIPTION_FILES:
                if member.isdir():
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError(f"selected asset is not a regular file: {member.name}")
                if path.suffix.lower() in {".py", ".sh", ".bash", ".ps1"}:
                    raise ValueError(f"executable source is not an asset: {member.name}")
                selected.append((member, relative))
        if not selected:
            raise ValueError("reviewed archive contains no selected assets")
        output.mkdir(parents=True, exist_ok=False)
        files = {}
        for member, relative in selected:
            data = archive.extractfile(member).read()
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            files[relative] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (output / "source_manifest.json").write_text(json.dumps({
        "archive_name": archive_path.name,
        "archive_sha256": digest,
        "source_revision": "archive hash; repository Git revision unavailable",
        "hand_upstream_revision": "075cc7d42cc1e756bdcbece0fc069a0779fc5237",
        "authority": "user-supplied assets for local thermal-pouring simulation",
        "license_review": "See workspace ref_docs/BARTENDER_ROBOT_INPUT.md; no whole-archive redistribution claim",
        "files": files,
    }, indent=2) + "\n")
    return output / "simulation/assets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_robot_assets(args.archive, args.output))


if __name__ == "__main__":
    main()
