"""Prepare the pinned official ALOHA-AgileX closure without importing physics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET
import zipfile

import yaml

SOURCE_REVISION = "30954692d06ba7e89f7a6b76064f4062c488fa81"
DATASET_REVISION = "785feb15aa4a4f532395ad2b1d2be5f28cb561ad"
DEFAULT_ASSET_DIR = Path(__file__).resolve().parents[4] / "data/runtime/local/robotwin" / DATASET_REVISION
ARCHIVE_SHA256 = "6b87d7d55e106d8ff25917e0538eb1e177fc549280e8a742a8cec3cb9f953fc6"
ARCHIVE_URL = f"https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/{DATASET_REVISION}/embodiments.zip"
PREFIX = "embodiments/aloha-agilex"
URDF = f"{PREFIX}/urdf/arx5_description_isaac.urdf"
SRDF = f"{PREFIX}/srdf/arx5_description_isaac.srdf"
CONFIG = f"{PREFIX}/config.yml"


def _mesh_path(filename):
    # Resolve the source URDF's relative mesh path inside the pinned ZIP.
    prefix = "aloha_maniskill_sim/meshes/"
    if not filename.startswith(prefix):
        raise ValueError(f"Unexpected mesh URI in pinned ALOHA profile: {filename}")
    return f"{PREFIX}/urdf/{filename}"


def _origin(element):
    origin = element.find("origin")
    return dict(pos="0 0 0", euler="0 0 0") if origin is None else dict(
        pos=origin.get("xyz", "0 0 0"), euler=origin.get("rpy", "0 0 0"))


def convert(root):
    """Preserve the full URDF articulation, collisions, inertials and limits.

    Render meshes remain source assets; MJCF uses collision geoms only.
    Joint drives use the source embodiment's gains and URDF effort limits.
    SRDF exclusions are retained; no mobile or rear-arm joints are discarded.
    """
    urdf = ET.parse(root / URDF).getroot()
    config = yaml.safe_load((root / CONFIG).read_text())
    model = ET.Element("mujoco", model="robotwin_aloha_agilex")
    ET.SubElement(model, "compiler", angle="radian", eulerseq="xyz", fusestatic="false")
    ET.SubElement(model, "option", timestep="0.004")
    assets = ET.SubElement(model, "asset")
    world = ET.SubElement(model, "worldbody")
    actuators = ET.SubElement(model, "actuator")
    links = {link.get("name"): link for link in urdf.findall("link")}
    children = {}
    for joint in urdf.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    child_names = {joint.find("child").get("link") for joint in urdf.findall("joint")}
    roots = set(links) - child_names
    if len(roots) != 1:
        raise ValueError("ALOHA profile requires one URDF root")
    gripper_names = {g["base"] for g in config["gripper_name"]}
    gripper_names.update(g[0] for group in config["gripper_name"] for g in group["mimic"])
    joints = []

    def add_link(name, parent, joint=None):
        body = ET.SubElement(parent, "body", name=name, **(_origin(joint) if joint is not None else {}))
        link = links[name]
        inertial = link.find("inertial")
        if inertial is not None:
            if any(float(v) != 0 for v in _origin(inertial)["euler"].split()):
                raise ValueError("Pinned ALOHA profile expects unrotated inertial frames")
            inertia = inertial.find("inertia")
            ET.SubElement(body, "inertial", pos=_origin(inertial)["pos"],
                          mass=inertial.find("mass").get("value"),
                          fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        if joint is not None and joint.get("type") != "fixed":
            joint_name, kind = joint.get("name"), joint.get("type")
            dynamics, limit = joint.find("dynamics"), joint.find("limit")
            attributes = dict(name=joint_name, type={"revolute": "hinge", "continuous": "hinge", "prismatic": "slide"}[kind],
                              axis=joint.find("axis").get("xyz"))
            if kind != "continuous":
                attributes.update(limited="true", range=f'{limit.get("lower")} {limit.get("upper")}')
            else:
                attributes["limited"] = "false"
            if dynamics is not None:
                attributes.update(damping=dynamics.get("damping", "0"), frictionloss=dynamics.get("friction", "0"))
            ET.SubElement(body, "joint", **attributes)
            prefix = "gripper" if joint_name in gripper_names else "joint"
            drive = dict(name=f"{joint_name}_drive", joint=joint_name,
                         kp=str(config[f"{prefix}_stiffness"]), kv=str(config[f"{prefix}_damping"]))
            if limit is not None and limit.get("effort") is not None:
                effort = limit.get("effort")
                drive.update(forcelimited="true", forcerange=f"-{effort} {effort}")
            ET.SubElement(actuators, "position", **drive)
            joints.append(joint_name)
        for index, collision in enumerate(link.findall("collision")):
            geometry = collision.find("geometry")
            shape = list(geometry)[0]
            attributes = dict(name=f"{name}_collision_{index}", **_origin(collision), density="0", friction="0.5 0.005 0.0001")
            if shape.tag == "mesh":
                mesh_name = f"{name}_mesh_{index}"
                ET.SubElement(assets, "mesh", name=mesh_name, file=_mesh_path(shape.get("filename")),
                              scale=shape.get("scale", "1 1 1"))
                attributes.update(type="mesh", mesh=mesh_name)
            elif shape.tag == "box":
                attributes.update(type="box", size=" ".join(str(float(v) / 2) for v in shape.get("size").split()))
            elif shape.tag == "cylinder":
                attributes.update(type="cylinder", size=f'{shape.get("radius")} {float(shape.get("length")) / 2}')
            else:
                raise ValueError(f"Unsupported pinned ALOHA collision: {shape.tag}")
            ET.SubElement(body, "geom", **attributes)
        for child in children.get(name, ()):
            add_link(child.find("child").get("link"), body, child)

    add_link(roots.pop(), world)
    contacts = ET.SubElement(model, "contact")
    omitted = []
    for pair in ET.parse(root / SRDF).findall("disable_collisions"):
        if pair.get("link1") not in links or pair.get("link2") not in links:
            missing = {pair.get("link1"), pair.get("link2")} - set(links)
            if not missing <= {"box", "world", "lef_camera"}:
                raise ValueError(f"Unexpected unknown SRDF body: {missing}")
            omitted.append(dict(pair.attrib))
            continue
        ET.SubElement(contacts, "exclude", body1=pair.get("link1"), body2=pair.get("link2"))
    ET.indent(model)
    ET.ElementTree(model).write(root / "aloha_agilex.xml", encoding="utf-8", xml_declaration=True)
    config["omitted_srdf_exclusions"] = omitted
    config["dof_names"] = joints
    (root / "robot.json").write_text(json.dumps(config, indent=2) + "\n")


def prepare(archive: Path, destination: Path):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("embodiments.zip SHA-256 does not match the pinned official archive")
    if destination.exists():
        raise FileExistsError(f"Use a new destination; refusing to overwrite {destination}")
    with zipfile.ZipFile(archive) as zipped:
        urdf = ET.fromstring(zipped.read(URDF))
        paths = {URDF, SRDF, CONFIG, "embodiments/README.md"}
        paths.update(_mesh_path(mesh.get("filename")) for mesh in urdf.findall(".//mesh"))
        # Retain referenced DAE textures as well, although rendering is deferred.
        for path in tuple(paths):
            if path.endswith(".dae"):
                tree = ET.fromstring(zipped.read(path))
                for entry in tree.findall(".//{*}library_images/{*}image/{*}init_from"):
                    texture = entry.text.strip()
                    if PurePosixPath(texture).name != texture:
                        raise ValueError(f"Unexpected texture URI in {path}: {texture}")
                    paths.add(str(PurePosixPath(path).parent / texture))
        for path in paths:
            if path not in zipped.namelist():
                raise FileNotFoundError(f"Archive lacks required asset: {path}")
        destination.mkdir(parents=True)
        records = []
        for path in sorted(paths):
            data = zipped.read(path)
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            records.append(dict(path=path, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                modifications="none", attribution="official-embodiments"))
    return finish_manifest(destination, records)


def finish_manifest(destination, records):
    """Generate runtime files and their manifest after source extraction."""
    convert(destination)
    generated = []
    for name in ("aloha_agilex.xml", "robot.json"):
        data = (destination / name).read_bytes()
        generated.append(dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                              source_paths=[URDF, SRDF, CONFIG], attribution="official-embodiments",
                              modifications="Collision-only MJCF / resolved robot metadata; see package NOTICE.md"))
    manifest = dict(schema="litchisim.robotwin.assets/v1", source_revision=SOURCE_REVISION,
                    dataset_revision=DATASET_REVISION, archive_url=ARCHIVE_URL, archive_sha256=ARCHIVE_SHA256,
                    redistribution_review="pending", files=records, generated=generated,
                    attributions={"official-embodiments": dict(
                        creator="RoboTwin contributors; ALOHA-AgileX / ARX robot model authors",
                        source_url=f"https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/{DATASET_REVISION}",
                        license="MIT (dataset and included embodiments/README.md declaration; per-mesh origins under review)",
                        license_url="https://opensource.org/license/mit", redistribution_review="pending")})
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=DEFAULT_ASSET_DIR,
                        help="Prepared asset directory (default: %(default)s)")
    args = parser.parse_args()
    manifest = prepare(args.archive, args.destination)
    print(f'Prepared {len(manifest["files"])} pinned source files and two generated files')


if __name__ == "__main__":
    main()
