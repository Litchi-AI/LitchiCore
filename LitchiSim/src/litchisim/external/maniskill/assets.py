"""Prepare the pinned, research-only asset closure without simulator imports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

SOURCE_REVISION = "62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3"
DEFAULT_ASSET_DIR = Path(__file__).resolve().parents[4] / "data/runtime/local/maniskill" / SOURCE_REVISION
SOURCE_URL = "https://github.com/haosulab/ManiSkill"
PANDA = "mani_skill/assets/robots/panda"
ASSET_PATHS = (
    f"{PANDA}/panda_v3.urdf", f"{PANDA}/panda_v3.srdf",
    *(f"{PANDA}/franka_description/meshes/collision/{name}.stl"
      for name in [*(f"link{i}" for i in range(8)), "hand"]),
    *(f"{PANDA}/franka_description/meshes/visual/{name}.glb"
      for name in [*(f"link{i}" for i in range(8)), "hand", "finger"]),
    f"{PANDA}/realsense2_description/meshes/d415.stl",
    "mani_skill/utils/scene_builder/table/assets/table.glb",
    "mani_skill/utils/building/assets/grid_texture.png",
)


def _numbers(values):
    return " ".join(str(v) for v in values)


def _origin(element):
    origin = element.find("origin")
    if origin is None:
        return {"pos": "0 0 0", "euler": "0 0 0"}
    return {"pos": origin.get("xyz", "0 0 0"), "euler": origin.get("rpy", "0 0 0")}


def convert_panda(root: Path) -> Path:
    """Convert the fixed Panda URDF profile into collision-only MJCF.

    Preserve link frames, authored inertials, scalar joint limits, collision
    geometry and SRDF exclusions. Source Panda drives independently command
    both fingers; the URDF mimic tag is therefore not a mechanical constraint.
    Visual meshes and camera rendering are retained as assets for a later track.
    """
    source = ET.parse(root / PANDA / "panda_v3.urdf").getroot()
    model = ET.Element("mujoco", model="maniskill_panda_wristcam")
    ET.SubElement(model, "compiler", angle="radian", eulerseq="xyz", fusestatic="false")
    ET.SubElement(model, "option", timestep="0.01")
    assets = ET.SubElement(model, "asset")
    world = ET.SubElement(model, "worldbody")
    actuator = ET.SubElement(model, "actuator")
    links = {link.get("name"): link for link in source.findall("link")}
    children = {}
    for joint in source.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)

    def add_link(name, parent, joint=None):
        body = ET.SubElement(parent, "body", name=name, **(_origin(joint) if joint is not None else {}))
        link = links[name]
        inertial = link.find("inertial")
        if inertial is not None:
            inertia = inertial.find("inertia")
            # This pinned profile has unrotated inertial frames.
            if _origin(inertial)["euler"] != "0 0 0":
                raise ValueError("Panda profile expects unrotated inertial frames")
            ET.SubElement(body, "inertial", pos=_origin(inertial)["pos"],
                          mass=inertial.find("mass").get("value"),
                          fullinertia=_numbers(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        if joint is not None and joint.get("type") != "fixed":
            limit = joint.find("limit")
            joint_name = joint.get("name")
            ET.SubElement(body, "joint", name=joint_name,
                          type={"revolute": "hinge", "prismatic": "slide"}[joint.get("type")],
                          axis=joint.find("axis").get("xyz"), limited="true",
                          range=f'{limit.get("lower")} {limit.get("upper")}', damping="0")
            ET.SubElement(actuator, "position", name=f"{joint_name}_drive", joint=joint_name,
                          kp="1000", kv="100", forcelimited="true", forcerange="-100 100")
        for index, collision in enumerate(link.findall("collision")):
            geometry = collision.find("geometry")
            attributes = dict(name=f"{name}_collision_{index}", **_origin(collision),
                              friction="2 0.005 0.0001" if "finger" in name else "0.3 0.005 0.0001",
                              density="0")
            mesh = geometry.find("mesh")
            if mesh is not None:
                mesh_name = f"{name}_mesh_{index}"
                ET.SubElement(assets, "mesh", name=mesh_name,
                              file=f'{PANDA}/{mesh.get("filename")}', scale=mesh.get("scale", "1 1 1"))
                attributes.update(type="mesh", mesh=mesh_name)
            else:
                box = geometry.find("box")
                if box is None:
                    raise ValueError("Panda profile only supports collision boxes and meshes")
                attributes.update(type="box", size=_numbers(float(v) / 2 for v in box.get("size").split()))
            ET.SubElement(body, "geom", **attributes)
        for child in children.get(name, ()):
            add_link(child.find("child").get("link"), body, child)

    add_link("panda_link0", world)
    contact = ET.SubElement(model, "contact")
    for pair in ET.parse(root / PANDA / "panda_v3.srdf").findall("disable_collisions"):
        ET.SubElement(contact, "exclude", body1=pair.get("link1"), body2=pair.get("link2"))
    ET.indent(model)
    destination = root / "panda_wristcam.xml"
    ET.ElementTree(model).write(destination, encoding="utf-8", xml_declaration=True)
    return destination


def prepare(source: Path, destination: Path, *, noncommercial: bool):
    if not noncommercial:
        raise ValueError("Confirm NonCommercial use with --noncommercial before copying assets")
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Expected source revision {SOURCE_REVISION}, got {revision}")
    # Compare each whitelisted file to Git, not merely the checkout HEAD.
    payloads = {}
    for relative in ASSET_PATHS:
        payload = (source / relative).read_bytes()
        pinned = subprocess.check_output(["git", "-C", str(source), "show", f"{revision}:{relative}"])
        if payload != pinned:
            raise ValueError(f"Modified source asset: {relative}")
        payloads[relative] = payload
    if destination.exists():
        raise FileExistsError(f"Use a new asset destination; refusing to overwrite {destination}")
    destination.mkdir(parents=True)
    files = []
    for relative, payload in payloads.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        role = "collision" if "collision" in relative else "visual"
        if relative.endswith((".urdf", ".srdf")):
            role = "robot_description"
        files.append(dict(source_path=relative, sha256=hashlib.sha256(payload).hexdigest(),
                          bytes=len(payload), role=role, attribution="maniskill-assets",
                          modifications="none"))
    generated = convert_panda(destination)
    manifest = dict(
        schema="litchisim.maniskill.assets/v1", source_revision=revision,
        intended_use="NonCommercial research", redistribution_review="pending",
        attributions={"maniskill-assets": dict(
            source_url=f"{SOURCE_URL}/tree/{revision}", creator="ManiSkill contributors; Panda: Franka Emika; camera: Intel RealSense",
            license="CC-BY-NC-4.0 (repository asset declaration; specific origins under review)",
            license_url="https://creativecommons.org/licenses/by-nc/4.0/legalcode",
            source_license_statement=f"{SOURCE_URL}/blob/{revision}/README.md#license",
            redistribution_review="pending")},
        files=files,
        generated=[dict(path=generated.name, sha256=hashlib.sha256(generated.read_bytes()).hexdigest(),
                        bytes=generated.stat().st_size, source_paths=[f"{PANDA}/panda_v3.urdf", f"{PANDA}/panda_v3.srdf"],
                        modifications="Collision-only MJCF; source controller gains; independent finger drives; SRDF exclusions; no render sensors")],
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(source / "README.md", destination / "SOURCE_README.md")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=DEFAULT_ASSET_DIR,
                        help="Prepared asset directory (default: %(default)s)")
    parser.add_argument("--noncommercial", action="store_true")
    args = parser.parse_args()
    manifest = prepare(args.source, args.destination, noncommercial=args.noncommercial)
    print(f'Prepared {len(manifest["files"])} pinned source assets; redistribution review pending')


if __name__ == "__main__":
    main()
