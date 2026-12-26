"""Run a reviewed metric banana scene through physics, replay and video.

Preparation and marker review are explicit inputs. Generated artifacts stay in
one new run directory; neither the raw source nor metric scene is overwritten.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from .boundaries import build_boundaries, add_full_hand_colliders
from .geometry import prepare_banana
from .markers import build_markers
from .material import BananaParams
from .layered_material import LayeredPeelProfile
from .physics_mesh import PhysicsMesh
from .metric_scene import MetricScene, RAW_SHA256
from .qa import evaluate_run
from .quicklook import write_quicklook
from .replay_physics import write_replay
from .simulate_physics import run_peel


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-source", type=Path, required=True)
    parser.add_argument("--metric-scene", type=Path, required=True)
    parser.add_argument("--metric-qa", type=Path, required=True)
    parser.add_argument("--reviewed-roles", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=1/240)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--cohesive-energy", type=float,
                        help="Provisional J/m² value; replace after peel measurements")
    parser.add_argument("--layered-physics-mesh", type=Path,
                        help="Blender-exported coarse shell NPZ with source UV map")
    parser.add_argument("--root-thickness-mm", type=float, default=2.5)
    parser.add_argument("--tab-thickness-mm", type=float, default=1.5)
    parser.add_argument("--cohesive-stiffness-factor", type=float, default=1.)
    parser.add_argument("--bending-stiffness", type=float, default=.01)
    parser.add_argument("--preferred-hinges", choices=("initial", "artist", "outward"),
                        default="initial", help="Hinge rest curvature; outward is a provisional broad free strip")
    parser.add_argument("--preferred-hinge-weight", type=float, default=1.0,
                        help="Fraction of the chosen-versus-initial preferred hinge angle")
    parser.add_argument("--outward-bend-deg", type=float, default=90.0,
                        help="Provisional free-strip bend away from fruit along root-to-tab length")
    parser.add_argument("--self-contact-distance-mm", type=float, default=1.)
    parser.add_argument("--self-contact-rest-exclusion-mm", type=float, default=3.)
    parser.add_argument("--hand-collision-links", choices=("all", "thumb_index", "active_thumb_index"),
                        default="all")
    parser.add_argument("--full-surface-contact", action="store_true")
    parser.add_argument("--no-strain-projection", action="store_true")
    parser.add_argument("--triangle-strain-projection-iterations", type=int, default=0,
                        help="Optional principal-stretch projection on coarse shell triangles")
    parser.add_argument("--contact-radius", type=float)
    parser.add_argument("--contact-stiffness", type=float)
    parser.add_argument("--soft-contact-stiffness", type=float,
                        help="Newton cloth-side contact stiffness; also applies to peel self-contact")
    parser.add_argument("--contact-projection-iterations", type=int, default=0,
                        help="Postsolve unilateral position sweeps for fitted hand links")
    parser.add_argument("--deterministic-soft-contacts", action="store_true",
                        help="Deterministic VBD accumulation and sorted soft contacts (slower)")
    parser.add_argument("--peel-thickness-mm", type=float,
                        help="Visible and physical sheet thickness; default 2 mm")
    parser.add_argument("--peel-bulk-density", type=float,
                        help="Provisional kg/m³; areal mass is thickness × bulk density")
    parser.add_argument("--relative-damping-s", type=float,
                        help="Velocity damping rate relative to the moving fruit, in 1/s")
    parser.add_argument("--pregrasp-support", type=float,
                        help="Rest-shape support of the ungripped tab in N/m")
    parser.add_argument("--require-qa-pass", action="store_true",
                        help="Stop before replay/video when a numerical gate fails")
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in
             ("raw_source", "metric_scene", "metric_qa", "reviewed_roles",
              "calibration", "blender", "ffmpeg")}
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"choose a fresh output directory: {run_dir}")
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name}: {path}")
    if _digest(paths["raw_source"]) != RAW_SHA256:
        raise ValueError("raw banana scene does not match the audited asset")
    metric = MetricScene(paths["metric_scene"], paths["raw_source"],
                         RAW_SHA256, _digest(paths["metric_scene"]),
                         paths["metric_qa"])
    metric.verify_identity()
    calibration = json.loads(paths["calibration"].read_text(encoding="utf-8"))
    prepared = prepare_banana(metric, calibration=calibration,
                              blender=paths["blender"])
    markers = build_markers(prepared, reviewed_roles=paths["reviewed_roles"])
    boundaries = build_boundaries(prepared, markers)
    physics_mesh = None
    layered_profile = None
    if args.layered_physics_mesh is not None:
        if args.peel_thickness_mm is not None or args.peel_bulk_density is not None:
            raise ValueError("layered thickness cannot be combined with a uniform peel override")
        with np.load(args.layered_physics_mesh.resolve(), allow_pickle=False) as mesh_data:
            physics_mesh = PhysicsMesh.from_arrays(
                mesh_data["source_world"], mesh_data["source_faces"],
                mesh_data["source_uv"], mesh_data["coarse_vertices"],
                mesh_data["coarse_faces"], root_source_ids=markers.root_ids,
                tab_source_ids=markers.tab_ids)
        layered_profile = LayeredPeelProfile(
            root_thickness_m=args.root_thickness_mm/1000,
            tab_thickness_m=args.tab_thickness_mm/1000)
        boundaries = add_full_hand_colliders(prepared, boundaries,
                                             blender=paths["blender"])
        baseline = replace(BananaParams(),
                           newton_stretch_stiffness=310.,
                           newton_area_stiffness=130.,
                           newton_bending_stiffness=args.bending_stiffness,
                           newton_bending_damping=.0002,
                           anchor_relative_damping_s=8.,
                           pregrasp_pose_support_N_m=20.,
                           cohesive_stiffness_Pa_m=7_500_000.*args.cohesive_stiffness_factor,
                           cohesive_peak_Pa=7_500.,
                           cohesive_energy_J_m2=40.,
                           contact_radius_m=args.self_contact_distance_mm/1000.)
    else:
        baseline = BananaParams()
    overrides = {}
    if args.cohesive_energy is not None:
        overrides["cohesive_energy_J_m2"] = args.cohesive_energy
    if args.contact_radius is not None:
        overrides["contact_radius_m"] = args.contact_radius
    if args.contact_stiffness is not None:
        overrides["contact_stiffness"] = args.contact_stiffness
    if args.peel_thickness_mm is not None or args.peel_bulk_density is not None:
        thickness = (baseline.peel_thickness_m if args.peel_thickness_mm is None
                     else args.peel_thickness_mm / 1000)
        bulk_density = (baseline.area_density_kg_m2 / baseline.peel_thickness_m
                        if args.peel_bulk_density is None else args.peel_bulk_density)
        overrides["peel_thickness_m"] = thickness
        overrides["area_density_kg_m2"] = thickness * bulk_density
    if args.relative_damping_s is not None:
        overrides["anchor_relative_damping_s"] = args.relative_damping_s
    if args.pregrasp_support is not None:
        overrides["pregrasp_pose_support_N_m"] = args.pregrasp_support
    params = replace(baseline, **overrides)
    if physics_mesh is not None:
        run_dir.mkdir(parents=True)
        reference_path = run_dir / "source_reference_for_contact.npz"
        np.savez_compressed(reference_path,
                            frames=np.asarray(prepared.prepared.frames),
                            peel_world=prepared.reference_peel_world_m)
        source_audit_path = run_dir / "source_hand_contact_all_frames.json"
        subprocess.run([str(paths["blender"]), "-b", str(paths["metric_scene"]),
                        "-t", "4", "--python-exit-code", "1", "--python",
                        str(Path(__file__).with_name("audit_hand_contact.py")), "--",
                        str(run_dir), str(source_audit_path),
                        str(paths["reviewed_roles"]), str(reference_path)], check=True)
        source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
        pinned = [(int(frame), item["pinned_root_faces"])
                  for frame, item in source_audit.items()
                  if item["pinned_root_faces"]]
        preflight = {"source_root_hand_crossing_frames": len(pinned),
                     "first_root_hand_crossing": pinned[0] if pinned else None,
                     "maximum_root_hand_crossing_faces": max(
                         (item[1] for item in pinned), default=0),
                     "status": "blocked" if pinned else "ready"}
        (run_dir / "source_contact_preflight.json").write_text(
            json.dumps(preflight, indent=2), encoding="utf-8")
        if pinned:
            raise RuntimeError("authored hand trajectory crosses permanent peel root; "
                               f"correct source hand path before solving: {run_dir}")
    print("SIMULATING", len(prepared.prepared.frames), "frames", flush=True)
    result = run_peel(prepared, markers, boundaries, params, dt=args.dt,
                      iterations=args.iterations,
                      physics_mesh=physics_mesh, layered_profile=layered_profile,
                      self_contact=physics_mesh is not None,
                      self_contact_rest_exclusion_radius_m=(
                          args.self_contact_rest_exclusion_mm/1000.
                          if physics_mesh is not None else 0.),
                      soft_contact_stiffness=args.soft_contact_stiffness,
                      contact_projection_iterations=args.contact_projection_iterations,
                      deterministic_soft_contacts=args.deterministic_soft_contacts,
                      full_surface_contact=args.full_surface_contact,
                      hand_collision_links=args.hand_collision_links,
                      sdf_cache_dir=run_dir.parent / "sdf_cache",
                      strain_projection_enabled=not args.no_strain_projection,
                      triangle_strain_projection_iterations=(
                          args.triangle_strain_projection_iterations),
                      preferred_hinges=args.preferred_hinges,
                      preferred_hinge_weight=args.preferred_hinge_weight,
                      outward_bend_deg=args.outward_bend_deg,
                      full_hand_collision=physics_mesh is not None,
                      progress=lambda progress: print(json.dumps(progress), flush=True))
    result.save(run_dir)
    thickness_path = None
    if physics_mesh is not None:
        s = np.clip(physics_mesh.render_map.interpolate_scalar(
            physics_mesh.longitudinal_s), 0., 1.)
        thickness_path = run_dir / "vertex_thickness.npz"
        np.savez_compressed(thickness_path,
                            thickness_m=layered_profile.evaluate(s).thickness_m,
                            longitudinal_s=s)
    write_quicklook(result, prepared, boundaries, output_dir=run_dir / "quicklook")
    hand_audit = None
    if physics_mesh is not None:
        audit_path = run_dir / "hand_contact_all_frames.json"
        subprocess.run([str(paths["blender"]), "-b", str(paths["metric_scene"]),
                        "-t", "4", "--python-exit-code", "1", "--python",
                        str(Path(__file__).with_name("audit_hand_contact.py")), "--",
                        str(run_dir), str(audit_path), str(paths["reviewed_roles"])],
                       check=True)
        hand_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    qa = evaluate_run(result, prepared, markers, boundaries,
                      physics_mesh=physics_mesh, hand_contact_audit=hand_audit)
    qa.save(run_dir / "banana_qa.json")
    failed = [name for name, passed in qa.gates.items() if not passed]
    if failed:
        print("QA_FAILED", json.dumps(failed), flush=True)
        if args.require_qa_pass or physics_mesh is not None:
            raise RuntimeError(f"physics QA failed; inspect {run_dir}")
    print("REPLAYING", flush=True)
    replay = write_replay(metric, prepared, result, output_dir=run_dir,
                          blender=paths["blender"])
    render_dir = run_dir / "render_final"
    command = [str(paths["blender"]), "--background", "--python-exit-code", "1",
               "--python", str(Path(__file__).with_name("render_physics.py")), "--",
               str(replay), str(render_dir), "--ffmpeg", str(paths["ffmpeg"])]
    if thickness_path is not None:
        command.extend(("--vertex-thickness", str(thickness_path)))
    print("RENDERING", flush=True)
    subprocess.run(command, check=True)
    print("VIDEO", render_dir / "banana_peel_physics.mp4", flush=True)


if __name__ == "__main__":
    main()
