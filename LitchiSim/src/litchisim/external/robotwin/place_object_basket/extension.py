"""Condition-neutral automatic extension intake and evidence gates."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

from litchisim.sensor_io.tactile_profile import load_tactile_calibration_profile

Condition = Literal["A", "B", "C"]


@dataclass(frozen=True)
class ExtensionCondition:
    name: Condition
    refinement_evidence: str | None
    refinement_manifest: Path | None
    tactile_profile: Path | None


def validate_condition_inputs(
    condition: str,
    *,
    refinement_manifest: str | Path | None = None,
    tactile_profile: str | Path | None = None,
    require_real_refinement: bool = False,
) -> ExtensionCondition:
    """Validate A/B/C inputs without silently promoting synthetic evidence."""

    if condition not in {"A", "B", "C"}:
        raise ValueError("condition must be A, B, or C")
    manifest_path: Path | None = None
    evidence: str | None = None
    if condition in {"B", "C"}:
        if refinement_manifest is None:
            raise FileNotFoundError(
                f"Condition {condition} requires a pre-split refinement manifest"
            )
        manifest_path = Path(refinement_manifest).expanduser().resolve()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != "litchi.place-object-basket-refinement/v1":
            raise ValueError("Unsupported refinement manifest schema")
        evidence = payload.get("evidence_kind")
        if evidence not in {"real_interaction", "synthetic_proxy"}:
            raise ValueError("refinement evidence_kind must be explicit")
        records = payload.get("calibration_records")
        if not isinstance(records, list) or not records:
            raise ValueError("refinement manifest needs pre-split calibration records")
        forbidden = set(payload.get("fit_parameters", ())) - {
            "geometry", "registration", "mass_kg"
        }
        if forbidden:
            raise ValueError(
                "refinement manifest requests forbidden parameters: "
                + ", ".join(sorted(forbidden))
            )
        if require_real_refinement and evidence != "real_interaction":
            raise ValueError("synthetic proxy cannot be reported as validated real-data refinement")

    tactile_path: Path | None = None
    if condition == "C":
        if tactile_profile is None:
            raise FileNotFoundError(
                "Condition C requires a calibrated, held-out-validated tactile profile"
            )
        tactile_path = Path(tactile_profile).expanduser().resolve()
        load_tactile_calibration_profile(tactile_path, require_validated=True)
        raise NotImplementedError(
            "A validated profile was supplied, but this task has no calibrated Aloha "
            "taxel topology or real tactile records; refusing fabricated tactile input"
        )
    if tactile_profile is not None:
        raise ValueError("tactile_profile is only valid for condition C")
    return ExtensionCondition(condition, evidence, manifest_path, tactile_path)
