# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deterministic recovery decisions and immutable attempt records.

This module is deliberately independent from any language model.  It decides
whether software recovery remains available, records exactly what an attempt
will reuse and rerun, and prevents an advisory assistant from turning an
unverified support deficit into a flight recommendation.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


RECOVERY_POLICY_VERSION = "dronestrata.recovery-policy/2.0.0"
ATTEMPT_SCHEMA = "dronestrata.recovery-attempt/v1"
DECISION_SCHEMA = "dronestrata.recovery-decision/v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_mapping(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _signed_manifest_valid(document: Mapping[str, Any]) -> bool:
    claimed = str(document.get("manifest_sha256") or "")
    unsigned = {key: value for key, value in document.items() if key != "manifest_sha256"}
    return len(claimed) == 64 and hashlib.sha256(_canonical_bytes(unsigned)).hexdigest() == claimed


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    os.replace(temporary, path)


def implementation_digest() -> str:
    """Bind decisions to the exact deterministic policy implementation."""

    source = Path(__file__).resolve().read_text(encoding="utf-8")
    marker = "# " + "ADVISORY DIAGNOSIS BOUNDARY"
    policy_source, separator, _diagnosis_source = source.partition(marker)
    if not separator:
        raise RuntimeError("Recovery policy source boundary is missing")
    return hashlib.sha256(policy_source.encode("utf-8")).hexdigest()


def recovery_attempt_signature(
    *,
    dataset_digest: str,
    source_checkpoint_id: str,
    action: str,
    parameters: Mapping[str, Any],
    dependency_identities: Mapping[str, Any] | None = None,
) -> str:
    dependencies = dict(dependency_identities or {})
    # A recommitted checkpoint has a new administrative id but no new
    # reconstruction evidence.  Prefer its stable content digest whenever the
    # checkpoint implementation provides one.
    source_identity = str(dependencies.get("checkpoint_content_sha256") or source_checkpoint_id)
    body = {
        "policy_version": RECOVERY_POLICY_VERSION,
        "policy_sha256": implementation_digest(),
        "dataset_digest": str(dataset_digest),
        "source_checkpoint_identity": source_identity,
        "action": str(action),
        "parameters": dict(parameters),
        "dependency_identities": dependencies,
    }
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def begin_recovery_attempt(
    run_dir: str | Path,
    *,
    source_run_dir: str | Path,
    dataset_digest: str,
    source_checkpoint_id: str,
    action: str,
    parameters: Mapping[str, Any],
    dependency_identities: Mapping[str, Any] | None = None,
    expected_improvement: Mapping[str, Any] | None = None,
    resource_budget: Mapping[str, Any] | None = None,
) -> Path:
    root = Path(run_dir).resolve(strict=False)
    source = Path(source_run_dir).resolve(strict=False)
    signature = recovery_attempt_signature(
        dataset_digest=dataset_digest,
        source_checkpoint_id=source_checkpoint_id,
        action=action,
        parameters=parameters,
        dependency_identities=dependency_identities,
    )
    path = root / "QA" / "recovery_attempt.json"
    document: dict[str, Any] = {
        "schema": ATTEMPT_SCHEMA,
        "policy_version": RECOVERY_POLICY_VERSION,
        "policy_sha256": implementation_digest(),
        "attempt_id": f"recovery-{uuid.uuid4().hex[:12]}",
        "attempt_signature": signature,
        "status": "running",
        "started_at": _utc_now(),
        "input": {
            "dataset_digest": str(dataset_digest),
            "source_checkpoint_id": str(source_checkpoint_id),
            "source_run": str(source),
        },
        "action": str(action),
        "parameters": dict(parameters),
        "dependency_identities": dict(dependency_identities or {}),
        "expected_improvement": dict(expected_improvement or {}),
        "resource_budget": dict(resource_budget or {}),
        "retained_stages": [
            "source_ingestion",
            "feature_matching",
            "camera_registration",
            "bundle_adjustment",
            "georeferencing",
            "patch_match_depth_estimation",
        ],
        "rerun_stages": [
            "checkpoint_integrity_verification",
            "conditional_depth_fusion",
            "dense_surface_filtering",
            "dsm_rasterization",
            "orthorectification",
            "product_qa",
        ],
        "publication_authority": "deterministic_product_contract_only",
    }
    document["manifest_sha256"] = hashlib.sha256(_canonical_bytes(document)).hexdigest()
    _write_json_atomic(path, document)
    return path


def finish_recovery_attempt(
    path: str | Path,
    *,
    status: str,
    outcome: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    target = Path(path)
    document = _read_mapping(target)
    if document is None or document.get("schema") != ATTEMPT_SCHEMA:
        raise ValueError("Recovery attempt manifest is missing or invalid")
    terminal = str(status).strip().lower()
    if terminal not in {"succeeded", "rejected", "failed", "cancelled"}:
        raise ValueError(f"Invalid recovery attempt outcome: {status}")
    document.update({
        "status": terminal,
        "finished_at": _utc_now(),
        "outcome": dict(outcome or {}),
        "repeatable_without_new_evidence": terminal == "cancelled",
    })
    if error:
        document["error"] = str(error)[:4000]
    document.pop("manifest_sha256", None)
    document["manifest_sha256"] = hashlib.sha256(_canonical_bytes(document)).hexdigest()
    _write_json_atomic(target, document)
    return document


def find_terminal_repeat(
    run_dirs: Iterable[str | Path],
    *,
    attempt_signature: str,
) -> dict[str, Any] | None:
    """Return the newest identical terminal attempt that gained no new evidence."""

    matches: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "QA" / "recovery_attempt.json"
        document = _read_mapping(path)
        if (
            document is not None
            and document.get("schema") == ATTEMPT_SCHEMA
            and document.get("attempt_signature") == attempt_signature
            and document.get("status") in {"rejected", "failed"}
            and document.get("repeatable_without_new_evidence") is False
        ):
            matches.append({**document, "manifest_path": str(path)})
    if not matches:
        return None
    return max(matches, key=lambda item: str(item.get("finished_at") or ""))


# ADVISORY DIAGNOSIS BOUNDARY


def _artifact_reference(run_dir: Path, relative: str) -> dict[str, Any] | None:
    path = run_dir / relative
    if not path.is_file():
        return None
    try:
        return {
            "path": relative,
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    except OSError:
        return None


def _retained_surface_checkpoint(run_dir: Path, dense_fusion: Mapping[str, Any]) -> bool:
    """Report a retained surface without substituting it for a depth audit.

    Full resume validation rehashes every checkpoint artifact. Diagnosis only
    establishes that the signed manifest and its essential payload remain
    present, which keeps this UI path bounded for very large point clouds.
    """

    checkpoint_root = run_dir / "checkpoints" / "post_dense"
    checkpoint = _read_mapping(checkpoint_root / "checkpoint.json") or {}
    if (
        checkpoint.get("schema") != "dronestrata.colmap-post-dense-checkpoint/v1"
        or checkpoint.get("status") != "ready"
        or not _signed_manifest_valid(checkpoint)
        or dense_fusion.get("status") != "passed"
        or int(dense_fusion.get("selected_point_count") or 0) <= 0
    ):
        return False
    artifacts = checkpoint.get("artifacts")
    if not isinstance(artifacts, list):
        return False
    retained: set[str] = set()
    for item in artifacts:
        if not isinstance(item, Mapping):
            continue
        target = str(item.get("target") or "")
        if target not in {"dense/fused.ply", "QA/dense_fusion.json"}:
            continue
        relative = Path(str(item.get("path") or ""))
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            return False
        artifact = checkpoint_root / relative
        try:
            if artifact.is_symlink() or not artifact.is_file():
                return False
            if artifact.stat().st_size != int(item.get("size_bytes") or -1):
                return False
        except (OSError, TypeError, ValueError):
            return False
        claimed_digest = str(item.get("sha256") or "")
        if len(claimed_digest) != 64:
            return False
        retained.add(target)
    return retained == {"dense/fused.ply", "QA/dense_fusion.json"}


def _linked_recovery_evidence(
    run_dir: Path,
    *,
    dataset_digest: str,
    dense_fusion: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Read a recovery audit only from a same-dataset run in the runs root."""

    spatial = dense_fusion.get("spatial_recovery")
    spatial = dict(spatial) if isinstance(spatial, Mapping) else {}
    raw_trace = str(spatial.get("decision_trace") or "")
    if not raw_trace or not dataset_digest:
        return {}, {}, None
    trace = Path(raw_trace).expanduser().resolve(strict=False)
    runs_root = run_dir.parent.resolve(strict=False)
    try:
        trace.relative_to(runs_root)
    except ValueError:
        return {}, {}, None
    if trace.name != "dense_surface_recovery.json" or trace.parent.name != "QA":
        return {}, {}, None
    linked_run = trace.parent.parent
    source_manifest = _read_mapping(linked_run / "source_manifest.json") or {}
    if str(source_manifest.get("dataset_fingerprint") or "") != dataset_digest:
        return {}, {}, None
    recovery = _read_mapping(trace) or {}
    source = _read_mapping(linked_run / "QA" / "saved_depth_recovery_source.json") or {}
    audit = source.get("depth_product_audit")
    audit = dict(audit) if isinstance(audit, Mapping) else {}
    if (
        source.get("status") != "passed"
        or not _signed_manifest_valid(source)
        or str(source.get("dataset_digest") or "") != dataset_digest
        or audit.get("status") != "passed"
        or int(audit.get("valid_product_count") or 0) != int(audit.get("product_count") or -1)
    ):
        return {}, {}, None
    try:
        reference = {
            "path": str((linked_run / "QA" / "saved_depth_recovery_source.json").relative_to(runs_root.parent)),
            "sha256": _sha256_file(linked_run / "QA" / "saved_depth_recovery_source.json"),
            "size_bytes": (linked_run / "QA" / "saved_depth_recovery_source.json").stat().st_size,
        }
    except (OSError, ValueError):
        reference = None
    return audit, recovery, reference


def diagnose_surface_failure(
    run_dir: str | Path,
    failure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a support failure without allowing a model to alter policy."""

    root = Path(run_dir).resolve(strict=False)
    stage_result = _read_mapping(root / "ortho_debug" / "stage_result.json") or {}
    product_contract = _read_mapping(root / "QA" / "product_contract.json") or {}
    supplied = dict(failure or {})
    product_qa = product_contract.get("qa")
    product_qa = dict(product_qa) if isinstance(product_qa, Mapping) else {}
    product_failures = product_qa.get("failures")
    product_failures = product_failures if isinstance(product_failures, list) else []
    active_product_failure = next(
        (
            dict(item) for item in product_failures
            if isinstance(item, Mapping) and item.get("overridden") is not True
        ),
        {},
    )
    supplied_code = str(supplied.get("code") or "")
    generic_supplied = not supplied_code or supplied_code in {
        "build_failed",
        "pipeline_failed",
        "process_failed",
        "product_validation_failed",
    }
    # Project history may retain only a generic process wrapper while the
    # immutable product contract contains the actual active QA failure.
    failure_doc = (
        active_product_failure
        if active_product_failure and generic_supplied
        else supplied or active_product_failure or stage_result
    )
    failure_code = str(failure_doc.get("code") or "")
    measurement = failure_doc.get("evidence")
    measurement = dict(measurement) if isinstance(measurement, Mapping) else {}
    if not measurement and isinstance(stage_result.get("evidence"), Mapping):
        measurement = dict(stage_result["evidence"])

    saved_source = _read_mapping(root / "QA" / "saved_depth_recovery_source.json") or {}
    depth_audit = _read_mapping(root / "QA" / "depth_product_integrity.json") or {}
    if (
        saved_source.get("status") == "passed"
        and _signed_manifest_valid(saved_source)
        and isinstance(saved_source.get("depth_product_audit"), Mapping)
    ):
        depth_audit = dict(saved_source["depth_product_audit"])
    recovery = _read_mapping(root / "QA" / "dense_surface_recovery.json") or {}
    stats = _read_mapping(root / "ortho_debug" / "stats.json") or {}
    dense_fusion = _read_mapping(root / "QA" / "dense_fusion.json") or {}
    dataset_digest = str(stats.get("dataset_fingerprint") or dense_fusion.get("dataset_fingerprint") or "")
    lineage_reference: dict[str, Any] | None = None
    if not depth_audit:
        linked_audit, linked_recovery, lineage_reference = _linked_recovery_evidence(
            root,
            dataset_digest=dataset_digest,
            dense_fusion=dense_fusion,
        )
        if linked_audit:
            depth_audit = linked_audit
            recovery = recovery or linked_recovery
    deficit = _read_mapping(root / "QA" / "deficit_classification.json") or {}

    depth_audit_available = bool(depth_audit)
    depth_eligible = (
        bool(depth_audit.get("fusion_only_recovery_eligible"))
        if depth_audit_available else None
    )
    surface_checkpoint_retained = _retained_surface_checkpoint(root, dense_fusion)
    recovery_status = str(
        recovery.get("status")
        or ("surface_checkpoint_retained" if surface_checkpoint_retained else "not_attempted")
    )
    binding = recovery.get("global_surface_binding")
    binding_passed = (
        binding.get("status") == "passed"
        if isinstance(binding, Mapping) else None
    )
    evidence_limited = int((deficit.get("class_counts") or {}).get("evidence_limited") or 0)

    if failure_code == "misregistration_evidence_incomplete":
        rejection_counts = measurement.get("rejection_counts")
        rejection_counts = dict(rejection_counts) if isinstance(rejection_counts, Mapping) else {}
        ambiguous = int(rejection_counts.get("ambiguous_repeated_texture") or 0)
        missing_rgb = int(rejection_counts.get("missing_rgb") or 0)
        classification = "mixed"
        confidence = 0.96 if ambiguous else 0.82
        action = "validate_alignment_evidence"
        explanation = (
            f"Surface recovery succeeded, but alignment could not be independently measured in "
            f"{ambiguous} repetitive-texture windows and RGB was absent in {missing_rgb} fixed-domain windows. "
            "Validate those exact preserved windows with an independently calibrated estimator before considering capture."
        )
    elif failure_code != "ortho.dsm_support":
        classification = "unknown"
        confidence = 0.45
        action = "inspect_failure_evidence"
        explanation = "The current failure is not a DSM-support rejection, so surface recovery policy does not classify it."
    elif depth_eligible and recovery_status in {"not_attempted", "checking_saved_depth_products"}:
        classification = "pipeline_recoverable"
        confidence = 0.99
        action = "resume_verified_saved_depths"
        explanation = (
            "Verified photometric depth products remain available, but their conservative fusion has not completed. "
            "Additional capture is not justified before this software-only recovery is measured."
        )
    elif depth_eligible and recovery_status in {"candidate_selected", "checking_saved_depth_products"} and not binding_passed:
        classification = "pipeline_recoverable"
        confidence = 0.95
        action = "finish_saved_depth_recovery"
        explanation = "Saved-depth recovery produced a candidate but has not completed provenance binding and product QA."
    elif recovery_status in {"candidate_selected", "accepted"} or binding_passed:
        classification = "mixed"
        confidence = 0.82
        action = "inspect_post_recovery_support"
        explanation = (
            "Software recovery was applied, but a support failure remains. Separate genuinely unobserved cells from "
            "surface-generation or footprint errors before planning any acquisition."
        )
    elif recovery_status in {"rejected", "failed", "not_eligible"} and evidence_limited > 0:
        classification = "acquisition_limited"
        confidence = 0.75
        action = "plan_minimum_targeted_infill"
        explanation = (
            "Verified software recovery is exhausted and independently classified evidence-limited regions remain. "
            "Only those measured regions are eligible for targeted acquisition planning."
        )
    else:
        classification = "unknown"
        confidence = 0.55
        action = "complete_evidence_audit"
        explanation = "Available artifacts do not yet prove whether the remaining deficit is software- or acquisition-limited."

    metric_names = (
        "raw_support_fraction",
        "bounded_support_fraction",
        "internal_nodata_fraction",
        "largest_internal_unsupported_area_m2",
        "unsupported_cell_count",
        "unsupported_fraction",
    )
    metrics = {name: measurement.get(name) for name in metric_names if measurement.get(name) is not None}
    for name in (
        "measured_windows",
        "planned_windows",
        "measured_p90_m",
        "coverage_penalized_p90_m",
        "rejection_counts",
    ):
        if measurement.get(name) is not None:
            metrics[name] = measurement[name]
    references = [
        ref for ref in (
            _artifact_reference(root, "ortho_debug/stage_result.json"),
            _artifact_reference(root, "ortho_debug/stats.json"),
            _artifact_reference(root, "ortho_debug/displacement_windows.json"),
            _artifact_reference(root, "ortho_debug/displacement_windows.npz"),
            _artifact_reference(root, "QA/product_contract.json"),
            _artifact_reference(root, "QA/saved_depth_recovery_source.json"),
            _artifact_reference(root, "QA/depth_product_integrity.json"),
            _artifact_reference(root, "QA/dense_surface_recovery.json"),
            _artifact_reference(root, "QA/dense_fusion.json"),
            _artifact_reference(root, "QA/recovery_attempt.json"),
            _artifact_reference(root, "checkpoints/post_dense/checkpoint.json"),
            lineage_reference,
        ) if ref is not None
    ]
    uncertainties: list[str] = []
    if surface_checkpoint_retained and not depth_audit_available:
        uncertainties.append(
            "The signed surface checkpoint is retained, but its superseded per-view depth audit is no longer retained; "
            "depth-view counts and saved-depth eligibility are therefore not measured. Full resume validation will "
            "rehash every checkpoint artifact before reuse."
        )
    if not (classification == "pipeline_recoverable" and depth_eligible is True):
        uncertainties.append(
            "A field acquisition recommendation requires a versioned cell-level deficit classification."
        )
    return {
        "schema": DECISION_SCHEMA,
        "policy_version": RECOVERY_POLICY_VERSION,
        "classification": classification,
        "confidence": confidence,
        "recommended_action": action,
        "explanation": explanation,
        "measured": {
            "failure_code": failure_code or None,
            "metrics": metrics,
            "registered_image_count": depth_audit.get("registered_image_count", stats.get("images_registered")),
            "photometric_depth_view_count": depth_audit.get("photometric_view_count"),
            "geometric_depth_view_count": depth_audit.get("geometric_view_count"),
            "paired_depth_view_count": depth_audit.get("paired_view_count"),
            "saved_depth_recovery_eligible": depth_eligible,
            "saved_depth_recovery_status": recovery_status,
            "global_surface_binding_passed": binding_passed,
            "depth_product_audit_available": depth_audit_available,
            "surface_checkpoint_retained": surface_checkpoint_retained,
        },
        "inferred": [{
            "claim": explanation,
            "confidence": confidence,
            "policy_rule": RECOVERY_POLICY_VERSION,
        }],
        "uncertainties": uncertainties,
        "artifact_references": references,
        "acquisition_plan_allowed": classification == "acquisition_limited",
        "llm_override_allowed": False,
    }
