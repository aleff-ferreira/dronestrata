# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dronestrata.golden_registry import (
    GoldenIntegrityError,
    active_golden,
    load_registry,
    register_golden,
)
from dronestrata.product_contract import PRODUCT_CONTRACT_SCHEMA, gate_against_golden


DIGEST = "d" * 64


def _register(tmp_path: Path, **kwargs) -> dict:
    ortho = kwargs.pop("ortho", None)
    if ortho is None:
        ortho = tmp_path / "golden.tif"
        ortho.write_bytes(b"golden raster bytes")
    defaults = dict(
        ortho_path=ortho,
        dataset_digest=DIGEST,
        method_version="2026-07-17.1",
        provenance_status="defensible",
        confirm_operator=True,
        path=tmp_path / "registry.json",
    )
    defaults.update(kwargs)
    return register_golden(**defaults)


def _accepted_contract() -> dict:
    return {
        "schema": PRODUCT_CONTRACT_SCHEMA,
        "artifacts": {
            "ortho": {"valid": True, "status": "valid", "georeference_status": "utm"},
            "dsm": {"valid": True, "status": "valid", "georeference_status": "utm"},
        },
        "contract_issues": [],
        "qa": {"status": "passed", "failures": [], "overrides": []},
        "state": "accepted",
        "valid": True,
        "publishable": True,
    }


def _audit_runner(missing_fraction: float):
    def run(baseline: Path, candidate: Path, output: Path) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "candidate_missing_fraction": missing_fraction,
            "candidate_valid_fraction_within_common_expected_domain": 1.0 - missing_fraction,
            "candidate_vs_baseline_fixed_domain_displacement": {"status": "measured", "measured_window_count": 100},
        }), encoding="utf-8")
        return output
    return run


def test_registration_requires_operator_confirmation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="operator confirmation"):
        _register(tmp_path, confirm_operator=False)


def test_registration_and_active_lookup_roundtrip(tmp_path: Path) -> None:
    entry = _register(tmp_path, provenance_status="qualified_legacy", note="legacy unbounded fill")
    found = active_golden(DIGEST, path=tmp_path / "registry.json")
    assert found is not None
    assert found["golden_id"] == entry["golden_id"]
    assert found["provenance_status"] == "qualified_legacy"
    assert active_golden("e" * 64, path=tmp_path / "registry.json") is None


def test_promotion_supersedes_but_never_deletes(tmp_path: Path) -> None:
    first = _register(tmp_path, established_at="2026-07-01T00:00:00Z")
    newer = tmp_path / "newer.tif"
    newer.write_bytes(b"improved golden bytes")
    second = _register(tmp_path, ortho=newer, established_at="2026-07-18T00:00:00Z")
    document = load_registry(tmp_path / "registry.json")
    assert len(document["goldens"]) == 2
    archived = next(item for item in document["goldens"] if item["golden_id"] == first["golden_id"])
    assert archived["superseded_by"] == second["golden_id"]
    active = active_golden(DIGEST, path=tmp_path / "registry.json")
    assert active["golden_id"] == second["golden_id"]


def test_modified_golden_bytes_raise_integrity_error(tmp_path: Path) -> None:
    ortho = tmp_path / "golden.tif"
    ortho.write_bytes(b"golden raster bytes")
    _register(tmp_path, ortho=ortho)
    ortho.write_bytes(b"tampered bytes")
    with pytest.raises(GoldenIntegrityError, match="changed since registration"):
        active_golden(DIGEST, path=tmp_path / "registry.json")


def test_gate_skips_without_registered_golden(tmp_path: Path) -> None:
    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
    )
    assert result["state"] == "accepted"
    assert result["golden_baseline"]["status"] == "skipped"
    assert result["golden_baseline"]["reason"] == "no_golden_registered"


def test_gate_rejects_material_coverage_regression(tmp_path: Path) -> None:
    _register(tmp_path)
    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
        audit_runner=_audit_runner(missing_fraction=0.064),
    )
    assert result["state"] == "rejected"
    assert result["golden_baseline"]["status"] == "failed"
    codes = [item["code"] for item in result["qa"]["failures"]]
    assert codes == ["golden_common_domain_coverage"]
    assert result["qa"]["failures"][0]["overrideable"] is True


def test_gate_passes_within_tolerance_and_records_audit(tmp_path: Path) -> None:
    _register(tmp_path)
    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
        audit_runner=_audit_runner(missing_fraction=0.001),
    )
    assert result["state"] == "accepted"
    section = result["golden_baseline"]
    assert section["status"] == "passed"
    assert section["candidate_missing_fraction"] == 0.001
    assert Path(section["audit_path"]).is_file()
    assert section["displacement"]["measured_window_count"] == 100


def test_coverage_failure_is_overridable_into_qualified_product(tmp_path: Path) -> None:
    _register(tmp_path)
    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
        coverage_tolerance=0.02,
        audit_runner=_audit_runner(missing_fraction=0.064),
        overrides={"golden_common_domain_coverage": {"reason": "documented gap", "actor": "user"}},
    )
    assert result["state"] == "accepted"
    assert result["qa"]["status"] == "overridden"
    assert result["qa"]["failures"][0]["overridden"] is True


def test_integrity_failure_cannot_be_overridden(tmp_path: Path) -> None:
    ortho = tmp_path / "golden.tif"
    ortho.write_bytes(b"golden raster bytes")
    _register(tmp_path, ortho=ortho)
    ortho.write_bytes(b"tampered bytes")
    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
        audit_runner=_audit_runner(missing_fraction=0.0),
        overrides={"golden_reference_integrity": {"reason": "attempt", "actor": "user"}},
    )
    assert result["state"] == "rejected"
    assert result["qa"]["failures"][0]["code"] == "golden_reference_integrity"
    assert result["qa"]["failures"][0]["overridden"] is False


def test_failed_audit_is_missing_evidence_not_a_pass(tmp_path: Path) -> None:
    _register(tmp_path)

    def broken(baseline: Path, candidate: Path, output: Path) -> Path:
        raise RuntimeError("gdal exploded")

    result = gate_against_golden(
        _accepted_contract(),
        candidate_ortho=tmp_path / "candidate.tif",
        dataset_digest=DIGEST,
        output_dir=tmp_path / "QA",
        registry_path=tmp_path / "registry.json",
        audit_runner=broken,
    )
    assert result["state"] == "rejected"
    assert result["golden_baseline"]["reason"] == "golden_common_domain_unavailable"
