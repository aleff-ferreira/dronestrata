# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

from dronestrata.compliance_report import (
    collect_report_inputs,
    generate_compliance_report,
    render_report_html,
)


def _seed_run(tmp_path: Path, *, state: str = "rejected") -> Path:
    run = tmp_path / "run"
    (run / "QA").mkdir(parents=True)
    (run / "ortho_debug").mkdir()
    (run / "QA" / "product_contract.json").write_text(json.dumps({
        "schema": "dronestrata.product-contract/v1",
        "state": state,
        "run_id": "run-x",
        "engine": "colmap",
        "dataset": {"digest": "d" * 64},
        "artifacts": {
            "ortho": {"content_sha256": "a" * 64, "georeference_status": "utm"},
            "dsm": {"content_sha256": "b" * 64, "georeference_status": "utm"},
        },
        "qa": {"failures": [
            {"code": "coverage", "message": "too many holes", "overrideable": True, "overridden": False},
        ]},
    }), encoding="utf-8")
    (run / "ortho_debug" / "stats.json").write_text(json.dumps({
        "dsm_bounded_support_fraction": 0.91,
        "valid_rgb_fraction_within_expected_footprint": 0.9,
        "local_displacement_p90_m": 0.8,
        "local_displacement_coverage_penalized_p90_m": 1.92,
        "dsm_support_measurement": {
            "raw_supported_cell_count_within_footprint_union": 70,
            "footprint_union_cell_count": 100,
        },
    }), encoding="utf-8")
    (run / "ortho_debug" / "targeted_infill_plan.json").write_text(json.dumps({
        "status": "plan_required",
        "plan_type": "fixed_domain_alignment_evidence",
        "estimate": {"additional_photos": 151, "capture_time_min": 7.84, "battery_segments": 1},
    }), encoding="utf-8")
    return run


def test_report_states_rejection_and_binds_hashes(tmp_path: Path) -> None:
    run = _seed_run(tmp_path)
    report = generate_compliance_report(run)
    document = report.read_text(encoding="utf-8")
    assert "REJECTED" in document
    assert "retained as evidence" in document
    assert "70.00%" in document  # direct support from counts
    assert "151" in document  # outstanding field acquisition
    assert "camera-reference residuals" in document
    assert report.with_suffix(report.suffix + ".sha256").is_file()
    inputs = collect_report_inputs(run)
    assert "product_contract" in inputs["artifacts"]
    assert all(len(item["sha256"]) == 64 for item in inputs["artifacts"].values())


def test_report_never_softens_missing_evidence(tmp_path: Path) -> None:
    run = tmp_path / "empty-run"
    (run / "QA").mkdir(parents=True)
    html_text = render_report_html(collect_report_inputs(run))
    assert "UNKNOWN" in html_text.upper()
    assert "Accuracy statement" in html_text


def test_accepted_with_override_is_labelled(tmp_path: Path) -> None:
    run = _seed_run(tmp_path, state="accepted")
    contract_path = run / "QA" / "product_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract["qa"]["failures"][0]["overridden"] = True
    contract_path.write_text(json.dumps(contract), encoding="utf-8")
    document = render_report_html(collect_report_inputs(run))
    assert "ACCEPTED (with recorded operator overrides)" in document
    assert "overridden by operator" in document
