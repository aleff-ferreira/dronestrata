# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from copy import deepcopy

from dronestrata.ortho_regression import compare
from dronestrata.product_contract import PRODUCT_CONTRACT_SCHEMA, PRODUCT_CONTRACT_VERSION, QA_SCHEMA


def _metrics() -> dict:
    return {
        "coverage_within_footprint_union": 0.999,
        "coverage_of_canvas": 0.98,
        "largest_fragment_fraction": 1.0,
        "images_contributing": 20,
        "sharpness_laplacian_var": 500.0,
        "seam_visibility_ratio": 1.1,
        "local_displacement_p90_m": 0.2,
        "overlap_color_diff_mean": 12.0,
        "color_mean_rgb": [80.0, 90.0, 70.0],
        "color_std_rgb": [30.0, 31.0, 29.0],
    }


def _contract(digest: str = "a" * 64) -> dict:
    return {
        "schema": PRODUCT_CONTRACT_SCHEMA,
        "schema_version": PRODUCT_CONTRACT_VERSION,
        "run_id": "run-1",
        "state": "accepted",
        "dataset": {"digest": digest},
        "artifacts": {
            "ortho": {
                "extent": [500000.0, 9000000.0, 500100.0, 9000100.0],
                "crs": {"epsg": 32720},
            }
        },
        "qa": {
            "schema": QA_SCHEMA,
            "metrics": _metrics(),
            "hotspots": [{"id": "north", "nx": 0.5, "ny": 0.2, "seam_diff": 10.0, "lapvar": 100.0}],
        },
    }


def test_complete_legacy_stats_remain_compatible_but_missing_metric_fails() -> None:
    baseline = _metrics()
    assert compare(baseline, deepcopy(baseline)) == []
    candidate = deepcopy(baseline)
    candidate.pop("local_displacement_p90_m")
    assert any("candidate missing required metric: local_displacement_p90_m" in failure for failure in compare(baseline, candidate))


def test_contract_binds_schema_dataset_run_extent_and_hotspots() -> None:
    baseline = _contract()
    assert compare(baseline, deepcopy(baseline)) == []

    content_changed = _contract("b" * 64)
    assert any("dataset content mismatch" in failure for failure in compare(baseline, content_changed))

    shrunken = deepcopy(baseline)
    shrunken["artifacts"]["ortho"]["extent"] = [500000.0, 9000000.0, 500090.0, 9000090.0]
    assert any("extent regression" in failure for failure in compare(baseline, shrunken))

    no_hotspots = deepcopy(baseline)
    no_hotspots["qa"].pop("hotspots")
    assert any("missing required hotspots" in failure for failure in compare(baseline, no_hotspots))

    no_run = deepcopy(baseline)
    no_run.pop("run_id")
    assert any("missing run_id" in failure for failure in compare(baseline, no_run))


def test_contract_rejects_schema_state_and_hotspot_evidence_regressions() -> None:
    baseline = _contract()
    schema_changed = deepcopy(baseline)
    schema_changed["qa"]["schema"] = "dronestrata.qa/v2"
    assert any("schema mismatch" in failure for failure in compare(baseline, schema_changed))

    rejected_baseline = deepcopy(baseline)
    rejected_baseline["state"] = "rejected"
    assert any("baseline product contract is not accepted" in failure for failure in compare(rejected_baseline, baseline))

    hotspot_missing_metric = deepcopy(baseline)
    hotspot_missing_metric["qa"]["hotspots"][0].pop("lapvar")
    assert any("missing required metric: lapvar" in failure for failure in compare(baseline, hotspot_missing_metric))
