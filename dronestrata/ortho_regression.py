# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fail-closed QA regression gate for orthomosaic product contracts.

Both schema-versioned product/QA documents and the original flat ``stats.json``
format are supported.  A complete pair of legacy documents remains comparable,
but once a baseline binds itself to a schema, dataset, extent, or hotspot set the
candidate must provide the same evidence.  Missing evidence is never a pass.

Usage:
  python -m dronestrata.ortho_regression --baseline baseline.json --candidate candidate.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .product_contract import (
    PRODUCT_CONTRACT_SCHEMA,
    PRODUCT_CONTRACT_VERSION,
    QA_SCHEMA,
    QA_OVERLAP_METRICS,
    QA_REQUIRED_METRICS,
    compare_extents,
    footprint_extent,
)


# (metric, direction, tolerance, kind)
# direction: "min" = candidate >= baseline - tol; "max" = candidate <= baseline + tol
# kind: "abs" = metric units; "rel" = fraction of baseline
CHECKS = [
    ("coverage_within_footprint_union", "min", 0.005, "abs"),
    ("coverage_of_canvas", "min", 0.005, "abs"),
    ("largest_fragment_fraction", "min", 0.02, "abs"),
    ("images_contributing", "min", 0, "abs"),
    ("sharpness_laplacian_var", "min", 0.05, "rel"),
    ("seam_visibility_ratio", "max", 0.05, "rel"),
    ("local_displacement_p90_m", "max", 0.10, "rel"),
    ("overlap_color_diff_mean", "max", 0.10, "rel"),
]

DISPLACEMENT_ABS_FLOOR_M = 0.30
COLOR_MEAN_TOL = 8.0
COLOR_STD_TOL = 0.15
EXTENT_BASELINE_COVERAGE_MIN = 0.995
EXTENT_AREA_RATIO_MIN = 0.995


@dataclass(frozen=True)
class _Snapshot:
    metrics: Mapping[str, Any]
    schema: tuple[Any, ...]
    strict: bool
    dataset_digest: str | None
    extent: Any
    crs: Any
    hotspots: Sequence[Any]
    hotspots_declared: bool
    run_id: str | None
    product_state: str | None
    evidence: Mapping[str, Any]
    policy_id: str | None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _digest(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip().casefold() or None
    if not isinstance(value, Mapping):
        return None
    direct = value.get("digest") or value.get("sha256")
    if isinstance(direct, str):
        return direct.strip().casefold() or None
    for key in ("fingerprint", "dataset_fingerprint", "content_fingerprint"):
        nested = _digest(value.get(key))
        if nested:
            return nested
    return None


def _extent(document: Mapping[str, Any], metrics: Mapping[str, Any]) -> tuple[Any, Any]:
    crs = document.get("crs")
    artifacts = document.get("artifacts")
    if isinstance(artifacts, Mapping) and isinstance(artifacts.get("ortho"), Mapping):
        ortho = artifacts["ortho"]
        if ortho.get("extent") is not None:
            return ortho.get("extent"), ortho.get("crs")
    for container in (document, metrics):
        for key in ("extent", "bounds"):
            if container.get(key) is not None:
                return container[key], container.get("crs", crs)
        if container.get("footprint") is not None:
            return footprint_extent(container["footprint"]), container.get("crs", crs)
        # Historical stats store width/height in metres but no map origin.  They
        # can still detect a shrinking output, though not a translated one.
        extent_m = container.get("extent_m")
        if (
            isinstance(extent_m, Sequence)
            and not isinstance(extent_m, (str, bytes))
            and len(extent_m) == 2
            and all(_finite(item) and item > 0 for item in extent_m)
        ):
            return [0.0, 0.0, float(extent_m[0]), float(extent_m[1])], "local-output-dimensions"
    return None, crs


def _snapshot(document: Mapping[str, Any]) -> _Snapshot:
    root_schema = document.get("schema")
    root_version = document.get("schema_version")
    strict = root_schema is not None or root_version is not None
    qa_schema = None
    hotspots: Any = ()
    hotspots_declared = False

    if root_schema == PRODUCT_CONTRACT_SCHEMA:
        qa = document.get("qa") if isinstance(document.get("qa"), Mapping) else {}
        qa_schema = qa.get("schema")
        metrics = qa.get("metrics") if isinstance(qa.get("metrics"), Mapping) else {}
        hotspots_declared = "hotspots" in qa or "crop_checks" in qa
        hotspots = qa.get("hotspots", qa.get("crop_checks", ()))
        dataset_digest = _digest(document.get("dataset"))
        evidence = qa.get("evidence") if isinstance(qa.get("evidence"), Mapping) else {}
        policy = qa.get("policy") if isinstance(qa.get("policy"), Mapping) else {}
        policy_id = str(policy.get("id")) if policy.get("id") else None
    elif isinstance(document.get("metrics"), Mapping):
        metrics = document["metrics"]
        hotspots_declared = "hotspots" in document or "crop_checks" in document
        hotspots = document.get("hotspots", document.get("crop_checks", ()))
        dataset_digest = (
            _digest(document.get("dataset"))
            or _digest(document.get("dataset_fingerprint"))
            or _digest(document.get("content_fingerprint"))
        )
        evidence = document.get("evidence") if isinstance(document.get("evidence"), Mapping) else {}
        policy_id = str(document.get("policy_id")) if document.get("policy_id") else None
    else:
        metrics = document
        hotspots_declared = "hotspots" in document or "crop_checks" in document
        hotspots = document.get("hotspots", document.get("crop_checks", ()))
        dataset_digest = (
            _digest(document.get("dataset"))
            or _digest(document.get("dataset_fingerprint"))
            or _digest(document.get("content_fingerprint"))
        )
        evidence = document.get("metric_evidence") if isinstance(document.get("metric_evidence"), Mapping) else {}
        policy_id = str(document.get("policy_id")) if document.get("policy_id") else None

    if not isinstance(hotspots, Sequence) or isinstance(hotspots, (str, bytes)):
        hotspots = ()
        hotspots_declared = False
    extent, crs = _extent(document, metrics)
    return _Snapshot(
        metrics=metrics,
        schema=(root_schema or "legacy-ortho-stats/v0", root_version, qa_schema),
        strict=strict,
        dataset_digest=dataset_digest,
        extent=extent,
        crs=crs,
        hotspots=hotspots,
        hotspots_declared=hotspots_declared,
        run_id=str(document.get("run_id")) if document.get("run_id") else None,
        product_state=str(document.get("state")) if document.get("state") else None,
        evidence=evidence,
        policy_id=policy_id,
    )


def _required_metric_failures(label: str, snapshot: _Snapshot) -> list[str]:
    failures: list[str] = []
    metrics = snapshot.metrics
    for metric in QA_REQUIRED_METRICS:
        value = metrics.get(metric)
        if metric in {"color_mean_rgb", "color_std_rgb"}:
            valid = (
                isinstance(value, Sequence)
                and not isinstance(value, (str, bytes))
                and len(value) == 3
                and all(_finite(item) for item in value)
            )
        else:
            valid = _finite(value)
        if not valid:
            item = snapshot.evidence.get(metric) if isinstance(snapshot.evidence.get(metric), Mapping) else {}
            if metric in QA_OVERLAP_METRICS and str(item.get("status") or "").casefold() in {
                "not_observable", "not_applicable"
            }:
                continue
            failures.append(f"{label} missing required metric: {metric}")
    return failures


def _hotspot_match(baseline: Mapping[str, Any], candidates: Sequence[Any]) -> Mapping[str, Any] | None:
    identifier = baseline.get("id")
    if identifier is not None:
        return next(
            (candidate for candidate in candidates if isinstance(candidate, Mapping) and candidate.get("id") == identifier),
            None,
        )
    nx, ny = baseline.get("nx"), baseline.get("ny")
    if not _finite(nx) or not _finite(ny):
        return None
    return next(
        (
            candidate
            for candidate in candidates
            if isinstance(candidate, Mapping)
            and _finite(candidate.get("nx"))
            and _finite(candidate.get("ny"))
            and abs(float(candidate["nx"]) - float(nx)) < 0.02
            and abs(float(candidate["ny"]) - float(ny)) < 0.02
        ),
        None,
    )


def _compare_hotspots(baseline: _Snapshot, candidate: _Snapshot) -> list[str]:
    failures: list[str] = []
    if baseline.hotspots_declared and not candidate.hotspots_declared:
        failures.append("candidate missing required hotspots")
    for index, raw_baseline in enumerate(baseline.hotspots):
        if not isinstance(raw_baseline, Mapping):
            failures.append(f"baseline hotspot {index} is invalid")
            continue
        matched = _hotspot_match(raw_baseline, candidate.hotspots)
        label = raw_baseline.get("id") or f"({raw_baseline.get('nx')},{raw_baseline.get('ny')})"
        if matched is None:
            failures.append(f"candidate missing required hotspot {label}")
            continue
        compared = False
        for metric in ("seam_diff", "lapvar"):
            if metric not in raw_baseline:
                continue
            compared = True
            baseline_value, candidate_value = raw_baseline.get(metric), matched.get(metric)
            if not _finite(baseline_value):
                failures.append(f"baseline hotspot {label} has invalid {metric}")
                continue
            if not _finite(candidate_value):
                failures.append(f"candidate hotspot {label} missing required metric: {metric}")
                continue
            if metric == "seam_diff" and candidate_value > baseline_value * 1.10 + 3.0:
                failures.append(
                    f"hotspot {label} seam_diff {candidate_value} vs baseline {baseline_value}"
                )
            if metric == "lapvar" and candidate_value < baseline_value * 0.85:
                failures.append(
                    f"hotspot {label} sharpness {candidate_value} vs baseline {baseline_value}"
                )
        if not compared:
            failures.append(f"baseline hotspot {label} has no comparable QA metrics")
    return failures


def compare(baseline: dict, candidate: dict) -> list[str]:
    """Return every reason the candidate cannot replace the locked baseline."""

    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        return ["baseline and candidate must be JSON objects"]
    try:
        base = _snapshot(baseline)
        cand = _snapshot(candidate)
    except (TypeError, ValueError) as exc:
        return [f"invalid regression metadata: {exc}"]

    failures: list[str] = []
    if base.schema != cand.schema:
        failures.append(f"schema mismatch: candidate {cand.schema!r} vs baseline {base.schema!r}")
    if base.policy_id and cand.policy_id != base.policy_id:
        failures.append(f"QA policy mismatch: candidate {cand.policy_id!r} vs baseline {base.policy_id!r}")
    for label, snapshot in (("baseline", base), ("candidate", cand)):
        if snapshot.schema[0] == PRODUCT_CONTRACT_SCHEMA:
            if snapshot.schema[1] != PRODUCT_CONTRACT_VERSION or snapshot.schema[2] != QA_SCHEMA:
                failures.append(f"{label} has unsupported or missing product/QA schema version")
            if snapshot.run_id is None:
                failures.append(f"{label} product contract missing run_id")
            if snapshot.product_state != "accepted":
                failures.append(f"{label} product contract is not accepted: {snapshot.product_state!r}")

    # Schema-versioned documents are contract-bound.  Legacy documents do not
    # suddenly fail just because the old producer had no concept of these fields.
    if base.strict or cand.strict or base.dataset_digest is not None or cand.dataset_digest is not None:
        if base.dataset_digest is None:
            failures.append("baseline missing dataset content fingerprint")
        if cand.dataset_digest is None:
            failures.append("candidate missing dataset content fingerprint")
        if base.dataset_digest and cand.dataset_digest and base.dataset_digest != cand.dataset_digest:
            failures.append(
                f"dataset content mismatch: candidate {cand.dataset_digest} vs baseline {base.dataset_digest}"
            )

    failures.extend(_required_metric_failures("baseline", base))
    failures.extend(_required_metric_failures("candidate", cand))

    for metric in QA_OVERLAP_METRICS:
        baseline_value, candidate_value = base.metrics.get(metric), cand.metrics.get(metric)
        if _finite(baseline_value) and not _finite(candidate_value):
            failures.append(f"candidate cannot compare baseline-observed metric: {metric}")
            continue
        if not (_finite(baseline_value) and _finite(candidate_value)):
            continue
        base_item = base.evidence.get(metric) if isinstance(base.evidence.get(metric), Mapping) else {}
        cand_item = cand.evidence.get(metric) if isinstance(cand.evidence.get(metric), Mapping) else {}
        base_method = str(base_item.get("method") or "").strip()
        cand_method = str(cand_item.get("method") or "").strip()
        if base_method and cand_method and base_method != cand_method:
            failures.append(
                f"QA evidence method mismatch for {metric}: candidate {cand_method!r} vs baseline {base_method!r}"
            )

    if base.strict and not base.hotspots_declared:
        failures.append("baseline missing required hotspots collection")
    if cand.strict and not cand.hotspots_declared:
        failures.append("candidate missing required hotspots collection")

    for metric, direction, tolerance, kind in CHECKS:
        baseline_value, candidate_value = base.metrics.get(metric), cand.metrics.get(metric)
        if not _finite(baseline_value) or not _finite(candidate_value):
            continue  # Missing/invalid values already failed above.
        margin = tolerance * abs(baseline_value) if kind == "rel" else tolerance
        if metric == "local_displacement_p90_m":
            margin = max(margin, DISPLACEMENT_ABS_FLOOR_M)
        if direction == "min" and candidate_value < baseline_value - margin:
            failures.append(
                f"{metric}: {candidate_value} < baseline {baseline_value} - {margin:.4g}"
            )
        if direction == "max" and candidate_value > baseline_value + margin:
            failures.append(
                f"{metric}: {candidate_value} > baseline {baseline_value} + {margin:.4g}"
            )

    baseline_means, candidate_means = base.metrics.get("color_mean_rgb"), cand.metrics.get("color_mean_rgb")
    if (
        isinstance(baseline_means, Sequence)
        and isinstance(candidate_means, Sequence)
        and len(baseline_means) == len(candidate_means) == 3
        and all(_finite(value) for value in [*baseline_means, *candidate_means])
    ):
        for channel, (baseline_value, candidate_value) in enumerate(zip(baseline_means, candidate_means)):
            if abs(candidate_value - baseline_value) > COLOR_MEAN_TOL:
                failures.append(
                    f"color_mean band{channel}: {candidate_value} vs baseline {baseline_value} (tol {COLOR_MEAN_TOL})"
                )

    baseline_stds, candidate_stds = base.metrics.get("color_std_rgb"), cand.metrics.get("color_std_rgb")
    if (
        isinstance(baseline_stds, Sequence)
        and isinstance(candidate_stds, Sequence)
        and len(baseline_stds) == len(candidate_stds) == 3
        and all(_finite(value) for value in [*baseline_stds, *candidate_stds])
    ):
        for channel, (baseline_value, candidate_value) in enumerate(zip(baseline_stds, candidate_stds)):
            if baseline_value == 0:
                if candidate_value != 0:
                    failures.append(
                        f"color_std band{channel}: {candidate_value} vs zero baseline"
                    )
            elif abs(candidate_value - baseline_value) / abs(baseline_value) > COLOR_STD_TOL:
                failures.append(
                    f"color_std band{channel}: {candidate_value} vs baseline {baseline_value} (tol {COLOR_STD_TOL:.0%})"
                )

    failures.extend(_compare_hotspots(base, cand))

    if base.strict or cand.strict or base.extent is not None or cand.extent is not None:
        if base.extent is None:
            failures.append("baseline missing product extent")
        if cand.extent is None:
            failures.append("candidate missing product extent")
        if base.extent is not None and cand.extent is not None:
            try:
                extent_result = compare_extents(
                    base.extent,
                    cand.extent,
                    baseline_crs=base.crs,
                    candidate_crs=cand.crs,
                    min_baseline_coverage=EXTENT_BASELINE_COVERAGE_MIN,
                    min_area_ratio=EXTENT_AREA_RATIO_MIN,
                )
            except (TypeError, ValueError) as exc:
                failures.append(f"invalid product extent: {exc}")
            else:
                if not extent_result["crs_match"]:
                    failures.append("extent CRS mismatch")
                if extent_result["baseline_coverage"] < EXTENT_BASELINE_COVERAGE_MIN:
                    failures.append(
                        "extent regression: candidate covers "
                        f"{extent_result['baseline_coverage']:.2%} of baseline "
                        f"(minimum {EXTENT_BASELINE_COVERAGE_MIN:.2%})"
                    )
                if extent_result["area_ratio"] < EXTENT_AREA_RATIO_MIN:
                    failures.append(
                        "extent regression: candidate area is "
                        f"{extent_result['area_ratio']:.2%} of baseline "
                        f"(minimum {EXTENT_AREA_RATIO_MIN:.2%})"
                    )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    try:
        baseline = json.loads(Path(args.baseline).read_text())
        candidate = json.loads(Path(args.candidate).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ORTHO REGRESSION: ERROR ({exc})", file=sys.stderr)
        return 2
    failures = compare(baseline, candidate)
    if failures:
        print("ORTHO REGRESSION: FAIL")
        for failure in failures:
            print("  -", failure)
        return 1
    print("ORTHO REGRESSION: PASS (all required evidence present; no regression)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
