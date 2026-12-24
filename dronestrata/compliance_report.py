# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-documenting compliance report generated from run evidence.

The report is assembled exclusively from recorded, hash-bound artifacts — the
product contract, QA stats, the observation evidence store, the fusion-policy
record, and the golden comparison.  It never recomputes a metric and never
softens a verdict: a rejected candidate produces a rejection report.  Every
cited artifact appears with its SHA-256 so the document can be verified
against the run it describes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


REPORT_SCHEMA = "dronestrata.compliance-report/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _fmt_fraction(value: Any) -> str:
    return f"{float(value):.2%}" if isinstance(value, (int, float)) else "—"


def _fmt(value: Any, spec: str = "") -> str:
    if value is None:
        return "—"
    if spec and isinstance(value, (int, float)):
        return format(value, spec)
    return str(value)


def collect_report_inputs(run_dir: Path) -> dict[str, Any]:
    """Gather every recorded artifact the report cites, with hashes."""

    qa_dir = run_dir / "QA"
    debug_dir = run_dir / "ortho_debug"
    inputs: dict[str, Any] = {"run_dir": str(run_dir), "artifacts": {}}

    def bind(key: str, path: Path, *, parse: bool = True) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        record: dict[str, Any] = {"path": str(path), "sha256": _sha256(path)}
        inputs["artifacts"][key] = record
        return _load_json(path) if parse else record

    inputs["contract"] = bind("product_contract", qa_dir / "product_contract.json")
    if (inputs["contract"] or {}).get("accuracy_plan_id"):
        from . import delivery_accuracy
        report = delivery_accuracy.read_current(run_dir, inputs["contract"])
        if report:
            inputs["accuracy"] = report
            inputs["artifacts"]["delivered_accuracy"] = {"path":delivery_accuracy.REPORT,
                                                        "sha256":delivery_accuracy.digest(delivery_accuracy.encoded(report))}
    inputs["stats"] = bind("qa_stats", debug_dir / "stats.json")
    inputs["evidence_store"] = bind("evidence_store", run_dir / "evidence" / "evidence_store.json")
    inputs["fusion_policy"] = bind("fusion_policy", debug_dir / "fusion_policy.json")
    inputs["recovery"] = bind("dense_surface_recovery", qa_dir / "dense_surface_recovery.json")
    inputs["infill_plan"] = bind("targeted_infill_plan", debug_dir / "targeted_infill_plan.json")
    inputs["source_manifest"] = bind("source_manifest", run_dir / "source_manifest.json")
    bind("evidence_map_png", debug_dir / "evidence_map_v0.png", parse=False)
    return inputs


def _section(title: str, body: str) -> str:
    return f"<section><h2>{html.escape(title)}</h2>{body}</section>"


def _kv_table(rows: list[tuple[str, str]]) -> str:
    cells = "".join(
        f"<tr><th>{html.escape(key)}</th><td>{html.escape(value)}</td></tr>" for key, value in rows
    )
    return f"<table>{cells}</table>"


def render_report_html(inputs: Mapping[str, Any], *, generated_at: str | None = None) -> str:
    contract = inputs.get("contract") or {}
    stats = inputs.get("stats") or {}
    state = str(contract.get("state") or "unknown")
    qa = contract.get("qa") or {}
    dataset = contract.get("dataset") or {}
    golden = contract.get("golden_baseline") or {}
    evidence = inputs.get("evidence_store") or {}
    policy = inputs.get("fusion_policy") or {}
    timestamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    tone = {
        "accepted": ("#1f7a33", "ACCEPTED"),
        "rejected": ("#a33327", "REJECTED — retained as evidence, not published"),
        "unreferenced": ("#8a6d1a", "UNREFERENCED — no georeferenced deliverable"),
        "invalid": ("#a33327", "INVALID — structural product failure"),
    }.get(state, ("#555555", state.upper()))
    overridden = [f for f in qa.get("failures") or [] if f.get("overridden")]
    banner_extra = " (with recorded operator overrides)" if overridden and state == "accepted" else ""

    parts: list[str] = []
    parts.append(
        f"<header><h1>Survey product compliance report</h1>"
        f"<div class='banner' style='background:{tone[0]}'>{html.escape(tone[1] + banner_extra)}</div>"
        f"<p class='meta'>Run {html.escape(str(contract.get('run_id') or inputs.get('run_dir') or ''))} · "
        f"generated {html.escape(timestamp)} · schema {REPORT_SCHEMA}</p></header>"
    )

    ortho_artifact = (contract.get("artifacts") or {}).get("ortho") or {}
    dsm_artifact = (contract.get("artifacts") or {}).get("dsm") or {}
    parts.append(_section("Product identity", _kv_table([
        ("Contract state", state),
        ("Engine", str(contract.get("engine") or "—")),
        ("Dataset digest", str(dataset.get("digest") or "—")),
        ("Orthomosaic SHA-256", str(ortho_artifact.get("content_sha256") or "—")),
        ("DSM SHA-256", str(dsm_artifact.get("content_sha256") or "—")),
        ("Georeference", str(ortho_artifact.get("georeference_status") or "—")),
    ])))

    metric_rows = [
        ("Direct DSM support", _fmt_fraction((stats.get("dsm_support_measurement") or {}).get(
            "raw_supported_cell_count_within_footprint_union", 0
        ) / max(1, (stats.get("dsm_support_measurement") or {}).get("footprint_union_cell_count") or 1)
            if stats.get("dsm_support_measurement") else None)),
        ("Bounded DSM support", _fmt_fraction(stats.get("dsm_bounded_support_fraction"))),
        ("Valid RGB within footprint", _fmt_fraction(stats.get("valid_rgb_fraction_within_expected_footprint"))),
        ("Local displacement p90", _fmt(stats.get("local_displacement_p90_m"), ".3f") + " m"),
        ("Coverage-penalized p90", _fmt(stats.get("local_displacement_coverage_penalized_p90_m"), ".3f") + " m"),
        ("Measurable displacement windows", _fmt(stats.get("local_displacement_samples")) + " / " + _fmt(stats.get("local_displacement_candidate_samples"))),
    ]
    failures = qa.get("failures") or []
    failure_rows = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(item.get("code"))),
            html.escape(str(item.get("message") or "")),
            "overridden by operator" if item.get("overridden") else ("overridable" if item.get("overrideable") else "structural"),
        )
        for item in failures
    )
    failure_table = (
        f"<table><tr><th>Code</th><th>Finding</th><th>Status</th></tr>{failure_rows}</table>"
        if failures else "<p>No QA failures recorded.</p>"
    )
    parts.append(_section("Quality acceptance", _kv_table(metric_rows) + failure_table))

    if golden:
        parts.append(_section("Golden baseline comparison", _kv_table([
            ("Gate status", str(golden.get("status") or "—")),
            ("Golden id", str(golden.get("golden_id") or "—")),
            ("Golden provenance", str(golden.get("provenance_status") or "—")),
            ("Candidate coverage of common domain", _fmt_fraction(golden.get("candidate_valid_fraction_within_common_expected_domain"))),
            ("Missing vs golden domain", _fmt_fraction(golden.get("candidate_missing_fraction"))),
        ])))

    summary = (evidence or {}).get("summary") or {}
    if summary:
        histogram = summary.get("reason_histogram") or {}
        rows = "".join(
            f"<tr><td>{html.escape(name)}</td><td>{count}</td></tr>"
            for name, count in sorted(histogram.items(), key=lambda item: -item[1])
            if count
        )
        body = _kv_table([
            ("Expected cells", _fmt(summary.get("expected_cell_count"))),
            ("Deficit cells", _fmt(summary.get("deficit_cell_count"))),
            ("Deficit cells with coded reason", _fmt(summary.get("deficit_with_reason_count"))),
        ]) + f"<table><tr><th>Reason</th><th>Cells</th></tr>{rows}</table>"
        png = (inputs.get("artifacts") or {}).get("evidence_map_png")
        if png:
            image = base64.b64encode(Path(png["path"]).read_bytes()).decode("ascii")
            body += (
                "<figure><img alt='Survey evidence map' src='data:image/png;base64,"
                + image
                + "'/><figcaption>Green: supported · amber: qualified fill · blue: software path · red: needs new photos</figcaption></figure>"
            )
        parts.append(_section("Observation evidence", body))

    if policy:
        policy_summary = policy.get("summary") or {}
        parts.append(_section("Surface method provenance", _kv_table([
            ("Fusion policy", str(policy.get("policy_version") or "—")),
            ("Strict geometric cells", _fmt(policy_summary.get("geometric_cell_count"))),
            ("Photometric recovery cells", _fmt(policy_summary.get("photometric_cell_count"))),
            ("Feather cells", _fmt(policy_summary.get("feather_cell_count"))),
            ("Method raster", str((inputs.get("artifacts") or {}).get("fusion_policy", {}).get("path", "—"))),
        ])))

    infill = inputs.get("infill_plan") or {}
    if infill.get("status") == "plan_required":
        estimate = infill.get("estimate") or {}
        parts.append(_section("Outstanding field acquisition", _kv_table([
            ("Plan type", str(infill.get("plan_type") or infill.get("schema") or "—")),
            ("Estimated additional photos", _fmt(estimate.get("additional_photos"))),
            ("Estimated capture minutes", _fmt(estimate.get("capture_time_min"), ".1f")),
            ("Battery segments", _fmt(estimate.get("battery_segments"))),
        ]) + "<p>The plan is advisory evidence only; the pilot verifies airspace, terrain, obstacles, weather, and battery before any flight.</p>"))

    measured = inputs.get("accuracy")
    if measured:
        parts.append(_section("Delivered-map accuracy", _kv_table(
            [("Engineering assessment", str(measured["state"])), ("Survey SHA-256", measured["survey_sha256"])]
            + [(k.upper() if k=="dsm" else k.title(),str(measured[k]["state"]))
               for k in ("camera","ortho","dsm","coverage","seams")]
        )))
    else:
        parts.append(_section("Accuracy statement", "<p>Independent survey accuracy has not been measured for this delivery. "
                              "The report records camera-reference residuals and relative confidence separately.</p>"))

    artifact_rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td class='mono'>{html.escape(record['sha256'])}</td></tr>"
        for key, record in sorted((inputs.get("artifacts") or {}).items())
    )
    parts.append(_section("Evidence bindings", (
        f"<table><tr><th>Artifact</th><th>SHA-256</th></tr>{artifact_rows}</table>"
    )))

    style = (
        "body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:960px;padding:0 1rem;color:#1a1a1a}"
        "h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2rem;border-bottom:1px solid #ccc;padding-bottom:.3rem}"
        ".banner{color:#fff;padding:.6rem 1rem;border-radius:8px;font-weight:600;display:inline-block}"
        ".meta{color:#666;font-size:.85rem}"
        "table{border-collapse:collapse;margin:.6rem 0;width:100%}"
        "th,td{border:1px solid #ddd;padding:.35rem .6rem;text-align:left;font-size:.9rem}"
        "th{background:#f5f5f5;width:34%}.mono{font-family:monospace;font-size:.75rem;word-break:break-all}"
        "figure{margin:1rem 0}img{max-width:100%;border:1px solid #ccc;border-radius:8px}"
        "figcaption{color:#666;font-size:.85rem}"
        "@media print{.banner{-webkit-print-color-adjust:exact}}"
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>DroneStrata compliance report</title><style>{style}</style></head>"
        f"<body>{''.join(parts)}</body></html>"
    )


def generate_compliance_report(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    run_dir = Path(run_dir).expanduser().resolve(strict=True)
    inputs = collect_report_inputs(run_dir)
    document = render_report_html(inputs)
    destination = (
        Path(output_path).expanduser() if output_path
        else run_dir / "QA" / "compliance_report.html"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(document, encoding="utf-8")
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    digest_path = destination.with_suffix(destination.suffix + ".sha256")
    digest_path.write_text(_sha256(destination) + "\n", encoding="utf-8")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    destination = generate_compliance_report(args.run_dir, args.output)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
