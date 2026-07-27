# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")
STYLES = (ROOT / "dronestrata" / "web" / "styles.css").read_text(encoding="utf-8")


def _section(start: str, end: str) -> str:
    return SCRIPT[SCRIPT.index(start) : SCRIPT.index(end)]


def test_failure_evidence_recursively_formats_structures_and_hides_process_tail() -> None:
    formatter = _section("function noisyFailureEvidenceKey", "function formatUnsupportedBounds")

    assert 'normalized === "output_tail"' in formatter
    assert 'normalized.endsWith("_output_tail")' in formatter
    assert ".map((item) => formatFailureEvidence(key, item, depth + 1))" in formatter
    assert 'for (const preferredKey of ["message", "summary", "detail", "label"])' in formatter
    assert "Object.entries(value)" in formatter
    assert 'normalizedKey.toLowerCase().includes("fraction")' in formatter
    assert "formatEvidencePercent(value)" in formatter
    assert "JSON.stringify(value)" not in formatter
    assert 'value.join(" x ")' not in formatter


def test_coverage_recovery_evidence_uses_decision_first_actual_payload_shape() -> None:
    selector = _section("function prioritizedFailureEvidenceEntries", "function completeMapCandidateExists")
    render = _section("function renderPipelineFailure", "function renderProduct")
    failure = {
        "code": "ortho.coverage_recovery_available",
        "category": "operator_action",
        "stage": "build_orthomosaic",
        "evidence": {
            "support_denominator": "registered_camera_footprint_union_cells",
            "footprint_union_cell_count": 2_382_926,
            "raw_support_fraction": 0.2583,
            "bounded_support_fraction": 0.811,
            "unsupported_within_footprint_cell_count": 450_973,
            "unsupported_within_footprint_fraction": 0.189,
            "unsupported_bbox_pixel": [84, 121, 1742, 1698],
            "unsupported_bbox_local_map_xy": [24.0, 31.5, 853.0, 820.0],
            "coverage_preflight": {
                "required_coverage_fraction": 0.85,
                "selected_fill_distance_m": 4.0,
                "selected_max_achievable_coverage_fraction": 0.811,
                "recovery_fill_distance_m": 6.0,
                "recovery_max_achievable_coverage_fraction": 0.903,
                "recommended_explicit_fill_distance_m": 6.0,
                "render_warranted": False,
            },
            "stage_result_path": "/runs/forest/ortho_debug/stage_result.json",
        },
        "actions": [{
            "code": "retry_with_dsm_fill_distance",
            "label": "Resume raster stages with 6 m DSM fill",
            "dsm_fill_distance_m": 6.0,
            "resume_mode": "resume_post_dense",
        }],
    }

    for key in (
        "required_coverage_fraction",
        "selected_fill_distance_m",
        "selected_max_achievable_coverage_fraction",
        "recovery_fill_distance_m",
        "recovery_max_achievable_coverage_fraction",
        "recommended_explicit_fill_distance_m",
    ):
        assert key in selector
    for key in (
        "raw_support_fraction",
        "bounded_support_fraction",
        "unsupported_within_footprint_cell_count",
        "unsupported_within_footprint_fraction",
        "unsupported_bbox_pixel",
        "unsupported_bbox_local_map_xy",
        "stage_result_path",
    ):
        assert key in selector
    assert selector.index('add("Current coverage ceiling"') < selector.index("Object.entries(source)")
    assert selector.index('add("Diagnostic recovery"') < selector.index("Object.entries(source)")
    assert selector.index('add("Recommended next attempt"') < selector.index("Object.entries(source)")
    assert selector.index('add("DSM support"') < selector.index("Object.entries(source)")
    assert selector.index('add("Unsupported area"') < selector.index("Object.entries(source)")
    assert selector.index('add("Unsupported bounds"') < selector.index("Object.entries(source)")
    assert "entries.slice(0, 8)" in selector
    assert "prioritizedFailureEvidenceEntries(" in render
    assert ".slice(0, 7)" not in render
    assert f'{failure["evidence"]["coverage_preflight"]["selected_max_achievable_coverage_fraction"]:.1%}' == "81.1%"
    assert f'{failure["evidence"]["coverage_preflight"]["required_coverage_fraction"]:.1%}' == "85.0%"
    assert f'{failure["evidence"]["coverage_preflight"]["recovery_max_achievable_coverage_fraction"]:.1%}' == "90.3%"
    assert "[object Object]" not in SCRIPT


def test_targeted_infill_is_last_resort_and_renders_a_numeric_estimate() -> None:
    helpers = _section("function targetedInfillPlanFor", "function completeMapCandidateExists")
    recovery = _section("function recoveryActionNotes", "function renderProduct")
    qa_recovery = _section("function qaFailureRecoveryDescription", "function renderQa")

    assert "source.targeted_infill_plan" in helpers
    assert "source.software_recovery" in helpers
    assert '["available", "in_progress"]' in helpers
    assert "measurement.targeted_infill_plan" in helpers
    assert "context.targeted_infill_plan" in helpers
    assert "additional photos" in helpers
    assert "min capture" in helpers
    assert "battery segment" in helpers
    assert "mapped gap" in helpers
    assert 'add("Targeted infill"' in helpers
    assert 'add("Flight decision"' in helpers
    assert "only after saved-depth repair and justified rebuild recovery are exhausted" in recovery
    assert "Targeted infill is available only after software recovery is exhausted" in qa_recovery


def test_coverage_recovery_operator_action_is_rendered_as_preflight_stop() -> None:
    preflight = _section("function rasterPreflightStopped", "function recoveryActionNotes")

    assert 'failure.code === "ortho.coverage_recovery_available"' in preflight
    assert "evidence.coverage_preflight || evidence.dsm_coverage_preflight" in preflight
    assert "coveragePreflight.render_warranted === false" in preflight
    assert "coverageDecisionStopped" in preflight


def test_raster_preflight_is_not_described_as_a_rejected_candidate() -> None:
    product = _section("function renderProduct", "function renderQa")

    assert '"Raster preflight stopped", "Map not rendered"' in product
    assert "before a complete map candidate existed" in product
    assert 'const normalized = preflightStopped ? "preflight_stopped"' in product
    assert "failureOwnsRecoveryActions" in product
    assert '$("retryButton").hidden = !resumable || failureOwnsRecoveryActions' in product
    assert '$("resumeButton").hidden = !checkpointResume || failureOwnsRecoveryActions' in product


def test_recovery_choices_disclose_reused_and_repeated_stages() -> None:
    recovery = _section("function recoveryActionNotes", "function renderProduct")

    assert "saved georeferenced camera solution and dense surface" in recovery
    assert "reruns dense-cloud filtering, DSM, orthomosaic, and QA" in recovery
    assert "unchanged inputs and settings can reproduce the same check" in recovery
    assert "reruns alignment, georeferencing, dense reconstruction, DSM, orthomosaic, and QA" in recovery
    assert "No quality or resource override is applied unless you explicitly choose it" in recovery
    assert 'action.description || action.message || action.label' not in recovery


def test_dsm_fill_recovery_is_confirmed_and_attempt_scoped() -> None:
    retry = _section("function dsmFillRetryAction", "function handleSeparateSurveyBuildError")

    assert 'item.code === "retry_with_dsm_fill_distance"' in retry
    assert 'String(action.resume_mode || "") !== "resume_post_dense"' in retry
    assert "fillDistance < 0.1 || fillDistance > 50" in retry
    assert "Photo matching, camera alignment, global georeferencing, and dense stereo reconstruction stay retained" in retry
    assert "dense-cloud crop/outlier filtering, DSM rasterization" in retry
    assert "Wider interpolation may reduce local surface fidelity" in retry
    assert "Final QA and any locked quality-baseline gates remain unchanged" in retry
    assert "applies only to this attempt; saved automatic and expert defaults stay unchanged" in retry
    assert 'retryRun(runId, "resume_post_dense", { dsm_fill_distance_m: fillDistance })' in retry
    assert "overrides: { ...state.overrides, ...attemptOnlyOverrides }" in retry
    assert "state.overrides =" not in retry
    assert "retryRun(runId, mode, attemptOnlyOverrides)" in retry


def test_dsm_fill_action_keeps_generic_recovery_choices_visible() -> None:
    index = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
    render = _section("function renderPipelineFailure", "function renderProduct")
    listeners = _section("function bindEvents", "bootstrap();")

    assert 'id="failureExpertButton"' in index
    assert 'id="failureRetryButton"' in index
    assert 'id="failureGenericResumeButton"' in index
    assert 'id="failureResumeButton"' in index
    assert 'const fillRetry = canResume ? dsmFillRetryAction(failure) : null' in render
    assert 'textContent = `Resume raster stages with ${fillLabel} m fill`' in render
    assert '$("failureGenericResumeButton").hidden = !canResume || !fillRetry' in render
    assert 'delete $("failureResumeButton").dataset.dsmFillDistance' in render
    assert 'retryRun($("failureGenericResumeButton").dataset.runId, "resume_post_dense")' in listeners
    assert 'button.dataset.recoveryAction === "retry_with_dsm_fill_distance"' in listeners


def test_mobile_build_status_cannot_widen_the_page() -> None:
    mobile = STYLES[STYLES.index("@media (max-width: 760px)") :]

    assert ".bandHeading {\n    display: grid;" in mobile
    assert "grid-template-columns: minmax(0, 1fr);" in mobile
    assert ".bandHeading > .buildControls" in mobile
    assert ".buildControls { min-width: 0; }" in mobile
    assert "overflow-wrap: anywhere;" in mobile
    assert ".topbar { position: relative;" in mobile
    assert ".diagnosticianSection { scroll-margin-block: 16px 70px; }" in mobile


def test_qa_exception_action_truthfully_starts_a_full_rebuild() -> None:
    qa = _section("function renderQa", "function mergeFailures")
    recovery = _section("function qaFailureRecoveryDescription", "function renderQa")
    dialog = _section("function openQaOverride", "async function submitQaOverride")
    submit = _section("async function submitQaOverride", "function openExportDialog")

    assert "No complete map candidate exists" in recovery
    assert "Rebuild with exception" in qa
    assert "This does not publish the stopped run" in dialog
    assert "alignment, georeferencing, dense reconstruction, DSM, orthomosaic, and QA all run again" in dialog
    assert "Record exception and rebuild" in dialog
    assert "await retryRun(run.run_id);" in submit


def test_rejected_qa_product_exposes_the_local_diagnostician() -> None:
    selector = _section("function diagnosticIssueFor", "function retryAllowedFor")
    product = _section("function renderProduct", "function renderQa")

    assert '["rejected", "invalid", "unreferenced"].includes(productStatus)' in selector
    assert "status.qa_failures || []" in selector
    assert "run.qa_failures || []" in selector
    assert 'schema: "dronestrata.diagnostic-issue/v1"' in selector
    assert "diagnosticIssueFor(productStatus, pipelineFailure, status, run, product)" in product
    assert "renderDiagnostician(status, run, diagnosticIssue)" in product
