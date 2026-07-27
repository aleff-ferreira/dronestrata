# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "dronestrata" / "web"


def _sources() -> tuple[str, str, str]:
    return (
        (WEB / "index.html").read_text(encoding="utf-8"),
        (WEB / "app.js").read_text(encoding="utf-8"),
        (WEB / "styles.css").read_text(encoding="utf-8"),
    )


def test_build_progress_separates_overall_stage_elapsed_and_eta_evidence() -> None:
    index, script, _ = _sources()

    for element_id in (
        "buildProgressTrack",
        "stageProgressTrack",
        "stageProgressLabel",
        "stageProgressValue",
        "progressElapsed",
        "progressConfidence",
    ):
        assert f'id="{element_id}"' in index
    assert "Overall workflow" in index
    assert "Time remaining unavailable" in index
    assert "function stageEvidence(progress, status)" in script
    assert 'progress.stage_determinate === true' in script
    assert 'stageFill.className = `progressFill${status.running ? " indeterminate" : ""}`' in script
    assert 'stageTrack.removeAttribute("aria-valuenow")' in script


def test_legacy_fictional_percent_and_eta_are_withheld() -> None:
    _, script, _ = _sources()

    progress = script[script.index("function renderProgress(status)"):script.index("function engineEvidenceSignature")]
    assert 'progress.schema === "dronestrata.build-progress/v2"' in progress
    assert 'status.running ? "In progress"' in progress
    assert 'status.running ? "Time remaining unavailable"' in progress
    assert '"Legacy estimate withheld"' in script
    pending = script[script.index("function renderPendingBuildStart()"):script.index("async function recoverActiveBuildAfterStartError")]
    assert "percent: 0" in pending
    assert "percent: 2" not in pending
    assert "overall_determinate: false" in pending


def test_legacy_dense_count_uses_registered_views_when_the_live_engine_exposes_them() -> None:
    _, script, _ = _sources()

    helper = script[script.index("function legacyDenseTotal"):script.index("function stageEvidence")]
    assert r"Processing view\s+\d+\s*\/\s*(\d+)" in helper
    assert r"geom_consistency:\s*1\b" in helper
    evidence = script[script.index("function stageEvidence"):script.index("function progressEnvelope")]
    assert "total = legacyDenseTotal(status, progress, depthMaps, imageCount)" in evidence


def test_same_job_overall_progress_and_stage_milestones_never_regress() -> None:
    _, script, _ = _sources()

    envelope = script[script.index("function progressEnvelope"):script.index("function progressElapsedSeconds")]
    assert "Math.max(previous.percent, eligiblePercent)" in envelope
    assert "Math.max(previous.stageIndex, currentIndex)" in envelope
    stage_track = script[script.index("function renderStageTrack"):script.index("function renderEvents")]
    assert "Math.max(currentIndex, achievedIndex)" in stage_track
    assert "index < activeIndex" in stage_track


def test_opaque_stage_keeps_the_achieved_overall_lower_bound_visible() -> None:
    _, script, _ = _sources()

    progress = script[script.index("function renderProgress(status)"):script.index("  $(\"progressEta\")")]
    assert 'status.running && trustedModel && percent > 0 ? `At least ${percentLabel}`' in progress
    assert '$("progressFill").className = "progressFill"' in progress
    assert '$("progressFill").style.width = `${percent}%`' in progress
    assert '$("progressFill").style.width = overallDeterminate ? `${percent}%` : "35%"' not in progress
    assert 'At least ${percentLabel} complete; current stage progress is being measured' in progress
    assert '$("buildProgressTrack").removeAttribute("aria-valuenow")' in progress


def test_v2_stage_fill_uses_composite_percent_while_label_keeps_unit_counts() -> None:
    _, script, _ = _sources()

    evidence = script[script.index("function stageEvidence(progress, status)"):script.index("function progressEnvelope")]
    assert 'let stagePercent = Number(progress.stage_percent)' in evidence
    assert 'trustedModel ? Number.isFinite(stagePercent) : hasCounts' in evidence
    assert 'trustedModel ? stagePercent : completed / total * 100' in evidence

    progress = script[script.index("function renderProgress(status)"):script.index("function engineEvidenceSignature")]
    assert "const stagePercent = evidence.percent" in progress
    assert "evidence.completed / evidence.total" not in progress
    assert 'evidence.hasCounts ? `${Math.min(evidence.completed, evidence.total).toLocaleString()} of ${evidence.total.toLocaleString()} ${evidence.unit}`' in progress
    assert 'stageFill.style.width = `${stagePercent}%`' in progress


def test_sse_and_poll_reject_older_status_revisions() -> None:
    _, script, _ = _sources()

    adoption = script[script.index("function mapSnapshotOrder"):script.index("function recordMapTransport")]
    assert "incoming.revision < previous.revision" in adoption
    assert "incoming.observedAt < previous.observedAt" in adoption
    assert "incoming.elapsed < previous.elapsed" in adoption
    assert "liveJobId === selectedJobId && jobId !== selectedJobId" in adoption
    poll = script[script.index("async function refreshMapStatus"):script.index("function productStateMessage")]
    assert poll.index("if (!adoptMapSnapshot(status)) return") < poll.index("renderMapStatus(status)")
    assert poll.index("renderMapStatus(status)") < poll.index("await refreshDurableState")
    stream = script[script.index("function startEventStream"):script.index("async function refreshBaselineStatus")]
    assert "if (adoptMapSnapshot(snapshot.map)) renderMapStatus(snapshot.map)" in stream
    refresh = script[script.index("async function refreshEverything"):script.index("function bindEvents")]
    assert "adoptMapSnapshot(sanitizeMapForProject(map, state.runs))" in refresh


def test_build_control_responses_use_the_same_ordered_snapshot_path() -> None:
    _, script, _ = _sources()

    for start, end, expected in (
        ("async function recoverActiveBuildAfterStartError", "async function startBuild", "adoptMapSnapshot(status)"),
        ("async function startBuild", "async function stopBuild", "adoptMapSnapshot(startedStatus)"),
        ("async function stopBuild", "async function retryRun", "adoptMapSnapshot(stoppedStatus)"),
        ("async function retryRun", "function handleSeparateSurveyBuildError", "adoptMapSnapshot(restartedStatus)"),
    ):
        section = script[script.index(start):script.index(end)]
        assert expected in section


def test_optional_checkpoint_cache_and_current_item_metadata_use_existing_counter_strip() -> None:
    _, script, _ = _sources()

    metadata = script[script.index("function progressMetadataValue"):script.index("function renderProgress")]
    progress = script[script.index("function renderProgress(status)"):script.index("function engineEvidenceSignature")]
    signature = script[script.index("function engineEvidenceSignature"):script.index("function observeEngineEvidence")]

    assert "progress.current_item" in metadata
    assert '[["checkpoint", "Saved surface"], ["cache", "Cache"]]' in metadata
    assert "completed_bytes" in metadata
    assert "completed_units" in metadata
    assert "artifact_count" in metadata
    assert "progressMetadataEntries(progress)" in progress
    assert '$("liveCounters").innerHTML' in progress
    assert "current_item: progress.current_item || null" in signature
    assert "checkpoint: progress.checkpoint || null" in signature
    assert "cache: progress.cache || null" in signature
    assert "stage_timings_seconds: progress.stage_timings_seconds || null" in signature


def test_progress_layout_remains_readable_on_narrow_screens() -> None:
    _, _, styles = _sources()

    assert ".stageProgressHeader," in styles
    assert ".progressMeta" in styles
    assert "flex-direction: column" in styles
    assert "overflow-wrap: anywhere" in styles
