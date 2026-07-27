# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "dronestrata" / "web"


def _sources() -> tuple[str, str]:
    return (
        (WEB / "index.html").read_text(encoding="utf-8"),
        (WEB / "app.js").read_text(encoding="utf-8"),
    )


def test_ui_bootstraps_durable_local_session_and_project() -> None:
    _, script = _sources()

    assert '"/api/session"' in script
    assert 'api("/api/projects/current")' in script
    assert 'api("/api/runs/history")' in script
    assert 'api("/api/map/status")' in script
    assert 'new EventSource("/api/events")' in script


def test_first_run_photo_workspace_uses_a_real_orthomosaic_visual() -> None:
    index, _ = _sources()
    styles = (WEB / "styles.css").read_text(encoding="utf-8")
    preview = WEB / "media" / "orthomosaic-canopy.png"

    assert index.index('id="mapView"') < index.index('class="dropPreview"')
    assert 'src="/media/orthomosaic-canopy.png"' in index
    assert 'alt=""' in index
    assert 'aria-hidden="true"' in index
    assert 'aria-describedby="photoFormatHint"' in index
    assert all(f'id="{control}"' in index for control in ["datasetDrop", "browsePhotosButton", "uploadFolderButton", "uploadFilesButton"])
    assert ".dropPreview" in styles
    assert "object-fit: cover" in styles
    assert preview.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_dashboard_uses_the_packaged_brand_mark_on_desktop_and_mobile() -> None:
    index, _ = _sources()
    styles = (WEB / "styles.css").read_text(encoding="utf-8")
    icon = WEB / "media" / "dronestrata_icon.png"

    assert index.count('src="/media/dronestrata_icon.png"') == 2
    assert 'rel="icon" type="image/png" href="/media/dronestrata_icon.png"' in index
    assert 'class="mobileBrandMark"' in index
    assert ".mobileBrandMark { display: block; }" in styles
    assert "--brand-cyan:" in styles
    assert "--brand-pink:" in styles
    assert icon.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_photo_drop_target_obeys_the_busy_mutation_lock() -> None:
    _, script = _sources()

    assert "function photoInputLocked()" in script
    assert 'if (!photoInputLocked()) uploadPhotos(event.dataTransfer.files)' in script
    assert 'if (!photoInputLocked()) $("photoFilesUpload").click()' in script


def test_automatic_build_sends_only_explicit_overrides() -> None:
    _, script = _sources()

    assert "config: { ...state.overrides }" in script
    assert "state.overrides = { ...state.overrides, qa_overrides: qaOverrides }" in script
    assert "mapConfig()" not in script
    assert "sampleFlightPayload" not in script
    assert "dronestrata_native_demo" not in script


def test_resource_recommendation_prefills_a_real_resolution_override() -> None:
    index, script = _sources()

    assert 'data-enable-override="ortho_resolution_m"' in index
    assert 'data-override-control="ortho_resolution_m"' in index
    assert "evidence.recommended_resolution_m" in script
    assert "{ ortho_resolution_m: recommended }" in script


def test_quality_and_storage_overrides_are_acknowledged() -> None:
    _, script = _sources()

    assert 'code: "low_disk_space"' in script
    assert 'decision: "accepted-risk"' in script
    assert 'code: "qa_override_retry"' in script
    assert "response.published" in script
    assert "response.remaining_failures" in script


def test_outputs_use_artifact_capabilities_and_rejected_export_is_opt_in() -> None:
    _, script = _sources()

    assert "/api/map/artifact?id=" in script
    assert "/api/map/artifact?path=" not in script
    assert '$("includeRejectedDebug").checked = false' in script
    assert "include_rejected_debug: $(\"includeRejectedDebug\").checked" in script


def test_ui_offers_resume_only_for_verified_post_dense_checkpoints() -> None:
    index, script = _sources()

    assert "Rebuild from photos" in index
    assert "Resume from saved surface" in index
    assert 'support.supported === true && support.mode === "resume_post_dense"' in script
    assert 'mode = "retry_new_run"' in script
    assert 'retryRun($("resumeButton").dataset.runId, "resume_post_dense")' in script
    assert "DNG requires conversion" in index
    assert "raw_conversion_required" in script


def test_ui_requires_three_usable_photos_and_surfaces_structural_dng_blocker() -> None:
    index, script = _sources()

    assert "image_count || 0) >= 3" in script
    assert "This is a structural input blocker and cannot be overridden" in script
    assert 'id="chooseConvertedButton"' in index
    assert "inspectionBlockers().length" in script


def test_restored_photo_folder_is_not_presented_as_unselected_before_inspection() -> None:
    _, script = _sources()

    assert 'const selectedPath = $("photosDir").value.trim()' in script
    assert '$("datasetLead").textContent = selectedPath || "No folder selected"' in script
    assert 'selectedPath ? "Not inspected" : "Not selected"' in script
    durable_refresh = script[script.index("async function refreshDurableState"):script.index("function startEventStream")]
    event_snapshot = script[script.index('source.addEventListener("snapshot"'):script.index("async function refreshBaselineStatus")]
    assert durable_refresh.index("hydrateProject(projectResponse.project)") < durable_refresh.index("renderDataset()")
    assert event_snapshot.index("hydrateProject(snapshot.project)") < event_snapshot.index("renderDataset()") < event_snapshot.index("if (snapshot.map)")
    assert "renderBuildAvailability()" in durable_refresh
    assert event_snapshot.rindex("renderBuildAvailability()") > event_snapshot.index("if (snapshot.map)")


def test_bootstrap_renders_hydrated_project_while_plan_evidence_refreshes() -> None:
    _, script = _sources()

    bootstrap = script[script.index("async function bootstrap()"):script.index("function hydrateProject")]
    initial_render = bootstrap.index("renderAll()")
    busy_start = bootstrap.index('setBusy("project", true)')
    plan_refresh = bootstrap.index("await refreshPlanEvidence({ bootstrap: true })")
    finally_block = bootstrap.index("} finally {")
    busy_clear = bootstrap.index('setBusy("project", false)')
    final_render = bootstrap.index("renderAll()", initial_render + 1)
    stream_start = bootstrap.index("startEventStream()")

    assert initial_render < busy_start < plan_refresh < finally_block < busy_clear < final_render < stream_start
    assert "The hydrated project remains usable" in bootstrap


def test_storage_override_is_bound_to_the_exact_preflight_evidence() -> None:
    index, script = _sources()

    assert 'id="approvalExactInput"' in index
    assert "BUILD WITH ${formatBytes(report.free_bytes).toUpperCase()} FREE" in script
    assert "storage_signature: storageSignature(report)" in script
    assert 'code !== "low_disk_space" || item.storage_signature === storageSignature()' in script


def test_dependency_gate_uses_selected_engine_readiness_and_persisted_install_job() -> None:
    index, script = _sources()

    assert "dependencies.engine_readiness" in script
    assert "engineReadiness.usable" in script
    assert "active_install" in script
    assert "/api/dependencies/install-status?id=" in script
    assert 'id="dependencyActivity"' in index
    assert 'id="cancelDependencyInstall"' in index
    assert 'api("/api/dependencies/cancel", { job_id: job.job_id })' in script
    assert '"cancelling", "cancel_requested"' in script
    assert 'response.install_status' in script
    assert 'String((job.progress || {}).stage || "").toLowerCase() === "cancelling"' in script


def test_recovery_distinguishes_retry_from_candidate_promotion() -> None:
    _, script = _sources()

    assert "No complete map candidate exists" in script
    assert "it does not publish this stopped run" in script
    assert "Review candidate promotion" in script
    assert "Promote retained candidate" in script
    assert 'api("/api/map/resume"' in script
    assert 'api("/api/map/accept-override"' in script


def test_quality_ui_keeps_map_surface_and_mask_semantics_separate() -> None:
    _, script = _sources()

    for label in [
        "Valid map inside survey",
        "Missing inside survey",
        "Sparse-validity area",
        "Largest interior gap",
        "Direct surface support",
        "Direct + bounded surface",
    ]:
        assert label in script

    assert 'key === "internal_nodata_fraction"' in script
    assert 'key === "low_valid_density_fraction"' in script
    assert 'key === "dsm_bounded_support_fraction"' in script
    assert 'key === "largest_internal_hole_area_m2"' in script
    assert "orderedKeys.map((key)" in script
    assert 'key === "coverage_of_canvas"' not in script[script.index("function qaMetricTone"):script.index("function setBadge")]


def test_published_preview_is_hash_verified_and_pixel_contract_bound() -> None:
    _, script = _sources()
    styles = (WEB / "styles.css").read_text(encoding="utf-8")

    assert "dronestrata.preview-render-contract/v1" in script
    assert "previewRenderContract.preview_content_sha256 === expectedDigest" in script
    assert 'window.crypto.subtle.digest("SHA-256", bytes)' in script
    assert "async function verifyDecodedPreview(image, renderContract)" in script
    assert "export { verifyDecodedPreview };" in script
    assert "image.naturalWidth !== dimensions[0]" in script
    assert "context.getImageData(0, 0, canvas.width, canvas.height).data" in script
    assert "actualPixelDigest !== expectedPixelDigest" in script
    assert 'cache: "no-store"' in script
    assert "Preview integrity failed" in script
    assert "previewBlobUrls: new Map()" in script
    assert "background-image: conic-gradient" in styles
    assert "inset: 0;" in styles[styles.index(".plannerDialog {"):]


def test_legacy_georeference_failure_explains_visual_registration() -> None:
    _, script = _sources()

    assert "function userFacingRunMessage(message)" in script
    assert 'raw.includes("[insufficient_3d_controls]")' in script
    assert "Your source photos may already have complete GPS" in script
    assert "COLMAP visually registered ${threshold} GPS-tagged photos" in script
    assert "This is a photo-matching issue, not proof of missing GPS" in script
    assert 'userFacingRunMessage(display.message)' in script
    assert 'userFacingRunMessage(status.message || run.message)' in script
    assert 'userFacingRunMessage(run.message) || humanize(status)' in script


def test_memory_safety_stop_is_distinct_actionable_and_operator_controlled() -> None:
    _, script = _sources()

    assert '"memory_safety_stopped"' in script
    assert '"Build stopped safely"' in script
    assert "Free memory and Retry" in script
    assert "change the engine or settings in Expert controls" in script
    assert "DroneStrata will not choose for you" in script
    assert "memory_safety: durable.memory_safety || status.memory_safety" in script
    assert "memory_safety: run.memory_safety || null" in script


def test_resource_preflight_has_durable_action_ui_and_no_qa_override_path() -> None:
    index, script = _sources()
    styles = (WEB / "styles.css").read_text(encoding="utf-8")

    assert 'id="pipelineFailure"' in index
    assert 'id="failureExpertButton"' in index
    assert 'id="failureRetryButton"' in index
    assert "function isResourceFailure(failure)" in script
    assert '.filter((failure) => !isResourceFailure(failure))' in script
    assert 'status === "action_required"' in script
    assert "failure: durable.failure || status.failure" in script
    assert "failure: run.failure || null" in script
    assert ".failureResolution" in styles
    assert 'schema: "dronestrata.pipeline-failure/v1"' in script
    assert 'terminalStatus === "memory_safety_stopped"' in script
    assert 'code: memorySafety.code || "memory_safety_stop"' in script
    assert "function retryAllowedFor(status, run, product)" in script
    assert "&& retryAllowedFor(status, run, product)" in script
    assert "&& retryAllowedFor(run, run, run.product || {})" in script
    assert "if (selected && !retryAllowedFor(selected, selected, selected.product || {}))" in script


def test_quality_baseline_state_is_bound_to_the_selected_run() -> None:
    _, script = _sources()

    assert "baselineByRun: new Map()" in script
    assert "baselinePending: new Set()" in script
    assert "state.baselineByRun.has(run.run_id)" in script
    assert 'run_id: run.run_id' in script


def test_explicit_overrides_preserve_other_acknowledgements() -> None:
    _, script = _sources()

    assert "preservedAcknowledgements" in script
    assert 'const acknowledgements = risky ?' in script
    assert 'code: "expert_risk_override"' in script
    assert 'if (risky && (!$("expertRiskCheck").checked || reason.length < 8))' in script
    assert '$("expertRisk").hidden = !risky' in script
    assert "state.acknowledgements = acknowledgements" in script


def test_preflight_controls_explain_real_blocking_work_without_polling_flicker() -> None:
    index, script = _sources()

    assert 'id="preflightActionState"' in index
    assert 'id="preflightActionElapsed"' in index
    assert 'aria-live="polite" aria-atomic="true"' in index
    assert 'function activePreflightBusyKey()' in script
    assert 'const blockingKeys = ["start", "retry", "upload", "inspect", "dependencyCancel", "dependency", "project"]' in script
    assert 'function renderPendingBuildStart()' in script
    assert 'function recoverActiveBuildAfterStartError(error)' in script
    assert '$("preflightBand").setAttribute("aria-busy", busy ? "true" : "false")' in script


def test_about_dialog_surfaces_the_agpl_source_offer_from_project_status() -> None:
    index, script = _sources()

    assert 'id="aboutButton"' in index
    assert 'id="aboutDialog"' in index
    assert 'href="https://github.com/aleff-ferreira/dronestrata"' in index
    assert 'href="/assets/THIRD-PARTY-NOTICES.txt"' in index
    assert 'aria-label="Close about dialog"' in index
    assert "GNU AGPL-3.0-or-later" in index
    assert 'status.license || "AGPL-3.0-or-later"' in script
    assert 'sourceUrl.startsWith("https://")' in script
    assert '$("aboutButton").addEventListener("click", openAboutDialog)' in script


def test_dialog_close_controls_cannot_submit_mutating_forms() -> None:
    index, script = _sources()

    assert 'closeDialog" value="cancel"' not in index
    assert index.count('class="iconButton closeDialog" type="button"') >= 6
    assert index.count('type="button" class="secondaryButton closeDialog">Cancel') == 3
    assert '$$(".closeDialog").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close("cancel")))' in script


def test_live_run_blocks_dataset_and_project_mutation_even_while_reviewing_history() -> None:
    _, script = _sources()

    assert "liveMap: null" in script
    assert "isBuildRunning()" in script
    assert "Stop the current build before choosing or inspecting another photo set" in script
    assert "Stop the current build first" in script


def test_exact_mission_validation_and_capture_choice_are_visible() -> None:
    index, script = _sources()

    assert "validation_ok" in script
    assert '"Needs review"' in script
    assert 'id="compareActiveMission"' in index
    assert "activeMissionIsValid()" in script
    assert "Check coverage again to apply this retake-height decision before export" in script


def test_embedded_flight_designer_can_use_device_location() -> None:
    index, script = _sources()

    assert 'id="plannerFrame"' in index
    assert 'allow="geolocation"' in index
    assert 'type: "dronestrata:planner-visibility", visible' in script
    assert "notifyPlannerVisibility(false)" in script


def test_progress_and_dialog_controls_expose_accessible_state() -> None:
    index, script = _sources()

    assert 'role="progressbar"' in index
    assert 'aria-current="step"' in script
    assert 'dialog.returnValue = "cancel"' in script
    assert '["ArrowDown", "ArrowUp", "Home", "End"]' in script


def test_saved_projects_can_be_reopened_without_losing_current_project_context() -> None:
    index, script = _sources()

    assert 'id="recentProjectsList"' in index
    assert 'api("/api/projects")' in script
    assert 'action: "open", project_id: projectId' in script
    assert "sanitizeMapForProject" in script
    assert "openProjectButton" in script


def test_separate_surveys_require_a_signature_bound_full_set_decision() -> None:
    index, script = _sources()

    assert 'id="combineSurveysButton"' in index
    assert 'requiredPhrase: "USE FULL PHOTO SET"' in script
    assert 'code: "combine_separate_surveys"' in script
    assert "segment_signature: signature" in script
    assert 'error_code !== "separate_surveys_review"' in script


def test_non_buildable_survey_candidates_remain_visible_but_disabled() -> None:
    _, script = _sources()

    assert "choice.buildable !== false && count >= 3" in script
    assert 'choice.blocker || "At least three overlapping photos' in script
    assert "Not enough overlap" in script
    assert "[data-subset-first]:not(:disabled)" in script


def test_ground_control_override_cannot_create_an_incomplete_engine_plan() -> None:
    index, script = _sources()

    assert 'data-enable-override="gcp_def"' in index
    assert 'data-enable-override="gcp_meas"' in index
    assert 'effective.georef_mode === "gcp" && effective.engine !== "micmac"' in script
    assert "Ground-control files required" in script


def test_nonblocking_qa_evidence_warnings_are_not_presented_as_overrides() -> None:
    _, script = _sources()

    assert "qa.warnings" in script
    assert "Nonblocking evidence limitation. No operator override is required." in script
    assert "evidenceWarning" in script


def test_product_delivery_surfaces_crs_ground_resolution_and_raster_dimensions() -> None:
    _, script = _sources()

    assert 'metricCard("Coordinate system", `EPSG:${crs.epsg}`' in script
    assert 'metricCard("Ground pixel"' in script
    assert 'metricCard("Map dimensions"' in script


def test_orientation_recovery_stages_remain_visible_in_the_main_progress_track() -> None:
    _, script = _sources()

    assert 'refine_alignment: "solve_cameras"' in script
    assert 'merge_alignment: "solve_cameras"' in script
    assert 'calibrate_camera: "solve_cameras"' in script


def test_large_browser_upload_can_be_cancelled_without_becoming_a_failed_dataset() -> None:
    index, script = _sources()

    assert 'id="cancelPhotoActivity"' in index
    assert "state.uploadRequest.abort()" in script
    assert 'error.message === "Upload cancelled"' in script


def test_dji_apply_is_bound_to_an_unexpired_exact_preview_plan() -> None:
    _, script = _sources()

    assert "response.plan_id" in script
    assert "response.mission_sha256 !== reference.sha256" in script
    assert "djiPreviewExpired" in script
    assert "plan_id: state.djiPreview.plan_id" in script
    assert "rollback_supported === true" in script
    assert "state.djiRollback.waypointRoot" in script
    assert 'requiredPhrase: "LOAD DEMO COORDINATES"' in script
    assert 'mission_sha256: reference.sha256' in script
