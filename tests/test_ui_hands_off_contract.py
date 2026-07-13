from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "dronesuit" / "web"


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
    assert "dronesuit_native_demo" not in script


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


def test_ui_does_not_claim_checkpoint_resume_or_raw_build_readiness() -> None:
    index, script = _sources()

    assert "Retry build" in index
    assert "Resume build" not in index + script
    assert "DNG requires conversion" in index
    assert "raw_conversion_required" in script


def test_ui_requires_three_usable_photos_and_surfaces_structural_dng_blocker() -> None:
    index, script = _sources()

    assert "image_count || 0) >= 3" in script
    assert "This is a structural input blocker and cannot be overridden" in script
    assert 'id="chooseConvertedButton"' in index
    assert "inspectionBlockers().length" in script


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

    assert "No complete product exists yet" in script
    assert "Review candidate promotion" in script
    assert "Promote retained candidate" in script
    assert 'api("/api/map/resume"' in script
    assert 'api("/api/map/accept-override"' in script


def test_quality_baseline_state_is_bound_to_the_selected_run() -> None:
    _, script = _sources()

    assert "baselineByRun: new Map()" in script
    assert "baselinePending: new Set()" in script
    assert "state.baselineByRun.has(run.run_id)" in script
    assert 'run_id: run.run_id' in script


def test_explicit_overrides_preserve_other_acknowledgements() -> None:
    _, script = _sources()

    assert "preservedAcknowledgements" in script
    assert 'code: risky ? "expert_risk_override" : "expert_recommendation_override"' in script
    assert "state.acknowledgements = acknowledgements" in script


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
    assert 'type: "dronesuit:planner-visibility", visible' in script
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
