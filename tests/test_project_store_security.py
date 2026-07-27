# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import os
from pathlib import Path

from dronestrata import app_server
from dronestrata.local_security import ServerSecurity
from dronestrata.project_store import ProjectStore
from dronestrata.app_server import _segment_decision_accepted, _storage_risk_accepted


def test_strong_dataset_identity_survives_move_and_mtime_change(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    (first / "IMG_0001.JPG").write_bytes(b"photo-one")
    (first / "IMG_0002.JPG").write_bytes(b"photo-two")

    before = store.fingerprint_dataset(first, strong=True)
    first.rename(second)
    for photo in second.iterdir():
        os.utime(photo, ns=(photo.stat().st_atime_ns, photo.stat().st_mtime_ns + 2_000_000_000))
    after = store.fingerprint_dataset(second, strong=True)

    assert before["fingerprint_kind"] == "sha256-content-manifest"
    assert before["fingerprint"] == after["fingerprint"]
    assert before["path"] != after["path"]


def test_strong_dataset_identity_rehashes_same_size_replacement(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    photos = tmp_path / "photos"
    photos.mkdir()
    photo = photos / "IMG_0001.JPG"
    photo.write_bytes(b"first-photo")
    original = photo.stat()
    before = store.fingerprint_dataset(photos, strong=True)

    photo.write_bytes(b"other-photo")
    os.utime(photo, ns=(original.st_atime_ns, original.st_mtime_ns))
    after = store.fingerprint_dataset(photos, strong=True)

    assert len(b"first-photo") == len(b"other-photo")
    assert before["fingerprint"] != after["fingerprint"]


def test_fast_reinspection_preserves_strong_identity_and_active_run(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "IMG_0001.JPG").write_bytes(b"photo-one")
    (photos / "IMG_0002.JPG").write_bytes(b"photo-two")
    strong = store.set_dataset(photos, inspection={"status": "initial"}, strong=True)
    store.begin_run(
        "map-existing",
        engine="colmap",
        photos_dir=str(photos),
        output_root=str(tmp_path / "runs"),
        configuration={},
        dataset=strong,
    )

    refreshed = store.set_dataset(photos, inspection={"status": "refreshed"}, strong=False)
    snapshot = store.snapshot()

    assert snapshot["active_run_id"] == "map-existing"
    assert refreshed["fingerprint_kind"] == "sha256-content-manifest"
    assert refreshed["fingerprint"] == strong["fingerprint"]
    assert refreshed["latest_fast_fingerprint"] != strong["fingerprint"]
    assert refreshed["inspection"] == {"status": "refreshed"}


def test_restart_marks_orphaned_run_interrupted(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    store = ProjectStore(root)
    store.begin_run(
        "map-test",
        engine="micmac",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path / "runs"),
        configuration={},
    )
    state = store.snapshot()
    state["runs"][0]["owner_pid"] = os.getpid() + 100_000
    (root / "current.json").write_text(json.dumps(state), encoding="utf-8")

    recovered = ProjectStore(root).run("map-test")

    assert recovered is not None
    assert recovered["running"] is False
    assert recovered["status"] == "interrupted"
    assert recovered["product_status"] == "not_published"


def test_run_progress_revision_rejects_delayed_snapshot_overwrite(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    store.begin_run(
        "map-progress-order",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path / "runs"),
        configuration={},
    )

    store.update_run(
        "map-progress-order",
        revision=12,
        stage="build_surface",
        progress={"percent": 54.0},
    )
    store.update_run(
        "map-progress-order",
        revision=11,
        stage="prepare_dataset",
        progress={"percent": 1.0},
    )

    run = store.run("map-progress-order")
    assert run is not None
    assert run["revision"] == 12
    assert run["stage"] == "build_surface"
    assert run["progress"]["percent"] == 54.0


def test_equal_revision_replay_cannot_undo_operator_terminal_state(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    store.begin_run(
        "map-progress-override",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path / "runs"),
        configuration={},
    )
    store.update_run(
        "map-progress-override",
        revision=12,
        status="rejected",
        product_status="rejected",
    )
    store.update_run(
        "map-progress-override",
        status="complete_with_override",
        product_status="accepted_with_override",
        failure=None,
    )

    store.update_run(
        "map-progress-override",
        revision=12,
        status="rejected",
        product_status="rejected",
        failure={"code": "stale_qa_failure"},
    )

    run = store.run("map-progress-override")
    assert run is not None
    assert run["revision"] == 12
    assert run["status"] == "complete_with_override"
    assert run["product_status"] == "accepted_with_override"
    assert run.get("failure") is None


def test_snapshot_persistence_rejects_revisionless_terminal_regression(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    run_root = tmp_path / "runs" / "map-published"
    run_root.mkdir(parents=True)
    store.begin_run(
        "map-published",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )
    store.update_run(
        "map-published",
        revision=8,
        running=False,
        status="complete_with_override",
        product_status="accepted_with_override",
        run_dir=str(run_root),
    )
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    app_server._persist_map_snapshot_locked(
        {
            "job_id": "map-published",
            "engine": "colmap",
            "running": False,
            "status": "rejected",
            "stage": "inspect_outputs",
            "product_status": "rejected",
            "run_dir": str(run_root),
        }
    )

    run = store.run("map-published")
    assert run is not None
    assert run["revision"] == 8
    assert run["status"] == "complete_with_override"
    assert run["product_status"] == "accepted_with_override"


def test_active_persistence_defers_recursive_artifact_walk_until_terminal(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    run_root = tmp_path / "runs" / "map-artifacts"
    qa_root = run_root / "QA"
    qa_root.mkdir(parents=True)
    (qa_root / "late-evidence.json").write_text("{}", encoding="utf-8")
    store.begin_run(
        "map-artifacts",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    base = {
        "job_id": "map-artifacts",
        "engine": "colmap",
        "stage": "build_surface",
        "product_status": "not_published",
        "run_dir": str(run_root),
        "artifacts": {},
    }
    app_server._persist_map_snapshot_locked(
        {**base, "revision": 1, "running": True, "status": "dense stereo"}
    )
    active = store.run("map-artifacts")
    assert active is not None
    assert not any(item.get("name") == "late-evidence.json" for item in active.get("artifacts") or [])

    app_server._persist_map_snapshot_locked(
        {
            **base,
            "revision": 2,
            "running": False,
            "status": "failed",
            "finished_at": "2026-07-14T10:00:00.000Z",
        }
    )
    terminal = store.run("map-artifacts")
    assert terminal is not None
    assert any(item.get("name") == "late-evidence.json" for item in terminal.get("artifacts") or [])


def test_startup_reconciles_terminal_engine_marker_before_interrupting(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    output_root = tmp_path / "runs"
    run_root = output_root / "run-finished"
    run_root.mkdir(parents=True)
    store.begin_run(
        "map-finished",
        engine="micmac",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(output_root),
        configuration={},
    )
    marker = {
        "job_id": "map-finished",
        "engine": "micmac",
        "running": False,
        "status": "failed",
        "stage": "failed",
        "message": "Engine stopped after retaining its diagnostic bundle.",
        "run_dir": str(run_root),
        "product_status": "not_published",
        "qa_failures": [],
        "overrideable_failures": [],
    }
    (run_root / "dronestrata_map_run.json").write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    app_server._reconcile_project_runs()
    store.recover_interrupted_runs()

    recovered = store.run("map-finished")
    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["running"] is False
    assert recovered["message"] == marker["message"]


def test_startup_reconciles_persisted_memory_safety_evidence(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    output_root = tmp_path / "runs"
    run_root = output_root / "run-memory-stop"
    run_root.mkdir(parents=True)
    store.begin_run(
        "map-memory-stop",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(output_root),
        configuration={},
    )
    safety = {
        "status": "stopped",
        "code": "memory_safety_stop",
        "reason_code": "group_rss_limit",
        "stage": "match_photos",
        "message": "DroneStrata stopped photo matching before system memory was exhausted.",
    }
    marker = {
        "job_id": "map-memory-stop",
        "engine": "colmap",
        "running": False,
        "status": "memory_safety_stopped",
        "stage": "match_photos",
        "message": safety["message"],
        "run_dir": str(run_root),
        "product_status": "not_published",
        "qa_failures": [],
        "overrideable_failures": [],
        "memory_safety": safety,
    }
    (run_root / "dronestrata_map_run.json").write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    app_server._reconcile_project_runs()
    store.recover_interrupted_runs()

    recovered = store.run("map-memory-stop")
    assert recovered is not None
    assert recovered["running"] is False
    assert recovered["status"] == "memory_safety_stopped"
    assert recovered["message"] == safety["message"]
    assert recovered["memory_safety"] == safety


def test_pipeline_failure_round_trips_through_run_history(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    run_root = tmp_path / "runs" / "run-resource-stop"
    run_root.mkdir(parents=True)
    store.begin_run(
        "map-resource-stop",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )
    failure = {
        "schema": "dronestrata.pipeline-failure/v1",
        "category": "resource_preflight",
        "code": "memory_preflight",
        "stage": "build_orthomosaic",
        "summary": "The requested canvas exceeds the safe memory budget.",
        "message": "Adjust the output plan before retrying.",
        "exit_code": 3,
        "retryable": True,
        "overrideable": False,
        "evidence": {"estimated_bytes": 13_700_422_752},
        "actions": [{"id": "expert", "label": "Adjust settings"}],
    }
    events = [
        {
            "timestamp": "2026-07-14T04:22:14.067Z",
            "level": "warning",
            "stage": "build_orthomosaic",
            "message": failure["message"],
        }
    ]
    restart_support = {
        "supported": False,
        "mode": "retry_new_run",
        "reason": "Retry preserves this run and starts fresh.",
    }
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    app_server._persist_map_snapshot_locked(
        {
            "job_id": "map-resource-stop",
            "engine": "colmap",
            "running": False,
            "status": "action_required",
            "stage": "build_orthomosaic",
            "message": failure["message"],
            "finished_at": "2026-07-14T04:22:14.067Z",
            "run_dir": str(run_root),
            "product_status": "not_published",
            "failure": failure,
            "events": events,
            "restart_support": restart_support,
            "qa_failures": [],
            "overrideable_failures": [],
        }
    )

    recovered = store.history()[0]
    assert recovered["status"] == "action_required"
    assert recovered["stage"] == "build_orthomosaic"
    assert recovered["finished_at"] == "2026-07-14T04:22:14.067Z"
    assert recovered["failure"] == failure
    assert recovered["events"] == events
    assert recovered["restart_support"] == restart_support

    app_server._persist_map_snapshot_locked(
        {
            "job_id": "map-resource-stop",
            "engine": "colmap",
            "running": False,
            "status": "complete_with_override",
            "stage": "inspect_outputs",
            "message": "Map product published with an operator-recorded QA override.",
            "finished_at": "2026-07-14T04:24:00.000Z",
            "run_dir": str(run_root),
            "product_status": "accepted_with_override",
            "failure": None,
            "events": events,
            "restart_support": restart_support,
            "qa_failures": [],
            "overrideable_failures": [],
        }
    )

    accepted = store.run("map-resource-stop")
    assert accepted is not None
    assert accepted["status"] == "complete_with_override"
    assert accepted["failure"] is None


def test_non_retryable_failure_is_rejected_at_resume_boundary(tmp_path: Path, monkeypatch) -> None:
    store = ProjectStore(tmp_path / "projects", recover_interrupted=False)
    store.begin_run(
        "map-non-retryable",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path / "runs"),
        configuration={},
    )
    store.update_run(
        "map-non-retryable",
        running=False,
        status="failed",
        failure={
            "schema": "dronestrata.pipeline-failure/v1",
            "category": "structural",
            "code": "source_identity_invalid",
            "retryable": False,
        },
    )
    monkeypatch.setattr(app_server, "PROJECTS", store)
    handler = object.__new__(app_server.DroneStrataHandler)
    handler._require_idle_map = lambda _operation: None
    handler._require_idle_dependency_install = lambda _operation: None

    try:
        handler._map_resume({"run_id": "map-non-retryable"})
    except ValueError as exc:
        assert "non-retryable" in str(exc)
    else:
        raise AssertionError("A non-retryable run crossed the resume API boundary")


def test_loading_project_without_runtime_lock_does_not_interrupt_live_run(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    store = ProjectStore(root)
    store.begin_run(
        "map-live",
        engine="micmac",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(tmp_path / "runs"),
        configuration={},
    )

    observer = ProjectStore(root, recover_interrupted=False)

    assert observer.run("map-live")["running"] is True
    assert json.loads((root / "current.json").read_text(encoding="utf-8"))["runs"][0]["running"] is True


def test_archived_projects_can_be_listed_and_reopened(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    first = store.snapshot()
    second = store.new_project("Second survey")

    listed = store.list_projects()
    reopened = store.open_project(first["project_id"])

    assert {item["project_id"] for item in listed} == {first["project_id"], second["project_id"]}
    assert reopened["project_id"] == first["project_id"]
    assert {item["project_id"] for item in store.list_projects()} == {first["project_id"], second["project_id"]}


def test_project_list_surfaces_inspected_photo_count(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "IMG_0001.JPG").write_bytes(b"one")
    (photos / "IMG_0002.JPG").write_bytes(b"two")
    store.set_dataset(photos, inspection={"image_count": 2})

    current = store.list_projects()[0]

    assert current["image_count"] == 2


def test_custom_run_artifact_requires_registered_capability(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    run_root = tmp_path / "operator-output" / "run-one"
    run_root.mkdir(parents=True)
    product = run_root / "products" / "Orthomosaic.tif"
    product.parent.mkdir()
    product.write_bytes(b"validity-is-checked-by-engine-before-registration")
    store.begin_run(
        "map-one",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )

    records = store.register_artifacts("map-one", run_root, [product, tmp_path / "outside.tif"])

    assert len(records) == 1
    assert store.resolve_artifact(records[0]["artifact_id"]) == product
    assert store.resolve_registered_path(product) == product


def test_artifact_capability_changes_when_bytes_change_with_restored_metadata(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path / "projects")
    run_root = tmp_path / "output" / "run-one"
    run_root.mkdir(parents=True)
    artifact = run_root / "Preview.png"
    artifact.write_bytes(b"first-preview")
    original_stat = artifact.stat()
    store.begin_run(
        "map-content-bound",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )
    first = store.register_artifacts("map-content-bound", run_root, [artifact])[0]

    artifact.write_bytes(b"other-preview")
    assert artifact.stat().st_size == original_stat.st_size
    os.utime(artifact, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    second = store.register_artifacts("map-content-bound", run_root, [artifact])[0]

    assert second["content_sha256"] != first["content_sha256"]
    assert second["artifact_id"] != first["artifact_id"]
    assert store.resolve_artifact(first["artifact_id"]) is None
    assert store.resolve_artifact(second["artifact_id"]) == artifact
    assert [item["artifact_id"] for item in store.run("map-content-bound")["artifacts"]] == [
        second["artifact_id"]
    ]
    assert list(store.snapshot()["artifacts"]) == [second["artifact_id"]]


def test_status_capabilities_collapse_legacy_ids_for_the_same_path(monkeypatch) -> None:
    path = "/tmp/run/QA/dronestrata_map_run.json"

    class LegacyStore:
        @staticmethod
        def run(_run_id):
            return {
                "artifacts": [
                    {"artifact_id": "old", "run_id": "run-one", "path": path, "name": "dronestrata_map_run.json"},
                    {"artifact_id": "current", "run_id": "run-one", "path": path, "name": "dronestrata_map_run.json"},
                ]
            }

    monkeypatch.setattr(app_server, "PROJECTS", LegacyStore())

    result = app_server._with_artifact_capabilities({"job_id": "run-one"})

    assert [item["artifact_id"] for item in result["artifact_capabilities"]] == ["current"]


def test_project_reload_compacts_legacy_capability_ids_by_run_and_path(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    store = ProjectStore(root, recover_interrupted=False)
    run_root = tmp_path / "run"
    run_root.mkdir()
    artifact = run_root / "QA.json"
    artifact.write_bytes(b"current")
    store.begin_run(
        "run-one",
        engine="colmap",
        photos_dir=str(tmp_path / "photos"),
        output_root=str(run_root.parent),
        configuration={},
    )
    current = store.register_artifacts("run-one", run_root, [artifact])[0]
    legacy = {**current, "artifact_id": "legacy-capability", "registered_at": "2020-01-01T00:00:00Z"}
    state = store.snapshot()
    state["artifacts"][legacy["artifact_id"]] = legacy
    state["runs"][0]["artifacts"] = [legacy, current]
    store.current_path.write_text(json.dumps(state), encoding="utf-8")

    reloaded = ProjectStore(root, recover_interrupted=False)

    assert [item["artifact_id"] for item in reloaded.run("run-one")["artifacts"]] == [
        current["artifact_id"]
    ]
    assert list(reloaded.snapshot()["artifacts"]) == [current["artifact_id"]]


def test_client_project_snapshot_does_not_duplicate_run_or_capability_indexes() -> None:
    project = {
        "project_id": "project-one",
        "name": "Survey",
        "active_run_id": "run-two",
        "runs": [
            {"run_id": "run-one", "product_status": "accepted"},
            {"run_id": "run-two", "product_status": "rejected"},
        ],
        "artifacts": {"capability": {"path": "/private/run/file.tif"}},
    }

    result = app_server._client_project_snapshot(project)

    assert result["active_run_id"] == "run-two"
    assert result["run_count"] == 2
    assert result["accepted_run_count"] == 1
    assert "runs" not in result
    assert "artifacts" not in result


def test_project_event_identity_ignores_progress_only_save_timestamp() -> None:
    before = {"project_id": "project-one", "active_run_id": "run-one", "updated_at": "2026-07-18T01:00:00Z"}
    after = {**before, "updated_at": "2026-07-18T01:00:01Z"}

    assert app_server._project_event_identity(before) == app_server._project_event_identity(after)
    assert app_server._project_event_identity(before) != app_server._project_event_identity(
        {**after, "active_run_id": "run-two"}
    )


def test_accepted_artifact_capability_must_be_declared_by_product_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    declared = tmp_path / "run" / "products" / "Orthomosaic.tif"
    rogue = tmp_path / "run" / "ortho_debug" / "old-preview.png"
    declared.parent.mkdir(parents=True)
    rogue.parent.mkdir(parents=True)
    declared.write_bytes(b"accepted-raster")
    rogue.write_bytes(b"stale-preview")
    monkeypatch.setattr(app_server, "validate_product_contract", lambda _contract: [])
    run = {
        "run_id": "run-content-bound",
        "product_status": "accepted",
        "product": {
            "artifacts": {
                "ortho": {
                    "path": str(declared),
                    "byte_size": declared.stat().st_size,
                    "content_sha256": app_server._sha256_path(declared),
                },
            },
        },
    }
    declared_record = {
        "run_id": run["run_id"],
        "path": str(declared),
        "size_bytes": declared.stat().st_size,
        "content_sha256": app_server._sha256_path(declared),
    }
    rogue_record = {
        "run_id": run["run_id"],
        "path": str(rogue),
        "size_bytes": rogue.stat().st_size,
        "content_sha256": app_server._sha256_path(rogue),
    }

    assert app_server._artifact_identity_is_current(run, declared, record=declared_record)
    assert not app_server._artifact_identity_is_current(run, rogue, record=rogue_record)


def test_loopback_session_and_lan_pairing_rules(tmp_path: Path) -> None:
    security = ServerSecurity(tmp_path / "token")
    security.configure("127.0.0.1", 8877)
    loopback_headers = {"Host": "127.0.0.1:8877"}

    assert security.can_issue_session("127.0.0.1", loopback_headers, "/api/session")
    assert not security.authorize("127.0.0.1", loopback_headers, "/api/projects/current")
    assert security.authorize(
        "127.0.0.1",
        {**loopback_headers, "X-DroneStrata-Token": security.token},
        "/api/projects/current",
    )

    security.configure("0.0.0.0", 8877)
    lan_headers = {"Host": "192.168.1.20:8877", "Origin": "http://192.168.1.20:8877"}
    assert not security.can_issue_session("192.168.1.50", lan_headers, "/api/session")
    assert security.can_issue_session(
        "192.168.1.50",
        lan_headers,
        f"/api/session?token={security.token}",
    )
    assert not security.host_allowed("attacker.example:8877")


def test_origin_and_fetch_metadata_are_exact_to_server_port(tmp_path: Path) -> None:
    security = ServerSecurity(tmp_path / "token")
    security.configure("127.0.0.1", 8877)
    same_origin = {
        "Host": "127.0.0.1:8877",
        "Origin": "http://127.0.0.1:8877",
        "Sec-Fetch-Site": "same-origin",
        "X-DroneStrata-Token": security.token,
    }
    other_port = {**same_origin, "Origin": "http://127.0.0.1:9999", "Sec-Fetch-Site": "same-site"}

    assert security.authorize("127.0.0.1", same_origin, "/api/projects/current") is True
    assert security.authorize("127.0.0.1", other_port, "/api/projects/current") is False
    assert security.can_issue_session("127.0.0.1", other_port, "/api/session") is False


def test_separate_survey_override_is_bound_to_exact_assessment() -> None:
    inspection = {"segment_assessment": {"decision_required": True, "signature": "a" * 64}}
    accepted = [{
        "code": "combine_separate_surveys",
        "confirmed": True,
        "decision": "override",
        "segment_signature": "a" * 64,
        "reason": "The two blocks cover one corridor and share verified overlap.",
    }]

    assert _segment_decision_accepted(inspection, accepted) is True
    accepted[0]["segment_signature"] = "b" * 64
    assert _segment_decision_accepted(inspection, accepted) is False


def test_low_disk_override_is_bound_to_current_storage_plan() -> None:
    report = {
        "signature": "plan-a",
        "output_root": "/maps",
        "free_bytes": 10_000,
        "estimated_working_bytes": 20_000,
        "estimate_basis": {"engine": "colmap"},
    }
    acknowledgement = [{
        "code": "low_disk_space",
        "confirmed": True,
        "decision": "accepted-risk",
        "storage_signature": "plan-a",
        "output_root": "/maps",
        "engine": "colmap",
        "free_bytes": 10_000,
        "estimated_working_bytes": 20_000,
    }]

    assert _storage_risk_accepted(acknowledgement, report) is True
    acknowledgement[0]["engine"] = "micmac"
    assert _storage_risk_accepted(acknowledgement, report) is False
