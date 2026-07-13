from __future__ import annotations

import json
import os
from pathlib import Path

from dronesuit import app_server
from dronesuit.local_security import ServerSecurity
from dronesuit.project_store import ProjectStore
from dronesuit.app_server import _segment_decision_accepted, _storage_risk_accepted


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
    (run_root / "dronesuit_map_run.json").write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(app_server, "PROJECTS", store)
    app_server.PERSIST_MARKERS.clear()

    app_server._reconcile_project_runs()
    store.recover_interrupted_runs()

    recovered = store.run("map-finished")
    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["running"] is False
    assert recovered["message"] == marker["message"]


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


def test_loopback_session_and_lan_pairing_rules(tmp_path: Path) -> None:
    security = ServerSecurity(tmp_path / "token")
    security.configure("127.0.0.1", 8877)
    loopback_headers = {"Host": "127.0.0.1:8877"}

    assert security.can_issue_session("127.0.0.1", loopback_headers, "/api/session")
    assert not security.authorize("127.0.0.1", loopback_headers, "/api/projects/current")
    assert security.authorize(
        "127.0.0.1",
        {**loopback_headers, "X-Dronesuit-Token": security.token},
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
        "X-Dronesuit-Token": security.token,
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
