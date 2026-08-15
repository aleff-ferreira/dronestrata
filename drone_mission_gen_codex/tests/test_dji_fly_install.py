# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from mission_planner import dji_fly_install
from mission_planner.dji_fly_install import (
    apply_add_mission_set,
    apply_install,
    plan_add_mission_set,
    plan_install,
    preimages_match,
    rollback_install_backup,
    scan_waypoint_root,
)
from mission_planner.generators import manual_waypoint_path
from mission_planner.kmz import build_kmz_bytes, sha256_data
from mission_planner.models import MissionSettings, Point


def _mission(name: str = "install_test", *, photos: bool = False):
    mission = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40), Point(0.001, 0.001, 40)],
        MissionSettings(
            name=name,
            altitude_m=40,
            speed_mps=4,
            rth_height_m=60,
            capture_mode="orthomosaic",
            capture_method="waypoint" if photos else "interval",
            trigger_mode="waypoint" if photos else "interval",
            manual_interval_required=not photos,
        ),
    )
    if photos:
        for waypoint in mission.waypoints:
            waypoint.photo = True
    return mission


def _placeholder(root: Path, folder_name: str, fake_profile, *, mtime: int, with_shot_snap: bool = True) -> Path:
    folder = root / folder_name
    folder.mkdir(parents=True)
    kmz = folder / f"{folder_name}.kmz"
    kmz.write_bytes(build_kmz_bytes(_mission(folder_name), fake_profile))
    root_kmz = root / f"{folder_name}.kmz"
    root_kmz.write_bytes(kmz.read_bytes())
    if with_shot_snap:
        image = folder / "image"
        image.mkdir()
        (image / "ShotSnap.json").write_text(json.dumps({"POI_POINT": {}, "WAY_POINT": {"WP_old.jpg": 0}}), encoding="utf-8")
    preview = root / "map_preview" / folder_name
    preview.mkdir(parents=True)
    (preview / f"{folder_name}.jpg").write_bytes(b"preview")
    for item in [folder, kmz, root_kmz, preview, *folder.rglob("*"), *preview.rglob("*")]:
        os.utime(item, (mtime, mtime))
    return folder


def _mission_set():
    first = manual_waypoint_path(
        [Point(0.0, 0.0, 40), Point(0.0, 0.001, 40), Point(0.0, 0.002, 40)],
        MissionSettings(
            name="forest_map_part_01",
            altitude_m=40,
            speed_mps=4,
            rth_height_m=60,
            capture_mode="orthomosaic",
            capture_method="waypoint",
            trigger_mode="waypoint",
            manual_interval_required=False,
        ),
    )
    second = manual_waypoint_path(
        [Point(0.0, 0.002, 40), Point(0.0, 0.003, 40), Point(0.0, 0.004, 40)],
        MissionSettings(
            name="forest_map_part_02",
            altitude_m=40,
            speed_mps=4,
            rth_height_m=60,
            capture_mode="orthomosaic",
            capture_method="waypoint",
            trigger_mode="waypoint",
            manual_interval_required=False,
        ),
    )
    for mission in (first, second):
        for waypoint in mission.waypoints:
            waypoint.photo = True
    return {
        "type": "segmented_wpml_stop_and_shoot",
        "original_mission_name": "forest_map",
        "segment_count": 2,
        "segment_waypoint_limit": 190,
        "segment_overlap": 1,
        "total_capture_waypoints": 5,
        "total_executed_photo_actions": 6,
    }, [first, second]


def test_scan_waypoint_root_selects_newest_placeholder_and_tracks_capabilities(fake_profile, tmp_path) -> None:
    root = tmp_path / "Android" / "data" / "dji.go.v5" / "files" / "waypoint"
    (root / "capability").mkdir(parents=True)
    speed = root / "capability" / "SPEEDCapability.json"
    speed.write_text('{"min":0.1,"max":15.0}', encoding="utf-8")
    clean = _placeholder(root, "11111111-1111-4111-8111-111111111111", fake_profile, mtime=100)
    latest = _placeholder(root, "22222222-2222-4222-8222-222222222222", fake_profile, mtime=200)
    (latest / "image" / "old_flight_thumbnail.jpg").write_bytes(b"stale")

    report = scan_waypoint_root(tmp_path)

    assert report["found"] is True
    assert report["path"].endswith("Android/data/dji.go.v5/files/waypoint")
    assert report["saved_mission_count"] == 2
    assert report["selected_placeholder"]["folder_name"] == latest.name
    assert report["selected_companion_template"]["folder_name"] == clean.name
    assert report["capability_hashes"]["capability/SPEEDCapability.json"]


def test_dry_run_reports_transactional_folder_actions(fake_profile, tmp_path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    (root / "capability" / "SPEEDCapability.json").write_text("{}", encoding="utf-8")
    folder = _placeholder(root, "33333333-3333-4333-8333-333333333333", fake_profile, mtime=100)
    mission = _mission(photos=True)

    report = plan_install(root, mission, fake_profile, placeholder_selector=folder.name)

    assert report["ok"] is True
    ops = [action["op"] for action in report["actions"]]
    assert "backup-folder" in ops
    assert "replace-folder-kmz" in ops
    assert "replace-root-kmz" in ops
    assert "write-shot-snap" in ops
    assert "leave-capability-json-untouched" in ops
    assert report["generated"]["take_photo_count"] == 3


def test_apply_install_backs_up_replaces_kmz_shotsnap_and_verifies(fake_profile, tmp_path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    capability = root / "capability" / "SPEEDCapability.json"
    capability.write_text('{"min":0.1,"max":15.0}', encoding="utf-8")
    folder = _placeholder(root, "44444444-4444-4444-8444-444444444444", fake_profile, mtime=100)
    (folder / "checksum_manifest.json").write_text(
        json.dumps({"kmz_sha256": "old", "files": {f"{folder.name}.kmz": {"sha256": "old"}}}),
        encoding="utf-8",
    )
    mission = _mission("with_photos", photos=True)
    expected_hash = sha256_data(build_kmz_bytes(mission, fake_profile))
    capability_before = capability.read_text(encoding="utf-8")

    preview = plan_install(root, mission, fake_profile, placeholder_selector=folder.name)
    report = apply_install(
        root,
        mission,
        fake_profile,
        placeholder_selector=folder.name,
        expected_preimage=preview["preconditions"],
    )

    assert report["ok"] is True
    assert report["verification"]["ok"] is True
    installed_kmz = folder / f"{folder.name}.kmz"
    assert sha256_data(installed_kmz.read_bytes()) == expected_hash
    assert sha256_data((root / f"{folder.name}.kmz").read_bytes()) == expected_hash
    snap = json.loads((folder / "image" / "ShotSnap.json").read_text(encoding="utf-8"))
    assert len(snap["WAY_POINT"]) == 3
    manifest = json.loads((folder / "checksum_manifest.json").read_text(encoding="utf-8"))
    assert manifest["kmz_sha256"] == expected_hash
    assert manifest["files"][f"{folder.name}.kmz"]["sha256"] == expected_hash
    assert report["updated_manifests"]
    assert not (root / "map_preview" / folder.name).exists()
    assert Path(report["backup_dir"], "mission_folder", folder.name, f"{folder.name}.kmz").exists()
    assert capability.read_text(encoding="utf-8") == capability_before
    with zipfile.ZipFile(installed_kmz) as zf:
        assert "takePhoto" in zf.read("wpmz/waylines.wpml").decode("utf-8")


def test_apply_without_preview_preimage_refuses_all_writes(fake_profile, tmp_path) -> None:
    root = tmp_path / "waypoint"
    root.mkdir()
    folder = _placeholder(root, "55555555-5555-4555-8555-555555555555", fake_profile, mtime=100)
    kmz = folder / f"{folder.name}.kmz"
    before = kmz.read_bytes()

    report = apply_install(root, _mission("unbound", photos=True), fake_profile, placeholder_selector=folder.name)

    assert report["ok"] is False
    assert "preview plan is required" in report["error"]
    assert kmz.read_bytes() == before
    assert not (root / ".mission_planner_backups").exists()


def test_add_mission_set_creates_verified_entries_without_touching_template_and_rolls_back(fake_profile, tmp_path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    capability = root / "capability" / "SPEEDCapability.json"
    capability.write_text('{"min":0.1,"max":15.0}', encoding="utf-8")
    template = _placeholder(root, "66666666-6666-4666-8666-666666666666", fake_profile, mtime=100)
    template_kmz = template / f"{template.name}.kmz"
    template_hash = sha256_data(template_kmz.read_bytes())
    (template / "checksum_manifest.json").write_text(
        json.dumps(
            {
                "mission_id": template.name,
                "kmz_name": f"{template.name}.kmz",
                "kmz_sha256": "old",
                "files": {f"{template.name}.kmz": {"sha256": "old"}},
            }
        ),
        encoding="utf-8",
    )
    mission_set, missions = _mission_set()

    preview = plan_add_mission_set(
        root,
        missions,
        fake_profile,
        mission_set,
        template_selector=template.name,
    )
    report = apply_add_mission_set(
        root,
        missions,
        fake_profile,
        mission_set,
        template_selector=template.name,
        planned_mission_ids=preview["planned_mission_ids"],
        expected_preimage=preview["preconditions"],
    )

    assert preview["ok"] is True
    assert preview["install_mode"] == "add_mission_set"
    assert report["ok"] is True
    assert report["verification"]["ok"] is True
    assert len(report["added_missions"]) == 2
    assert sha256_data(template_kmz.read_bytes()) == template_hash
    assert (root / "map_preview" / template.name).is_dir()
    assert capability.read_text(encoding="utf-8") == '{"min":0.1,"max":15.0}'
    for item in report["added_missions"]:
        mission_id = item["mission_id"]
        folder_kmz = root / mission_id / f"{mission_id}.kmz"
        assert folder_kmz.is_file()
        assert sha256_data(folder_kmz.read_bytes()) == item["generated"]["sha256"]
        assert sha256_data((root / f"{mission_id}.kmz").read_bytes()) == item["generated"]["sha256"]
        snap = json.loads((root / mission_id / "image" / "ShotSnap.json").read_text(encoding="utf-8"))
        assert len(snap["WAY_POINT"]) == 3
        manifest = json.loads((root / mission_id / "checksum_manifest.json").read_text(encoding="utf-8"))
        assert manifest["mission_id"] == mission_id
        assert manifest["kmz_name"] == f"{mission_id}.kmz"
        assert f"{mission_id}.kmz" in manifest["files"]
        assert f"{template.name}.kmz" not in manifest["files"]

    rollback = rollback_install_backup(root, report["backup_dir"])

    assert rollback["ok"] is True
    assert rollback["rollback_verified"] is True
    assert Path(rollback["recoverable_removed_copy"]).is_dir()
    for item in report["added_missions"]:
        assert not (root / item["mission_id"]).exists()
        assert not (root / item["kmz_name"]).exists()
    assert sha256_data(template_kmz.read_bytes()) == template_hash


def test_add_mission_set_rejects_false_overlap_before_scanning_device(fake_profile, tmp_path) -> None:
    mission_set, missions = _mission_set()
    missions[1].waypoints[0].point = Point(1.0, 1.0, 40)

    report = plan_add_mission_set(tmp_path / "missing", missions, fake_profile, mission_set)

    assert report["ok"] is False
    assert any(issue["code"] == "mission-set-overlap-mismatch" for issue in report["validation"]["issues"])


def test_add_mission_set_needs_no_preexisting_saved_mission(fake_profile, tmp_path) -> None:
    root = tmp_path / "waypoint"
    (root / "capability").mkdir(parents=True)
    (root / "capability" / "SPEEDCapability.json").write_text("{}", encoding="utf-8")
    mission_set, missions = _mission_set()

    preview = plan_add_mission_set(root, missions, fake_profile, mission_set)
    report = apply_add_mission_set(
        root,
        missions,
        fake_profile,
        mission_set,
        planned_mission_ids=preview["planned_mission_ids"],
        expected_preimage=preview["preconditions"],
    )

    assert preview["ok"] is True
    assert preview["template"] is None
    assert any(action["op"] == "create-new-mission-folder" for action in preview["actions"])
    assert report["ok"] is True
    assert report["verification"]["ok"] is True
    for item in report["added_missions"]:
        mission_id = item["mission_id"]
        assert (root / mission_id / f"{mission_id}.kmz").is_file()
        assert (root / mission_id / "image" / "ShotSnap.json").is_file()
        assert (root / f"{mission_id}.kmz").is_file()

    rollback = rollback_install_backup(root, report["backup_dir"])

    assert rollback["ok"] is True
    assert all(not (root / item["mission_id"]).exists() for item in report["added_missions"])


def test_mtp_preimage_comparison_ignores_only_staging_root_and_root_bound_hash() -> None:
    left = {
        "schema": "dronestrata.dji-preimage.v1",
        "root": "/first/mirror/waypoint",
        "folder_name": "mission",
        "folder": {"tree_sha256": "same"},
        "preimage_sha256": "root-bound-left",
    }
    right = {
        **left,
        "root": "/second/mirror/waypoint",
        "preimage_sha256": "root-bound-right",
    }

    assert preimages_match(left, right, ignore_root=True)
    assert not preimages_match(left, {**right, "folder": {"tree_sha256": "changed"}}, ignore_root=True)


def test_mission_set_apply_failure_removes_every_partial_addition(fake_profile, tmp_path, monkeypatch) -> None:
    root = tmp_path / "waypoint"
    root.mkdir()
    template = _placeholder(root, "77777777-7777-4777-8777-777777777777", fake_profile, mtime=100)
    template_hash = sha256_data((template / f"{template.name}.kmz").read_bytes())
    mission_set, missions = _mission_set()
    preview = plan_add_mission_set(
        root,
        missions,
        fake_profile,
        mission_set,
        template_selector=template.name,
    )
    original_verify = dji_fly_install._verify_installed
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        verified = original_verify(*args, **kwargs)
        if calls == 2:
            verified["ok"] = False
        return verified

    monkeypatch.setattr(dji_fly_install, "_verify_installed", fail_second)

    report = apply_add_mission_set(
        root,
        missions,
        fake_profile,
        mission_set,
        template_selector=template.name,
        planned_mission_ids=preview["planned_mission_ids"],
        expected_preimage=preview["preconditions"],
    )

    assert report["ok"] is False
    assert report["rolled_back"] is True
    assert report["rollback"]["rollback_verified"] is True
    assert all(not (root / mission_id).exists() for mission_id in preview["planned_mission_ids"])
    assert all(not (root / f"{mission_id}.kmz").exists() for mission_id in preview["planned_mission_ids"])
    assert sha256_data((template / f"{template.name}.kmz").read_bytes()) == template_hash
