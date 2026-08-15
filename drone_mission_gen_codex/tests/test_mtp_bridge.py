# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import json
import subprocess
from pathlib import Path

from mission_planner import mtp_bridge
from mission_planner.mtp_bridge import WindowsMtpWaypointBridge, looks_like_windows_mtp_path, windows_path_to_wsl_path


def test_detects_portuguese_android_mtp_waypoint_path():
    assert looks_like_windows_mtp_path(
        r"This PC\Operator's phone\Internal storage\Android\data\dji.go.v5\files\waypoint"
    )


def test_does_not_mark_real_filesystem_paths_as_mtp():
    assert not looks_like_windows_mtp_path(
        r"C:\Users\User\AppData\Local\DroneStrata\mtp_waypoint_bridge\waypoint"
    )
    assert not looks_like_windows_mtp_path(
        "/mnt/c/Users/User/AppData/Local/DroneStrata/mtp_waypoint_bridge/waypoint"
    )


def test_converts_windows_staging_path_to_wsl_mount_path():
    assert (
        windows_path_to_wsl_path(r"C:\Users\User\AppData\Local\DroneStrata\mtp_waypoint_bridge\waypoint")
        == "/mnt/c/Users/User/AppData/Local/DroneStrata/mtp_waypoint_bridge/waypoint"
    )


def test_powershell_runner_spools_large_variables_to_files(monkeypatch, tmp_path):
    large_report = "x" * 300_000
    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        command_line = " ".join(str(item) for item in args)
        assert len(command_line) < 2_000
        variables_path = Path(args[-1])
        variables = json.loads(variables_path.read_text(encoding="utf-8"))
        assert variables["ReportJson"] == large_report
        assert "ReportJson" not in command_line
        return subprocess.CompletedProcess(args, 0, stdout='{"ok":true}\n', stderr="")

    monkeypatch.setattr(mtp_bridge, "_powershell_bridge_dir", lambda: tmp_path)
    monkeypatch.setattr(mtp_bridge, "_wsl_path_to_windows", lambda path: str(path))
    monkeypatch.setattr(mtp_bridge.subprocess, "run", fake_run)

    result = mtp_bridge._run_powershell(
        "powershell.exe",
        "OutJson @{ ok=$true }",
        {"ReportJson": large_report, "MtpPath": r"Este Computador\Phone\Internal storage"},
        timeout=5,
    )

    assert result.returncode == 0
    assert "-File" in captured["args"]
    assert not list(tmp_path.iterdir())


def test_export_script_uses_verified_copy_and_fallback_insert():
    script = mtp_bridge._export_script()

    assert "WaitForMtpChildSize" in script
    assert "WaitForMtpMissionStructure" in script
    assert "NewFallbackMissionInsert" in script
    assert "CopyNewMissionSetEntry" in script
    assert 'install_mode -eq "add_mission_set"' in script
    assert "resumed_existing_folder" in script
    assert "root_already_present" in script
    assert "Exact sizes and SHA-256 hashes are checked after a fresh phone re-import." in script
    assert "target mission identity already exists on phone" not in script
    assert "fallback_insert" in script
    assert "InvokeVerb" not in script


def test_phone_verification_accepts_fallback_insert_target(monkeypatch, tmp_path):
    payload = b"generated mission kmz"
    expected_hash = hashlib.sha256(payload).hexdigest()
    phone_root = tmp_path / "phone_waypoint"
    mission = phone_root / "NEW-MISSION"
    (mission / "image").mkdir(parents=True)
    (mission / "NEW-MISSION.kmz").write_bytes(payload)
    (mission / "image" / "ShotSnap.json").write_text("[]", encoding="utf-8")
    (phone_root / "NEW-MISSION.kmz").write_bytes(payload)
    bridge = WindowsMtpWaypointBridge(tmp_path)

    monkeypatch.setattr(
        bridge,
        "import_waypoint",
        lambda mtp_path, purpose: {"ok": True, "mirror_wsl_path": str(phone_root), "mtp_path": mtp_path, "purpose": purpose},
    )

    result = bridge.verify_phone_copy(
        r"Este Computador\Phone\Internal storage\Android\data\dji.go.v5\files\waypoint",
        {
            "placeholder": {"folder_name": "OLD-MISSION", "kmz_name": "OLD-MISSION.kmz", "root_kmz_paths": ["OLD-MISSION.kmz"]},
            "generated": {"sha256": expected_hash, "take_photo_count": 1},
        },
        {"fallback_insert": {"folder_name": "NEW-MISSION", "kmz_name": "NEW-MISSION.kmz", "root_kmz_name": "NEW-MISSION.kmz"}},
    )

    assert result["ok"] is True
    assert result["checks"] == {
        "folder_kmz_hash_match": True,
        "root_kmz_hashes_match": True,
        "shot_snap_present": True,
    }
    assert result["details"]["mode"] == "fallback_insert"


def test_phone_verification_checks_every_added_mission_set_entry(monkeypatch, tmp_path):
    phone_root = tmp_path / "phone_waypoint"
    added = []
    for index in range(1, 3):
        mission_id = f"00000000-0000-4000-8000-00000000000{index}"
        payload = f"segment-{index}".encode()
        expected_hash = hashlib.sha256(payload).hexdigest()
        folder = phone_root / mission_id
        (folder / "image").mkdir(parents=True)
        (folder / f"{mission_id}.kmz").write_bytes(payload)
        (folder / "image" / "ShotSnap.json").write_text(
            json.dumps(
                {
                    "POI_POINT": {},
                    "WAY_POINT": {f"WP_PLANNED_{photo + 1:04d}.jpg": photo for photo in range(10)},
                }
            ),
            encoding="utf-8",
        )
        (phone_root / f"{mission_id}.kmz").write_bytes(payload)
        added.append(
            {
                "segment": index,
                "mission_id": mission_id,
                "kmz_name": f"{mission_id}.kmz",
                "generated": {"sha256": expected_hash, "take_photo_count": 10},
            }
        )
    bridge = WindowsMtpWaypointBridge(tmp_path)
    monkeypatch.setattr(
        bridge,
        "import_waypoint",
        lambda mtp_path, purpose: {
            "ok": True,
            "mirror_wsl_path": str(phone_root),
            "mtp_path": mtp_path,
            "purpose": purpose,
        },
    )

    result = bridge.verify_phone_copy(
        r"Este Computador\Phone\Internal storage\Android\data\dji.go.v5\files\waypoint",
        {"install_mode": "add_mission_set", "added_missions": added},
        {"install_mode": "add_mission_set"},
    )

    assert result["ok"] is True
    assert result["details"]["mode"] == "mission_set_add"
    assert result["details"]["segment_count"] == 2
    assert all(result["checks"].values())
    assert all(
        segment["shot_snap_photo_count"] == 10
        for segment in result["details"]["segments"]
    )
