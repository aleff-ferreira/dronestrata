# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from io import BytesIO
from pathlib import Path

from dronestrata.file_access import FileAccessService, UploadItem, parse_multipart_upload
from dronestrata.paths import WORKSPACE_ROOT
from dronestrata.safe_ops import OperationLog


def test_file_locations_include_references_and_upload_root(tmp_path: Path) -> None:
    service = FileAccessService(upload_root=tmp_path / "uploads", log=OperationLog(tmp_path / "logs"))

    locations = service.locations()
    paths = {item["path"] for item in locations["roots"]}

    assert str((WORKSPACE_ROOT / "references").resolve()) in paths
    assert locations["upload_root"].endswith("uploads")
    assert "Upload from this browser" in locations["help"]


def test_file_browser_lists_photo_candidates(tmp_path: Path) -> None:
    photos = tmp_path / "DCIM" / "DJI_001"
    photos.mkdir(parents=True)
    (photos / "DJI_0001.JPG").write_bytes(b"jpg")
    (photos / "notes.txt").write_text("ignore", encoding="utf-8")

    service = FileAccessService(upload_root=tmp_path / "uploads", log=OperationLog(tmp_path / "logs"))
    listing = service.list_directory(photos, kind="photos")

    assert listing["ok"] is True
    assert [entry["name"] for entry in listing["entries"]] == ["DJI_0001.JPG"]
    assert listing["entries"][0]["kind"] == "photo"


def test_uploaded_folder_preserves_safe_relative_paths_and_logs(tmp_path: Path) -> None:
    log = OperationLog(tmp_path / "logs")
    service = FileAccessService(upload_root=tmp_path / "uploads", log=log)

    result = service.save_uploaded_files(
        "photos",
        [
            UploadItem("DCIM/DJI_001/DJI_0001.JPG", BytesIO(b"one")),
            UploadItem("../escape.JPG", BytesIO(b"two")),
        ],
    )

    upload_root = Path(result["path"])
    assert result["file_count"] == 2
    assert (upload_root / "DCIM" / "DJI_001" / "DJI_0001.JPG").read_bytes() == b"one"
    assert (upload_root / "escape.JPG").read_bytes() == b"two"
    assert not (tmp_path / "escape.JPG").exists()
    assert result["usable_path"] == str(upload_root / "DCIM" / "DJI_001")
    assert result["usable_image_count"] == 1
    assert "Browser upload saved" in (tmp_path / "logs" / "operation_log.jsonl").read_text(encoding="utf-8")


def test_uploaded_flat_photo_selection_uses_upload_root(tmp_path: Path) -> None:
    service = FileAccessService(upload_root=tmp_path / "uploads", log=OperationLog(tmp_path / "logs"))

    result = service.save_uploaded_files(
        "photos",
        [
            UploadItem("DJI_0001.JPG", BytesIO(b"one")),
            UploadItem("DJI_0002.JPG", BytesIO(b"two")),
        ],
    )

    assert result["usable_path"] == result["path"]
    assert result["usable_image_count"] == 2


def test_multipart_files_spool_to_managed_disk_and_fields_are_bounded(tmp_path: Path) -> None:
    boundary = "dronestrata-test-boundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"role\"\r\n\r\nphotos\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"DJI_0001.JPG\"\r\n"
        "Content-Type: image/jpeg\r\n\r\nphoto-bytes\r\n"
        f"--{boundary}--\r\n"
    ).encode("ascii")

    fields, uploads = parse_multipart_upload(
        BytesIO(body),
        f"multipart/form-data; boundary={boundary}",
        len(body),
        spool_dir=tmp_path,
    )

    assert fields == {"role": "photos"}
    assert len(uploads) == 1
    assert uploads[0].stream is None
    assert uploads[0].temporary_path.read_bytes() == b"photo-bytes"
    uploads[0].temporary_path.unlink()


def test_multipart_rejects_oversized_control_field(tmp_path: Path) -> None:
    boundary = "bounded"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"role\"\r\n\r\n"
        + "x" * 33
        + f"\r\n--{boundary}--\r\n"
    ).encode("ascii")

    import pytest

    with pytest.raises(ValueError, match="field exceeds"):
        parse_multipart_upload(
            BytesIO(body),
            f"multipart/form-data; boundary={boundary}",
            len(body),
            spool_dir=tmp_path,
            max_field_bytes=32,
        )
