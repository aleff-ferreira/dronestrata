# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
import hashlib
import io
import json
import sys
import threading
import time
from pathlib import Path

import dronestrata.dependency_doctor as doctor
import pytest
from dronestrata.safe_ops import OperationLog


def test_status_reports_all_registry_entries() -> None:
    data = doctor.dependency_status()
    names = {item["name"] for item in data["checks"]}
    assert {"python", "pillow", "exifread", "numpy", "mm3d", "gdal", "powershell"} <= names
    for item in data["checks"]:
        assert item["status"] in {"ok", "missing", "fixable", "unavailable", "unknown"}
        assert item["detail"]
    python_check = next(item for item in data["checks"] if item["name"] == "python")
    assert python_check["status"] == "ok"


def test_installed_python_packages_report_ok() -> None:
    data = doctor.dependency_status()
    by_name = {item["name"]: item for item in data["checks"]}
    assert by_name["pillow"]["status"] == "ok"
    assert by_name["exifread"]["status"] == "ok"
    assert by_name["pillow"]["install"] is None


def test_install_rejects_unknown_dependency(tmp_path: Path) -> None:
    result = doctor.install_dependency("rm -rf /", log=OperationLog(tmp_path))
    assert result["ok"] is False
    assert "Unknown dependency" in result["error"]


def test_missing_package_offers_pip_install_with_approval(monkeypatch) -> None:
    import importlib.util

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: None if name == "exifread" else real_find_spec(name, *args),
    )
    data = doctor.dependency_status()
    exif = next(item for item in data["checks"] if item["name"] == "exifread")
    assert exif["status"] == "missing"
    assert exif["install"]["kind"] == "pip"
    assert exif["install"]["requires_approval"] is True
    assert data["ok"] is False
    assert "missing or broken" in data["summary"]


def test_mm3d_permission_repair(tmp_path: Path, monkeypatch) -> None:
    micmac = tmp_path / "micmac"
    bin_dir = micmac / "bin"
    aux_dir = micmac / "binaire-aux" / "linux"
    bin_dir.mkdir(parents=True)
    aux_dir.mkdir(parents=True)
    mm3d = bin_dir / "mm3d"
    mm3d.write_bytes(b"#!/bin/sh\nprintf 'MicMac Tapioca Tapas Malt\\n'\n")
    mm3d.chmod(0o644)
    helper = aux_dir / "siftpp_tgi.LINUX"
    helper.write_bytes(b"bin")
    helper.chmod(0o644)

    monkeypatch.setattr(doctor, "MICMAC_ROOT", micmac)
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path / "tools")
    monkeypatch.setattr(doctor, "BUNDLED_MM3D", mm3d)
    monkeypatch.setattr(doctor, "MICMAC_EXEC_DIRS", (bin_dir, aux_dir))
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)

    status = doctor._mm3d_check()
    assert status["status"] == "fixable"

    result = doctor.install_dependency("mm3d", log=OperationLog(tmp_path / "logs"))
    assert result["ok"] is True
    assert os.access(mm3d, os.X_OK)
    assert os.access(helper, os.X_OK)
    assert doctor._mm3d_check()["status"] == "ok"


def test_conda_tools_report_conda_remediation_not_apt(monkeypatch) -> None:
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", Path("/nonexistent/bin"))
    monkeypatch.setattr(doctor, "MICROMAMBA_LOCAL", Path("/nonexistent/micromamba"))
    data = doctor.dependency_status()
    by_name = {item["name"]: item for item in data["checks"]}
    for name in ("exiftool", "exiv2", "imagemagick"):
        check = by_name[name]
        assert check["status"] == "missing"
        assert check["required"] is False
        assert check["install"]["kind"] == "conda"
        assert check["install"]["requires_approval"] is True
        assert "conda-forge" in check["install"]["action"] + check["install"]["command"]
        assert "apt" not in (check["install"]["command"] or "")
    assert by_name["micromamba"]["status"] == "fixable"
    assert by_name["micromamba"]["install"]["kind"] == "bootstrap"
    # optional tools must not flip the overall status
    assert all(c["required"] is False for c in data["checks"] if c["name"] in ("exiftool", "exiv2", "imagemagick", "micromamba"))


def test_tools_found_in_managed_env_without_path(tmp_path: Path, monkeypatch) -> None:
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    exiftool = env_bin / "exiftool"
    exiftool.write_text("#!/bin/sh\nexit 0\n")
    exiftool.chmod(0o755)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", env_bin)
    check = doctor._conda_tool_check("exiftool", "test")
    assert check["status"] == "ok"
    assert str(exiftool) in check["detail"]


def test_present_but_broken_tool_reports_fixable(tmp_path: Path, monkeypatch) -> None:
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    convert = env_bin / "convert"
    convert.write_text("#!/bin/sh\nexit 127\n")  # simulates missing shared library
    convert.chmod(0o755)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", env_bin)
    check = doctor._conda_tool_check("imagemagick", "test")
    assert check["status"] == "fixable"
    assert "fails to run" in check["detail"]
    assert check["install"]["kind"] == "conda"


def test_conda_install_creates_then_solves_union(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)

        class Done:
            returncode = 0
            stdout = "installed"
            stderr = ""

        return Done()

    fake_mamba = tmp_path / "micromamba"
    fake_mamba.write_text("#!/bin/sh\n")
    fake_mamba.chmod(0o755)
    monkeypatch.setattr(doctor, "MICROMAMBA_LOCAL", fake_mamba)
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path)
    monkeypatch.setattr(doctor, "TOOLS_ENV", tmp_path / "env")
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", tmp_path / "env" / "bin")
    monkeypatch.setattr(doctor, "_run_supervised", fake_run)
    monkeypatch.setattr(doctor, "_verify_conda_tool", lambda name: None)

    result = doctor.install_dependency("exiftool", log=OperationLog(tmp_path / "logs"))
    assert result["ok"] is True
    mamba_calls = [call for call in calls if call and call[0] == str(fake_mamba)]
    assert mamba_calls[0][1] == "create"  # env does not exist yet
    assert "conda-forge" in mamba_calls[0]
    assert "exiftool" in mamba_calls[0]

    # env now exists with exiftool present: the next install must re-solve both
    # tools in one transaction so the env stays consistent.
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    (env_bin / "exiftool").write_text("#!/bin/sh\nexit 0\n")
    result = doctor.install_dependency("exiv2", log=OperationLog(tmp_path / "logs"))
    assert result["ok"] is True
    mamba_calls = [call for call in calls if call and call[0] == str(fake_mamba)]
    assert mamba_calls[1][1] == "install"
    assert "exiv2" in mamba_calls[1]
    assert "exiftool" in mamba_calls[1]  # union solve


def test_failed_verification_marks_install_failed(tmp_path: Path, monkeypatch) -> None:
    def fake_run(command, **kwargs):
        class Done:
            returncode = 0
            stdout = "installed"
            stderr = ""

        return Done()

    fake_mamba = tmp_path / "micromamba"
    fake_mamba.write_text("#!/bin/sh\n")
    fake_mamba.chmod(0o755)
    monkeypatch.setattr(doctor, "MICROMAMBA_LOCAL", fake_mamba)
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path)
    monkeypatch.setattr(doctor, "TOOLS_ENV", tmp_path / "env")
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", tmp_path / "env" / "bin")
    monkeypatch.setattr(doctor, "_run_supervised", fake_run)

    result = doctor.install_dependency("imagemagick", log=OperationLog(tmp_path / "logs"))
    assert result["ok"] is False
    assert "verification failed" in result["output"].lower()


def test_activate_tools_env_prepends_path(tmp_path: Path, monkeypatch) -> None:
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", env_bin)
    monkeypatch.setenv("PATH", "/usr/bin")
    assert doctor.activate_tools_env() is True
    assert os.environ["PATH"].startswith(str(env_bin))
    doctor.activate_tools_env()
    assert os.environ["PATH"].count(str(env_bin)) == 1  # idempotent


def test_micromamba_url_matches_architecture(monkeypatch) -> None:
    monkeypatch.setattr(doctor.platform, "machine", lambda: "x86_64")
    assert "linux-64" in doctor._micromamba_download_url()
    monkeypatch.setattr(doctor.platform, "machine", lambda: "aarch64")
    assert "linux-aarch64" in doctor._micromamba_download_url()


def test_mm3d_missing_has_manual_guidance(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path / "tools")
    monkeypatch.setattr(doctor, "MICMAC_ROOT", tmp_path / "none")
    monkeypatch.setattr(doctor, "BUNDLED_MM3D", tmp_path / "none" / "bin" / "mm3d")
    monkeypatch.setattr(doctor, "SOURCE_CHECKOUT_MM3D", tmp_path / "none" / "source" / "bin" / "mm3d")
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    status = doctor._mm3d_check()
    assert status["status"] == "missing"
    assert "micmac" in status["install"]["action"].lower()
    result = doctor.install_dependency("mm3d", log=OperationLog(tmp_path / "logs"))
    assert result["ok"] is False


def test_missing_mm3d_offers_pinned_automatic_source_build(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(doctor, "MICMAC_ROOT", tmp_path / "none")
    monkeypatch.setattr(doctor, "BUNDLED_MM3D", tmp_path / "none" / "bin" / "mm3d")
    monkeypatch.setattr(doctor, "SOURCE_CHECKOUT_MM3D", tmp_path / "none" / "source" / "bin" / "mm3d")
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(doctor.platform, "machine", lambda: "x86_64")

    status = doctor._mm3d_check()

    assert status["status"] == "missing"
    assert status["install"]["kind"] == "source-build"
    assert status["install"]["requires_approval"] is True
    assert status["install"]["source"]["commit"] == doctor.MICMAC_SOURCE_COMMIT
    assert len(status["install"]["source"]["sha256"]) == 64
    assert status["install"]["storage"]["working_space_bytes"] >= 8 * 1024**3


def test_source_checkout_micmac_is_detected_without_becoming_install_target(tmp_path: Path, monkeypatch) -> None:
    source_mm3d = tmp_path / "orthoGEN" / "micmac" / "bin" / "mm3d"
    source_mm3d.parent.mkdir(parents=True)
    source_mm3d.write_text("#!/bin/sh\nprintf 'MicMac Tapioca Tapas Malt\\n'\n", encoding="utf-8")
    source_mm3d.chmod(0o755)
    monkeypatch.setattr(doctor, "BUNDLED_MM3D", tmp_path / "managed" / "micmac" / "bin" / "mm3d")
    monkeypatch.setattr(doctor, "SOURCE_CHECKOUT_MM3D", source_mm3d)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)

    status = doctor._mm3d_check()

    assert status["status"] == "ok"
    assert str(source_mm3d) in status["detail"]
    assert doctor.MICMAC_ROOT == doctor.MANAGED_MICMAC_ROOT


def test_managed_artifacts_fail_closed_on_unknown_platform(monkeypatch) -> None:
    monkeypatch.setattr(doctor.platform, "system", lambda: "Plan9")
    monkeypatch.setattr(doctor.platform, "machine", lambda: "mystery")

    with pytest.raises(RuntimeError, match="unsupported"):
        doctor._micromamba_artifact()
    offer = doctor._micmac_install_offer()
    assert offer["kind"] == "unsupported"
    assert offer["requires_approval"] is False


def test_gdal_readiness_requires_translate_and_warp(tmp_path: Path, monkeypatch) -> None:
    env_bin = tmp_path / "env" / "bin"
    env_bin.mkdir(parents=True)
    for name in ("gdal_translate", "gdalwarp"):
        executable = env_bin / name
        executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        executable.chmod(0o755)
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path)
    monkeypatch.setattr(doctor, "TOOLS_ENV_BIN", env_bin)

    ready = doctor._gdal_check()
    assert ready["status"] == "ok"
    assert set(ready["capability_probe"]["executables"]) == {"gdal_translate", "gdalwarp"}

    (env_bin / "gdalwarp").unlink()
    broken = doctor._gdal_check()
    assert broken["status"] == "fixable"
    assert broken["capability_probe"]["missing_or_broken"] == "gdalwarp"


def test_verified_download_rejects_checksum_mismatch(tmp_path: Path, monkeypatch) -> None:
    payload = b"pinned artifact"

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(doctor.urllib.request, "urlopen", lambda *_args, **_kwargs: Response(payload))
    destination = tmp_path / "artifact.tar.bz2"
    expected = hashlib.sha256(payload).hexdigest()

    doctor._download_verified("https://example.invalid/artifact", destination, expected, max_bytes=1024)
    assert destination.read_bytes() == payload

    destination.unlink()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        doctor._download_verified("https://example.invalid/artifact", destination, "0" * 64, max_bytes=1024)
    assert not destination.exists()


def _learned_model_artifacts(payloads: tuple[bytes, bytes]) -> tuple[dict, ...]:
    filenames = ("aliked-n16rot.onnx", "bruteforce-matcher.onnx")
    return tuple(
        {
            "name": filename,
            "filename": filename,
            "url": f"https://example.invalid/{filename}",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "max_bytes": 1024,
        }
        for filename, payload in zip(filenames, payloads, strict=True)
    )


def _write_colmap_learned_runtime(env: Path) -> None:
    provider = env / "lib" / "libonnxruntime_providers_cuda.so"
    provider.parent.mkdir(parents=True)
    provider.write_bytes(b"provider")
    metadata = env / "conda-meta"
    metadata.mkdir(parents=True)
    for name, version in doctor._COLMAP_LEARNED_RUNTIME_PACKAGES.items():
        (metadata / f"{name}.json").write_text(
            json.dumps({"name": name, "version": version}),
            encoding="utf-8",
        )


def test_colmap_environment_pins_aliked_cuda_runtime() -> None:
    assert "cuda-version=12.9" in doctor.COLMAP_SPECS
    assert "libcufft=11.4.1.4" in doctor.COLMAP_SPECS
    assert "cudnn=9.10.2.21" in doctor.COLMAP_SPECS
    artifacts = {item["filename"]: item for item in doctor.COLMAP_LEARNED_MODELS}
    assert artifacts["aliked-n16rot.onnx"]["sha256"] == "39c423d0a6f03d39ec89d3d1d61853765c2fb6a8b8381376c703e5758778a547"
    assert artifacts["bruteforce-matcher.onnx"]["sha256"] == "3c1282f96d83f5ffc861a873298d08bbe5219f59af59223f5ceab5c41a182a47"
    assert all("lightglue" not in str(item["filename"]).lower() for item in doctor.COLMAP_LEARNED_MODELS)


def test_colmap_learned_readiness_is_offline_and_fails_for_missing_models(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "env_colmap"
    model_root = tmp_path / "models"
    _write_colmap_learned_runtime(env)
    monkeypatch.setattr(doctor, "COLMAP_ENV", env)
    monkeypatch.setattr(doctor, "COLMAP_MODEL_ROOT", model_root)
    monkeypatch.setattr(
        doctor,
        "_run_probe",
        lambda *_args, **_kwargs: type(
            "Probe",
            (),
            {
                "returncode": 0,
                "stdout": "libcufft.so.11 => /managed/libcufft.so.11\nlibcudnn.so.9 => /managed/libcudnn.so.9",
                "stderr": "",
            },
        )(),
    )
    monkeypatch.setattr(
        doctor.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: pytest.fail("readiness checks must never download models"),
    )

    result = doctor._colmap_learned_recovery_check()

    assert result["ok"] is False
    assert {item["status"] for item in result["models"]} == {"missing"}
    assert "aliked-n16rot.onnx is missing" in result["detail"]
    assert not model_root.exists()


def test_colmap_learned_readiness_verifies_models_and_runtime(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "env_colmap"
    model_root = tmp_path / "models"
    payloads = (b"feature model", b"matcher model")
    artifacts = _learned_model_artifacts(payloads)
    _write_colmap_learned_runtime(env)
    model_root.mkdir(parents=True)
    for artifact, payload in zip(artifacts, payloads, strict=True):
        (model_root / artifact["filename"]).write_bytes(payload)
    monkeypatch.setattr(doctor, "COLMAP_ENV", env)
    monkeypatch.setattr(doctor, "COLMAP_MODEL_ROOT", model_root)
    monkeypatch.setattr(doctor, "COLMAP_LEARNED_MODELS", artifacts)
    monkeypatch.setattr(
        doctor,
        "_run_probe",
        lambda *_args, **_kwargs: type(
            "Probe",
            (),
            {
                "returncode": 0,
                "stdout": "libcufft.so.11 => /managed/libcufft.so.11\nlibcudnn.so.9 => /managed/libcudnn.so.9",
                "stderr": "",
            },
        )(),
    )

    ready = doctor._colmap_learned_recovery_check()
    assert ready["ok"] is True
    assert all(item["status"] == "ok" for item in ready["models"])

    (model_root / "aliked-n16rot.onnx").write_bytes(b"tampered")
    corrupt = doctor._colmap_learned_recovery_check()
    assert corrupt["ok"] is False
    assert "failed SHA-256 verification" in corrupt["detail"]


def test_colmap_learned_readiness_includes_approved_repair_offer(monkeypatch) -> None:
    monkeypatch.setattr(
        doctor,
        "_colmap_learned_recovery_check",
        lambda: {"ok": False, "detail": "verified recovery model is missing"},
    )
    monkeypatch.setattr(
        doctor,
        "_colmap_install_offer",
        lambda *, repair: {"requires_approval": True, "repair": repair},
    )

    result = doctor.colmap_learned_recovery_readiness()

    assert result == {
        "ok": False,
        "detail": "verified recovery model is missing",
        "install": {"requires_approval": True, "repair": True},
    }


def test_colmap_readiness_blocks_with_approved_repair_when_aliked_is_not_ready(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / "env_colmap"
    executable = env / "bin" / "colmap"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(doctor, "COLMAP_ENV", env)
    monkeypatch.setattr(doctor, "_gpu_present", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_colmap_learned_recovery_check",
        lambda: {"ok": False, "detail": "ALIKED recovery is not ready: models are missing."},
    )
    import dronestrata.hardware as hardware

    monkeypatch.setattr(
        hardware,
        "probe_colmap_cuda",
        lambda _path: {"usable": True, "version": doctor.COLMAP_VERSION, "detail": "CUDA SIFT passed"},
    )

    status = doctor._colmap_check()

    assert status["status"] == "fixable"
    assert "safe forest recovery is unavailable" in status["detail"]
    assert status["install"]["requires_approval"] is True
    assert {item["filename"] for item in status["install"]["models"]} == {
        "aliked-n16rot.onnx",
        "bruteforce-matcher.onnx",
    }


def test_colmap_learned_model_download_requires_approved_install(tmp_path: Path, monkeypatch) -> None:
    payloads = (b"feature model", b"matcher model")
    artifacts = _learned_model_artifacts(payloads)
    model_root = tmp_path / "models"
    monkeypatch.setattr(doctor, "COLMAP_MODEL_ROOT", model_root)
    monkeypatch.setattr(doctor, "COLMAP_LEARNED_MODELS", artifacts)
    monkeypatch.setattr(doctor, "_emit_install_progress", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(doctor, "_INSTALL_CONTEXT", None)
    with pytest.raises(RuntimeError, match="approved managed dependency install"):
        doctor._install_colmap_learned_models(OperationLog(tmp_path / "unapproved-logs"))

    downloads: list[tuple[str, Path, str, int]] = []

    def verified_download(url, destination, expected_sha256, *, max_bytes):
        artifact_index = next(index for index, artifact in enumerate(artifacts) if artifact["url"] == url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payloads[artifact_index])
        assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected_sha256
        downloads.append((url, destination, expected_sha256, max_bytes))

    monkeypatch.setattr(doctor, "_download_verified", verified_download)
    monkeypatch.setattr(doctor, "_INSTALL_CONTEXT", {"job_id": "approved", "dependency": "colmap"})

    installed = doctor._install_colmap_learned_models(OperationLog(tmp_path / "approved-logs"))

    assert len(downloads) == 2
    assert len(installed) == 2
    assert all(Path(item["path"]).is_file() for item in installed)


def test_managed_cache_cleanup_and_uninstall_are_scoped(tmp_path: Path, monkeypatch) -> None:
    tools = tmp_path / ".dronestrata_tools"
    cache = tools / "cache"
    engine = tools / "env_colmap"
    cache.mkdir(parents=True)
    engine.mkdir(parents=True)
    (cache / "archive").write_bytes(b"cache")
    (engine / "binary").write_bytes(b"engine")
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tools)
    monkeypatch.setattr(doctor, "TOOLS_CACHE", cache)
    doctor._record_installation("colmap", {"version": "test", "source": "test", "paths": [str(engine)]})

    cleaned = doctor.cleanup_dependency_cache(log=OperationLog(tmp_path / "logs"))
    removed = doctor.uninstall_dependency("colmap", log=OperationLog(tmp_path / "logs"))

    assert cleaned["freed_bytes"] == len(b"cache")
    assert removed["ok"] is True
    assert not engine.exists()
    assert tmp_path.exists()


def test_verified_complete_colmap_route_is_ready_without_micmac(monkeypatch) -> None:
    def check(status: str, detail: str):
        return lambda: {"status": status, "detail": detail, "version": None, "purpose": "test", "install": None}

    monkeypatch.setattr(
        doctor,
        "_REGISTRY",
        {
            "python": ("Python", True, check("ok", "ready")),
            "pillow": ("Pillow", True, check("ok", "ready")),
            "exifread": ("Exif", True, check("ok", "ready")),
            "mm3d": ("MicMac", False, check("missing", "not installed")),
            "make": ("Make", False, check("missing", "not installed")),
            "gdal": ("GDAL", False, check("ok", "product raster tools passed")),
            "pdal": ("PDAL", False, check("ok", "point-cloud tools passed")),
            "exiftool": ("ExifTool", False, check("missing", "not installed")),
            "exiv2": ("Exiv2", False, check("missing", "not installed")),
            "imagemagick": ("ImageMagick", False, check("missing", "not installed")),
            "colmap": ("COLMAP", False, check("ok", "CUDA probe passed")),
            "odm": ("ODM", False, check("unavailable", "not installed")),
        },
    )

    status = doctor.dependency_status()

    assert status["ok"] is True
    assert status["engine_readiness"]["recommended_engine"] == "colmap"
    assert status["engine_readiness"]["engines"]["micmac"]["usable"] is False
    assert next(item for item in status["checks"] if item["name"] == "mm3d")["required_for"] == ["micmac"]


def test_cpu_route_requires_complete_micmac_toolchain(monkeypatch) -> None:
    def check(status: str):
        return lambda: {"status": status, "detail": status, "version": None, "purpose": "test", "install": None}

    monkeypatch.setattr(
        doctor,
        "_REGISTRY",
        {
            "python": ("Python", True, check("ok")),
            "pillow": ("Pillow", True, check("ok")),
            "exifread": ("Exif", True, check("ok")),
            "mm3d": ("MicMac", False, check("ok")),
            "make": ("Make", False, check("missing")),
            "gdal": ("GDAL", False, check("ok")),
            "pdal": ("PDAL", False, check("missing")),
            "exiftool": ("ExifTool", False, check("ok")),
            "exiv2": ("Exiv2", False, check("ok")),
            "imagemagick": ("ImageMagick", False, check("ok")),
            "colmap": ("COLMAP", False, check("unavailable")),
            "odm": ("ODM", False, check("unavailable")),
        },
    )

    blocked = doctor.dependency_status()
    assert blocked["ok"] is False
    assert blocked["engine_readiness"]["engines"]["micmac"]["blockers"][0]["name"] == "make"

    doctor._REGISTRY["make"] = ("Make", False, check("ok"))
    ready = doctor.dependency_status()
    assert ready["ok"] is True
    assert ready["engine_readiness"]["recommended_engine"] == "micmac"


def test_dependency_install_status_is_durable_and_reports_progress(tmp_path: Path, monkeypatch) -> None:
    updates: list[dict] = []
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path / "tools")
    monkeypatch.setattr(doctor, "_install_storage", lambda _name: None)
    monkeypatch.setattr(doctor, "_run_remediation", lambda _name, _log: {"ok": True, "output": "verified"})
    monkeypatch.setattr(doctor, "dependency_status", lambda: {"ok": True, "summary": "ready"})

    result = doctor.install_dependency(
        "pillow",
        log=OperationLog(tmp_path / "logs"),
        progress=updates.append,
    )
    status = doctor.dependency_install_status()

    assert result["ok"] is True
    assert status["state"] == "completed"
    assert status["progress_pct"] == 100
    assert status["dependency"] == "pillow"
    assert updates[0]["phase"] == "preflight"
    assert updates[-1]["state"] == "completed"


def test_orphaned_dependency_install_becomes_retryable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path / "tools")
    doctor.atomic_write_json(
        doctor._install_status_path(),
        {
            "schema": "dronestrata.dependency-install.v1",
            "state": "running",
            "pid": 999_999_999,
            "dependency": "mm3d",
            "progress_pct": 62,
        },
    )

    status = doctor.dependency_install_status()

    assert status["state"] == "interrupted"
    assert status["retryable"] is True
    assert status["running"] is False


@pytest.mark.skipif(os.name != "posix", reason="process-group assertion is POSIX-specific")
def test_cancel_install_stops_subprocess_group_and_allows_retry(tmp_path: Path, monkeypatch) -> None:
    tools = tmp_path / "tools"
    parent_ready = tmp_path / "parent-ready"
    delayed_child_output = tmp_path / "child-survived"
    results: list[dict] = []
    monkeypatch.setattr(doctor, "TOOLS_ROOT", tools)
    monkeypatch.setattr(doctor, "_install_storage", lambda _name: None)
    monkeypatch.setattr(doctor, "dependency_status", lambda: {"ok": True, "summary": "ready"})

    child_code = (
        "import time; from pathlib import Path; "
        "time.sleep(1.0); "
        f"Path({str(delayed_child_output)!r}).write_text('survived')"
    )
    parent_code = (
        "import subprocess, sys, time; from pathlib import Path; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"Path({str(parent_ready)!r}).write_text(str(child.pid)); "
        "time.sleep(30)"
    )

    def blocking_remediation(_name, _log):
        doctor._run_supervised([sys.executable, "-c", parent_code], timeout=60)
        return {"ok": True, "output": "unexpected completion"}

    monkeypatch.setattr(doctor, "_run_remediation", blocking_remediation)
    worker = threading.Thread(
        target=lambda: results.append(doctor.install_dependency("pillow", log=OperationLog(tmp_path / "logs")))
    )
    worker.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not parent_ready.exists():
        time.sleep(0.02)
    assert parent_ready.exists()
    running = doctor.dependency_install_status()
    while time.monotonic() < deadline and not running.get("active_child_pid"):
        time.sleep(0.02)
        running = doctor.dependency_install_status()
    assert running["state"] == "running"
    assert running["active_child_pid"] > 0
    assert running["active_child_pgid"] != os.getpgrp()

    cancellation = doctor.cancel_dependency_install()
    worker.join(timeout=5)

    assert cancellation["ok"] is True
    assert not worker.is_alive()
    assert results[0]["cancelled"] is True
    final = doctor.dependency_install_status()
    assert final["state"] == "cancelled"
    assert final["retryable"] is True
    time.sleep(1.2)
    assert not delayed_child_output.exists(), "cancellation must terminate descendants, not only their parent"

    monkeypatch.setattr(doctor, "_run_remediation", lambda _name, _log: {"ok": True, "output": "verified"})
    retry = doctor.install_dependency("pillow", log=OperationLog(tmp_path / "retry-logs"))
    assert retry["ok"] is True
    assert doctor.dependency_install_status()["state"] == "completed"


def test_cancel_install_closes_active_download_and_removes_partial_file(tmp_path: Path, monkeypatch) -> None:
    entered_read = threading.Event()
    response_closed = threading.Event()
    destination = tmp_path / "artifact"
    results: list[dict] = []

    class BlockingResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

        def read(self, _size):
            entered_read.set()
            response_closed.wait(timeout=10)
            raise OSError("response closed")

        def close(self):
            response_closed.set()

    monkeypatch.setattr(doctor, "TOOLS_ROOT", tmp_path / "tools")
    monkeypatch.setattr(doctor, "_install_storage", lambda _name: None)
    monkeypatch.setattr(doctor.urllib.request, "urlopen", lambda *_args, **_kwargs: BlockingResponse())

    def download_remediation(_name, _log):
        doctor._download_verified("https://example.invalid/artifact", destination, "0" * 64, max_bytes=1024)
        return {"ok": True}

    monkeypatch.setattr(doctor, "_run_remediation", download_remediation)
    worker = threading.Thread(
        target=lambda: results.append(doctor.install_dependency("pillow", log=OperationLog(tmp_path / "logs")))
    )
    worker.start()
    assert entered_read.wait(timeout=5)

    cancellation = doctor.cancel_dependency_install()
    worker.join(timeout=5)

    assert cancellation["cancel_requested"] is True
    assert response_closed.is_set()
    assert not worker.is_alive()
    assert results[0]["cancelled"] is True
    assert doctor.dependency_install_status()["state"] == "cancelled"
    assert not destination.exists()
    assert not list(destination.parent.glob(f".{destination.name}.tmp-*"))
