# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path

from dronestrata import geo_output


def test_managed_gdal_edit_uses_sibling_python_after_relocation(tmp_path: Path, monkeypatch) -> None:
    managed = tmp_path / "managed tools"
    managed.mkdir()
    alias = tmp_path / "relocated"
    alias.symlink_to(managed, target_is_directory=True)
    monkeypatch.setattr(geo_output, "MANAGED_TOOLS_ROOT", alias)
    binary = managed / "env_colmap" / "bin"
    assert geo_output.gdal_edit_command(str(binary)) == [
        str(binary / "python"), "-I", "-B", str(binary / "gdal_edit.py"),
    ]


def test_system_gdal_keeps_its_own_launcher(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(geo_output, "MANAGED_TOOLS_ROOT", tmp_path / "managed")
    binary = tmp_path / "managed-other" / "bin"
    assert geo_output.gdal_edit_command(str(binary)) == [str(binary / "gdal_edit.py")]
