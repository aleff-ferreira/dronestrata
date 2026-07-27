# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import builtins
import importlib
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_required_manifests_do_not_force_gradio() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = "\n".join(pyproject["project"].get("dependencies", []))
    legacy_requirements = (ROOT / "orthoGEN" / "requirements.txt").read_text(encoding="utf-8")

    assert "gradio" not in deps.lower()
    assert "gradio" not in legacy_requirements.lower()
    assert "Pillow" in deps
    assert "exifread" in deps


def test_core_imports_raise_if_gradio_is_touched(monkeypatch) -> None:
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "gradio" or name.startswith("gradio."):
            raise AssertionError("dronestrata runtime attempted to import Gradio")
        return real_import(name, globals, locals, fromlist, level)

    for module_name in [
        "dronestrata.photo_map_engine",
        "dronestrata.capture_success",
        "dronestrata.app_server",
        "dronestrata.flight_package",
        "dronestrata.operator_journey",
    ]:
        sys.modules.pop(module_name, None)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    for module_name in [
        "dronestrata.photo_map_engine",
        "dronestrata.capture_success",
        "dronestrata.app_server",
        "dronestrata.flight_package",
        "dronestrata.operator_journey",
    ]:
        importlib.import_module(module_name)


def test_cli_help_runs_without_gradio() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "dronestrata", "--help"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    assert result.returncode == 0
    assert "Native drone flight design" in result.stdout
    assert "gradio" not in (result.stdout + result.stderr).lower()
