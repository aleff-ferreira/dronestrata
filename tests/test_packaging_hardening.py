# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import importlib
import tomllib
import socket
import sys
from pathlib import Path

import pytest

from dronestrata.safe_ops import RuntimeInstanceLock, select_server_port


def test_wheel_configuration_contains_runtime_siblings_and_assets() -> None:
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    setuptools = config["tool"]["setuptools"]
    package_find = setuptools["packages"]["find"]
    package_data = setuptools["package-data"]

    assert setuptools["include-package-data"] is False
    assert {"dronestrata*", "drone_mission_gen_codex*", "orthoGEN*"} <= set(package_find["include"])
    assert "orthoGEN.micmac*" in package_find["exclude"]
    assert "profiles/*.json" in package_data["drone_mission_gen_codex"]
    assert "web/assets/*.js" in package_data["drone_mission_gen_codex"]
    assert "web/assets/*.png" in package_data["drone_mission_gen_codex"]
    assert "web/media/*.png" in package_data["dronestrata"]
    assert Path("drone_mission_gen_codex/__init__.py").is_file()
    assert Path("orthoGEN/__init__.py").is_file()
    assert "CleanBuildPy" in Path("setup.py").read_text(encoding="utf-8")


def test_install_and_runner_use_local_noneditable_runtime() -> None:
    install = Path("install.sh").read_text(encoding="utf-8")
    runner = Path("start.sh").read_text(encoding="utf-8")

    assert "--no-cache-dir" in install
    assert ' -e "' not in install
    assert "GETPIP_SHA256=" in install
    assert "automatic map-engine installation is not verified" in install
    assert "creating its private environment" in runner
    assert "sys.version_info >= (3, 11)" in install
    assert "sys.version_info >= (3, 11)" in runner
    assert '"Pillow": "12.3.0"' in runner
    assert "launcher_main" in runner
    assert "MANAGED_TOOLS_ROOT" in runner
    assert "$TOOLS_ROOT/env_micmac_build/bin" in runner
    assert 'cd "$HERE"' in runner


def test_project_is_agpl_dual_licensed() -> None:
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    project = config["project"]

    assert project["license"] == "AGPL-3.0-or-later"
    assert project["license-files"] == ["LICENSE", "NOTICE", "COMMERCIAL.md"]
    assert config["tool"]["setuptools"]["include-package-data"] is False
    for name in project["license-files"]:
        assert Path(name).is_file()
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in Path("LICENSE").read_text(encoding="utf-8")
    assert "Copyright (C) 2026 Aleff Ferreira Francisco" in Path("LICENSE").read_text(encoding="utf-8")


def test_console_entry_uses_friendly_launcher() -> None:
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["scripts"]["dronestrata"] == "dronestrata.safe_ops:launcher_main"


def test_module_entry_is_import_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    import dronestrata.safe_ops as safe_ops

    def unexpected_launch(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("importing dronestrata.__main__ launched the UI")

    monkeypatch.setattr(safe_ops, "launcher_main", unexpected_launch)
    sys.modules.pop("dronestrata.__main__", None)
    module = importlib.import_module("dronestrata.__main__")

    assert callable(module.main)


def test_port_collision_selects_next_port_and_strict_mode_fails() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]

        selected, moved = select_server_port("127.0.0.1", port)
        assert moved is True
        assert selected != port
        with pytest.raises(OSError):
            select_server_port("127.0.0.1", port, strict=True)


def test_runtime_instance_lock_prevents_two_mutable_servers(tmp_path: Path) -> None:
    first = RuntimeInstanceLock(tmp_path)
    second = RuntimeInstanceLock(tmp_path)

    assert first.acquire() is True
    first.publish("127.0.0.1", 8877)
    assert second.acquire() is False
    assert second.existing()["port"] == 8877

    first.release()
    assert second.acquire() is True
    second.release()


def test_launcher_requires_explicit_plaintext_lan_override() -> None:
    from dronestrata.safe_ops import launcher_main

    assert launcher_main(["--host", "0.0.0.0", "--no-open"]) == 2


def test_legacy_planner_server_cannot_open_a_second_control_plane() -> None:
    from drone_mission_gen_codex.mission_planner.server import serve

    with pytest.raises(RuntimeError, match="standalone planner server was retired"):
        serve("unused-profile.json")
