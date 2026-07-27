# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import importlib
import io
from email.message import Message

import pytest

from dronestrata import app_server, photo_map_engine, plugins
from dronestrata.plugins import PluginRegistry, load_plugins


class _FakeEntryPoint:
    def __init__(self, name: str, register) -> None:
        self.name = name
        self._register = register

    def load(self):
        return self._register


class _TurboAdapter:
    name = "turbo"
    label = "Turbo"
    working_space_multiplier = 11

    def available(self) -> bool:
        return True

    def restart_support(self) -> dict:
        return {"supported": False, "mode": "retry_new_run", "reason": "Retry creates a fresh run."}

    def run(self, images_dir, config, *, stop_event, run_id):
        yield {"stage": "prepare_dataset", "message": "noop"}


def _handler_shell(path: str, *, method: str = "POST", body: bytes = b"", client: str = "203.0.113.9"):
    handler = object.__new__(app_server.DroneStrataHandler)
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.requestline = f"{method} {path} HTTP/1.1"
    handler.client_address = (client, 40000)
    headers = Message()
    headers["Content-Length"] = str(len(body))
    if body:
        headers["Content-Type"] = "application/json"
    handler.headers = headers
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    handler.close_connection = True
    return handler


def _status_line(handler) -> bytes:
    return handler.wfile.getvalue().split(b"\r\n", 1)[0]


def test_no_plugins_keeps_registry_empty_and_builtin_catalog_exact(monkeypatch) -> None:
    registry = PluginRegistry()
    report = load_plugins(registry=registry, entry_points=[])

    assert report == []
    assert registry.routes_get == {} and registry.routes_post == {}
    assert registry.engines == {} and registry.exporters == {}
    assert photo_map_engine.engine_names() == ["colmap", "micmac", "odm"]
    assert photo_map_engine.engine_working_space_multiplier("colmap") == 12
    assert photo_map_engine.engine_working_space_multiplier("odm") == 9
    assert photo_map_engine.engine_working_space_multiplier("micmac") == 7

    monkeypatch.setattr(app_server, "environment_summary", lambda: {})
    status = app_server._project_status()
    assert status["engines"]["map_build"]["available_engines"] == ["colmap", "micmac", "odm"]
    assert status["license"] == "AGPL-3.0-or-later"
    assert status["source_url"] == "https://github.com/aleff-ferreira/dronestrata"


def test_broken_plugin_is_logged_and_skipped_while_good_plugin_registers() -> None:
    events: list[tuple[str, str]] = []

    class _Recorder:
        def record(self, event: str, message: str, **details) -> None:
            events.append((event, str(details.get("plugin"))))

    saved_context = dict(plugins.REGISTRY._context)
    plugins.install_context(log=lambda: _Recorder())
    try:
        registry = PluginRegistry()

        def broken(_registry) -> None:
            raise RuntimeError("broken plugin")

        def good(target: PluginRegistry) -> None:
            target.register_post_route("/api/pro/export", lambda handler, parsed, payload: None)

        report = load_plugins(
            registry=registry,
            entry_points=[_FakeEntryPoint("broken", broken), _FakeEntryPoint("good", good)],
        )
    finally:
        plugins.REGISTRY._context.clear()
        plugins.REGISTRY._context.update(saved_context)

    assert report == [
        {"plugin": "broken", "ok": False, "error": "broken plugin"},
        {"plugin": "good", "ok": True},
    ]
    assert "/api/pro/export" in registry.routes_post
    assert ("plugin_load_failed", "broken") in events


def test_plugin_discovery_failure_is_reported_not_raised() -> None:
    class _ExplodingEntryPoints:
        def __iter__(self):
            raise RuntimeError("metadata backend unavailable")

    report = load_plugins(registry=PluginRegistry(), entry_points=_ExplodingEntryPoints())

    assert report == [{"plugin": "<discovery>", "ok": False, "error": "metadata backend unavailable"}]


def _configured_security(tmp_path):
    from dronestrata.local_security import ServerSecurity

    security = ServerSecurity(token_path=tmp_path / "server_token")
    security.configure("127.0.0.1", 8877)
    return security


def test_plugin_route_is_rejected_without_pairing_auth(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_server, "SECURITY", _configured_security(tmp_path))
    calls: list[object] = []
    monkeypatch.setitem(plugins.REGISTRY.routes_post, "/api/pro/export", lambda handler, parsed, payload: calls.append(payload))

    handler = _handler_shell("/api/pro/export", body=b'{"x": 1}')
    handler.do_POST()

    assert b"401" in _status_line(handler)
    assert calls == []


def test_plugin_get_route_is_rejected_without_pairing_auth(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(app_server, "SECURITY", _configured_security(tmp_path))
    calls: list[object] = []
    monkeypatch.setitem(plugins.REGISTRY.routes_get, "/api/pro/status", lambda handler, parsed, payload: calls.append(parsed))

    handler = _handler_shell("/api/pro/status", method="GET")
    handler.do_GET()

    assert b"401" in _status_line(handler)
    assert calls == []


def test_plugin_route_dispatches_after_auth_and_unknown_path_stays_404(monkeypatch) -> None:
    class _AllowAll:
        def authorize(self, _ip, _headers, _path) -> bool:
            return True

    monkeypatch.setattr(app_server, "SECURITY", _AllowAll())
    seen: dict[str, object] = {}

    def route(handler, parsed, payload) -> None:
        seen["payload"] = payload
        handler._json(200, {"ok": True})

    monkeypatch.setitem(plugins.REGISTRY.routes_post, "/api/pro/export", route)

    dispatched = _handler_shell("/api/pro/export", body=b'{"x": 1}')
    dispatched.do_POST()
    unknown = _handler_shell("/api/pro/unknown", body=b"{}")
    unknown.do_POST()

    assert seen["payload"] == {"x": 1}
    assert b"200" in _status_line(dispatched)
    assert b"404" in _status_line(unknown)


def test_plugin_engine_extends_catalog_allowlist_and_multiplier(monkeypatch) -> None:
    # Resolve the live module the same way the plugin seam does at call time:
    # another test legitimately re-imports dronestrata modules, so a binding
    # captured at collection time can be a stale duplicate.
    live = importlib.import_module("dronestrata.photo_map_engine")
    monkeypatch.setattr(live, "_PLUGIN_ENGINES", {})
    registry = PluginRegistry()
    registry.register_engine("turbo", _TurboAdapter())

    assert live.engine_names() == ["colmap", "micmac", "odm", "turbo"]
    assert live.engine_working_space_multiplier("turbo") == 11
    config = live.config_from_payload({"engine": "turbo"})
    assert config.engine == "turbo"
    plan = live.build_map_command_plan(["a.jpg", "b.jpg", "c.jpg"], config)
    assert plan["engine"] == "turbo"
    assert plan["commands"]

    with pytest.raises(ValueError):
        registry.register_engine("colmap", _TurboAdapter())
    with pytest.raises(ValueError):
        live.config_from_payload({"engine": "warp"})


def test_plugin_dependency_extends_doctor_and_engine_readiness(monkeypatch) -> None:
    dependency_doctor = importlib.import_module("dronestrata.dependency_doctor")
    monkeypatch.setattr(dependency_doctor, "_REGISTRY", dict(dependency_doctor._REGISTRY))
    monkeypatch.setattr(dependency_doctor, "_REQUIRED_FOR", dict(dependency_doctor._REQUIRED_FOR))
    monkeypatch.setattr(dependency_doctor, "_PLUGIN_ENGINE_DEPENDENCIES", {})

    registry = PluginRegistry()
    registry.register_dependency(
        "turbo-cli",
        "Turbo CLI",
        lambda: {"status": "ok", "detail": "", "version": "1.0", "install": None},
        required_for=["turbo"],
        engine="turbo",
    )

    assert "turbo-cli" in dependency_doctor._REGISTRY
    assert dependency_doctor._REQUIRED_FOR["turbo-cli"] == ["turbo"]
    with pytest.raises(ValueError):
        registry.register_dependency("turbo-cli", "Duplicate", lambda: {"status": "ok", "detail": ""})

    checks = [
        {"name": "turbo-cli", "label": "Turbo CLI", "status": "ok", "detail": "", "required_for": ["turbo"]},
    ]
    readiness = dependency_doctor._engine_readiness(checks)
    assert readiness["engines"]["turbo"]["usable"] is True
    assert readiness["engines"]["turbo"]["required_dependencies"] == ["turbo-cli"]
