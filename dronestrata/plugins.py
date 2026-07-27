# SPDX-License-Identifier: AGPL-3.0-or-later
"""Entry-point plugin seam.

Separately installed packages can extend dronestrata without forking it by
exposing an entry point in the ``dronestrata.plugins`` group::

    [project.entry-points."dronestrata.plugins"]
    pro = "dronestrata_pro.plugin:register"

Each entry point resolves to ``register(registry: PluginRegistry) -> None``.
With no plugins installed the registry stays empty and runtime behavior is
identical to a plain dronestrata installation. Plugin registration failures are
logged and never prevent the server from starting.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Protocol, runtime_checkable

PLUGIN_ENTRY_POINT_GROUP = "dronestrata.plugins"

# handler(http_handler, parsed_url, payload) -> None; payload is None for GET.
# Routes are dispatched only after the pairing-token authorization check.
RouteHandler = Callable[[Any, Any, Any], None]

# exporter(http_handler, payload, product_report) -> None; product_report is
# None for flight exports and the verified product report for map deliveries.
Exporter = Callable[[Any, Mapping[str, Any], Any], None]


@runtime_checkable
class EngineAdapter(Protocol):
    """Contract for a plugin map engine, modeled on the built-in ODM engine.

    ``run`` is a generator that yields the same status-update mappings the
    built-in engines emit (``stage``, ``message``, ``run_dir``, ``ortho_path``,
    ``product_status`` ...); the manager applies each update under its lock and
    enforces the common terminal product contract afterwards.
    """

    name: str
    label: str
    working_space_multiplier: int

    def available(self) -> bool: ...

    def restart_support(self) -> Mapping[str, Any]: ...

    def run(
        self,
        images_dir: str,
        config: Any,
        *,
        stop_event: threading.Event,
        run_id: str,
    ) -> Iterator[Mapping[str, Any]]: ...


@dataclass
class PluginRegistry:
    """Mutable extension surface handed to each plugin's register function."""

    routes_get: dict[str, RouteHandler] = field(default_factory=dict)
    routes_post: dict[str, RouteHandler] = field(default_factory=dict)
    engines: dict[str, EngineAdapter] = field(default_factory=dict)
    exporters: dict[str, Exporter] = field(default_factory=dict)
    dependency_checks: list[str] = field(default_factory=list)
    _context: dict[str, Callable[[], Any]] = field(default_factory=dict)

    # -- registration API used by plugins -------------------------------
    def register_get_route(self, path: str, handler: RouteHandler) -> None:
        self.routes_get[self._route_key(path)] = handler

    def register_post_route(self, path: str, handler: RouteHandler) -> None:
        self.routes_post[self._route_key(path)] = handler

    def register_engine(self, name: str, adapter: EngineAdapter) -> None:
        from . import photo_map_engine

        key = photo_map_engine.register_plugin_engine(name, adapter)
        self.engines[key] = adapter

    def register_exporter(self, name: str, exporter: Exporter) -> None:
        key = str(name).strip().lower()
        if not key:
            raise ValueError("Exporter name must not be empty.")
        if key in {"kmz", "instructions", "audit"}:
            raise ValueError(f"Exporter name {key!r} is reserved for built-in exports.")
        self.exporters[key] = exporter

    def register_dependency(
        self,
        name: str,
        label: str,
        check: Callable[[], Mapping[str, Any]],
        *,
        required_for: list[str] | None = None,
        engine: str | None = None,
        engine_dependencies: list[str] | None = None,
    ) -> None:
        """Add a system check to the dependency doctor.

        ``check`` follows the doctor contract and returns at least
        ``{"status": ..., "detail": ...}``. When ``engine`` is given, the named
        engine is added to the doctor's readiness report with
        ``engine_dependencies`` (defaulting to this check) as its blockers.
        """
        from . import dependency_doctor

        dependency_doctor.register_plugin_dependency(
            name,
            label,
            check,
            required_for=required_for,
        )
        if engine:
            dependency_doctor.register_plugin_engine_dependencies(
                engine, engine_dependencies if engine_dependencies is not None else [name]
            )
        self.dependency_checks.append(str(name))

    # -- host services (late-bound; never cache the returned objects) ----
    def get_log(self) -> Any:
        return self._context["log"]()

    def get_projects(self) -> Any:
        return self._context["projects"]()

    def get_security(self) -> Any:
        return self._context["security"]()

    def get_flight(self) -> Any:
        return self._context["flight"]()

    def get_files(self) -> Any:
        return self._context["files"]()

    def get_maps(self) -> Any:
        # MAPS is rebound by the server when an idle manager is reset, so the
        # live object must be resolved on every call, never captured once.
        return self._context["maps"]()

    @staticmethod
    def _route_key(path: str) -> str:
        key = str(path).strip()
        if not key.startswith("/api/"):
            raise ValueError("Plugin routes must live under /api/.")
        return key


REGISTRY = PluginRegistry()
_LOADED = False


def install_context(**getters: Callable[[], Any]) -> None:
    """Install late-binding getters for host services (called by the server)."""
    REGISTRY._context.update(getters)


def load_plugins(*, registry: PluginRegistry | None = None, entry_points: Any = None) -> list[dict[str, Any]]:
    """Load every ``dronestrata.plugins`` entry point exactly once per process.

    Returns a report of attempted plugins. A plugin that raises during load or
    registration is reported and logged, and the server keeps starting.
    """
    global _LOADED
    target = registry if registry is not None else REGISTRY
    if registry is None:
        if _LOADED:
            return []
        _LOADED = True
    report: list[dict[str, Any]] = []
    try:
        if entry_points is None:
            from importlib.metadata import entry_points as _entry_points

            entry_points = _entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
        candidates = list(entry_points)
    except Exception as exc:
        _log_failure("plugin discovery", exc)
        return [{"plugin": "<discovery>", "ok": False, "error": str(exc)}]
    for entry_point in candidates:
        plugin_name = str(getattr(entry_point, "name", entry_point))
        try:
            register = entry_point.load()
            register(target)
        except Exception as exc:
            _log_failure(plugin_name, exc)
            report.append({"plugin": plugin_name, "ok": False, "error": str(exc)})
            continue
        report.append({"plugin": plugin_name, "ok": True})
    return report


def _log_failure(plugin_name: str, exc: Exception) -> None:
    try:
        log = REGISTRY._context.get("log")
        recorder = log() if callable(log) else None
        if recorder is not None and hasattr(recorder, "record"):
            recorder.record(
                "plugin_load_failed",
                f"Plugin {plugin_name!r} failed to load and was skipped.",
                plugin=plugin_name,
                error=str(exc),
            )
    except Exception:
        pass
