from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .paths import OP_LOG_DIR


PROJECT_SCHEMA_VERSION = 1
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_file(path: Path) -> str:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise RuntimeError(f"Photo changed while its dataset identity was being verified: {path.name}")
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        with staging.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        staging.chmod(0o600)
        os.replace(staging, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        staging.unlink(missing_ok=True)


class ProjectStore:
    """Durable source of truth for the local operator workflow.

    The store records evidence, not UI navigation. A dataset, mission, build,
    artifact, QA verdict, or acknowledged override can therefore survive a
    browser refresh and server restart without a manual "mark complete" step.
    """

    def __init__(
        self,
        root: str | Path = OP_LOG_DIR / "projects",
        *,
        recover_interrupted: bool = True,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.root.chmod(0o700)
        self.current_path = self.root / "current.json"
        self._lock = threading.RLock()
        self._state = self._load_or_create()
        if recover_interrupted:
            self._recover_interrupted_runs()

    @contextmanager
    def _process_lock(self) -> Iterator[None]:
        lock_path = self.root / ".lock"
        handle = lock_path.open("a+")
        try:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            handle.close()

    def _new_state(self, *, name: str = "Untitled mapping project") -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": PROJECT_SCHEMA_VERSION,
            "project_id": f"project-{uuid.uuid4().hex[:12]}",
            "name": name,
            "created_at": now,
            "updated_at": now,
            "dataset": None,
            "mission": None,
            "suggestion": None,
            "configuration": {"overrides": {}, "acknowledgements": []},
            "active_run_id": None,
            "runs": [],
            "artifacts": {},
        }

    def _load_or_create(self) -> dict[str, Any]:
        if self.current_path.is_file():
            try:
                value = json.loads(self.current_path.read_text(encoding="utf-8"))
                if isinstance(value, dict) and value.get("schema_version") == PROJECT_SCHEMA_VERSION:
                    return value
            except (OSError, ValueError):
                pass
            # Never erase the only copy of a damaged or future-schema project.
            # Preserve it for support/manual recovery before starting clean.
            try:
                corrupt = self.root / f"current.corrupt-{uuid.uuid4().hex[:10]}.json"
                os.replace(self.current_path, corrupt)
                corrupt.chmod(0o600)
            except OSError:
                pass
        value = self._new_state()
        _atomic_json(self.current_path, value)
        return value

    def _save(self) -> None:
        self._state["updated_at"] = _utc_now()
        with self._process_lock():
            _atomic_json(self.current_path, self._state)

    def _recover_interrupted_runs(self) -> None:
        changed = False
        for run in self._state.get("runs", []):
            # Construction happens once at server startup; any persisted running
            # flag is therefore orphaned even if the OS happened to reuse a PID.
            if run.get("running"):
                run["running"] = False
                run["status"] = "interrupted"
                run["product_status"] = run.get("product_status") or "not_published"
                run["message"] = "The server stopped while this run was active. Retry starts a fresh run and preserves this evidence."
                run["finished_at"] = _utc_now()
                changed = True
        if changed:
            self._save()

    def recover_interrupted_runs(self) -> None:
        """Recover orphaned runs only after the runtime singleton is held."""
        with self._lock:
            self._recover_interrupted_runs()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)

    def new_project(self, name: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self.current_path.is_file():
                archive = self.root / f"{self._state['project_id']}.json"
                _atomic_json(archive, self._state)
            project_name = (name or "Untitled mapping project").strip() or "Untitled mapping project"
            self._state = self._new_state(name=project_name[:120])
            self._save()
            return self.snapshot()

    @staticmethod
    def _project_summary(value: Mapping[str, Any], *, current: bool) -> dict[str, Any]:
        runs = value.get("runs") if isinstance(value.get("runs"), list) else []
        accepted = sum(
            1
            for run in runs
            if isinstance(run, Mapping) and run.get("product_status") in {"accepted", "accepted_with_override"}
        )
        dataset = value.get("dataset") if isinstance(value.get("dataset"), Mapping) else {}
        inspection = dataset.get("inspection") if isinstance(dataset.get("inspection"), Mapping) else {}
        return {
            "project_id": value.get("project_id"),
            "name": value.get("name") or "Untitled mapping project",
            "created_at": value.get("created_at"),
            "updated_at": value.get("updated_at"),
            "current": current,
            "run_count": len(runs),
            "accepted_product_count": accepted,
            "dataset_path": dataset.get("path"),
            "image_count": dataset.get("image_count") or inspection.get("image_count") or dataset.get("file_count"),
        }

    def list_projects(self) -> list[dict[str, Any]]:
        """List reopenable local projects without loading their full evidence."""
        with self._lock:
            current_id = str(self._state.get("project_id") or "")
            summaries = [self._project_summary(self._state, current=True)]
            seen = {current_id}
            for path in sorted(self.root.glob("project-*.json")):
                try:
                    value = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                project_id = str(value.get("project_id") or "") if isinstance(value, dict) else ""
                if (
                    project_id in seen
                    or value.get("schema_version") != PROJECT_SCHEMA_VERSION
                    or not re.fullmatch(r"project-[a-f0-9]{12}", project_id)
                    or path.stem != project_id
                ):
                    continue
                summaries.append(self._project_summary(value, current=False))
                seen.add(project_id)
            return sorted(
                summaries,
                key=lambda item: (bool(item.get("current")), str(item.get("updated_at") or "")),
                reverse=True,
            )[:100]

    def open_project(self, project_id: str) -> dict[str, Any]:
        """Atomically make an archived project current while preserving this one."""
        wanted = str(project_id or "").strip()
        if not re.fullmatch(r"project-[a-f0-9]{12}", wanted):
            raise ValueError("Invalid project identity.")
        with self._lock:
            if wanted == self._state.get("project_id"):
                return self.snapshot()
            source = self.root / f"{wanted}.json"
            try:
                value = json.loads(source.read_text(encoding="utf-8"))
            except FileNotFoundError:
                raise ValueError("The selected local project was not found.") from None
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"The selected local project is unreadable: {exc}") from exc
            if (
                not isinstance(value, dict)
                or value.get("schema_version") != PROJECT_SCHEMA_VERSION
                or value.get("project_id") != wanted
            ):
                raise ValueError("The selected local project failed its schema and identity check.")
            archive = self.root / f"{self._state['project_id']}.json"
            _atomic_json(archive, self._state)
            self._state = value
            self._recover_interrupted_runs()
            self._save()
            return self.snapshot()

    def _image_paths(self, folder: str | Path) -> list[Path]:
        root = Path(folder).expanduser().resolve(strict=False)
        if not root.is_dir():
            return []
        return sorted(
            (item for item in root.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda item: item.name.lower(),
        )

    def fingerprint_dataset(self, folder: str | Path, *, strong: bool = False) -> dict[str, Any]:
        root = Path(folder).expanduser().resolve(strict=False)
        images = self._image_paths(root)
        entries: list[dict[str, Any]] = []
        total = 0
        for path in images:
            stat = path.stat()
            total += stat.st_size
            # Trust transitions always re-read every byte. Filesystem metadata is
            # useful only for the fast preflight and can be restored by a caller,
            # so it must neither enter nor short-circuit the strong identity.
            entry: dict[str, Any] = {"name": path.name, "size": stat.st_size}
            if strong:
                entry["sha256"] = _sha256_file(path)
            else:
                entry["mtime_ns"] = stat.st_mtime_ns
            entries.append(entry)
        fingerprint = hashlib.sha256(_json_bytes(entries)).hexdigest()
        return {
            "path": str(root),
            "fingerprint": fingerprint,
            "digest": fingerprint,
            "fingerprint_kind": "sha256-content-manifest" if strong else "sha256-fast-manifest",
            "image_count": len(images),
            "total_size_bytes": total,
            "manifest": entries if len(entries) <= 200 else None,
        }

    def set_dataset(
        self,
        folder: str | Path,
        *,
        inspection: Mapping[str, Any] | None = None,
        suggestion: Mapping[str, Any] | None = None,
        strong: bool = False,
    ) -> dict[str, Any]:
        evidence = self.fingerprint_dataset(folder, strong=strong)
        evidence["inspected_at"] = _utc_now()
        if inspection is not None:
            evidence["inspection"] = dict(inspection)
        with self._lock:
            previous = self._state.get("dataset") or {}
            changed = previous.get("fingerprint") != evidence["fingerprint"] or previous.get("path") != evidence["path"]
            self._state["dataset"] = evidence
            self._state["suggestion"] = dict(suggestion) if suggestion is not None else None
            if changed:
                self._state["active_run_id"] = None
                self._state["configuration"] = {"overrides": {}, "acknowledgements": []}
            self._save()
            return deepcopy(evidence)

    def set_mission_reference(self, mission: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._state["mission"] = {**dict(mission), "selected_at": _utc_now()}
            self._save()
            return deepcopy(self._state["mission"])

    def clear_mission_reference(self) -> None:
        with self._lock:
            if self._state.get("mission") is not None:
                self._state["mission"] = None
                self._save()

    def set_configuration(
        self,
        *,
        suggested: Mapping[str, Any] | None,
        overrides: Mapping[str, Any] | None,
        acknowledgements: Iterable[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        with self._lock:
            self._state["suggestion"] = dict(suggested or {})
            self._state["configuration"] = {
                "overrides": dict(overrides or {}),
                "acknowledgements": [dict(item) for item in acknowledgements],
                "updated_at": _utc_now(),
            }
            self._save()
            return deepcopy(self._state["configuration"])

    def begin_run(
        self,
        run_id: str,
        *,
        engine: str,
        photos_dir: str,
        output_root: str,
        configuration: Mapping[str, Any],
        dataset: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            run = {
                "run_id": run_id,
                "engine": engine,
                "photos_dir": str(Path(photos_dir).expanduser().resolve(strict=False)),
                "output_root": str(Path(output_root).expanduser().resolve(strict=False)),
                "configuration": dict(configuration),
                "dataset_fingerprint": (dataset or self._state.get("dataset") or {}).get("fingerprint"),
                "status": "starting",
                "product_status": "not_published",
                "message": "Preparing build.",
                "running": True,
                "owner_pid": os.getpid(),
                "started_at": _utc_now(),
                "finished_at": None,
                "run_dir": None,
                "qa": None,
                "artifacts": [],
                "overrides": [],
            }
            self._state.setdefault("runs", []).append(run)
            self._state["runs"] = self._state["runs"][-100:]
            self._state["active_run_id"] = run_id
            self._save()
            return deepcopy(run)

    def update_run(self, run_id: str, **updates: Any) -> dict[str, Any] | None:
        with self._lock:
            run = next((item for item in self._state.get("runs", []) if item.get("run_id") == run_id), None)
            if run is None:
                return None
            changed = False
            for key, value in updates.items():
                if value is not None or key in {"qa", "finished_at", "run_dir"}:
                    copied = deepcopy(value)
                    if run.get(key) != copied:
                        run[key] = copied
                        changed = True
            if updates.get("running") is False and not run.get("finished_at"):
                run["finished_at"] = _utc_now()
                changed = True
            if changed:
                self._save()
            return deepcopy(run)

    def run(self, run_id: str | None = None) -> dict[str, Any] | None:
        wanted = run_id or self._state.get("active_run_id")
        with self._lock:
            found = next((item for item in self._state.get("runs", []) if item.get("run_id") == wanted), None)
            return deepcopy(found) if found else None

    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(list(reversed(self._state.get("runs", []))))

    def record_override(
        self,
        run_id: str,
        *,
        code: str,
        reason: str,
        acknowledgement: str,
        actor: str = "local_operator",
    ) -> dict[str, Any]:
        item = {
            "override_id": f"override-{uuid.uuid4().hex[:12]}",
            "code": code,
            "reason": reason,
            "acknowledgement": acknowledgement,
            "actor": actor,
            "recorded_at": _utc_now(),
        }
        with self._lock:
            run = next((entry for entry in self._state.get("runs", []) if entry.get("run_id") == run_id), None)
            if run is None:
                raise KeyError(f"Unknown run: {run_id}")
            run.setdefault("overrides", []).append(item)
            self._state.setdefault("configuration", {}).setdefault("acknowledgements", []).append(item)
            self._save()
        return item

    def register_artifacts(self, run_id: str, run_root: str | Path, paths: Iterable[str | Path]) -> list[dict[str, Any]]:
        root = Path(run_root).expanduser().resolve(strict=False)
        registered: list[dict[str, Any]] = []
        with self._lock:
            changed = False
            for raw in paths:
                path = Path(raw).expanduser().resolve(strict=False)
                if not path.is_file() or not (path == root or root in path.parents):
                    continue
                artifact_id = hashlib.sha256(f"{self._state['project_id']}\0{run_id}\0{path}".encode()).hexdigest()[:24]
                current = self._state.setdefault("artifacts", {}).get(artifact_id)
                record = {
                    "artifact_id": artifact_id,
                    "run_id": run_id,
                    "path": str(path),
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "registered_at": (current or {}).get("registered_at") or _utc_now(),
                }
                if current != record:
                    self._state["artifacts"][artifact_id] = record
                    changed = True
                registered.append(record)
            run = next((entry for entry in self._state.get("runs", []) if entry.get("run_id") == run_id), None)
            if run is not None:
                if run.get("run_dir") != str(root):
                    run["run_dir"] = str(root)
                    changed = True
                existing: dict[str, dict[str, Any]] = {}
                for item in run.get("artifacts", []):
                    artifact_id = str(item.get("artifact_id") or "")
                    path = Path(str(item.get("path") or "")).expanduser().resolve(strict=False)
                    if artifact_id and path.is_file() and root in path.parents:
                        existing[artifact_id] = item
                    elif artifact_id:
                        self._state.get("artifacts", {}).pop(artifact_id, None)
                        changed = True
                for record in registered:
                    if existing.get(record["artifact_id"]) != record:
                        existing[record["artifact_id"]] = record
                        changed = True
                updated_artifacts = list(existing.values())
                if run.get("artifacts") != updated_artifacts:
                    run["artifacts"] = updated_artifacts
                    changed = True
            if changed:
                self._save()
        return deepcopy(registered)

    def resolve_artifact(self, artifact_id: str) -> Path | None:
        with self._lock:
            record = self._state.get("artifacts", {}).get(artifact_id)
            if not isinstance(record, dict):
                return None
            run = next((item for item in self._state.get("runs", []) if item.get("run_id") == record.get("run_id")), None)
            if not run or not run.get("run_dir"):
                return None
            root = Path(run["run_dir"]).expanduser().resolve(strict=False)
            path = Path(record.get("path") or "").expanduser().resolve(strict=False)
            if root not in path.parents or not path.is_file():
                return None
            return path

    def artifact_context(self, artifact_id: str) -> dict[str, Any] | None:
        """Return the capability record and owning run for a trust decision."""
        with self._lock:
            record = self._state.get("artifacts", {}).get(artifact_id)
            if not isinstance(record, dict):
                return None
            run = next(
                (item for item in self._state.get("runs", []) if item.get("run_id") == record.get("run_id")),
                None,
            )
            if not isinstance(run, dict):
                return None
            return {"record": deepcopy(record), "run": deepcopy(run)}

    def resolve_registered_path(self, raw: str | Path) -> Path | None:
        path = Path(raw).expanduser().resolve(strict=False)
        if not path.is_file():
            return None
        with self._lock:
            for run in self._state.get("runs", []):
                if not run.get("run_dir"):
                    continue
                root = Path(run["run_dir"]).expanduser().resolve(strict=False)
                if root in path.parents:
                    return path
        return None
