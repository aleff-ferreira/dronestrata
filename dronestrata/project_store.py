# SPDX-License-Identifier: AGPL-3.0-or-later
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
        if self._compact_artifact_index():
            self._save()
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

    def _compact_artifact_index(self) -> bool:
        """Remove superseded capability IDs without touching retained evidence."""

        artifact_store = self._state.get("artifacts")
        if not isinstance(artifact_store, dict):
            artifact_store = {}
        compacted_store: dict[str, dict[str, Any]] = {}
        changed = not isinstance(self._state.get("artifacts"), dict)
        path_state: dict[tuple[str, str], tuple[bool, int, int]] = {}
        for run in self._state.get("runs", []):
            if not isinstance(run, dict):
                continue
            run_id = str(run.get("run_id") or "")
            root = Path(str(run.get("run_dir") or "")).expanduser().resolve(strict=False)
            chosen: dict[str, tuple[tuple[int, str, int], dict[str, Any]]] = {}
            for index, item in enumerate(run.get("artifacts") or []):
                if not isinstance(item, dict):
                    continue
                artifact_id = str(item.get("artifact_id") or "")
                stored = artifact_store.get(artifact_id)
                if (
                    not artifact_id
                    or not isinstance(stored, dict)
                    or str(stored.get("run_id") or "") != run_id
                    or str(stored.get("path") or "") != str(item.get("path") or "")
                ):
                    continue
                path = Path(str(stored.get("path") or "")).expanduser().resolve(strict=False)
                path_key = str(path)
                state_key = (str(root), path_key)
                if state_key not in path_state:
                    try:
                        relative_parts = path.relative_to(root).parts
                        stat = path.stat()
                        path_state[state_key] = (
                            root in path.parents and "orthorectify_attempts" not in relative_parts,
                            int(stat.st_size),
                            int(stat.st_mtime_ns),
                        )
                    except (OSError, ValueError):
                        path_state[state_key] = (False, -1, -1)
                valid, size_bytes, mtime_ns = path_state[state_key]
                if not valid:
                    continue
                metadata_current = int(
                    stored.get("size_bytes") == size_bytes and stored.get("mtime_ns") == mtime_ns
                )
                score = (metadata_current, str(stored.get("registered_at") or ""), index)
                previous = chosen.get(path_key)
                if previous is None or score >= previous[0]:
                    chosen[path_key] = (score, stored)
            compacted = [record for _, record in chosen.values()]
            if run.get("artifacts") != compacted:
                run["artifacts"] = compacted
                changed = True
            for record in compacted:
                compacted_store[str(record["artifact_id"])] = record
        if artifact_store != compacted_store:
            self._state["artifacts"] = compacted_store
            changed = True
        return changed

    def _recover_interrupted_runs(self) -> None:
        changed = False
        for run in self._state.get("runs", []):
            if str(run.get("engine") or "").lower() == "colmap" and run.get("run_dir"):
                try:
                    from .colmap_engine import restart_support as colmap_restart_support

                    recovered_support = colmap_restart_support(str(run["run_dir"]))
                except Exception:
                    recovered_support = None
                if recovered_support and run.get("restart_support") != recovered_support:
                    run["restart_support"] = recovered_support
                    changed = True
            # Construction happens once at server startup; any persisted running
            # flag is therefore orphaned even if the OS happened to reuse a PID.
            if run.get("running"):
                run["running"] = False
                run["status"] = "interrupted"
                run["product_status"] = run.get("product_status") or "not_published"
                support = run.get("restart_support") if isinstance(run.get("restart_support"), dict) else {}
                if support.get("supported") and support.get("mode") == "resume_post_dense":
                    run["message"] = (
                        "The server stopped after the dense surface was saved. Resume verifies that surface, then continues in a new run."
                    )
                else:
                    run["message"] = "The server stopped before a reusable surface was saved. Rebuild starts from photos and preserves this evidence."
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
            # Resume and historical-run identity checks need the complete list.
            # Even several thousand name/size records are small compared with
            # one source image, while dropping it makes large surveys
            # impossible to verify without rereading every photo.
            "manifest": entries,
        }

    @staticmethod
    def _manifest_name_sizes(value: Any) -> tuple[tuple[str, int], ...] | None:
        if not isinstance(value, list):
            return None
        normalized: list[tuple[str, int]] = []
        for item in value:
            if not isinstance(item, Mapping) or item.get("name") is None or item.get("size") is None:
                return None
            try:
                normalized.append((str(item["name"]), int(item["size"])))
            except (TypeError, ValueError):
                return None
        return tuple(sorted(normalized))

    def set_dataset(
        self,
        folder: str | Path,
        *,
        inspection: Mapping[str, Any] | None = None,
        suggestion: Mapping[str, Any] | None = None,
        strong: bool = False,
    ) -> dict[str, Any]:
        evidence = self.fingerprint_dataset(folder, strong=strong)
        return self.set_dataset_evidence(
            evidence,
            inspection=inspection,
            suggestion=suggestion,
        )

    def set_dataset_evidence(
        self,
        evidence: Mapping[str, Any],
        *,
        inspection: Mapping[str, Any] | None = None,
        suggestion: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically commit identity evidence computed before any state mutation."""

        evidence = deepcopy(dict(evidence))
        fingerprint = evidence.get("fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("Dataset evidence has no valid fingerprint")
        if evidence.get("fingerprint_kind") not in {"sha256-content-manifest", "sha256-fast-manifest"}:
            raise ValueError("Dataset evidence uses an unsupported fingerprint kind")
        evidence["inspected_at"] = _utc_now()
        if inspection is not None:
            evidence["inspection"] = dict(inspection)
        with self._lock:
            previous = self._state.get("dataset") or {}
            same_path = previous.get("path") == evidence["path"]
            same_fingerprint = previous.get("fingerprint") == evidence["fingerprint"]
            preserve_strong_identity = (
                same_path
                and previous.get("fingerprint_kind") == "sha256-content-manifest"
                and evidence.get("fingerprint_kind") == "sha256-fast-manifest"
                and self._manifest_name_sizes(previous.get("manifest")) is not None
                and self._manifest_name_sizes(previous.get("manifest"))
                == self._manifest_name_sizes(evidence.get("manifest"))
            )
            changed = not (same_path and same_fingerprint) and not preserve_strong_identity
            if preserve_strong_identity:
                # A UI refresh is intentionally metadata-only. Keep the
                # byte-level identity that an earlier build established so an
                # unchanged reinspection cannot detach its run history.
                evidence["latest_fast_fingerprint"] = evidence["fingerprint"]
                evidence["latest_fast_inspected_at"] = evidence["inspected_at"]
                for key in ("fingerprint", "digest", "fingerprint_kind", "manifest"):
                    evidence[key] = deepcopy(previous.get(key))
            self._state["dataset"] = evidence
            self._state["suggestion"] = dict(suggestion) if suggestion is not None else None
            if changed:
                self._state["active_run_id"] = None
                self._state["configuration"] = {"overrides": {}, "acknowledgements": []}
            self._save()
            return deepcopy(evidence)

    def compare_dataset_metadata(self, folder: str | Path, *, expected_fingerprint: str | None) -> dict[str, Any]:
        """Compare names and sizes without hashing or changing the current project."""

        with self._lock:
            stored = deepcopy(self._state.get("dataset"))
        if not isinstance(stored, Mapping) or stored.get("fingerprint") != expected_fingerprint:
            return {"available": False, "matches": None}
        expected_manifest = stored.get("manifest")
        if not isinstance(expected_manifest, list):
            return {"available": False, "matches": None}
        current = self.fingerprint_dataset(folder, strong=False)
        current_manifest = current.get("manifest")
        if not isinstance(current_manifest, list):
            return {"available": False, "matches": None}
        expected = sorted(
            (str(item.get("name")), int(item.get("size")))
            for item in expected_manifest
            if isinstance(item, Mapping) and item.get("name") is not None and item.get("size") is not None
        )
        actual = sorted(
            (str(item.get("name")), int(item.get("size")))
            for item in current_manifest
            if isinstance(item, Mapping) and item.get("name") is not None and item.get("size") is not None
        )
        return {
            "available": True,
            "matches": actual == expected,
            "expected_file_count": len(expected),
            "actual_file_count": len(actual),
        }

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
            incoming_revision = updates.get("revision")
            current_revision = run.get("revision")
            if incoming_revision is not None and current_revision is not None:
                try:
                    # A revision is an immutable manager snapshot identity. An
                    # equal revision can arrive late from another HTTP worker
                    # after an operator has changed the durable terminal state;
                    # accepting it would replay stale product/progress fields.
                    if int(incoming_revision) <= int(current_revision):
                        return deepcopy(run)
                except (TypeError, ValueError):
                    pass
            changed = False
            for key, value in updates.items():
                if value is not None or key in {"qa", "failure", "finished_at", "run_dir"}:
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

    def register_artifacts(
        self,
        run_id: str,
        run_root: str | Path,
        paths: Iterable[str | Path],
        *,
        replace: bool = False,
    ) -> list[dict[str, Any]]:
        root = Path(run_root).expanduser().resolve(strict=False)
        registered: list[dict[str, Any]] = []
        with self._lock:
            changed = False
            artifact_store = self._state.setdefault("artifacts", {})
            for raw in paths:
                path = Path(raw).expanduser().resolve(strict=False)
                if not path.is_file() or not (path == root or root in path.parents):
                    continue
                relative_parts = path.relative_to(root).parts
                if "orthorectify_attempts" in relative_parts:
                    # Retry evidence remains on disk and in logs, but it must not
                    # become a UI capability beside the canonical final bundle.
                    continue
                stat = path.stat()
                current_records = [
                    item
                    for item in artifact_store.values()
                    if isinstance(item, dict)
                    and item.get("run_id") == run_id
                    and item.get("path") == str(path)
                ]
                current = current_records[-1] if current_records else None
                # Registration is a trust transition. Re-read the bytes even
                # when size and timestamps match; those metadata can be restored
                # after tampering and must never preserve a stale capability.
                content_sha256 = _sha256_file(path)
                stat = path.stat()
                artifact_id = hashlib.sha256(
                    f"{self._state['project_id']}\0{run_id}\0{path}\0{content_sha256}".encode()
                ).hexdigest()[:24]
                record = {
                    "artifact_id": artifact_id,
                    "run_id": run_id,
                    "path": str(path),
                    "name": path.name,
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "content_sha256": content_sha256,
                    "registered_at": (current or {}).get("registered_at") or _utc_now(),
                }
                for stale in current_records:
                    stale_id = str(stale.get("artifact_id") or "")
                    if stale_id and stale_id != artifact_id:
                        artifact_store.pop(stale_id, None)
                        changed = True
                if current != record:
                    artifact_store[artifact_id] = record
                    changed = True
                registered.append(record)
            run = next((entry for entry in self._state.get("runs", []) if entry.get("run_id") == run_id), None)
            if run is not None:
                if run.get("run_dir") != str(root):
                    run["run_dir"] = str(root)
                    changed = True
                existing_by_path: dict[str, dict[str, Any]] = {}
                prior_artifacts = list(run.get("artifacts", []))
                for item in prior_artifacts:
                    artifact_id = str(item.get("artifact_id") or "")
                    if replace:
                        if artifact_id:
                            self._state.get("artifacts", {}).pop(artifact_id, None)
                            changed = True
                        continue
                    path = Path(str(item.get("path") or "")).expanduser().resolve(strict=False)
                    try:
                        relative_parts = path.relative_to(root).parts
                    except ValueError:
                        relative_parts = ()
                    if (
                        artifact_id
                        and path.is_file()
                        and root in path.parents
                        and "orthorectify_attempts" not in relative_parts
                    ):
                        path_key = str(path)
                        previous = existing_by_path.get(path_key)
                        previous_id = str((previous or {}).get("artifact_id") or "")
                        if previous_id and previous_id != artifact_id:
                            self._state.get("artifacts", {}).pop(previous_id, None)
                            changed = True
                        existing_by_path[path_key] = item
                    elif artifact_id:
                        self._state.get("artifacts", {}).pop(artifact_id, None)
                        changed = True
                for record in registered:
                    if self._state.setdefault("artifacts", {}).get(record["artifact_id"]) != record:
                        self._state["artifacts"][record["artifact_id"]] = record
                        changed = True
                    path_key = str(record["path"])
                    previous = existing_by_path.get(path_key)
                    previous_id = str((previous or {}).get("artifact_id") or "")
                    if previous_id and previous_id != record["artifact_id"]:
                        self._state.get("artifacts", {}).pop(previous_id, None)
                        changed = True
                    if previous != record:
                        existing_by_path[path_key] = record
                        changed = True
                updated_artifacts = list(existing_by_path.values())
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
