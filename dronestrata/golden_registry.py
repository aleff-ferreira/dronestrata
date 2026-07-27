# SPDX-License-Identifier: AGPL-3.0-or-later
"""Governed registry of golden baseline products.

A golden is the locked reference a candidate must be compared against on the
common evaluation domain.  Goldens are content-addressed, never deleted, and
never promoted implicitly: registration requires explicit operator
confirmation, and superseding a golden archives it in place.  A golden whose
bytes no longer match its recorded digest is an integrity failure that no
override can silence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import OP_LOG_DIR


GOLDEN_REGISTRY_SCHEMA = "dronestrata.golden-registry/v1"
DEFAULT_REGISTRY_PATH = OP_LOG_DIR / "golden" / "registry.json"
PROVENANCE_STATUSES = ("defensible", "qualified_legacy")
_HEX_SHA256_LENGTH = 64


class GoldenIntegrityError(RuntimeError):
    """A registered golden is missing or its bytes changed since registration."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _registry_path(path: str | Path | None) -> Path:
    return Path(path).expanduser() if path is not None else DEFAULT_REGISTRY_PATH


def load_registry(path: str | Path | None = None) -> dict[str, Any]:
    registry_path = _registry_path(path)
    if not registry_path.is_file():
        return {"schema": GOLDEN_REGISTRY_SCHEMA, "goldens": []}
    document = json.loads(registry_path.read_text(encoding="utf-8"))
    if document.get("schema") != GOLDEN_REGISTRY_SCHEMA or not isinstance(document.get("goldens"), list):
        raise ValueError(f"Unrecognized golden registry document: {registry_path}")
    return document


def _write_registry(document: dict[str, Any], path: str | Path | None) -> None:
    registry_path = _registry_path(path)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    staging = registry_path.with_name(f".{registry_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staging.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, registry_path)
    finally:
        staging.unlink(missing_ok=True)


def _verify_entry(entry: dict[str, Any]) -> None:
    checks = [("ortho_path", "ortho_sha256")]
    if entry.get("dsm_path"):
        checks.append(("dsm_path", "dsm_sha256"))
    for path_key, sha_key in checks:
        artifact = Path(str(entry[path_key]))
        if not artifact.is_file():
            raise GoldenIntegrityError(
                f"Golden {entry['golden_id']} artifact is missing: {artifact}"
            )
        actual = _sha256_file(artifact)
        if actual != entry[sha_key]:
            raise GoldenIntegrityError(
                f"Golden {entry['golden_id']} artifact changed since registration: {artifact}"
            )


def active_golden(
    dataset_digest: str,
    *,
    path: str | Path | None = None,
    verify: bool = True,
) -> dict[str, Any] | None:
    """Return the newest non-superseded golden bound to a dataset digest.

    With ``verify`` (the default), the golden's bytes are re-hashed; a mismatch
    raises :class:`GoldenIntegrityError` rather than silently returning a
    reference that no longer matches its recorded evidence.
    """

    digest = str(dataset_digest or "").lower()
    if len(digest) != _HEX_SHA256_LENGTH:
        raise ValueError("A golden lookup requires the full dataset SHA-256 digest")
    matches = [
        entry for entry in load_registry(path)["goldens"]
        if entry.get("dataset_digest") == digest and not entry.get("superseded_by")
    ]
    if not matches:
        return None
    entry = max(matches, key=lambda item: str(item.get("established_at") or ""))
    if verify:
        _verify_entry(entry)
    return dict(entry)


def register_golden(
    *,
    ortho_path: str | Path,
    dataset_digest: str,
    method_version: str,
    provenance_status: str,
    confirm_operator: bool,
    dsm_path: str | Path | None = None,
    note: str = "",
    established_at: str | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Promote a product to golden; supersedes any prior golden for the dataset."""

    if confirm_operator is not True:
        raise ValueError("Golden promotion requires explicit operator confirmation")
    if provenance_status not in PROVENANCE_STATUSES:
        raise ValueError(f"provenance_status must be one of {PROVENANCE_STATUSES}")
    digest = str(dataset_digest or "").lower()
    if len(digest) != _HEX_SHA256_LENGTH or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("dataset_digest must be a full SHA-256 hex digest")
    if not str(method_version).strip():
        raise ValueError("method_version must be recorded for every golden")
    ortho = Path(ortho_path).expanduser().resolve(strict=True)
    ortho_sha = _sha256_file(ortho)
    dsm = Path(dsm_path).expanduser().resolve(strict=True) if dsm_path else None
    dsm_sha = _sha256_file(dsm) if dsm else None
    golden_id = hashlib.sha256(f"{digest}\0{ortho_sha}".encode("utf-8")).hexdigest()[:16]
    timestamp = established_at or _utc_now()

    document = load_registry(path)
    for entry in document["goldens"]:
        if entry.get("golden_id") == golden_id and not entry.get("superseded_by"):
            return dict(entry)
    for entry in document["goldens"]:
        if entry.get("dataset_digest") == digest and not entry.get("superseded_by"):
            entry["superseded_by"] = golden_id
            entry["superseded_at"] = timestamp
    record = {
        "golden_id": golden_id,
        "dataset_digest": digest,
        "ortho_path": str(ortho),
        "ortho_sha256": ortho_sha,
        "dsm_path": str(dsm) if dsm else None,
        "dsm_sha256": dsm_sha,
        "method_version": str(method_version),
        "provenance_status": provenance_status,
        "note": str(note),
        "established_at": timestamp,
        "superseded_by": None,
        "superseded_at": None,
    }
    document["goldens"].append(record)
    _write_registry(document, path)
    return dict(record)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register", help="Promote a product to golden")
    register.add_argument("--ortho", required=True, type=Path)
    register.add_argument("--dsm", type=Path)
    register.add_argument("--dataset-digest", required=True)
    register.add_argument("--method-version", required=True)
    register.add_argument("--provenance", required=True, choices=PROVENANCE_STATUSES)
    register.add_argument("--note", default="")
    register.add_argument(
        "--confirm",
        action="store_true",
        help="Required: golden promotion is an operator decision, never implicit",
    )
    commands.add_parser("list", help="Show all registered goldens")
    args = parser.parse_args(argv)
    if args.command == "register":
        entry = register_golden(
            ortho_path=args.ortho,
            dsm_path=args.dsm,
            dataset_digest=args.dataset_digest,
            method_version=args.method_version,
            provenance_status=args.provenance,
            note=args.note,
            confirm_operator=bool(args.confirm),
            path=args.registry,
        )
        print(json.dumps(entry, indent=2, sort_keys=True))
        return 0
    document = load_registry(args.registry)
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
