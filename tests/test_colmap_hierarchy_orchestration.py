# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hierarchical acquisition orchestration: record reconciliation, publication gate,
capture-position binding, and the authoritative bundle runtime record.

Everything here runs at stubbed seams; no COLMAP process is executed.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest

from dronestrata import capture_success, colmap_engine
from dronestrata.acquisition import (
    AcquisitionManifestError,
    bind_acquisition_manifest,
    optimize_acquisition,
)
from dronestrata.capture_success import PhotoPoint


# --------------------------------------------------------------------------- fixtures


def _request(**updates: object) -> dict[str, object]:
    request: dict[str, object] = {
        "name": "hierarchy_orchestration_test",
        "polygon": [
            {"lat": -3.1000, "lon": -60.0000},
            {"lat": -3.1000, "lon": -59.9982},
            {"lat": -3.0984, "lon": -59.9982},
            {"lat": -3.0984, "lon": -60.0000},
        ],
        "camera": {
            "name": "calibrated test camera",
            "image_width_px": 8064,
            "image_height_px": 6048,
            "sensor_width_mm": 13.2,
            "sensor_height_mm": 8.8,
            "focal_length_mm": 8.8,
            "provenance": "unit-test calibration certificate",
        },
        "target_product_tier": "survey",
        "target_gsd_cm_px": 2.5,
        "operational_min_altitude_m": 20,
        "operational_max_altitude_m": 120,
        "profile_max_altitude_m": 120,
        "terrain_relief_m": 4,
        "canopy_relief_m": 16,
        "minimum_clearance_m": 15,
        "expected_matchability": 0.6,
        "simulation_cells": 196,
    }
    request.update(updates)
    return request


@pytest.fixture(scope="module")
def single_level_manifest() -> dict:
    manifest = optimize_acquisition(_request(target_product_tier="reconnaissance"))["manifest"]
    assert len(manifest["levels"]) == 1
    return manifest


@pytest.fixture(scope="module")
def two_level_manifest() -> dict:
    """Smallest known request that makes the optimizer add an overview level.

    The first candidate is the cheap known-good one; the others only run if a
    future optimizer revision changes its level decision for it.
    """

    tiny = [
        {"lat": -3.1000, "lon": -60.0000},
        {"lat": -3.1000, "lon": -59.9992},
        {"lat": -3.0993, "lon": -59.9992},
        {"lat": -3.0993, "lon": -60.0000},
    ]
    small = [
        {"lat": -3.1000, "lon": -60.0000},
        {"lat": -3.1000, "lon": -59.9988},
        {"lat": -3.0989, "lon": -59.9988},
        {"lat": -3.0989, "lon": -60.0000},
    ]
    candidates = (
        dict(target_gsd_cm_px=1.5, canopy_relief_m=30, simulation_cells=100, polygon=tiny, expected_matchability=0.4),
        dict(target_gsd_cm_px=1.2, canopy_relief_m=30, simulation_cells=100, polygon=small, expected_matchability=0.4),
        dict(target_gsd_cm_px=1.2, canopy_relief_m=30),
    )
    for updates in candidates:
        result = optimize_acquisition(_request(**updates))
        manifest = result.get("manifest") if result.get("ok") else None
        if isinstance(manifest, dict) and len(manifest.get("levels") or []) >= 2:
            return manifest
    raise AssertionError("no candidate request produced a multi-level acquisition manifest")


def _attempts(*, hierarchy_passes: bool, recovery_model: str = "sparse_recovery/0") -> list[dict]:
    hierarchy = {
        "name": "hierarchy_authoritative_bundle",
        "matching": "hierarchy",
        "registered_images": 12,
        "registration_ratio": 0.6,
        "aoi_extent_ratio": 0.9,
        "passes_registration_gate": hierarchy_passes,
        "passes_aoi_gate": True,
        "passes_reconstruction_gates": hierarchy_passes,
        "model": "sparse/0",
        "selected": False,
        "components": [{"model": "sparse/0", "selected": False}],
    }
    recovery = {
        "name": "recovery",
        "matching": "exhaustive",
        "registered_images": 19,
        "registration_ratio": 0.95,
        "aoi_extent_ratio": 0.97,
        "passes_registration_gate": True,
        "passes_aoi_gate": True,
        "passes_reconstruction_gates": True,
        "model": recovery_model,
        "selected": True,
        "components": [{"model": recovery_model, "selected": True}],
    }
    return [hierarchy, recovery]


def _orchestration(**updates: object) -> dict:
    record: dict = {
        "schema": colmap_engine.ACQUISITION_ORCHESTRATION_SCHEMA,
        "status": colmap_engine.ACQUISITION_ORCHESTRATION_COMPLETE,
        "authoritative": True,
        "manifest_sha256": "a" * 64,
        "binding_sha256": "b" * 64,
        "matching": {"method": "bounded_manifest_pairs", "pair_count": 40},
        "authoritative_model": "sparse/0",
        "authority": "one final adjustment over all registered measured levels",
    }
    record.update(updates)
    return record


# ------------------------------------------------- finding 01: record reconciliation


def test_reconciliation_rewrites_record_when_recovery_displaces_authoritative_model() -> None:
    rewritten = colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse_recovery/0",
        attempts=_attempts(hierarchy_passes=False),
    )

    assert rewritten is not None
    assert rewritten["status"] == colmap_engine.ACQUISITION_ORCHESTRATION_SUPERSEDED
    assert rewritten["status"] == "superseded_by_recovery"
    assert rewritten["authoritative"] is False
    # The original claim stays visible for audit; only the status changed.
    assert rewritten["authoritative_model"] == "sparse/0"
    assert rewritten["matching"]["method"] == "bounded_manifest_pairs"
    superseded = rewritten["superseded"]
    assert superseded["selected_model"] == "sparse_recovery/0"
    assert superseded["authoritative_model"] == "sparse/0"
    assert superseded["winning_attempt"]["name"] == "recovery"
    assert superseded["winning_attempt"]["matching"] == "exhaustive"
    assert superseded["winning_attempt"]["model"] == "sparse_recovery/0"
    assert superseded["authoritative_attempt"]["name"] == "hierarchy_authoritative_bundle"
    assert superseded["authoritative_attempt"]["passes_registration_gate"] is False
    assert "failed the recorded reconstruction gates" in superseded["reason"]
    assert "'recovery'" in superseded["reason"]


def test_reconciliation_leaves_record_alone_when_authoritative_model_is_selected() -> None:
    assert colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse/0",
        attempts=_attempts(hierarchy_passes=True),
    ) is None


def test_reconciliation_records_selection_rule_when_authoritative_bundle_passed_gates() -> None:
    # A refinement can outscore a bundle that itself passed every gate; the
    # reason must not invent a gate failure that was never recorded.
    attempts = _attempts(hierarchy_passes=True, recovery_model="sparse_prior_refinement/0")
    attempts[1]["name"] = "prior_refinement"
    attempts[1]["matching"] = "pose_prior_refinement"
    rewritten = colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse_prior_refinement/0",
        attempts=attempts,
    )

    assert rewritten is not None
    assert rewritten["superseded"]["winning_attempt"]["name"] == "prior_refinement"
    assert "selection rule" in rewritten["superseded"]["reason"]
    assert "failed" not in rewritten["superseded"]["reason"]


def test_reconciliation_refuses_record_without_authoritative_model() -> None:
    with pytest.raises(ValueError, match="does not name its authoritative model"):
        colmap_engine._reconcile_acquisition_orchestration(
            _orchestration(authoritative_model=None),
            selected_model="sparse/0",
            attempts=[],
        )


def test_reconciliation_rewrites_on_disk_record_only_when_displaced(tmp_path: Path) -> None:
    path = tmp_path / "QA" / "acquisition_orchestration.json"
    colmap_engine._write_json_atomic(path, _orchestration())
    before = path.read_bytes()

    assert colmap_engine._reconcile_acquisition_orchestration_record(
        path, selected_model="sparse/0", attempts=_attempts(hierarchy_passes=True)
    ) is None
    assert path.read_bytes() == before

    rewritten = colmap_engine._reconcile_acquisition_orchestration_record(
        path, selected_model="sparse_recovery/0", attempts=_attempts(hierarchy_passes=False)
    )
    assert rewritten is not None
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == rewritten
    assert on_disk["status"] == "superseded_by_recovery"
    assert on_disk["authoritative"] is False


def test_superseded_failure_is_structured_and_names_the_escapes() -> None:
    rewritten = colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse_recovery/0",
        attempts=_attempts(hierarchy_passes=False),
    )
    assert rewritten is not None
    failure = colmap_engine._acquisition_orchestration_superseded_failure(
        rewritten, selected_model="sparse_recovery/0"
    )

    assert isinstance(failure, colmap_engine.PipelineStageFailure)
    assert failure.failure["code"] == "acquisition_orchestration_superseded"
    assert failure.failure["overrideable"] is False
    assert failure.failure["evidence"]["superseded"]["winning_attempt"]["name"] == "recovery"
    assert {action["code"] for action in failure.failure["actions"]} == {
        "rebuild_recovery_off",
        "rebuild_without_acquisition_manifest",
        "refly_acquisition",
    }
    assert "without the acquisition manifest" in failure.failure["message"]
    assert "re-fly" in failure.failure["message"]


def test_prior_refinement_is_skipped_for_hierarchy_runs_instead_of_superseding_the_bundle() -> None:
    # The hierarchical authoritative bundle already applies the GPS-prior
    # policy over all levels; a refinement pass that strictly improved the
    # global fit would otherwise be adopted, mark the record superseded, and
    # dead-end the run before dense work with recovery at its default.
    source = inspect.getsource(colmap_engine.run_colmap)
    refinement_start = source.index('"status": "GPS-prior alignment refinement"')
    skip = source.index("a separate refinement pass would displace")
    assert skip < refinement_start
    gate = source.rfind("hierarchy_runtime is not None", 0, skip)
    assert gate != -1
    gate_block = source[gate:refinement_start]
    assert '"name": "prior_refinement"' in gate_block
    assert '"selected": False' in gate_block
    # The skip and the refinement are one if/elif chain: hierarchy runs never
    # reach the refinement branch.
    assert "\n        elif (\n            require_utm\n" in gate_block
    # The reconciliation rule itself stays strict: any adopted refinement in a
    # hierarchy run would still be recorded as displacement.
    rewritten = colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse_prior_refinement/0",
        attempts=[
            *_attempts(hierarchy_passes=True)[:1],
            {"name": "prior_refinement", "matching": "pose_prior_refinement", "model": "sparse_prior_refinement/0", "selected": True},
        ],
    )
    assert rewritten is not None and rewritten["status"] == "superseded_by_recovery"


# ------------------------------------------------------ finding 01: publication gate


def test_publication_issue_is_none_only_for_vouched_model() -> None:
    assert colmap_engine._acquisition_orchestration_publication_issue(
        _orchestration(), selected_model="sparse/0"
    ) is None

    mismatch = colmap_engine._acquisition_orchestration_publication_issue(
        _orchestration(), selected_model="sparse_recovery/0"
    )
    assert mismatch is not None
    assert "'sparse_recovery/0'" in mismatch and "'sparse/0'" in mismatch
    assert "without the acquisition manifest" in mismatch
    assert "re-fly" in mismatch

    unrecorded = colmap_engine._acquisition_orchestration_publication_issue(
        _orchestration(), selected_model=None
    )
    assert unrecorded is not None
    assert "not recorded" in unrecorded

    superseded_record = colmap_engine._reconcile_acquisition_orchestration(
        _orchestration(),
        selected_model="sparse_recovery/0",
        attempts=_attempts(hierarchy_passes=False),
    )
    assert superseded_record is not None
    # Even a caller that lies about the selected model cannot get past a
    # record whose status is no longer complete.
    superseded = colmap_engine._acquisition_orchestration_publication_issue(
        superseded_record, selected_model="sparse/0"
    )
    assert superseded is not None
    assert "'superseded_by_recovery'" in superseded
    assert "'recovery'" in superseded

    # A status edited back to complete cannot outrun the explicit flag.
    tampered = colmap_engine._acquisition_orchestration_publication_issue(
        {**superseded_record, "status": colmap_engine.ACQUISITION_ORCHESTRATION_COMPLETE},
        selected_model="sparse/0",
    )
    assert tampered is not None
    assert "non-authoritative" in tampered


def _stage_hierarchical_evidence(
    run_dir: Path,
    manifest: dict,
    *,
    orchestration_updates: dict | None = None,
    dropped: int = 0,
) -> dict:
    """Write manifest, binding, orchestration, and a fake multiscale evidence raster."""

    qa = run_dir / "QA"
    qa.mkdir(parents=True, exist_ok=True)
    names = [f"DJI_{index + 1:04d}.JPG" for index in range(len(manifest["images"]))]
    binding = bind_acquisition_manifest(manifest, names)
    colmap_engine._write_json_atomic(qa / "acquisition_manifest.json", manifest)
    colmap_engine._write_json_atomic(qa / "acquisition_binding.json", binding)
    orchestration = _orchestration(
        manifest_sha256=manifest["integrity"]["sha256"],
        binding_sha256=binding["integrity"]["sha256"],
    )
    orchestration.update(orchestration_updates or {})
    colmap_engine._write_json_atomic(qa / "acquisition_orchestration.json", orchestration)
    raster = run_dir / "evidence" / "multiscale_evidence.tif"
    raster.parent.mkdir(parents=True, exist_ok=True)
    raster.write_bytes(b"multiscale-evidence-raster")
    bound = len(names)
    dropped_names = sorted(names)[:dropped]
    summary = {
        "schema": "dronestrata.multiscale-raster-evidence/v1",
        "manifest_sha256": manifest["integrity"]["sha256"],
        "binding_sha256": binding["integrity"]["sha256"],
        "raster_sha256": hashlib.sha256(raster.read_bytes()).hexdigest(),
        "synthetic_observations_count_as_independent": False,
        "fine_measured_geometry_fraction": 0.9,
        "coarse_fallback_geometry_fraction": 0.05,
        "unresolved_geometry_fraction": 0.05,
        "registration_dropout": {
            "present": dropped > 0,
            "bound_image_count": bound,
            "registered_image_count": bound - dropped,
            "dropped_image_count": dropped,
            "dropped_fraction": dropped / bound,
            "dropped_filenames": dropped_names,
            "evidence_scope": "registered_subset_of_bound_capture",
        },
    }
    colmap_engine._write_json_atomic(qa / "multiscale_evidence.json", summary)
    return orchestration


def test_product_evidence_gate_refuses_displaced_model_and_superseded_status(
    tmp_path: Path, single_level_manifest: dict
) -> None:
    run_dir = tmp_path / "run"
    _stage_hierarchical_evidence(run_dir, single_level_manifest)

    bound = len(single_level_manifest["images"])
    with pytest.raises(ValueError, match="not the recorded authoritative all-level bundle"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse_recovery/0", registered_image_count=bound
        )
    with pytest.raises(ValueError, match="not recorded"):
        colmap_engine._product_acquisition_evidence(run_dir, selected_model=None, registered_image_count=bound)

    superseded_run = tmp_path / "superseded"
    _stage_hierarchical_evidence(
        superseded_run,
        single_level_manifest,
        orchestration_updates={
            "status": colmap_engine.ACQUISITION_ORCHESTRATION_SUPERSEDED,
            "authoritative": False,
            "superseded": {
                "selected_model": "sparse_recovery/0",
                "authoritative_model": "sparse/0",
                "winning_attempt": {"name": "recovery", "matching": "exhaustive"},
                "reason": "recorded for the test",
            },
        },
    )
    with pytest.raises(ValueError, match="superseded_by_recovery") as refusal:
        colmap_engine._product_acquisition_evidence(
            superseded_run, selected_model="sparse/0", registered_image_count=bound
        )
    assert "without the acquisition manifest" in str(refusal.value)
    assert "re-fly" in str(refusal.value)


def test_product_evidence_accepts_vouched_model_and_carries_registration_dropout(
    tmp_path: Path, single_level_manifest: dict
) -> None:
    bound = len(single_level_manifest["images"])
    clean_run = tmp_path / "clean"
    _stage_hierarchical_evidence(clean_run, single_level_manifest)
    evidence = colmap_engine._product_acquisition_evidence(
        clean_run, selected_model="sparse/0", registered_image_count=bound
    )
    assert evidence is not None
    assert evidence["orchestration_status"] == "authoritative_bundle_complete"
    assert evidence["authoritative_model"] == "sparse/0"
    assert evidence["registration_dropout"]["present"] is False
    assert evidence["registration_dropout"]["dropped_image_count"] == 0

    dropout_run = tmp_path / "dropout"
    _stage_hierarchical_evidence(dropout_run, single_level_manifest, dropped=2)
    evidence = colmap_engine._product_acquisition_evidence(
        dropout_run, selected_model="sparse/0", registered_image_count=bound - 2
    )
    assert evidence is not None
    assert evidence["registration_dropout"]["present"] is True
    assert evidence["registration_dropout"]["dropped_image_count"] == 2
    assert len(evidence["registration_dropout"]["dropped_filenames"]) == 2


def test_product_evidence_reconciles_dropout_against_binding_and_registration(
    tmp_path: Path, single_level_manifest: dict
) -> None:
    """QA/multiscale_evidence.json is not content-bound: a stale or edited
    dropout block must not keep a claim the binding and registration refute."""

    bound = len(single_level_manifest["images"])
    run_dir = tmp_path / "run"
    _stage_hierarchical_evidence(run_dir, single_level_manifest, dropped=2)
    summary_path = run_dir / "QA" / "multiscale_evidence.json"
    honest = json.loads(summary_path.read_text(encoding="utf-8"))

    def stage(dropout_updates: dict) -> None:
        summary = json.loads(json.dumps(honest))
        summary["registration_dropout"].update(dropout_updates)
        colmap_engine._write_json_atomic(summary_path, summary)

    # The published reconstruction registered fewer images than the summary says.
    with pytest.raises(ValueError, match="does not match the published reconstruction"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 3
        )
    # An unrecorded registration count cannot be reconciled at all.
    with pytest.raises(ValueError, match="not recorded"):
        colmap_engine._product_acquisition_evidence(run_dir, selected_model="sparse/0")

    # A summary edited to hide the dropout contradicts the binding arithmetic.
    stage({"present": False, "dropped_image_count": 0, "dropped_filenames": [], "dropped_fraction": 0.0})
    with pytest.raises(ValueError, match="do not add up to the bound capture"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 2
        )
    stage({
        "present": False,
        "bound_image_count": bound - 2,
        "dropped_image_count": 0,
        "dropped_filenames": [],
        "dropped_fraction": 0.0,
    })
    with pytest.raises(ValueError, match="does not match the capture binding"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 2
        )
    # Filenames outside the binding, a presence flag contradicting the count,
    # and a filename list that disagrees with the count are all refused.
    stage({"dropped_filenames": ["not-bound-1.JPG", "not-bound-2.JPG"]})
    with pytest.raises(ValueError, match="outside the capture binding"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 2
        )
    stage({"present": False})
    with pytest.raises(ValueError, match="presence flag contradicts"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 2
        )
    stage({"dropped_filenames": honest["registration_dropout"]["dropped_filenames"][:1]})
    with pytest.raises(ValueError, match="do not match the recorded dropped image count"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=bound - 2
        )
    # The honest record still passes.
    stage({})
    evidence = colmap_engine._product_acquisition_evidence(
        run_dir, selected_model="sparse/0", registered_image_count=bound - 2
    )
    assert evidence is not None and evidence["registration_dropout"]["present"] is True


def test_product_evidence_requires_recorded_dropout_block(
    tmp_path: Path, single_level_manifest: dict
) -> None:
    run_dir = tmp_path / "run"
    _stage_hierarchical_evidence(run_dir, single_level_manifest)
    summary_path = run_dir / "QA" / "multiscale_evidence.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    del summary["registration_dropout"]
    colmap_engine._write_json_atomic(summary_path, summary)

    with pytest.raises(ValueError, match="does not record capture-registration dropout"):
        colmap_engine._product_acquisition_evidence(
            run_dir, selected_model="sparse/0", registered_image_count=len(single_level_manifest["images"])
        )


# --------------------------------------------- finding 05: tier derivation wiring


class _StopAtContract(Exception):
    pass


def test_validate_and_publish_feeds_registration_dropout_to_tier_and_selected_model_to_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dronestrata import product_contract

    seen: dict[str, object] = {}

    def fake_evidence(run_dir: Path, *, selected_model: str | None, registered_image_count: int | None) -> dict:
        seen["selected_model"] = selected_model
        seen["registered_image_count"] = registered_image_count
        return {
            "schema": "dronestrata.product-acquisition-evidence/v1",
            "target_product_tier": "survey",
            "fine_measured_geometry_fraction": 1.0,
            "coarse_fallback_geometry_fraction": 0.0,
            "registration_dropout": {"present": True, "dropped_image_count": 3},
        }

    def capture_contract(**kwargs: object) -> dict:
        seen["tier_facts"] = kwargs["tier_facts"]
        seen["acquisition_evidence"] = kwargs["acquisition_evidence"]
        raise _StopAtContract()

    monkeypatch.setattr(colmap_engine, "_product_acquisition_evidence", fake_evidence)
    monkeypatch.setattr(product_contract, "build_product_contract", capture_contract)

    with pytest.raises(_StopAtContract):
        colmap_engine._validate_and_publish(
            tmp_path / "ortho.tif",
            tmp_path / "dsm.tif",
            tmp_path,
            engine="colmap",
            dataset={},
            require_utm=True,
            qa_overrides=None,
            qa={"registration": {"selected_component": "sparse/0", "registered_images": 17}},
        )

    assert seen["selected_model"] == "sparse/0"
    assert seen["registered_image_count"] == 17
    tier_facts = seen["tier_facts"]
    assert isinstance(tier_facts, dict)
    assert tier_facts["capture_registration_dropout"] is True
    assert tier_facts["acquisition_target_tier"] == "survey"
    assert seen["acquisition_evidence"]["registration_dropout"]["present"] is True


def test_validate_and_publish_keeps_legacy_tier_facts_without_acquisition_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dronestrata import product_contract

    seen: dict[str, object] = {}
    monkeypatch.setattr(
        colmap_engine,
        "_product_acquisition_evidence",
        lambda run_dir, *, selected_model, registered_image_count: None,
    )

    def capture_contract(**kwargs: object) -> dict:
        seen["tier_facts"] = kwargs["tier_facts"]
        raise _StopAtContract()

    monkeypatch.setattr(product_contract, "build_product_contract", capture_contract)
    with pytest.raises(_StopAtContract):
        colmap_engine._validate_and_publish(
            tmp_path / "ortho.tif",
            tmp_path / "dsm.tif",
            tmp_path,
            engine="colmap",
            dataset={},
            require_utm=True,
            qa_overrides=None,
            qa={"registration": {}},
        )

    assert seen["tier_facts"] == {
        "sparse_origin": "classical",
        "monocular_fill_present": False,
        "coarse_fallback_present": False,
        "fine_geometry_incomplete": False,
    }


# ------------------------------------------ finding 04: capture positions in binding


def _photo_point(
    path: Path,
    *,
    index: int,
    lat: float | None,
    lon: float | None,
    relative_altitude_m: float | None,
    absolute_altitude_m: float | None = None,
) -> PhotoPoint:
    return PhotoPoint(
        name=path.name,
        lat=lat,
        lon=lon,
        altitude_m=relative_altitude_m if relative_altitude_m is not None else absolute_altitude_m,
        altitude_reference="relative_xmp" if relative_altitude_m is not None else "absolute_gps",
        relative_altitude_m=relative_altitude_m,
        absolute_altitude_m=absolute_altitude_m,
        captured_at=f"2026-08-13T12:00:{index:02d}",
        sequence=index,
    )


def _planned(manifest: dict) -> list[dict]:
    by_id = {image["image_id"]: image for image in manifest["images"]}
    return [by_id[image_id] for image_id in manifest["observation_order"]]


def _stub_extractor(monkeypatch: pytest.MonkeyPatch, records: dict[str, dict]) -> None:
    def extractor(path: Path, *, include_quality: bool = True) -> PhotoPoint:
        return _photo_point(path, **records[path.name])

    monkeypatch.setattr(capture_success, "_extract_photo_point", extractor)


def _sources(tmp_path: Path, count: int) -> list[Path]:
    sources = []
    for index in range(count):
        path = tmp_path / f"DJI_{index + 1:04d}.JPG"
        path.touch()
        sources.append(path)
    return sources


def test_consistent_flight_binds_and_records_verified_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, two_level_manifest: dict
) -> None:
    planned = _planned(two_level_manifest)
    sources = _sources(tmp_path, len(planned))
    records = {
        path.name: {
            "index": index + 1,
            "lat": image["planned_position"]["lat"] + 2e-5,
            "lon": image["planned_position"]["lon"] - 2e-5,
            "relative_altitude_m": float(image["altitude_m"]) + 1.0,
        }
        for index, (path, image) in enumerate(zip(sources, planned))
    }
    _stub_extractor(monkeypatch, records)
    qa = tmp_path / "QA"
    qa.mkdir()

    runtime = colmap_engine._prepare_acquisition_hierarchy(two_level_manifest, sources, qa)

    binding = runtime["binding"]
    verification = binding["position_verification"]
    assert verification["status"] == "verified"
    assert verification["checked_horizontal_count"] == len(planned)
    assert verification["checked_altitude_count"] == len(planned)
    assert verification["max_horizontal_deviation_m"] < 5.0
    assert verification["max_relative_altitude_deviation_m"] < 1e-6
    assert binding["capture_order_evidence"]["position_record_count"] == len(planned)
    on_disk = json.loads((qa / "acquisition_binding.json").read_text(encoding="utf-8"))
    assert on_disk["position_verification"]["status"] == "verified"


def test_level_swap_mis_bind_is_refused_by_captured_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, two_level_manifest: dict
) -> None:
    planned = _planned(two_level_manifest)
    overview = [index for index, image in enumerate(planned) if image["level_index"] == 0]
    detail = [index for index, image in enumerate(planned) if image["level_index"] == 1]
    assert overview and len(detail) >= 2
    sources = _sources(tmp_path, len(planned))
    records = {
        path.name: {
            "index": index + 1,
            "lat": image["planned_position"]["lat"],
            "lon": image["planned_position"]["lon"],
            "relative_altitude_m": float(image["altitude_m"]),
        }
        for index, (path, image) in enumerate(zip(sources, planned))
    }
    # Count-preserving execution deviation: the overview frame was actually
    # shot in a detail slot and a detail frame in the overview slot.  The
    # chronology alone binds them without complaint; only the recorded
    # positions can reveal that the files sit at the wrong level.
    swapped_detail = detail[len(detail) // 2]
    overview_slot, detail_slot = sources[overview[0]].name, sources[swapped_detail].name
    overview_record = dict(records[overview_slot])
    detail_record = dict(records[detail_slot])
    for key in ("lat", "lon", "relative_altitude_m"):
        records[overview_slot][key] = detail_record[key]
        records[detail_slot][key] = overview_record[key]
    _stub_extractor(monkeypatch, records)
    qa = tmp_path / "QA"
    qa.mkdir()

    with pytest.raises(AcquisitionManifestError, match="captured positions contradict the bound plan"):
        colmap_engine._prepare_acquisition_hierarchy(two_level_manifest, sources, qa)
    assert not (qa / "acquisition_binding.json").exists()


def test_horizontal_mis_bind_is_refused_by_captured_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, single_level_manifest: dict
) -> None:
    planned = _planned(single_level_manifest)
    sources = _sources(tmp_path, len(planned))
    records = {
        path.name: {
            "index": index + 1,
            "lat": image["planned_position"]["lat"],
            "lon": image["planned_position"]["lon"],
            "relative_altitude_m": float(image["altitude_m"]),
        }
        for index, (path, image) in enumerate(zip(sources, planned))
    }
    # ~44 m north of the planned point: well outside the 25 m tolerance.
    records[sources[1].name]["lat"] += 0.0004
    _stub_extractor(monkeypatch, records)
    qa = tmp_path / "QA"
    qa.mkdir()

    with pytest.raises(AcquisitionManifestError, match="horizontal deviation"):
        colmap_engine._prepare_acquisition_hierarchy(single_level_manifest, sources, qa)


def test_no_gps_run_binds_and_records_positions_not_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, single_level_manifest: dict
) -> None:
    planned = _planned(single_level_manifest)
    sources = _sources(tmp_path, len(planned))
    records = {
        path.name: {"index": index + 1, "lat": None, "lon": None, "relative_altitude_m": None}
        for index, path in enumerate(sources)
    }
    _stub_extractor(monkeypatch, records)
    qa = tmp_path / "QA"
    qa.mkdir()

    runtime = colmap_engine._prepare_acquisition_hierarchy(single_level_manifest, sources, qa)

    verification = runtime["binding"]["position_verification"]
    assert verification["status"] == "not_available"
    assert verification["checked_horizontal_count"] == 0
    assert runtime["binding"]["capture_order_evidence"]["position_record_count"] == 0


def test_capture_positions_share_one_altitude_reference_and_tolerate_gaps() -> None:
    base = {"name": "x", "captured_at": "t", "parsed": None, "sequence": 1}
    relative_only = [
        {**base, "lat": 1.0, "lon": 2.0, "relative_altitude_m": 80.0, "absolute_altitude_m": 130.0},
        {**base, "lat": 1.1, "lon": 2.1, "relative_altitude_m": 81.0, "absolute_altitude_m": None},
    ]
    positions = colmap_engine._acquisition_capture_positions(relative_only)
    assert positions == [
        {"latitude": 1.0, "longitude": 2.0, "altitude_m": 80.0},
        {"latitude": 1.1, "longitude": 2.1, "altitude_m": 81.0},
    ]

    absolute_only = [
        {**base, "lat": 1.0, "lon": 2.0, "relative_altitude_m": None, "absolute_altitude_m": 130.0},
        {**base, "lat": 1.1, "lon": 2.1, "relative_altitude_m": None, "absolute_altitude_m": 131.0},
    ]
    positions = colmap_engine._acquisition_capture_positions(absolute_only)
    assert positions is not None
    assert [entry["altitude_m"] for entry in positions] == [130.0, 131.0]

    mixed = [
        {**base, "lat": 1.0, "lon": 2.0, "relative_altitude_m": 80.0, "absolute_altitude_m": None},
        {**base, "lat": 1.1, "lon": 2.1, "relative_altitude_m": None, "absolute_altitude_m": 131.0},
    ]
    positions = colmap_engine._acquisition_capture_positions(mixed)
    assert positions is not None
    # Mixed references cannot be compared median-centred: horizontal check
    # only, altitude withheld rather than falsely refused.
    assert [entry["altitude_m"] for entry in positions] == [None, None]
    assert [entry["latitude"] for entry in positions] == [1.0, 1.1]

    gaps = [
        {**base, "lat": None, "lon": 2.0, "relative_altitude_m": None, "absolute_altitude_m": None},
        {**base, "lat": 1.1, "lon": 2.1, "relative_altitude_m": 81.0, "absolute_altitude_m": None},
    ]
    positions = colmap_engine._acquisition_capture_positions(gaps)
    assert positions is not None
    assert positions[0] is None
    assert positions[1] == {"latitude": 1.1, "longitude": 2.1, "altitude_m": 81.0}

    nothing = [
        {**base, "lat": None, "lon": None, "relative_altitude_m": None, "absolute_altitude_m": None},
    ]
    assert colmap_engine._acquisition_capture_positions(nothing) is None


# ------------------------------------------- minor: authoritative bundle runtime cap


def test_hierarchy_bundle_runtime_record_flags_possible_truncation_only_at_cap() -> None:
    cap = colmap_engine._HIERARCHY_BUNDLE_MAX_RUNTIME_SECONDS
    under = colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=cap - 1.0, cap_seconds=cap)
    assert under == {
        "elapsed_seconds": float(cap - 1.0),
        "cap_seconds": cap,
        "capped": True,
        "possible_truncation": False,
    }
    at_cap = colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=cap, cap_seconds=cap)
    assert at_cap["possible_truncation"] is True
    over = colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=cap + 90.4, cap_seconds=cap)
    assert over["possible_truncation"] is True
    assert over["elapsed_seconds"] == round(cap + 90.4, 3)
    uncapped = colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=5000.0, cap_seconds=None)
    assert uncapped == {
        "elapsed_seconds": 5000.0,
        "cap_seconds": None,
        "capped": False,
        "possible_truncation": False,
    }
    with pytest.raises(ValueError):
        colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=-1.0, cap_seconds=cap)
    with pytest.raises(ValueError):
        colmap_engine._hierarchy_bundle_runtime_record(elapsed_seconds=1.0, cap_seconds=0)


def test_pose_prior_bundle_command_carries_the_recorded_runtime_cap(tmp_path: Path) -> None:
    command = colmap_engine._hierarchy_pose_prior_bundle_command(
        "colmap",
        tmp_path / "db.db",
        tmp_path / "images",
        tmp_path / "triangulated",
        tmp_path / "final",
        prior_position_std_xy_m=0.05,
        prior_position_std_z_m=0.1,
        robust_prior_loss=False,
        refine_principal_point=False,
        fix_focal_length=True,
    )
    cap = command[command.index("--Mapper.max_runtime_seconds") + 1]
    assert cap == str(colmap_engine._HIERARCHY_BUNDLE_MAX_RUNTIME_SECONDS) == "1800"
