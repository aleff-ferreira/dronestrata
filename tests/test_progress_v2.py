# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import sys
import types
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from dronestrata import colmap_engine, odm_engine
from dronestrata import photo_map_engine as pme


def _manager_with_progress(
    engine: str = "colmap",
    image_count: int = 100,
    *,
    post_dense_resume: bool = False,
) -> pme.MapBuildManager:
    config = pme.MapBuildConfig(engine=engine)
    commands = pme.build_map_command_plan([f"IMG_{index:04d}.JPG" for index in range(image_count)], config)["commands"]
    started_at = "2026-07-14T10:00:00.000Z"
    manager = pme.MapBuildManager()
    manager.state = pme.MapBuildJobState(
        job_id="progress-test",
        engine=engine,
        running=True,
        status="starting",
        stage="prepare_dataset",
        started_at=started_at,
        image_count=image_count,
        commands=commands,
        progress=pme._initial_progress(
            engine,
            image_count,
            config,
            commands=commands,
            post_dense_resume=post_dense_resume,
            started_at=started_at,
        ),
        revision=1,
        updated_at=started_at,
        observed_at=started_at,
    )
    return manager


def test_recovery_trace_keeps_overall_progress_and_milestones_monotonic(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    manager = _manager_with_progress()
    trace = [
        {"stage": "georeference", "status": "GPS model ready"},
        {"stage": "match_photos", "status": "COLMAP matching recovery"},
        {"stage": "solve_cameras", "status": "Registration recovery solve"},
        {"stage": "build_surface", "status": "Preparing dense bounds"},
        {
            "stage": "build_surface",
            "status": "COLMAP dense stereo",
            "completed_units": 30,
            "total_units": 200,
            "unit": "depth maps",
        },
    ]

    percents: list[float] = []
    completed: list[set[str]] = []
    candidates: list[float] = []
    for update in trace:
        manager._apply_update({"running": True, **update})
        progress = manager.state.progress
        percents.append(progress.percent)
        candidates.append(progress.candidate_percent)
        completed.append(set(progress.completed_stages))

    assert percents == sorted(percents)
    assert all(left <= right for left, right in zip(completed, completed[1:]))
    assert candidates[1] < percents[1]
    assert manager.state.progress.current_stage == "build_surface"
    assert manager.state.progress.overall_stage == "build_surface"
    assert manager.state.progress.overall_stage_index <= manager.state.progress.stage_count


def test_explicit_stage_is_authoritative_and_status_inference_is_legacy(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    manager = _manager_with_progress()

    manager._apply_update({"stage": "georeference", "status": "COLMAP matching recovery", "running": True})
    assert manager.state.progress.current_stage == "georeference"

    manager._apply_update({"status": "COLMAP matching recovery", "running": True})
    assert manager.state.progress.current_stage == "match_photos"


def test_same_phase_counter_regression_does_not_reduce_progress(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    manager = _manager_with_progress()
    manager._apply_update(
        {
            "stage": "match_photos",
            "status": "Matching",
            "running": True,
            "completed_units": 80,
            "total_units": 100,
            "unit": "photo pairs",
        }
    )
    first = manager.state.progress
    manager._apply_update(
        {
            "stage": "match_photos",
            "status": "Matching counter refresh",
            "running": True,
            "completed_units": 2,
            "total_units": 100,
            "unit": "photo pairs",
        }
    )
    second = manager.state.progress

    assert second.completed_units == 80
    assert second.stage_percent == first.stage_percent
    assert second.percent == first.percent


def test_fresh_durable_counter_evidence_overrides_same_stage_fallback(monkeypatch) -> None:
    scans = iter(
        (
            {"image_count": 10, "registered_images": 10, "depth_maps": 2},
            {"image_count": 10, "registered_images": 10, "depth_maps": 8},
        )
    )
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: next(scans))
    manager = _manager_with_progress(image_count=10)

    manager._apply_update({"stage": "build_surface", "status": "Dense stereo", "running": True})
    assert manager.state.progress.completed_units == 2
    manager._apply_update({"stage": "build_surface", "status": "Dense stereo", "running": True})

    assert manager.state.progress.completed_units == 8
    assert manager.state.progress.stage_percent == 40.0


def test_stage_fraction_is_monotonic_when_a_signal_total_is_revised(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    manager = _manager_with_progress()
    manager._apply_update(
        {
            "stage": "match_photos",
            "status": "Matching",
            "running": True,
            "completed_units": 50,
            "total_units": 100,
            "unit": "photo pairs",
        }
    )
    first = manager.state.progress
    manager._apply_update(
        {
            "stage": "match_photos",
            "status": "Matching expanded pair graph",
            "running": True,
            "completed_units": 55,
            "total_units": 200,
            "unit": "photo pairs",
        }
    )
    second = manager.state.progress

    assert second.stage_percent == first.stage_percent == 50.0
    assert second.percent == first.percent


def test_snapshot_poll_is_progress_revision_and_observation_pure(monkeypatch) -> None:
    manager = _manager_with_progress()
    manager._apply_update({"stage": "georeference", "status": "GPS ready", "running": True})
    progress_before = asdict(manager.state.progress)
    revision_before = manager.state.revision
    observed_before = manager.state.observed_at
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("poll rescanned counters")))

    first = manager.snapshot()
    second = manager.snapshot()

    assert manager.state.revision == revision_before
    assert first["revision"] == second["revision"] == revision_before
    assert first["observed_at"] == second["observed_at"] == observed_before
    assert asdict(manager.state.progress) == progress_before
    assert first["progress"]["percent"] == second["progress"]["percent"]
    assert first["progress"]["eta_low_seconds"] == second["progress"]["eta_low_seconds"]
    assert first["progress"]["eta_high_seconds"] == second["progress"]["eta_high_seconds"]


def test_eta_uses_stable_stage_rate_and_never_elapsed_percent_extrapolation(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    clock = iter((0.0, 10.0, 20.0))
    monkeypatch.setattr(pme.time, "monotonic", lambda: next(clock))
    manager = _manager_with_progress()
    planned_total = manager.state.progress.estimated_total_seconds

    for completed in (10, 20, 30):
        manager._apply_update(
            {
                "stage": "build_surface",
                "status": "COLMAP dense stereo",
                "running": True,
                "completed_units": completed,
                "total_units": 100,
                "unit": "depth maps",
            }
        )

    progress = manager.state.progress
    assert progress.eta_basis == "measured_stage_rate"
    assert progress.confidence == "measured"
    assert progress.eta_low_seconds is not None
    assert progress.eta_high_seconds is not None
    assert progress.eta_low_seconds <= progress.remaining_seconds <= progress.eta_high_seconds
    assert progress.estimated_total_seconds == planned_total
    assert "Measured range" in progress.eta_range_label


def test_orthorectifier_signals_and_durable_depth_maps_are_determinate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pme, "_COUNTERS_TTL_SECONDS", 0.0)
    manager = _manager_with_progress(image_count=10)
    manager._apply_update(
        {
            "stage": "build_orthomosaic",
            "status": "Orthorectifying",
            "running": True,
            "log": "[ortho] warped 7/10 images; current=IMG_0007.JPG",
        }
    )
    warped = manager.state.progress
    assert warped.stage_determinate is True
    assert (warped.completed_units, warped.total_units, warped.unit) == (7, 10, "photos")
    assert warped.current_item == "IMG_0007.JPG"
    manager._apply_update(
        {"stage": "build_orthomosaic", "status": "Orthorectifying", "running": True, "log": "[ortho] seam evidence 3/8 windows"}
    )
    seams = manager.state.progress
    assert seams.stage_percent > warped.stage_percent
    assert (seams.completed_units, seams.total_units, seams.unit) == (3, 8, "seam windows")

    manager._apply_update(
        {
            "stage": "build_orthomosaic",
            "status": "Writing orthomosaic",
            "running": True,
            "log": "[ortho] writing output 4/9 windows; rows=769-1024",
        }
    )
    writing = manager.state.progress
    assert writing.stage_percent > seams.stage_percent
    assert writing.stage_subphase == "orthorectify_write"
    assert writing.current_item == "rows 769-1024"

    depth_dir = tmp_path / "dense" / "stereo" / "depth_maps"
    depth_dir.mkdir(parents=True)
    for index in range(17):
        (depth_dir / f"map-{index}.bin").write_bytes(b"depth")
    manager.state.run_dir = str(tmp_path)
    manager.state.stage = "build_surface"
    manager._refresh_progress()
    dense = manager.state.progress
    assert dense.stage_determinate is True
    assert (dense.completed_units, dense.total_units, dense.unit) == (17, 20, "depth maps")


def test_learned_recovery_reports_exact_photo_progress_and_monotonic_subphases(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 198})
    manager = _manager_with_progress(image_count=198)

    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "COLMAP learned recovery feature extraction (GPU)",
            "running": True,
            "log": "Processed file [73/198]",
        }
    )
    feature = manager.state.progress
    assert (feature.completed_units, feature.total_units, feature.unit) == (73, 198, "photos")
    assert feature.stage_subphase == "learned_feature_extraction"
    assert feature.current_item == "photo 73/198"

    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "COLMAP learned recovery spatial matching (GPU)",
            "running": True,
            "log": "Processing image [104/198]",
        }
    )
    spatial = manager.state.progress
    assert spatial.stage_subphase == "learned_spatial_matching"
    assert spatial.stage_percent == 41.3
    assert spatial.stage_percent > feature.stage_percent
    assert spatial.current_item == "photo 104/198"

    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "COLMAP learned recovery sequential matching (GPU)",
            "running": True,
            "log": "Processing image [5/198]",
        }
    )
    sequential = manager.state.progress
    assert sequential.stage_subphase == "learned_sequential_matching"
    assert sequential.stage_percent > spatial.stage_percent
    assert sequential.current_item == "photo 5/198"

    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "Delayed learned recovery spatial matching (GPU)",
            "running": True,
            "log": "Processing image [198/198]",
        }
    )
    delayed = manager.state.progress
    assert delayed.stage_subphase == "learned_sequential_matching"
    assert delayed.stage_percent == sequential.stage_percent
    assert delayed.current_item == sequential.current_item


def test_generic_recovery_item_does_not_replace_last_measured_photo(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 198})
    manager = _manager_with_progress(image_count=198)
    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "COLMAP learned recovery spatial matching (GPU)",
            "running": True,
            "log": "Processing image [104/198]",
        }
    )
    manager._apply_update(
        {
            "stage": "refine_alignment",
            "status": "COLMAP learned recovery spatial matching (GPU)",
            "current_item": "COLMAP learned recovery spatial matching (GPU)",
            "running": True,
        }
    )

    assert manager.state.progress.current_item == "photo 104/198"


def test_learned_recovery_measured_eta_includes_remaining_recovery_subphases(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 198})
    clock = iter((0.0, 10.0, 20.0))
    monkeypatch.setattr(pme.time, "monotonic", lambda: next(clock))
    manager = _manager_with_progress(image_count=198)

    for completed in (1, 2, 3):
        manager._apply_update(
            {
                "stage": "refine_alignment",
                "status": "COLMAP learned recovery feature extraction (GPU)",
                "running": True,
                "log": f"Processed file [{completed}/198]",
            }
        )

    progress = manager.state.progress
    phase_index = next(
        index for index, phase in enumerate(progress.phase_plan)
        if phase["stage"] == "refine_alignment"
    )
    current_budget = int(progress.phase_plan[phase_index]["budget_seconds"])
    later_budget = sum(int(phase["budget_seconds"]) for phase in progress.phase_plan[phase_index + 1:])
    expected_tail = current_budget * (1.0 - pme._LEARNED_RECOVERY_SUBPHASE_BANDS["learned_feature_extraction"][1])
    measured_remaining = (198 - 3) / 0.1
    expected_low = round(measured_remaining * 0.80 + (expected_tail + later_budget) * 0.65)

    assert progress.eta_basis == "measured_stage_rate"
    assert progress.eta_low_seconds == expected_low


def test_ortho_seam_subphases_do_not_share_throughput_samples(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 10})
    manager = _manager_with_progress(image_count=10)
    for completed in (1, 2, 3):
        manager._apply_update(
            {
                "stage": "build_orthomosaic",
                "status": "Orthorectifying",
                "running": True,
                "log": f"[ortho] seam evidence {completed}/10 windows",
            }
        )
    assert manager.state.progress.stage_subphase == "orthorectify_seam_evidence"
    assert len(manager._throughput_samples) == 3

    manager._apply_update(
        {
            "stage": "build_orthomosaic",
            "status": "Orthorectifying",
            "running": True,
            "log": "[ortho] seam selection 1/10 windows",
        }
    )

    assert manager.state.progress.stage_subphase == "orthorectify_seam_selection"
    assert manager.state.progress.completed_units == 1
    assert manager._throughput_key is not None
    assert manager._throughput_key[1] == "orthorectify_seam_selection"
    assert [sample[1] for sample in manager._throughput_samples] == [1.0]


def test_measured_ortho_eta_includes_unmeasured_composite_tail(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 10})
    manager = _manager_with_progress(image_count=10)
    manager.state.stage = "build_orthomosaic"
    progress = pme._progress_for_state(
        manager.state,
        image_count=10,
        update={"log": "[ortho] warped 5/10 images"},
        stable_rate=1.0,
    )
    phase = progress.phase_plan[progress.stage_index - 1]
    later_budget = sum(
        int(item["budget_seconds"])
        for item in progress.phase_plan[progress.stage_index :]
    )
    eta_without_composite_tail = int(round(5 * 0.80 + later_budget * 0.65))

    assert progress.eta_basis == "measured_stage_rate"
    assert progress.eta_low_seconds is not None
    assert progress.eta_low_seconds > eta_without_composite_tail
    assert phase["budget_seconds"] > 0

    generic = pme._progress_for_state(
        manager.state,
        image_count=10,
        update={"completed_units": 5, "total_units": 10, "unit": "photos"},
        stable_rate=1.0,
    )
    assert generic.stage_subphase == "explicit"
    assert generic.eta_basis == "planning_model"


def test_checkpoint_cache_context_and_stage_timings_survive_later_updates(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 10})
    manager = _manager_with_progress(image_count=10)
    manager._apply_update(
        {
            "stage": "prepare_dataset",
            "status": "Verifying saved dense surface",
            "running": True,
            "completed_units": 1,
            "total_units": 3,
            "unit": "checkpoint steps",
            "subphase": "checkpoint_verify",
            "current_item": "27 of 27 checkpoint artifacts",
            "checkpoint": {"id": "post-dense-test", "artifact_count": 27},
            "cache": {
                "hit": True,
                "retained_stages": ["alignment", "dense stereo"],
                "pending_stages": ["DSM", "orthomosaic", "validation"],
            },
        }
    )
    manager._apply_update(
        {
            "stage": "build_surface",
            "status": "Building DSM from saved cloud",
            "running": True,
            "current_item": "DSM rasterization",
        }
    )

    progress = manager.state.progress
    assert progress.checkpoint["id"] == "post-dense-test"
    assert progress.cache["hit"] is True
    assert progress.cache["pending_stages"][-1] == "validation"
    assert progress.current_item == "DSM rasterization"
    assert "prepare_dataset" in progress.stage_timings_seconds
    assert "build_surface" in progress.stage_timings_seconds


def test_post_dense_resume_trace_keeps_checkpoint_and_surface_progress_truthful(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 27})
    manager = _manager_with_progress(image_count=27, post_dense_resume=True)
    checkpoint_context = {
        "checkpoint": {"checkpoint_id": "post-dense-test", "status": "running"},
        "cache": {
            "hit": True,
            "checkpoint_id": "post-dense-test",
            "artifact_count": 27,
            "pending_stages": ["DSM", "orthomosaic", "validation"],
        },
    }
    trace = [
        {
            "stage": "prepare_dataset",
            "status": "Saved surface cache found",
            "completed_units": 0,
            "total_units": 27,
            "unit": "saved artifacts",
            "subphase": "checkpoint_cache_hit",
            "current_item": "Checkpoint manifest",
            **checkpoint_context,
        },
        {
            "stage": "prepare_dataset",
            "status": "Verifying saved surface cache",
            "completed_units": 27,
            "total_units": 27,
            "unit": "saved artifacts",
            "subphase": "checkpoint_verify",
            "current_item": "Integrity and QA verified",
        },
        {
            "stage": "prepare_dataset",
            "status": "Restoring saved surface cache",
            "completed_units": 27,
            "total_units": 27,
            "unit": "saved artifacts",
            "subphase": "checkpoint_materialize",
            "current_item": "Saved surface restored",
        },
        {
            "stage": "prepare_dataset",
            "status": "Saving resumed surface checkpoint",
            "completed_units": 27,
            "total_units": 27,
            "unit": "saved artifacts",
            "subphase": "checkpoint_recommit",
            "current_item": "New checkpoint committed",
        },
        {
            "stage": "prepare_dataset",
            "status": "Saved surface cache ready",
            "completed_units": 27,
            "total_units": 27,
            "unit": "saved artifacts",
            "subphase": "checkpoint_ready",
            "current_item": "Saved surface prepared",
            "checkpoint": {"checkpoint_id": "post-dense-test", "status": "ready"},
            "cache": {"restored": True, "recommit_status": "ready"},
        },
        {
            "stage": "build_surface",
            "status": "Bounding dense surface",
            "completed_units": 0,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_filtering",
            "current_item": "Cleaning point cloud",
        },
        {
            "stage": "build_surface",
            "status": "Cleaning point cloud",
            "current_item": "Cleaning point cloud",
        },
        {
            "stage": "build_surface",
            "status": "Validating usable dense surface",
            "completed_units": 1,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_validation",
            "current_item": "Validating filtered dense surface",
        },
        {
            "stage": "build_surface",
            "status": "Building DSM surface",
            "completed_units": 2,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_dsm",
            "current_item": "Building DSM surface",
        },
        {
            "stage": "build_surface",
            "status": "Building DSM surface",
            "current_item": "Building DSM surface",
        },
        {
            "stage": "build_surface",
            "status": "Checking surface diagnostics",
            "completed_units": 3,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_diagnostics",
            "current_item": "Checking surface diagnostics",
        },
        {
            "stage": "build_surface",
            "status": "Delayed surface validation event",
            "completed_units": 1,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_validation",
            "current_item": "Stale validation item",
        },
        {
            "stage": "build_surface",
            "status": "DSM ready for orthorectification",
            "completed_units": 4,
            "total_units": 4,
            "unit": "surface steps",
            "subphase": "resume_surface_ready",
            "current_item": "DSM ready",
        },
    ]

    observed: list[pme.MapBuildProgress] = []
    for update in trace:
        manager._apply_update({"running": True, **update})
        observed.append(manager.state.progress)

    assert [progress.percent for progress in observed] == sorted(progress.percent for progress in observed)
    assert [progress.stage_percent for progress in observed[:5]] == [0.0, 36.0, 70.0, 98.0, 100.0]
    assert all(progress.current_stage == "prepare_dataset" for progress in observed[:5])

    active_surface = observed[5:12]
    assert [progress.stage_percent for progress in active_surface] == [0.0, 0.0, 25.0, 50.0, 50.0, 75.0, 75.0]
    assert all(progress.current_stage == "build_surface" for progress in active_surface)
    assert all(progress.unit == "surface steps" for progress in active_surface)
    assert all(progress.total_units == 4 for progress in active_surface)
    assert all(progress.stage_percent < 100.0 for progress in active_surface)
    assert not any(progress.unit == "saved artifacts" for progress in observed[5:])
    assert active_surface[-1].completed_units == 3
    assert active_surface[-1].current_item == "Checking surface diagnostics"

    final = observed[-1]
    assert final.stage_percent == 100.0
    assert final.current_item == "DSM ready"
    assert final.cache["hit"] is True
    assert final.cache["restored"] is True
    assert final.cache["recommit_status"] == "ready"
    assert final.checkpoint["status"] == "ready"


def test_dense_total_uses_registered_camera_evidence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pme, "_COUNTERS_TTL_SECONDS", 0.0)
    qa_dir = tmp_path / "QA"
    qa_dir.mkdir()
    (qa_dir / "registration.json").write_text(
        '{"source_images": 10, "registered_images": 9}',
        encoding="utf-8",
    )
    sparse_dir = tmp_path / "dense" / "sparse"
    sparse_dir.mkdir(parents=True)
    (sparse_dir / "images.bin").write_bytes((7).to_bytes(8, "little"))
    depth_dir = tmp_path / "dense" / "stereo" / "depth_maps"
    depth_dir.mkdir(parents=True)
    for index in range(8):
        (depth_dir / f"map-{index}.bin").write_bytes(b"depth")
    manager = _manager_with_progress(image_count=10)
    manager.state.run_dir = str(tmp_path)
    manager.state.stage = "build_surface"

    manager._refresh_progress()

    assert manager.state.progress.counters["registered_images"] == 7
    assert manager.state.progress.completed_units == 8
    assert manager.state.progress.total_units == 14


def test_resume_plan_uses_a_post_dense_runtime_estimate() -> None:
    config = pme.MapBuildConfig(engine="colmap", dense_quality="balanced")
    fresh = pme._initial_progress("colmap", 200, config)
    resumed = pme._initial_progress("colmap", 200, config, post_dense_resume=True)

    assert resumed.plan_id == "colmap_post_dense_resume"
    assert resumed.estimated_total_seconds == pme._estimated_post_dense_resume_seconds(200, config)
    assert resumed.estimated_total_seconds < fresh.estimated_total_seconds
    assert sum(int(phase["budget_seconds"]) for phase in resumed.phase_plan) == resumed.estimated_total_seconds


def test_colmap_counters_follow_source_symlinks_and_report_depth_semantics(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pme, "_COUNTERS_TTL_SECONDS", 0.0)
    source = tmp_path / "source.JPG"
    source.write_bytes(b"photo")
    images = tmp_path / "images"
    images.mkdir()
    (images / "source.JPG").symlink_to(source)
    # A product raster at run root is not an input photo.
    (tmp_path / "dsm_raw.tif").write_bytes(b"raster")
    depth_dir = tmp_path / "dense" / "stereo" / "depth_maps"
    depth_dir.mkdir(parents=True)
    (depth_dir / "source.JPG.photometric.bin").write_bytes(b"depth")
    (depth_dir / "source.JPG.geometric.bin").write_bytes(b"depth")
    (depth_dir / "partial.JPG.photometric.bin").write_bytes(b"depth")

    counters = pme._run_counters(tmp_path, image_count_hint=2)

    assert counters["source_images"] == 1
    assert counters["working_images"] == 1
    assert counters["photometric_depth_views"] == 2
    assert counters["geometric_depth_views"] == 1
    assert counters["depth_views_ready"] == 1
    assert counters["depth_products"] == 3
    assert counters["depth_maps"] == 3


def test_failures_retain_last_achievement_and_product_contracts_reach_100(monkeypatch) -> None:
    monkeypatch.setattr(pme, "_run_counters", lambda *_args, **_kwargs: {"image_count": 100})
    manager = _manager_with_progress()
    manager._apply_update(
        {
            "stage": "build_surface",
            "status": "Dense stereo",
            "running": True,
            "completed_units": 40,
            "total_units": 100,
            "unit": "depth maps",
        }
    )
    achieved = manager.state.progress.percent
    manager._apply_update(
        {
            "stage": "build_surface",
            "status": "Dense stereo failed",
            "running": False,
            "failure": {"stage": "build_surface", "code": "dense_failed", "message": "Dense failed"},
        }
    )
    assert manager.state.progress.percent == achieved
    assert manager.state.progress.remaining_seconds is None
    assert manager.state.progress.eta_basis == "unavailable"

    accepted = _manager_with_progress()
    accepted.state.product_status = "accepted"
    accepted.state.running = False
    accepted.state.stage = "inspect_outputs"
    accepted._refresh_progress()
    assert accepted.state.progress.percent == 100.0
    assert accepted.state.progress.eta_low_seconds == accepted.state.progress.eta_high_seconds == 0


def test_all_engine_start_paths_publish_valid_weighted_progress_plans(tmp_path: Path, monkeypatch) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for index in range(3):
        Image.new("RGB", (8, 8), (index, index, index)).save(photos / f"IMG_{index:04d}.JPG")

    fake_pipeline = types.ModuleType("pipeline")

    class FakeMicMacPipeline:
        def stop(self) -> None:
            return None

    fake_pipeline.MicMacPipeline = FakeMicMacPipeline
    monkeypatch.setitem(sys.modules, "pipeline", fake_pipeline)
    monkeypatch.setattr(colmap_engine, "colmap_available", lambda: True)
    monkeypatch.setattr(colmap_engine, "colmap_recovery_preflight", lambda _profile: {"ok": True})
    monkeypatch.setattr(colmap_engine, "colmap_resume_preflight", lambda **_kwargs: {"ok": True})
    monkeypatch.setattr(colmap_engine, "restart_support", lambda *_args, **_kwargs: {"supported": False})
    monkeypatch.setattr(odm_engine, "odm_available", lambda: True)
    monkeypatch.setattr(odm_engine, "restart_support", lambda: {"supported": False})

    starts = []
    for engine in ("micmac", "colmap", "odm"):
        manager = pme.MapBuildManager()
        starts.append(
            manager.start(
                str(photos),
                pme.MapBuildConfig(engine=engine, output_root=str(tmp_path / f"runs-{engine}")),
                defer_start=True,
            )["status"]
        )
    resume_manager = pme.MapBuildManager()
    starts.append(
        resume_manager.start(
            str(photos),
            pme.MapBuildConfig(engine="colmap", output_root=str(tmp_path / "runs-resume")),
            defer_start=True,
            resume_run_dir=tmp_path / "source-run",
        )["status"]
    )

    for status in starts:
        progress = status["progress"]
        assert progress["schema"] == "dronestrata.build-progress/v2"
        assert progress["stage_index"] == 1
        assert progress["stage_count"] == len(progress["phase_plan"])
        assert 1 <= progress["overall_stage_index"] <= progress["stage_count"]
        assert status["revision"] == 1
        assert status["updated_at"] == status["observed_at"]

    for status in starts[:3]:
        phases = status["progress"]["phase_plan"]
        largest = max(phases, key=lambda phase: phase["weight"])
        assert largest["stage"] == "build_surface"
    assert starts[3]["progress"]["plan_id"] == "colmap_post_dense_resume"
    assert max(starts[3]["progress"]["phase_plan"], key=lambda phase: phase["weight"])["stage"] == "build_orthomosaic"
