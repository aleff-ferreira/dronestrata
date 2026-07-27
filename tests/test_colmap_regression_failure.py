# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dronestrata import colmap_engine


def _metrics(*, regressed: bool = False) -> dict[str, object]:
    return {
        "coverage_within_footprint_union": 0.8636 if regressed else 0.9031,
        "coverage_of_canvas": 0.6593 if regressed else 0.7255,
        "largest_fragment_fraction": 0.99,
        "images_contributing": 197 if regressed else 198,
        "sharpness_laplacian_var": 22_251.4 if regressed else 23_715.4,
        "color_mean_rgb": [80.0, 90.0, 70.0],
        "color_std_rgb": [20.0, 22.0, 18.0],
        "seam_visibility_ratio": 1.0,
        "local_displacement_p90_m": 0.5,
        "overlap_color_diff_mean": 5.0,
        "extent_m": [900.0, 900.0],
    }


def _process_failure(
    baseline: Path,
    candidate: Path,
    *,
    process_log: Path | None = None,
) -> colmap_engine.ExternalProcessFailure:
    command = [
        "/managed/python",
        "-m",
        "dronestrata.ortho_regression",
        "--baseline",
        str(baseline),
        "--candidate",
        str(candidate),
    ]
    return colmap_engine.ExternalProcessFailure(
        "Regression gate vs locked baseline",
        1,
        command,
        ["ORTHO REGRESSION: FAIL", "coverage metric output is not the API"],
        progress_stage="build_orthomosaic",
        process_log=process_log,
    )


def test_regression_process_failure_becomes_measured_pipeline_rejection(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    debug = run_dir / "ortho_debug"
    staging = run_dir / ".staging"
    checkpoint = run_dir / "checkpoints" / "post_dense" / "checkpoint.json"
    debug.mkdir(parents=True)
    staging.mkdir()
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text("{}", encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    candidate = debug / "stats.json"
    baseline.write_text(json.dumps(_metrics()), encoding="utf-8")
    candidate.write_text(json.dumps(_metrics(regressed=True)), encoding="utf-8")
    ortho = staging / "Orthomosaic.tif"
    dsm = staging / "dsm.tif"
    ortho.write_bytes(b"candidate ortho")
    dsm.write_bytes(b"candidate dsm")
    process_log = run_dir / "QA" / "process_logs" / "regression.log"

    failure = colmap_engine._orthorectify_regression_failure(
        _process_failure(baseline, candidate, process_log=process_log),
        baseline_path=baseline,
        candidate_stats_path=candidate,
        candidate_ortho=ortho,
        candidate_dsm=dsm,
        run_dir=run_dir,
    )

    assert failure is not None
    assert failure["status"] == "rejected"
    assert failure["category"] == "regression"
    assert failure["code"] == "baseline_regression"
    assert failure["stage"] == "build_orthomosaic"
    assert failure["retryable"] is True
    assert failure["overrideable"] is True
    evidence = failure["evidence"]
    assert evidence["baseline_stats_path"] == str(baseline)
    assert evidence["candidate_stats_path"] == str(candidate)
    assert evidence["saved_surface_checkpoint_path"] == str(checkpoint)
    assert evidence["process_log_path"] == str(process_log)
    assert evidence["comparison_failure_count"] == 4
    deficits = {item["metric"]: item for item in evidence["metric_deficits"]}
    assert deficits["coverage_within_footprint_union"]["baseline"] == pytest.approx(0.9031)
    assert deficits["coverage_within_footprint_union"]["candidate"] == pytest.approx(0.8636)
    assert deficits["coverage_within_footprint_union"]["tolerance_margin"] == pytest.approx(0.005)
    assert deficits["coverage_within_footprint_union"]["allowed_limit"] == pytest.approx(0.8981)
    assert deficits["coverage_within_footprint_union"]["deficit"] == pytest.approx(0.0345)
    assert deficits["sharpness_laplacian_var"]["tolerance_kind"] == "relative"
    assert deficits["sharpness_laplacian_var"]["tolerance"] == pytest.approx(0.05)
    assert set(item["code"] for item in failure["actions"]) == {
        "inspect_regression_candidate",
        "resume_post_dense",
        "fresh_rebuild",
    }
    report = json.loads((run_dir / "QA" / "orthomosaic_regression.json").read_text())
    assert report["status"] == "rejected"
    assert len(report["metric_deficits"]) == 4


def test_regression_translation_is_limited_to_the_exact_gate(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(json.dumps(_metrics()), encoding="utf-8")
    candidate.write_text(json.dumps(_metrics(regressed=True)), encoding="utf-8")
    process = colmap_engine.ExternalProcessFailure(
        "Some other Python stage",
        1,
        ["python", "-m", "dronestrata.ortho_regression", "--baseline", str(baseline), "--candidate", str(candidate)],
        ["failed"],
        progress_stage="build_orthomosaic",
    )

    assert colmap_engine._orthorectify_regression_failure(
        process,
        baseline_path=baseline,
        candidate_stats_path=candidate,
        candidate_ortho=tmp_path / "ortho.tif",
        candidate_dsm=tmp_path / "dsm.tif",
        run_dir=tmp_path,
    ) is None


def test_invalid_regression_evidence_is_not_labeled_as_measured_regression(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text("not json", encoding="utf-8")
    candidate.write_text(json.dumps(_metrics(regressed=True)), encoding="utf-8")
    command = [
        "python",
        "-m",
        "dronestrata.ortho_regression",
        "--baseline",
        str(baseline),
        "--candidate",
        str(candidate),
    ]
    process = colmap_engine.ExternalProcessFailure(
        "Regression gate vs locked baseline",
        2,
        command,
        ["ORTHO REGRESSION: ERROR"],
        progress_stage="build_orthomosaic",
    )

    failure = colmap_engine._orthorectify_regression_failure(
        process,
        baseline_path=baseline,
        candidate_stats_path=candidate,
        candidate_ortho=tmp_path / "ortho.tif",
        candidate_dsm=tmp_path / "dsm.tif",
        run_dir=tmp_path,
    )

    assert failure is not None
    assert failure["status"] == "failed"
    assert failure["code"] == "baseline_regression_evidence_invalid"
    assert failure["overrideable"] is False
    assert failure["evidence"]["metric_deficits"] == []
    assert failure["evidence"]["comparison_failures"] == [
        "locked baseline is missing, unreadable, or not a JSON object",
    ]


def test_regression_candidate_quarantine_is_retained_and_exposed(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    staging = run_dir / ".staging"
    debug = run_dir / "ortho_debug"
    staging.mkdir(parents=True)
    debug.mkdir()
    ortho = staging / "Orthomosaic.tif"
    dsm = staging / "dsm.tif"
    ortho.write_bytes(b"ortho")
    dsm.write_bytes(b"dsm")
    (debug / "stats.json").write_text("{}", encoding="utf-8")
    failure = {
        "category": "regression",
        "code": "baseline_regression",
        "evidence": {"candidate_artifacts": {"orthomosaic": str(ortho), "dsm": str(dsm)}},
    }

    quarantine = colmap_engine._quarantine_staging(run_dir, "baseline_regression")
    retained = colmap_engine._attach_regression_candidate_preservation(failure, quarantine)

    assert quarantine is not None
    assert not staging.exists()
    assert retained["evidence"]["candidate_preserved"] is True
    assert retained["evidence"]["candidate_quarantine_path"] == str(quarantine)
    assert Path(retained["evidence"]["candidate_artifacts"]["orthomosaic"]).read_bytes() == b"ortho"
    assert Path(retained["evidence"]["candidate_artifacts"]["dsm"]).read_bytes() == b"dsm"
    assert (debug / "stats.json").is_file()


def test_rasterize_raises_typed_regression_without_publishing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "run"
    dense = run_dir / "dense"
    model = run_dir / "model_txt"
    dense.mkdir(parents=True)
    model.mkdir()
    fused = dense / "fused.ply"
    fused.write_bytes(b"ply")
    (model / "cameras.txt").write_text("# camera\n", encoding="utf-8")
    (model / "images.txt").write_text("# images\n", encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(_metrics()), encoding="utf-8")
    ortho = run_dir / ".staging" / "Orthomosaic.tif"
    dsm = run_dir / ".staging" / "dsm.tif"

    def fake_stream(command, stage, current_run_dir, *, progress_stage, stop_event=None):
        del stop_event
        if "orthorectify.py" in " ".join(command):
            ortho.parent.mkdir(parents=True, exist_ok=True)
            ortho.write_bytes(b"candidate ortho")
            dsm.write_bytes(b"candidate dsm")
            debug = current_run_dir / "ortho_debug"
            debug.mkdir(parents=True, exist_ok=True)
            (debug / "stats.json").write_text(json.dumps(_metrics(regressed=True)), encoding="utf-8")
        if stage == "Regression gate vs locked baseline":
            raise colmap_engine.ExternalProcessFailure(
                stage,
                1,
                command,
                ["human output intentionally ignored"],
                progress_stage=progress_stage,
            )
        yield {"status": stage, "stage": progress_stage, "run_dir": str(current_run_dir), "running": True}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_validate_filtered_dense_surface", lambda *_args, **_kwargs: {})

    with pytest.raises(colmap_engine.PipelineStageFailure) as caught:
        list(colmap_engine._rasterize(
            fused,
            ortho,
            run_dir,
            0.08,
            baseline=baseline,
            dsm_out=dsm,
            prepared_model_txt=model,
            prepared_crop_contract={
                "schema": "dronestrata.dense-crop/v1",
                "pdal_bounds": "([-10,10],[-10,10],[-20,0])",
            },
            dsm_fill_distance_m=6.0,
        ))

    failure = caught.value.failure
    assert failure["code"] == "baseline_regression"
    assert failure["category"] == "regression"
    assert failure["evidence"]["output_tail"] == ["human output intentionally ignored"]
    assert ortho.read_bytes() == b"candidate ortho"
    assert dsm.read_bytes() == b"candidate dsm"
    assert (run_dir / "QA" / "orthomosaic_regression.json").is_file()
    assert not (run_dir / "products").exists()
