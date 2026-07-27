# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dronestrata import colmap_engine, orthorectify


def _stage_result(*, status: str = "candidate", failures: list[str] | None = None) -> dict:
    codes = ["coverage"] if failures is None else failures
    return {
        "schema": "dronestrata.stage-result/v1",
        "component": "orthorectify",
        "stage": "build_orthomosaic",
        "status": status,
        "code": "ortho.qa_candidate" if status == "candidate" else "ortho.passed",
        "exit_code": 0,
        "evidence": {"failures": [{"code": code} for code in codes]},
    }


def _stats(*, retry: bool = False) -> dict:
    return {
        "schema": "dronestrata.ortho-stats/v2",
        "dataset_fingerprint": "sha256:photos",
        "validation_status": "passed" if retry else "failed",
        "validation_failures": [] if retry else [{"code": "coverage", "overridden": False}],
        "coverage_within_footprint_union": 0.86 if retry else 0.82,
        "required_coverage_fraction": 0.85,
        "dsm_fill_distance_mode": "explicit" if retry else "automatic",
        "dsm_fill_distance_m": 6.0 if retry else 4.0,
        "sharpness_laplacian_var": 980.0 if retry else 1000.0,
        "seam_visibility_ratio": 1.05 if retry else 1.0,
        "local_displacement_p90_m": 0.7 if retry else 0.5,
        "local_displacement_samples": 20,
        "local_displacement_severe_samples": 1,
        "crs": {"epsg": 32720, "wkt": "WKT", "units": "metre"},
        "coordinate_frame": "global_utm",
        "working_frame_anchor": {"x": 830000.0, "y": 9600000.0},
        "geo_transform": [830000.0, 0.08, 0.0, 9601000.0, 0.0, -0.08],
        "extent": [830000.0, 9600000.0, 831000.0, 9601000.0],
        "extent_m": [1000.0, 1000.0],
        "canvas_px": [12500, 12500],
        "resolution_m": 0.08,
        "images_total": 198,
        "images_registered": 198,
        "registration_ratio": 1.0,
        "unregistered_images": [],
    }


def test_coverage_retry_requires_a_small_automatic_4m_coverage_only_miss() -> None:
    decision = colmap_engine._orthorectify_coverage_retry_eligibility(
        _stage_result(),
        _stats(),
    )

    assert decision["eligible"] is True
    assert decision["shortfall_fraction"] == pytest.approx(0.03)

    multiple = _stats()
    multiple["validation_failures"].append({"code": "seam_visibility"})
    assert colmap_engine._orthorectify_coverage_retry_eligibility(
        _stage_result(failures=["coverage", "seam_visibility"]),
        multiple,
    )["eligible"] is False

    too_far = _stats()
    too_far["coverage_within_footprint_union"] = 0.799
    assert "coverage_shortfall_outside_retry_window" in (
        colmap_engine._orthorectify_coverage_retry_eligibility(_stage_result(), too_far)["reason_codes"]
    )

    explicit = _stats()
    explicit["dsm_fill_distance_mode"] = "explicit"
    assert "initial_fill_not_automatic_4m" in (
        colmap_engine._orthorectify_coverage_retry_eligibility(_stage_result(), explicit)["reason_codes"]
    )


def test_coverage_retry_selection_enforces_absolute_relative_and_invariant_guards() -> None:
    initial = _stats()
    retry = _stats(retry=True)

    selected = colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        retry,
    )
    assert selected["accepted"] is True
    assert selected["relative_metrics"]["sharpness_ratio"] == pytest.approx(0.98)

    sharpness_regression = dict(retry, sharpness_laplacian_var=949.0)
    assert "sharpness_regressed" in colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        sharpness_regression,
    )["reason_codes"]

    seam_regression = dict(retry, seam_visibility_ratio=1.11)
    assert "seam_visibility_regressed" in colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        seam_regression,
    )["reason_codes"]

    displacement_regression = dict(retry, local_displacement_p90_m=1.51)
    reasons = colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        displacement_regression,
    )["reason_codes"]
    assert "local_displacement_absolute_limit" in reasons
    assert "local_displacement_regressed" in reasons

    severe = dict(retry, local_displacement_severe_samples=3)
    assert "local_displacement_severe_ratio" in colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        severe,
    )["reason_codes"]

    moved = dict(retry, extent=[830001.0, 9600000.0, 831001.0, 9601000.0])
    changed = colmap_engine._orthorectify_retry_selection(
        initial,
        _stage_result(status="passed", failures=[]),
        moved,
    )
    assert "geospatial_or_registration_contract_changed" in changed["reason_codes"]
    assert changed["changed_invariants"] == ["extent"]


def _restore_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    run_dir = tmp_path / "run"
    ortho = run_dir / ".staging" / "Orthomosaic.tif"
    dsm = run_dir / ".staging" / "dsm.tif"
    debug = run_dir / "ortho_debug"
    ortho.parent.mkdir(parents=True)
    debug.mkdir(parents=True)
    ortho.write_bytes(b"initial-ortho")
    dsm.write_bytes(b"initial-dsm")
    (debug / "stats.json").write_text(json.dumps(_stats()), encoding="utf-8")
    (debug / "stage_result.json").write_text(json.dumps(_stage_result()), encoding="utf-8")
    attempt = run_dir / "QA" / "orthorectify_attempts" / "01-automatic-4m"
    colmap_engine._snapshot_orthorectify_attempt(
        attempt,
        ortho=ortho,
        dsm=dsm,
        debug_dir=debug,
        label="automatic-4m",
        require_outputs=True,
    )
    ortho.write_bytes(b"retry-ortho")
    dsm.write_bytes(b"retry-dsm")
    (debug / "stats.json").write_text(json.dumps(_stats(retry=True)), encoding="utf-8")
    (debug / "stage_result.json").write_text(
        json.dumps(_stage_result(status="passed", failures=[])),
        encoding="utf-8",
    )
    return attempt, ortho, dsm, debug


def test_restore_staging_failure_leaves_live_candidate_and_archive_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt, ortho, dsm, debug = _restore_fixture(tmp_path)
    monkeypatch.setattr(
        colmap_engine,
        "_install_independent_checkpoint_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("injected staging copy failure")),
    )

    with pytest.raises(colmap_engine.OrthorectifyRestoreError) as caught:
        colmap_engine._restore_orthorectify_attempt(
            attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug,
        )

    assert ortho.read_bytes() == b"retry-ortho"
    assert dsm.read_bytes() == b"retry-dsm"
    assert json.loads((debug / "stats.json").read_text())["dsm_fill_distance_m"] == 6.0
    assert (attempt / "outputs" / "ortho.tif").read_bytes() == b"initial-ortho"
    assert (attempt / "outputs" / "dsm.tif").read_bytes() == b"initial-dsm"
    assert colmap_engine._validate_orthorectify_attempt_bundle(attempt)["label"] == "automatic-4m"
    assert caught.value.evidence["archived_fallback_valid"] is True
    assert caught.value.evidence["live_candidate_rolled_back"] is True


def test_restore_replacement_failure_rolls_back_the_complete_live_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempt, ortho, dsm, debug = _restore_fixture(tmp_path)
    real_replace = colmap_engine.os.replace

    def fail_second_install(source, destination):
        source_path = Path(source)
        destination_path = Path(destination)
        if (
            destination_path == dsm
            and source_path.name == "dsm.tif"
            and ".restore-" in source_path.as_posix()
        ):
            raise OSError("injected group replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr(colmap_engine.os, "replace", fail_second_install)

    with pytest.raises(colmap_engine.OrthorectifyRestoreError) as caught:
        colmap_engine._restore_orthorectify_attempt(
            attempt,
            ortho=ortho,
            dsm=dsm,
            debug_dir=debug,
        )

    assert ortho.read_bytes() == b"retry-ortho"
    assert dsm.read_bytes() == b"retry-dsm"
    assert json.loads((debug / "stats.json").read_text())["dsm_fill_distance_m"] == 6.0
    assert (attempt / "outputs" / "ortho.tif").read_bytes() == b"initial-ortho"
    assert colmap_engine._validate_orthorectify_attempt_bundle(attempt)["label"] == "automatic-4m"
    assert caught.value.evidence["live_candidate_rolled_back"] is True
    assert caught.value.evidence["rollback_errors"] == []


def _run_fake_rasterize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retry_sharpness: float = 980.0,
    retry_process_failure: bool = False,
    analyzer_oserror: bool = False,
    explicit_fill: float | None = None,
) -> tuple[list[list[str]], Path, Path]:
    run_dir = tmp_path / "run"
    dense = run_dir / "dense"
    dense.mkdir(parents=True)
    fused = dense / "fused.ply"
    fused.write_bytes(b"ply")
    model = run_dir / "model_txt"
    model.mkdir()
    (model / "cameras.txt").write_text("# camera\n", encoding="utf-8")
    (model / "images.txt").write_text("# images\n", encoding="utf-8")
    ortho = run_dir / ".staging" / "Orthomosaic.tif"
    dsm = run_dir / ".staging" / "dsm.tif"
    commands: list[list[str]] = []
    ortho_runs = 0

    def fake_stream(command, stage, current_run_dir, *, progress_stage, stop_event=None):
        nonlocal ortho_runs
        commands.append(list(command))
        if analyzer_oserror and stage == "Model QA (reprojection stats)":
            raise FileNotFoundError("optional model analyzer is unavailable")
        if "orthorectify.py" in " ".join(command):
            ortho_runs += 1
            output_ortho = Path(command[command.index("--out-ortho") + 1])
            output_dsm = Path(command[command.index("--out-dsm") + 1])
            debug = Path(command[command.index("--debug-dir") + 1])
            output_ortho.parent.mkdir(parents=True, exist_ok=True)
            output_ortho.write_bytes(b"retry-ortho" if ortho_runs == 2 else b"initial-ortho")
            output_dsm.write_bytes(b"retry-dsm" if ortho_runs == 2 else b"initial-dsm")
            debug.mkdir(parents=True, exist_ok=True)
            is_retry = ortho_runs == 2
            stats = _stats(retry=is_retry)
            if is_retry:
                stats["sharpness_laplacian_var"] = retry_sharpness
            if explicit_fill is not None and not is_retry:
                stats["dsm_fill_distance_mode"] = "explicit"
                stats["dsm_fill_distance_m"] = explicit_fill
            (debug / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
            (debug / "stage_result.json").write_text(
                json.dumps(_stage_result(
                    status="passed" if is_retry else "candidate",
                    failures=[] if is_retry else ["coverage"],
                )),
                encoding="utf-8",
            )
            if is_retry and retry_process_failure:
                raise colmap_engine.ExternalProcessFailure(
                    stage,
                    9,
                    command,
                    ["synthetic retry failure"],
                    progress_stage=progress_stage,
                )
        yield {"status": stage, "running": True, "run_dir": str(current_run_dir)}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_validate_filtered_dense_surface", lambda *_args, **_kwargs: {})
    list(colmap_engine._rasterize(
        fused,
        ortho,
        run_dir,
        0.08,
        dsm_out=dsm,
        prepared_model_txt=model,
        prepared_crop_contract={
            "schema": "dronestrata.dense-crop/v1",
            "pdal_bounds": "([-10,10],[-10,10],[-20,0])",
        },
        dsm_fill_distance_m=explicit_fill,
    ))
    return commands, ortho, dsm


def test_rasterizer_accepts_one_guarded_6m_coverage_retry_and_preserves_both_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands, ortho, dsm = _run_fake_rasterize(tmp_path, monkeypatch)
    orthorectify_commands = [
        command for command in commands if "orthorectify.py" in " ".join(command)
    ]

    assert len(orthorectify_commands) == 2
    assert "--dsm-fill-distance-m" not in orthorectify_commands[0]
    retry_index = orthorectify_commands[1].index("--dsm-fill-distance-m")
    assert orthorectify_commands[1][retry_index + 1] == "6"
    assert ortho.read_bytes() == b"retry-ortho"
    assert dsm.read_bytes() == b"retry-dsm"
    attempts = tmp_path / "run" / "QA" / "orthorectify_attempts"
    assert (attempts / "01-automatic-4m" / "outputs" / "ortho.tif").read_bytes() == b"initial-ortho"
    assert (attempts / "02-explicit-6m" / "outputs" / "ortho.tif").read_bytes() == b"retry-ortho"
    recovery = json.loads(
        (tmp_path / "run" / "QA" / "orthorectify_automatic_recovery.json").read_text()
    )
    assert recovery["status"] == "accepted"
    assert recovery["selected_attempt"] == "explicit-6m"


def test_missing_optional_model_analyzer_does_not_block_orthorectification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands, ortho, _dsm = _run_fake_rasterize(
        tmp_path,
        monkeypatch,
        analyzer_oserror=True,
    )

    assert ortho.read_bytes() == b"retry-ortho"
    assert len([command for command in commands if "orthorectify.py" in " ".join(command)]) == 2


def test_rasterizer_restores_4m_candidate_when_6m_quality_regresses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _commands, ortho, dsm = _run_fake_rasterize(
        tmp_path,
        monkeypatch,
        retry_sharpness=900.0,
    )

    assert ortho.read_bytes() == b"initial-ortho"
    assert dsm.read_bytes() == b"initial-dsm"
    restored_stats = json.loads((tmp_path / "run" / "ortho_debug" / "stats.json").read_text())
    assert restored_stats["dsm_fill_distance_mode"] == "automatic"
    assert restored_stats["validation_failures"] == [{"code": "coverage", "overridden": False}]
    recovery = json.loads(
        (tmp_path / "run" / "QA" / "orthorectify_automatic_recovery.json").read_text()
    )
    assert recovery["status"] == "restored_initial"
    assert "sharpness_regressed" in recovery["selection"]["reason_codes"]


def test_rasterizer_restores_4m_candidate_when_6m_process_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _commands, ortho, dsm = _run_fake_rasterize(
        tmp_path,
        monkeypatch,
        retry_process_failure=True,
    )

    assert ortho.read_bytes() == b"initial-ortho"
    assert dsm.read_bytes() == b"initial-dsm"
    attempts = tmp_path / "run" / "QA" / "orthorectify_attempts"
    assert (attempts / "02-explicit-6m" / "attempt.json").is_file()
    recovery = json.loads(
        (tmp_path / "run" / "QA" / "orthorectify_automatic_recovery.json").read_text()
    )
    assert recovery["status"] == "restored_initial"
    assert recovery["reason"] == "retry_process_failed"
    assert recovery["retry_process_failure"]["exit_code"] == 9


def test_retry_process_failure_remains_primary_when_fallback_restore_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_install = colmap_engine._install_independent_checkpoint_file

    def fail_restore_only(source, destination, **kwargs):
        if ".restore-" in Path(destination).as_posix():
            raise OSError("injected restore failure")
        return real_install(source, destination, **kwargs)

    monkeypatch.setattr(colmap_engine, "_install_independent_checkpoint_file", fail_restore_only)

    with pytest.raises(colmap_engine.PipelineStageFailure) as caught:
        _run_fake_rasterize(
            tmp_path,
            monkeypatch,
            retry_process_failure=True,
        )

    failure = caught.value.failure
    assert failure["code"] == "orthorectify_coverage_retry_process_failed"
    assert failure["stage"] == "build_orthomosaic"
    assert failure["evidence"]["primary_retry_failure"]["exit_code"] == 9
    assert failure["evidence"]["primary_retry_failure"]["output_tail"] == ["synthetic retry failure"]
    assert "injected restore failure" in failure["evidence"]["restore_failure"]["restore_error"]
    attempt = tmp_path / "run" / "QA" / "orthorectify_attempts" / "01-automatic-4m"
    assert (attempt / "outputs" / "ortho.tif").read_bytes() == b"initial-ortho"
    assert (attempt / "outputs" / "dsm.tif").read_bytes() == b"initial-dsm"
    assert colmap_engine._validate_orthorectify_attempt_bundle(attempt)["label"] == "automatic-4m"
    recovery = json.loads(
        (tmp_path / "run" / "QA" / "orthorectify_automatic_recovery.json").read_text()
    )
    assert recovery["status"] == "restore_failed"
    assert recovery["reason"] == "retry_process_failed"
    assert recovery["retry_process_failure"]["exit_code"] == 9


def test_explicit_fill_is_forwarded_and_never_automatically_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands, _ortho, _dsm = _run_fake_rasterize(
        tmp_path,
        monkeypatch,
        explicit_fill=5.5,
    )
    orthorectify_commands = [
        command for command in commands if "orthorectify.py" in " ".join(command)
    ]

    assert len(orthorectify_commands) == 1
    fill_index = orthorectify_commands[0].index("--dsm-fill-distance-m")
    assert orthorectify_commands[0][fill_index + 1] == "5.5"
    assert not (tmp_path / "run" / "QA" / "orthorectify_automatic_recovery.json").exists()


def test_explicit_fill_does_not_suppress_saved_depth_surface_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    dense = run_dir / "dense"
    model = run_dir / "model_txt"
    qa = run_dir / "QA"
    for directory in (dense, model, qa):
        directory.mkdir(parents=True, exist_ok=True)
    fused = dense / "fused.ply"
    fused.write_bytes(b"weak-surface")
    (model / "cameras.txt").write_text("# camera\n", encoding="utf-8")
    (model / "images.txt").write_text("# images\n", encoding="utf-8")
    ortho_runs = 0
    recovery_calls: list[Path] = []
    refresh_calls: list[Path] = []

    def fake_stream(command, stage, current_run_dir, *, progress_stage, stop_event=None):
        nonlocal ortho_runs
        del stop_event
        if "orthorectify.py" in " ".join(command):
            ortho_runs += 1
            fill_index = command.index("--dsm-fill-distance-m")
            assert command[fill_index + 1] == "6"
            if ortho_runs == 1:
                debug = Path(command[command.index("--debug-dir") + 1])
                debug.mkdir(parents=True, exist_ok=True)
                (debug / "stage_result.json").write_text(json.dumps({
                    "schema": "dronestrata.stage-result/v1",
                    "component": "orthorectify",
                    "stage": "build_orthomosaic",
                    "status": "rejected",
                    "code": "ortho.dsm_support",
                    "exit_code": 2,
                    "summary": "synthetic weak surface",
                    "evidence": {},
                }), encoding="utf-8")
                raise colmap_engine.ExternalProcessFailure(
                    stage,
                    2,
                    command,
                    ["synthetic weak surface"],
                    progress_stage=progress_stage,
                )
        yield {"status": stage, "running": True, "run_dir": str(current_run_dir)}

    def fake_recovery(path, **_kwargs):
        recovery_calls.append(Path(path))
        Path(path).write_bytes(b"recovered-surface")
        yield {"status": "Recovering surface", "running": True}
        return Path(path)

    def fake_refresh(path, **_kwargs):
        refresh_calls.append(Path(path))
        yield {"status": "Binding recovered surface", "running": True}
        return {"checkpoint_id": "recovered"}

    monkeypatch.setattr(colmap_engine, "_stream", fake_stream)
    monkeypatch.setattr(colmap_engine, "_surface_support_recovery", fake_recovery)
    monkeypatch.setattr(colmap_engine, "_refresh_global_surface_after_recovery", fake_refresh)
    monkeypatch.setattr(colmap_engine, "_record_surface_recovery_product_qa", lambda _path: {})
    monkeypatch.setattr(colmap_engine, "_validate_filtered_dense_surface", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(colmap_engine, "_model_image_count", lambda _path: 103)

    updates = list(colmap_engine._rasterize(
        fused,
        run_dir / ".staging" / "Orthomosaic.tif",
        run_dir,
        0.08,
        dsm_out=run_dir / ".staging" / "dsm.tif",
        prepared_model_txt=model,
        prepared_crop_contract={
            "schema": "dronestrata.dense-crop/v1",
            "pdal_bounds": "([-10,10],[-10,10],[-20,0])",
        },
        dsm_fill_distance_m=6.0,
        surface_recovery_workspace=tmp_path / "verified-depth-workspace",
    ))

    assert ortho_runs == 2
    assert recovery_calls == [fused]
    assert refresh_calls == [fused]
    assert any(update.get("status") == "Validating recovered surface" for update in updates)


@pytest.mark.parametrize("value", [0.0, 0.09, 50.01, float("nan"), float("inf")])
def test_rasterizer_rejects_invalid_explicit_fill_distance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    with pytest.raises(ValueError, match="between 0.1 and 50"):
        _run_fake_rasterize(tmp_path, monkeypatch, explicit_fill=value)


@pytest.mark.parametrize("value", ["0", "0.09", "50.01", "nan", "inf"])
def test_orthorectify_cli_rejects_invalid_explicit_fill_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
) -> None:
    monkeypatch.setattr(
        orthorectify.sys,
        "argv",
        [
            "orthorectify.py",
            "--model-dir", "model",
            "--images-dir", "images",
            "--dsm", "raw.tif",
            "--out-ortho", "ortho.tif",
            "--out-dsm", "dsm.tif",
            "--dsm-fill-distance-m", value,
        ],
    )

    with pytest.raises(SystemExit) as stopped:
        orthorectify._main()

    assert stopped.value.code == 2
