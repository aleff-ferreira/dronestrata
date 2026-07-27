# SPDX-License-Identifier: AGPL-3.0-or-later
"""DroneStrata GLUEMAP entry point with phase-isolated model residency."""

from __future__ import annotations

import copy
import ctypes
import gc
import os
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _release_unused_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        malloc_trim = ctypes.CDLL(None).malloc_trim
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        malloc_trim(0)
    except (AttributeError, OSError):
        pass


def _configured_path(argv: list[str]) -> Path | None:
    for index, item in enumerate(argv):
        if item == "--config" and index + 1 < len(argv):
            return Path(argv[index + 1]).expanduser().resolve(strict=False)
        if item.startswith("--config="):
            return Path(item.split("=", 1)[1]).expanduser().resolve(strict=False)
    return None


def _repair_partial_sift_cache(config_path: Path | None) -> dict[str, Any]:
    """Remove only a partial SIFT database left by an interrupted run."""

    record: dict[str, Any] = {
        "schema": "dronestrata.gluemap-sift-cache-check/v1",
        "status": "not_applicable",
    }
    if config_path is None or not config_path.is_file():
        return record
    try:
        config_text = config_path.read_text(encoding="utf-8")
        try:
            import yaml

            config = yaml.safe_load(config_text) or {}
        except ModuleNotFoundError:
            # The production GLUEMAP environment includes PyYAML. Keep this
            # narrow fallback for lightweight diagnostics importing the entry
            # point without managed dependencies.
            config = {}
            for line in config_text.splitlines():
                key, separator, value = line.partition(":")
                if separator and key in {"images_path", "write_path"}:
                    config[key] = value.strip()
        images_path = Path(config["images_path"]).expanduser().resolve(strict=True)
        write_path = Path(config["write_path"]).expanduser().resolve(strict=False)
    except (KeyError, OSError, TypeError, ValueError):
        return record

    database = write_path / "database_sift.db"
    if not database.is_file():
        record["status"] = "cache_missing"
        return record
    image_suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    expected = Counter(
        path.name
        for path in images_path.rglob("*")
        if path.is_file() and path.suffix.lower() in image_suffixes
    )
    try:
        connection = sqlite3.connect(
            f"file:{database}?mode=ro",
            uri=True,
            timeout=5,
        )
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            actual = Counter(
                Path(row[0]).name
                for row in connection.execute("SELECT name FROM images")
            )
        finally:
            connection.close()
        complete = integrity == ("ok",) and actual == expected and bool(expected)
    except sqlite3.Error:
        complete = False

    record.update(
        status="valid" if complete else "invalidated_partial_cache",
        expected_images=sum(expected.values()),
        database=str(database),
    )
    if complete:
        return record
    for suffix in ("", "-shm", "-wal"):
        try:
            Path(f"{database}{suffix}").unlink(missing_ok=True)
        except OSError:
            pass
    # These products depend on the SIFT database. Learned star predictions do
    # not, so they remain available for the genuinely incremental retry.
    for name in (
        "database_merged.db",
        "database_tracks.db",
        "pairs.txt",
        "twoview_result.pth",
        "pipeline_timing.pth",
    ):
        try:
            (write_path / name).unlink(missing_ok=True)
        except OSError:
            pass
    return record


def _cuda_colmap_environment(binary: Path) -> dict[str, str]:
    environment = os.environ.copy()
    prefix = binary.resolve().parents[1]
    library_dir = prefix / "lib"
    existing_library_path = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(library_dir), existing_library_path) if value
    )
    preloads = [
        str(path)
        for path in (
            library_dir / "libatomic.so.1",
            library_dir / "libiomp5.so",
        )
        if path.is_file()
    ]
    if preloads:
        environment["LD_PRELOAD"] = " ".join(preloads)
    return environment


def _install_cuda_colmap_bridge() -> bool:
    """Use DroneStrata's CUDA COLMAP for GLUEMAP SIFT and pair matching."""

    binary_value = os.environ.get("DRONESTRATA_COLMAP_CUDA_BIN")
    if not binary_value:
        return False
    binary = Path(binary_value).expanduser().resolve(strict=False)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return False

    from gluemap.utils import colmap as colmap_utils

    pycolmap = colmap_utils.pycolmap
    if getattr(pycolmap, "_dronestrata_cuda_bridge", False):
        return True
    child_environment = _cuda_colmap_environment(binary)

    def run_colmap(arguments: list[str]) -> None:
        subprocess.run(
            [str(binary), *arguments],
            check=True,
            env=child_environment,
            text=True,
        )

    def accelerated_extract_features(
        database_path,
        image_path,
        image_names,
        camera_mode,
        reader_options,
        extraction_options=None,
        **kwargs,
    ) -> None:
        del camera_mode, kwargs
        database = Path(database_path).expanduser().resolve(strict=False)
        image_root = Path(image_path).expanduser().resolve(strict=True)
        image_list = database.with_suffix(".images.txt")
        normalized_names = []
        for name in image_names:
            path = Path(name)
            if path.is_absolute():
                path = path.resolve().relative_to(image_root)
            normalized_names.append(path.as_posix())
        image_list.write_text("\n".join(normalized_names) + "\n", encoding="utf-8")
        gpu_index = str(getattr(extraction_options, "gpu_index", "-1"))
        threads = max(
            1,
            int(os.environ.get("DRONESTRATA_GLUEMAP_SIFT_THREADS", "1")),
        )
        run_colmap(
            [
                "feature_extractor",
                "--database_path",
                str(database),
                "--image_path",
                str(image_root),
                "--image_list_path",
                str(image_list),
                "--ImageReader.camera_model",
                str(reader_options.camera_model),
                "--ImageReader.single_camera_per_image",
                "1",
                "--FeatureExtraction.use_gpu",
                "1",
                "--FeatureExtraction.gpu_index",
                gpu_index,
                "--FeatureExtraction.num_threads",
                str(threads),
            ]
        )

    def accelerated_match_image_pairs(
        *,
        database_path,
        matching_options,
        pairing_options,
        **kwargs,
    ) -> None:
        del kwargs
        gpu_index = str(getattr(matching_options, "gpu_index", "-1"))
        threads = max(
            1,
            int(os.environ.get("DRONESTRATA_GLUEMAP_THREADS", "1")),
        )
        run_colmap(
            [
                "matches_importer",
                "--database_path",
                str(Path(database_path).expanduser().resolve(strict=True)),
                "--match_list_path",
                str(Path(pairing_options.match_list_path).resolve(strict=True)),
                "--match_type",
                "pairs",
                "--FeatureMatching.use_gpu",
                "1",
                "--FeatureMatching.gpu_index",
                gpu_index,
                "--FeatureMatching.num_threads",
                str(threads),
            ]
        )

    pycolmap.extract_features = accelerated_extract_features
    pycolmap.match_image_pairs = accelerated_match_image_pairs
    pycolmap._dronestrata_cuda_bridge = True
    return True


def _install_phase_isolation() -> dict[str, Any]:
    """Prevent GLUEMAP's phase loaders from retaining the pose backbone."""

    import torch
    from gluemap import cli
    from gluemap.controllers import base_inference
    from gluemap.controllers import image_retrieval
    from gluemap.controllers import star_inference
    from gluemap.controllers import twoview_inference
    from gluemap.utils import gpu, model_loader

    original_load_models = model_loader.load_models
    cuda_colmap_bridge = _install_cuda_colmap_bridge()

    memory_efficient_mapanything = _truthy(
        os.environ.get("DRONESTRATA_MAPANYTHING_MEMORY_EFFICIENT")
    )
    if memory_efficient_mapanything:
        from mapanything.models.mapanything.model import MapAnything

        if not getattr(MapAnything, "_dronestrata_memory_efficient", False):
            original_mapanything_infer = MapAnything.infer

            def memory_efficient_infer(self, *args, **kwargs):
                # MapAnything's documented implementation adaptively
                # minibatches only its dense prediction head, the measured
                # VRAM bottleneck. The model, inputs and output contract stay
                # unchanged and all computation remains CUDA accelerated.
                kwargs["memory_efficient_inference"] = True
                return original_mapanything_infer(self, *args, **kwargs)

            MapAnything.infer = memory_efficient_infer
            MapAnything._dronestrata_memory_efficient = True

    def load_exact_models(args, keys=None):
        chosen_model = getattr(args, "chosen_model", "pi3")
        requested = {chosen_model} if keys is None else set(keys)
        effective_args = args
        if chosen_model not in requested:
            # Older GLUEMAP releases unconditionally add chosen_model. A
            # sentinel keeps phase-only SALAD/DG calls exact on those builds.
            effective_args = copy.copy(args)
            effective_args.chosen_model = "__dronestrata_phase_only__"
        models, device = original_load_models(effective_args, keys=requested)
        _release_unused_memory()
        return models, device

    model_loader.load_models = load_exact_models
    image_retrieval.load_models = load_exact_models
    twoview_inference.load_models = load_exact_models
    star_inference.load_models = load_exact_models

    original_retrieval_release = image_retrieval.SaladRetrievalPipeline._release_model

    def release_retrieval_model(self) -> None:
        original_retrieval_release(self)
        _release_unused_memory()

    image_retrieval.SaladRetrievalPipeline._release_model = release_retrieval_model

    original_inference_release = base_inference.BaseInferencePipeline._release_models

    def release_inference_models(self) -> None:
        original_inference_release(self)
        _release_unused_memory()

    base_inference.BaseInferencePipeline._release_models = release_inference_models

    star_pipeline = star_inference.StarInferencePipeline
    if (
        _truthy(os.environ.get("DRONESTRATA_GLUEMAP_PHASED_STAR"))
        and not getattr(star_pipeline, "_dronestrata_phased_residency", False)
    ):
        from gluemap.estimators.track_inference import TrackInference

        original_star_load = star_pipeline._load_models
        original_star_run_inference = star_pipeline._run_inference

        def phase_models(self) -> bool:
            return (
                not getattr(self.args, "use_dummy_tracks", False)
                and self.preloaded_models is None
            )

        def load_pose_model_only(self):
            if not phase_models(self):
                return original_star_load(self)
            chosen_model = getattr(self.args, "chosen_model", "pi3")
            if self.models is None:
                self.models, self.device = load_exact_models(
                    self.args, keys={chosen_model}
                )
                self._owns_models = True
            return self.models

        def run_pose_batch_only(self, batch_inference, batch):
            if not phase_models(self):
                return star_pipeline._dronestrata_original_run_batch(self, batch_inference, batch)
            outputs = batch_inference.main(
                batch,
                # Upstream rejects include_track=False unless this flag is
                # true; no dummy data is produced because tracking is omitted.
                use_dummy_tracks=True,
                include_track=False,
            )
            return outputs, {
                "forward_times": outputs.pop("_forward_time", 0.0),
                "tracking_times": outputs.pop("_track_time", 0.0),
            }

        def run_two_phase_inference(self, data_loader):
            result = original_star_run_inference(self, data_loader)
            if not phase_models(self):
                return result
            outputs, indices, batch_times, extras, load_time = result
            self._release_models()
            tracker_models, tracker_device = load_exact_models(
                self.args, keys={"vggsfm"}
            )
            tracker = TrackInference(tracker_models["vggsfm"], tracker_device)
            tracking_times = []
            try:
                with torch.no_grad():
                    for output, batch in zip(outputs, data_loader, strict=True):
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        started = time.perf_counter()
                        tracks = tracker.predict(batch, use_dummy_tracks=False)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        tracking_times.append(time.perf_counter() - started)
                        output["tracks"] = tracks["track"].cpu()
                        output["vis"] = tracks["vis"].cpu()
                        output["conf"] = tracks["conf"].cpu()
            finally:
                del tracker
                tracker_models.clear()
                _release_unused_memory()
            extras["tracking_times"] = tracking_times
            return outputs, indices, batch_times, extras, load_time

        star_pipeline._dronestrata_original_run_batch = star_pipeline._run_batch_step
        star_pipeline._phase_models = phase_models
        star_pipeline._load_models = load_pose_model_only
        star_pipeline._run_batch_step = run_pose_batch_only
        star_pipeline._run_inference = run_two_phase_inference
        star_pipeline._dronestrata_phased_residency = True

    def init_without_model_allocation(args):
        gpu.init_distributed_mode(args)
        rank = gpu.get_rank()
        world_size = gpu.get_world_size()
        if getattr(args, "cpu", False):
            device = torch.device("cpu")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        return rank, world_size, device, dtype

    cli.init_distributed = init_without_model_allocation
    return {
        "phase_exact_loading": True,
        "startup_model_allocation": False,
        "cpu_allocator_trim": True,
        "phased_star_inference": _truthy(
            os.environ.get("DRONESTRATA_GLUEMAP_PHASED_STAR")
        ),
        "mapanything_memory_efficient": memory_efficient_mapanything,
        "cuda_colmap_bridge": cuda_colmap_bridge,
    }


def main() -> int:
    from gluemap import cli

    cache_check = _repair_partial_sift_cache(_configured_path(sys.argv[1:]))
    if cache_check["status"] == "invalidated_partial_cache":
        print(
            "DroneStrata invalidated an incomplete SIFT cache before resume: "
            f"{cache_check['database']}",
            file=sys.stderr,
            flush=True,
        )
    _install_phase_isolation()
    result = cli.demo_main()
    return int(result or 0)


if __name__ == "__main__":
    raise SystemExit(main())
