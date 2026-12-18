# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

try:  # Installed package
    from .neighbors import build_neighbor_graph, chunk_images, neighbors_for_chunk, read_exif_gps, write_mm3d_rel, write_neighbor_xml
    from .outputs import discover_outputs, zip_artifacts
    from .previews import make_preview
    from .georef import georeference_orientation
    from .utils import (
        StopRequested, build_pattern, check_mm3d_available, cleanup_intermediates,
        copy_or_symlink_images, detect_mm3d_version, detect_use_gpu_support,
        ensure_dir, list_images, resolve_mm3d_path, mm3d_ready, normalize_path,
        MEMORY_GUARD_EXIT_CODE, ProcessMemorySafetyStop,
        external_process_memory_guard_kwargs, guarded_popen,
        terminate_process_tree, timestamp, write_json,
    )
except ImportError:  # Legacy direct import after adding orthoGEN/ to sys.path
    from neighbors import build_neighbor_graph, chunk_images, neighbors_for_chunk, read_exif_gps, write_mm3d_rel, write_neighbor_xml
    from outputs import discover_outputs, zip_artifacts
    from previews import make_preview
    from georef import georeference_orientation
    from utils import (
        StopRequested, build_pattern, check_mm3d_available, cleanup_intermediates,
        copy_or_symlink_images, detect_mm3d_version, detect_use_gpu_support,
        ensure_dir, list_images, resolve_mm3d_path, mm3d_ready, normalize_path,
        MEMORY_GUARD_EXIT_CODE, ProcessMemorySafetyStop,
        external_process_memory_guard_kwargs, guarded_popen,
        terminate_process_tree, timestamp, write_json,
    )

RESTART_SUPPORT = {
    "supported": False,
    "mode": "retry_new_run",
    "reason": "MicMac intermediates are not content-addressed checkpoints; retry creates a new run and preserves prior evidence.",
}

CANONICAL_PROGRESS_STAGES = frozenset({
    "prepare_dataset",
    "match_photos",
    "calibrate_camera",
    "solve_cameras",
    "merge_alignment",
    "refine_alignment",
    "georeference",
    "build_surface",
    "build_orthomosaic",
    "inspect_outputs",
})


def restart_support() -> Dict[str, object]:
    return dict(RESTART_SUPPORT)


class MicMacPipeline:
    LOG_TAIL_LINES = 1200
    LOG_BUFFER_LIMIT = 8000
    STREAM_EVERY_N_LINES = 8

    def __init__(self) -> None:
        self.logs: List[str] = []
        self._log_lock = threading.Lock()
        self.current_status: str = ""
        self.current_stage: str = "prepare_dataset"
        self.status_banner: Optional[str] = None
        self.stop_event = threading.Event()
        self.manifest: Dict = {}
        self.current_proc: Optional[object] = None
        self.base_env: Optional[Dict[str, str]] = None
        self.current_run_dir: Optional[str] = None
        self.failure: Optional[Dict[str, object]] = None

    def stop(self) -> None:
        self.stop_event.set()

    # --- helpers ---------------------------------------------------------
    def _state(
        self,
        ortho_preview: Optional[str] = None,
        dsm_preview: Optional[str] = None,
        ortho_path: Optional[str] = None,
        dsm_path: Optional[str] = None,
        product: Optional[Dict] = None,
    ) -> Dict:
        status = self.current_status
        if self.status_banner and not (status or "").lower().startswith("complete"):
            status = f"{self.status_banner}\n{status}" if status else self.status_banner
        state = {
            "log": "\n".join(self.logs[-self.LOG_TAIL_LINES :]),
            "status": status,
            "stage": self.current_stage,
            "ortho_preview": ortho_preview,
            "dsm_preview": dsm_preview,
            "ortho_path": ortho_path,
            "dsm_path": dsm_path,
            "run_dir": self.current_run_dir,
            "restart_support": restart_support(),
        }
        if self.failure is not None:
            state["failure"] = dict(self.failure)
            state["running"] = False
        if product is not None:
            failures = (product.get("qa") or {}).get("failures") or []
            state.update({
                "product": product,
                "product_status": product.get("state"),
                "ok": product.get("state") == "accepted",
                "qa_failures": [failure for failure in failures if not failure.get("overridden")],
                "overrideable_failures": [failure for failure in failures if failure.get("overrideable")],
            })
        return state

    def _set_status(self, status: str, stage: str) -> None:
        if stage not in CANONICAL_PROGRESS_STAGES:
            raise ValueError(f"Unknown canonical progress stage: {stage}")
        self.current_status = status
        self.current_stage = stage

    def _log(self, msg: str) -> None:
        # The subprocess stdout drainer thread logs concurrently with the main loop.
        with self._log_lock:
            self.logs.append(msg)
            if len(self.logs) > self.LOG_BUFFER_LIMIT:
                del self.logs[: -self.LOG_BUFFER_LIMIT]

    def _log_mm_error(self, workdir: str) -> None:
        """Surface the last MicMac MM-Error file to the UI for faster diagnosis."""
        err_dir = Path(workdir) / "Tmp-MM-Dir"
        if not err_dir.exists():
            return
        errors = sorted(err_dir.glob("MM-Error-*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not errors:
            return
        latest = errors[0]
        try:
            lines = latest.read_text(encoding="utf-8", errors="ignore").splitlines()
            tail = "\n".join(lines[-40:])
            self._log(f"MicMac error details ({latest.name}):\n{tail}")
        except Exception:
            return

    def _tiepoint_stats(self, homol_dir: Path, images: List[str]) -> Dict:
        """Approximate tie-point quality metrics from Homol/ directory."""
        stats: Dict[str, object] = {
            "pairs": 0,
            "approx_tie_points": 0,
            "avg_tie_points_per_pair": 0.0,
            "avg_neighbors_per_image": 0.0,
            "max_neighbors": 0,
            "images_without_neighbors": [],
        }
        if not homol_dir.exists():
            return stats
        neighbors = Counter()
        pair_counts: List[int] = []
        for dat in homol_dir.glob("**/*.dat"):
            try:
                src = dat.parent.name.replace("Pastis", "")
                neighbors[src] += 1
                stats["pairs"] += 1
                # Rough estimate: each tie point is ~32 bytes (4 doubles) in .dat
                approx = max(1, dat.stat().st_size // 32)
                stats["approx_tie_points"] += approx
                pair_counts.append(approx)
            except Exception:
                continue
        if stats["pairs"]:
            stats["avg_tie_points_per_pair"] = round(
                float(stats["approx_tie_points"]) / float(stats["pairs"]), 2
            )
        if neighbors:
            stats["avg_neighbors_per_image"] = round(sum(neighbors.values()) / len(neighbors), 2)
            stats["max_neighbors"] = max(neighbors.values())
        missing = [im for im in images if im not in neighbors]
        stats["images_without_neighbors"] = missing
        return stats

    def _homol_graph(self, homol_dir: Path, images: List[str]) -> Dict[str, set]:
        wanted = set(images)
        graph = {im: set() for im in images}
        if not homol_dir.exists():
            return graph
        for dat in homol_dir.glob("**/*.dat"):
            src = dat.parent.name.replace("Pastis", "")
            dst = dat.stem
            if src in wanted and dst in wanted:
                graph[src].add(dst)
                graph[dst].add(src)
        return graph

    def _largest_homol_component(self, homol_dir: Path, images: List[str]) -> List[str]:
        graph = self._homol_graph(homol_dir, images)
        seen = set()
        best = set()
        for image in images:
            if image in seen:
                continue
            stack = [image]
            component = set()
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                stack.extend(graph.get(current, set()) - component)
            seen.update(component)
            if len(component) > len(best):
                best = component
        return [image for image in images if image in best and graph.get(image)]

    def _orientation_images(self, run_dir: Path, ori_name: str, ordered_images: List[str]) -> List[str]:
        ori_dir = run_dir / f"Ori-{ori_name}"
        if not ori_dir.exists():
            return []
        oriented = set()
        for xml in ori_dir.glob("Orientation-*.xml"):
            name = xml.name[len("Orientation-") : -len(".xml")]
            oriented.add(name)
        return [image for image in ordered_images if image in oriented]

    def _camera_centers(self, run_dir: Path, ori_name: str) -> Dict[str, tuple]:
        """Parse the perspective-centre (X Y Z) of each oriented camera."""
        ori_dir = run_dir / f"Ori-{ori_name}"
        centers: Dict[str, tuple] = {}
        if not ori_dir.exists():
            return centers
        centre_re = re.compile(r"<Centre>\s*([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s*</Centre>")
        for xml in ori_dir.glob("Orientation-*.xml"):
            try:
                m = centre_re.search(xml.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            if m:
                name = xml.name[len("Orientation-") : -len(".xml")]
                centers[name] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        return centers

    def _bounded_dense_plan(self, run_dir: Path, ori_name: str, images: List[str], max_ortho_px: int = 10000) -> Dict:
        """Guard the dense/ortho stage against the two blow-ups seen on weak
        vegetation networks: a few outlier camera centres (from a rough Martini
        seed that Campari could not reject) inflate the terrain bounding box, and
        MicMac's auto ResolTerrain over that box makes Malt allocate a multi-GB
        DSM grid (observed: 30 GB, then a segfault).

        Returns the inlier image list plus a ResolTerrain that caps the ortho to
        ~max_ortho_px per side. Ground units are frame-agnostic, so the cap
        self-adapts (a tight ~500 m survey lands near the true GSD; an
        outlier-inflated box degrades gracefully to a coarse-but-renderable ortho).
        """
        centers = self._camera_centers(run_dir, ori_name)
        plan: Dict[str, object] = {"inliers": list(images), "resol_terrain": None, "excluded": []}
        pts = [(name, xy[0], xy[1]) for name, xy in centers.items()]
        if len(pts) < 4:
            return plan
        xs = sorted(p[1] for p in pts)
        ys = sorted(p[2] for p in pts)
        med_x, med_y = xs[len(xs) // 2], ys[len(ys) // 2]
        # Robust scale via median absolute deviation; keep cameras within a
        # generous 6x-MAD radius, which drops far-flung outliers without touching
        # a normally dispersed survey block.
        dev = sorted(math.hypot(p[1] - med_x, p[2] - med_y) for p in pts)
        mad = dev[len(dev) // 2] or (dev[-1] or 1.0)
        radius = max(6.0 * mad, dev[int(0.9 * (len(dev) - 1))])
        inliers = [(name, x, y) for (name, x, y) in pts if math.hypot(x - med_x, y - med_y) <= radius]
        if len(inliers) < max(4, int(0.5 * len(pts))):
            inliers = pts  # too aggressive; keep everything and rely on the resolution cap
        excluded = [name for (name, _x, _y) in pts if name not in {n for (n, _a, _b) in inliers}]
        ordered = [img for img in images if img in {n for (n, _a, _b) in inliers}]
        extent = max(
            (max(x for _n, x, _y in inliers) - min(x for _n, x, _y in inliers)),
            (max(y for _n, _x, y in inliers) - min(y for _n, _x, y in inliers)),
            1e-6,
        )
        plan["inliers"] = ordered or list(images)
        plan["excluded"] = excluded
        plan["resol_terrain"] = extent / float(max(1000, max_ortho_px))
        return plan

    def _reproj_stats(self) -> Dict:
        stats: Dict[str, object] = {"sigma_samples": [], "median_sigma": None, "lines": []}
        sigma_re = re.compile(r"Sigma[^=]*=\s*([0-9.]+)")
        lines = [ln for ln in self.logs if "Sigma" in ln or "reproj" in ln.lower()]
        stats["lines"] = lines[-10:]
        for ln in lines:
            m = sigma_re.search(ln)
            if m:
                try:
                    stats["sigma_samples"].append(float(m.group(1)))
                except ValueError:
                    continue
        if stats["sigma_samples"]:
            try:
                med = sorted(stats["sigma_samples"])[len(stats["sigma_samples"]) // 2]
                stats["median_sigma"] = med
            except Exception:
                pass
        return stats

    def _gcp_stats(self) -> Dict:
        stats: Dict[str, object] = {"rmse_samples": [], "lines": []}
        rmse_re = re.compile(r"RMSE[^0-9]*([0-9.]+)")
        lines = [ln for ln in self.logs if "GCP" in ln or "Campari" in ln]
        stats["lines"] = lines[-10:]
        for ln in lines:
            m = rmse_re.search(ln)
            if m:
                try:
                    stats["rmse_samples"].append(float(m.group(1)))
                except ValueError:
                    continue
        return stats

    def _write_qa_report(self, run_dir: Path, qa: Dict) -> None:
        qa_dir = run_dir / "QA"
        ensure_dir(qa_dir.as_posix())
        write_json(qa_dir / "qa.json", qa)

    def _quarantine_private_stages(self, run_dir: Path, reason: str) -> None:
        root = run_dir / ".dronestrata-staging"
        if not root.is_dir():
            return
        from dronestrata.product_contract import quarantine_artifacts

        for stage in list(root.iterdir()):
            if not stage.is_dir():
                continue
            try:
                quarantine_artifacts(stage, run_dir / "quarantine", reason=reason)
            except Exception as exc:
                self._log(f"Could not quarantine private product stage {stage.name}: {exc}")
        try:
            root.rmdir()
        except OSError:
            pass

    def _assemble_tawny_tiles(
        self,
        run_dir: Path,
        tawny_source: str,
        ortho_out: str,
    ) -> Generator[Dict, None, None]:
        """Assemble Tawny's overflow tiles into one streaming BigTIFF.

        MicMac falls back to ``<stem>_Tile_<column>_<row>.tif`` when a classic
        TIFF crosses 4 GiB, but can leave a tiny corrupt file at the requested
        output path.  The tile names and world file are sufficient to build a
        lossless VRT without loading the survey into RAM.
        """

        source_dir = run_dir / tawny_source
        requested = source_dir / ortho_out
        try:
            from PIL import Image

            with Image.open(requested) as image:
                image.verify()
            if requested.stat().st_size > 1024:
                return
        except Exception:
            pass
        stem = Path(ortho_out).stem
        suffix = Path(ortho_out).suffix or ".tif"
        tile_re = re.compile(rf"^{re.escape(stem)}_Tile_(\d+)_(\d+){re.escape(suffix)}$", re.IGNORECASE)
        indexed: dict[tuple[int, int], tuple[Path, int, int]] = {}
        for tile in sorted(source_dir.glob(f"{stem}_Tile_*_*{suffix}")):
            match = tile_re.match(tile.name)
            if not match:
                continue
            try:
                with Image.open(tile) as image:
                    width, height = image.size
                    if image.mode not in {"RGB", "RGBA"} or width <= 0 or height <= 0:
                        raise ValueError(f"unsupported tile mode or dimensions: {image.mode} {image.size}")
            except Exception as exc:
                raise RuntimeError(f"Tawny overflow tile is unreadable ({tile.name}): {exc}") from exc
            indexed[(int(match.group(1)), int(match.group(2)))] = (tile, width, height)
        if not indexed:
            return
        columns = max(column for column, _row in indexed) + 1
        rows = max(row for _column, row in indexed) + 1
        missing = [(column, row) for row in range(rows) for column in range(columns) if (column, row) not in indexed]
        if missing:
            raise RuntimeError(f"Tawny overflow mosaic is missing {len(missing)} tile(s): {missing[:6]}")
        column_widths = [max(indexed[(column, row)][1] for row in range(rows)) for column in range(columns)]
        row_heights = [max(indexed[(column, row)][2] for column in range(columns)) for row in range(rows)]
        width, height = sum(column_widths), sum(row_heights)
        x_offsets = [sum(column_widths[:column]) for column in range(columns)]
        y_offsets = [sum(row_heights[:row]) for row in range(rows)]

        world_file = requested.with_suffix(".tfw")
        try:
            a, d, b, e, c, f = [float(line.strip()) for line in world_file.read_text().splitlines() if line.strip()]
        except (OSError, ValueError) as exc:
            raise RuntimeError("Tawny overflow tiles have no readable world file") from exc
        geotransform = (c - a / 2 - b / 2, a, b, f - d / 2 - e / 2, d, e)

        vrt = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
        ET.SubElement(vrt, "GeoTransform").text = ", ".join(f"{value:.17g}" for value in geotransform)
        color_names = ("Red", "Green", "Blue")
        for band_number, color in enumerate(color_names, 1):
            band = ET.SubElement(vrt, "VRTRasterBand", dataType="Byte", band=str(band_number))
            ET.SubElement(band, "ColorInterp").text = color
            for row in range(rows):
                for column in range(columns):
                    tile, tile_width, tile_height = indexed[(column, row)]
                    source = ET.SubElement(band, "SimpleSource")
                    ET.SubElement(source, "SourceFilename", relativeToVRT="1").text = tile.name
                    ET.SubElement(source, "SourceBand").text = str(band_number)
                    ET.SubElement(
                        source,
                        "SrcRect",
                        xOff="0",
                        yOff="0",
                        xSize=str(tile_width),
                        ySize=str(tile_height),
                    )
                    ET.SubElement(
                        source,
                        "DstRect",
                        xOff=str(x_offsets[column]),
                        yOff=str(y_offsets[row]),
                        xSize=str(tile_width),
                        ySize=str(tile_height),
                    )
        ET.indent(vrt, space="  ")
        vrt_path = source_dir / f".{stem}.tawny-tiles.vrt"
        ET.ElementTree(vrt).write(vrt_path, encoding="utf-8", xml_declaration=True)
        translate = self._gdal_tool("gdal_translate")
        if not translate:
            raise RuntimeError("GDAL gdal_translate is required to assemble Tawny overflow tiles")
        assembled = source_dir / f".{stem}.bigtiff-{uuid.uuid4().hex}.tif"
        self._set_status("Assembling tiled orthomosaic", "build_orthomosaic")
        self._log(f"Tawny emitted {len(indexed)} overflow tiles; assembling {width}x{height} lossless BigTIFF.")
        try:
            yield from self._run_cmd(
                [
                    translate,
                    "-of", "GTiff",
                    "-co", "BIGTIFF=YES",
                    "-co", "TILED=YES",
                    "-co", "COMPRESS=LZW",
                    "-co", "NUM_THREADS=ALL_CPUS",
                    vrt_path.as_posix(),
                    assembled.as_posix(),
                ],
                run_dir.as_posix(),
            )
            os.replace(assembled, requested)
        finally:
            assembled.unlink(missing_ok=True)
        qa_dir = run_dir / "QA"
        ensure_dir(qa_dir.as_posix())
        write_json(qa_dir / "tawny_tiles.json", {
            "schema": "dronestrata.tawny-tiles/v1",
            "source": tawny_source,
            "tile_count": len(indexed),
            "grid": [columns, rows],
            "size": [width, height],
            "output": requested.as_posix(),
        })

    def _normalise_tawny_rgba(
        self,
        run_dir: Path,
        tawny_source: str,
        ortho_path: Path,
    ) -> Generator[Dict, None, Dict[str, object]]:
        """Attach MicMac's authoritative terrain mask as the alpha band."""

        from PIL import Image

        with Image.open(ortho_path) as image:
            width, height, mode = image.width, image.height, image.mode
        if mode == "RGBA":
            return {"status": "measured", "method": "native Tawny alpha"}
        translate = self._gdal_tool("gdal_translate")
        warp = self._gdal_tool("gdalwarp")
        if not translate or not warp:
            return {"status": "error", "method": "MicMac terrain mask", "reason": "GDAL tools unavailable"}

        source_dir = run_dir / tawny_source
        mask_manifest = source_dir / "MTDMaskOrtho.xml"
        try:
            mask_tree = ET.parse(mask_manifest).getroot()
            mask_value = (mask_tree.findtext("NameFile") or "").strip()
            metadata_value = (mask_tree.findtext("NameMTD") or "").strip()
            mask_path = (source_dir / mask_value).resolve()
            metadata_path = (source_dir / metadata_value).resolve()
            metadata = ET.parse(metadata_path).getroot()
            mask_size = [int(value) for value in (metadata.findtext("NombrePixels") or "").split()]
            mask_origin = [float(value) for value in (metadata.findtext("OriginePlani") or "").split()]
            mask_resolution = [float(value) for value in (metadata.findtext("ResolutionPlani") or "").split()]
            if len(mask_size) != 2 or len(mask_origin) != 2 or len(mask_resolution) != 2 or not mask_path.is_file():
                raise ValueError("mask metadata is incomplete")
        except (OSError, ValueError, ET.ParseError) as exc:
            # Keep a usable candidate for explicit operator inspection, but mark
            # coverage evidence as unavailable so the common QA contract rejects
            # it unless that suggestion is acknowledged.
            fallback = ortho_path.with_name(f".{ortho_path.stem}.rgba-{uuid.uuid4().hex}.tif")
            try:
                yield from self._run_cmd(
                    [warp, "-overwrite", "-dstalpha", "-co", "BIGTIFF=YES", "-co", "COMPRESS=LZW", "-co", "TILED=YES", ortho_path.as_posix(), fallback.as_posix()],
                    run_dir.as_posix(),
                )
                os.replace(fallback, ortho_path)
            finally:
                fallback.unlink(missing_ok=True)
            return {"status": "not_observable", "method": "fallback all-valid alpha", "reason": str(exc)}

        world_file = ortho_path.with_suffix(".tfw")
        try:
            a, d, b, e, c, f = [float(line.strip()) for line in world_file.read_text().splitlines() if line.strip()]
        except (OSError, ValueError) as exc:
            raise RuntimeError("MicMac orthomosaic has no readable world file for terrain-mask alignment") from exc
        ortho_gt = (c - a / 2 - b / 2, a, b, f - d / 2 - e / 2, d, e)
        corners = [
            (ortho_gt[0], ortho_gt[3]),
            (ortho_gt[0] + width * ortho_gt[1], ortho_gt[3] + width * ortho_gt[4]),
            (ortho_gt[0] + height * ortho_gt[2], ortho_gt[3] + height * ortho_gt[5]),
            (ortho_gt[0] + width * ortho_gt[1] + height * ortho_gt[2], ortho_gt[3] + width * ortho_gt[4] + height * ortho_gt[5]),
        ]
        bounds = (min(x for x, _y in corners), min(y for _x, y in corners), max(x for x, _y in corners), max(y for _x, y in corners))
        mask_gt = (
            mask_origin[0] - mask_resolution[0] / 2,
            mask_resolution[0],
            0.0,
            mask_origin[1] - mask_resolution[1] / 2,
            0.0,
            mask_resolution[1],
        )
        mask_vrt = source_dir / f".coverage-mask-{uuid.uuid4().hex}.vrt"
        aligned_mask = source_dir / f".coverage-mask-aligned-{uuid.uuid4().hex}.tif"
        rgba_vrt = source_dir / f".rgba-{uuid.uuid4().hex}.vrt"
        normalized = source_dir / f".rgba-{uuid.uuid4().hex}.tif"
        try:
            mask_root = ET.Element("VRTDataset", rasterXSize=str(mask_size[0]), rasterYSize=str(mask_size[1]))
            ET.SubElement(mask_root, "GeoTransform").text = ", ".join(f"{value:.17g}" for value in mask_gt)
            mask_band = ET.SubElement(mask_root, "VRTRasterBand", dataType="Byte", band="1")
            mask_source = ET.SubElement(mask_band, "SimpleSource")
            ET.SubElement(mask_source, "SourceFilename", relativeToVRT="0").text = mask_path.as_posix()
            ET.SubElement(mask_source, "SourceBand").text = "1"
            ET.ElementTree(mask_root).write(mask_vrt, encoding="utf-8", xml_declaration=True)
            yield from self._run_cmd(
                [
                    warp, "-overwrite", "-r", "near", "-ot", "Byte", "-wo", "INIT_DEST=0",
                    "-te", *(f"{value:.17g}" for value in bounds),
                    "-ts", str(width), str(height),
                    "-co", "BIGTIFF=YES", "-co", "TILED=YES", "-co", "COMPRESS=LZW",
                    mask_vrt.as_posix(), aligned_mask.as_posix(),
                ],
                run_dir.as_posix(),
            )
            rgba_root = ET.Element("VRTDataset", rasterXSize=str(width), rasterYSize=str(height))
            ET.SubElement(rgba_root, "GeoTransform").text = ", ".join(f"{value:.17g}" for value in ortho_gt)
            for band_number, color in enumerate(("Red", "Green", "Blue"), 1):
                band = ET.SubElement(rgba_root, "VRTRasterBand", dataType="Byte", band=str(band_number))
                ET.SubElement(band, "ColorInterp").text = color
                source = ET.SubElement(band, "SimpleSource")
                ET.SubElement(source, "SourceFilename", relativeToVRT="0").text = ortho_path.as_posix()
                ET.SubElement(source, "SourceBand").text = str(band_number)
            alpha = ET.SubElement(rgba_root, "VRTRasterBand", dataType="Byte", band="4")
            ET.SubElement(alpha, "ColorInterp").text = "Alpha"
            alpha_source = ET.SubElement(alpha, "ComplexSource")
            ET.SubElement(alpha_source, "SourceFilename", relativeToVRT="0").text = aligned_mask.as_posix()
            ET.SubElement(alpha_source, "SourceBand").text = "1"
            ET.SubElement(alpha_source, "ScaleOffset").text = "0"
            ET.SubElement(alpha_source, "ScaleRatio").text = "255"
            ET.ElementTree(rgba_root).write(rgba_vrt, encoding="utf-8", xml_declaration=True)
            yield from self._run_cmd(
                [
                    translate, "-of", "GTiff", "-co", "BIGTIFF=YES", "-co", "TILED=YES",
                    "-co", "COMPRESS=LZW", "-co", "NUM_THREADS=ALL_CPUS",
                    rgba_vrt.as_posix(), normalized.as_posix(),
                ],
                run_dir.as_posix(),
            )
            os.replace(normalized, ortho_path)
        finally:
            for temporary in (mask_vrt, aligned_mask, rgba_vrt, normalized):
                temporary.unlink(missing_ok=True)
        return {
            "status": "measured",
            "method": "MicMac MTDMaskOrtho terrain support",
            "source_mask": mask_path.as_posix(),
        }

    @staticmethod
    def _gdal_tool(name: str) -> Optional[str]:
        from dronestrata.paths import MANAGED_TOOLS_ROOT

        found = shutil.which(name)
        if found:
            return found
        for bundled in (
            MANAGED_TOOLS_ROOT / "env" / "bin" / name,
            MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / name,
            MANAGED_TOOLS_ROOT / "env_micmac_build" / "bin" / name,
        ):
            if bundled.is_file():
                return bundled.as_posix()
        return None

    @staticmethod
    def _qa_python() -> Optional[str]:
        from dronestrata.paths import MANAGED_TOOLS_ROOT

        candidates = (
            MANAGED_TOOLS_ROOT / "env" / "bin" / "python",
            MANAGED_TOOLS_ROOT / "env_colmap" / "bin" / "python",
            MANAGED_TOOLS_ROOT / "env_micmac_build" / "bin" / "python",
        )
        return next((path.as_posix() for path in candidates if path.is_file()), None)

    @staticmethod
    def _override_enabled(overrides: Optional[Dict[str, object]], code: str) -> bool:
        value = (overrides or {}).get(code)
        return value is True or (isinstance(value, str) and value.lower() in {"1", "true", "yes"})

    def _gate_orientation_ratio(
        self,
        oriented: int,
        total: int,
        minimum: float,
        overrides: Optional[Dict[str, object]],
    ) -> None:
        ratio = oriented / total if total else 0.0
        gate = {
            "code": "partial_registration",
            "value": ratio,
            "threshold": minimum,
            "overrideable": True,
            "overridden": self._override_enabled(overrides, "partial_registration"),
        }
        self.manifest.setdefault("qa_gates", []).append(gate)
        if ratio < minimum and not gate["overridden"]:
            self._log(
                f"Registration QA warning: only {oriented}/{total} photos ({ratio:.1%}) were registered; "
                "continuing to a quarantinable candidate so this suggestion can be explicitly overridden."
            )
        elif ratio < minimum:
            self._log(
                f"Operator override accepted: continuing with {oriented}/{total} registered photos ({ratio:.1%})."
            )

    def _run_cmd(
        self,
        cmd: List[str],
        workdir: str,
        env: Optional[Dict[str, str]] = None,
        allow_gpu_fallback: bool = False,
    ) -> Generator[Dict, None, None]:
        """Run a MicMac command with robust stdout draining to avoid pipe backpressure hangs."""
        mm3d_path = resolve_mm3d_path()
        if mm3d_path and cmd and cmd[0] == "mm3d":
            cmd = [mm3d_path] + cmd[1:]
        start_ts = timestamp()
        rc: Optional[int] = None
        proc: Optional[subprocess.Popen] = None
        attempt = 0
        base_env = env.copy() if env else (self.base_env.copy() if self.base_env else os.environ.copy())
        while True:
            try:
                seen_oom = False
                command_tail: deque[str] = deque(maxlen=30)
                self._log(f"$ {' '.join(cmd)}")
                popen_kwargs = (
                    {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
                    if os.name == "nt"
                    else {}
                )
                proc = guarded_popen(
                    cmd,
                    cwd=workdir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=env or base_env,
                    **external_process_memory_guard_kwargs(),
                    **popen_kwargs,
                )
                assert proc.stdout is not None

                def _drain_stdout() -> None:
                    nonlocal seen_oom
                    for raw_line in iter(proc.stdout.readline, ""):
                        command_tail.append(raw_line.rstrip())
                        if any(err in raw_line.lower() for err in ("out of memory", "cuda error", "bad_alloc", "cannot allocate", "failed to alloc")):
                            seen_oom = True
                        self._log(raw_line.rstrip())
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

                drainer = threading.Thread(target=_drain_stdout, daemon=True)
                drainer.start()

                last_yield = time.time()
                poll_interval = 0.5
                while True:
                    if self.stop_event.is_set():
                        self._log("Stop requested; terminating subprocess group.")
                        terminate_process_tree(proc)
                        raise StopRequested()
                    try:
                        proc.wait(timeout=poll_interval)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    now = time.time()
                    if now - last_yield >= poll_interval:
                        yield self._state()
                        last_yield = now

                rc = int(proc.returncode or 0)
                drainer.join(timeout=2)
            except StopRequested:
                self._log("Processing halted by user.")
                yield self._state()
                raise
            except Exception as exc:
                self._log(f"Command failed: {' '.join(cmd)} -> {exc}")
                yield self._state()
                raise
            finally:
                effective_env = env or base_env
                self.manifest.setdefault("commands", []).append(
                    {
                        "cmd": " ".join(cmd),
                        "cwd": workdir,
                        "started": start_ts,
                        "return_code": rc,
                        "env": {"CUDA_VISIBLE_DEVICES": effective_env.get("CUDA_VISIBLE_DEVICES", "")},
                    }
                )
            if isinstance(rc, int) and rc == 0 and not seen_oom:
                yield self._state()
                return
            if rc == MEMORY_GUARD_EXIT_CODE:
                stopped = ProcessMemorySafetyStop.from_output(self.current_status or "MicMac processing", command_tail)
                self.failure = stopped.failure_payload(engine="micmac")
                self._log(str(stopped))
                yield self._state()
                raise stopped
            if isinstance(rc, int) and rc == 0 and seen_oom and not (allow_gpu_fallback and attempt == 0):
                self._log(
                    "Command exited 0 but reported an allocation/CUDA failure; rejecting the stage because its outputs may be partial."
                )
                yield self._state()
                raise RuntimeError("Command reported an allocation/CUDA failure despite exit code 0")
            if allow_gpu_fallback and attempt == 0:
                self._log("GPU attempt failed or OOM detected; retrying on CPU.")
                # Strip/disable UseGpu
                fallback_cmd = []
                for part in cmd:
                    if part.startswith("UseGpu"):
                        continue
                    fallback_cmd.append(part)
                fallback_cmd.append("UseGpu=0")
                cmd = fallback_cmd
                env = base_env.copy()
                env.pop("CUDA_VISIBLE_DEVICES", None)
                attempt += 1
                continue
            if isinstance(rc, int) and rc != 0:
                self._log(f"Command returned non-zero exit code: {rc}")
                self._log_mm_error(workdir)
                yield self._state()
                raise RuntimeError(f"Command failed with exit {rc}")
            yield self._state()
            return

    def _finish_with_dense(
        self,
        pattern_all: str,
        run_dir: Path,
        ori_to_use: str,
        georef_mode: str,
        gcp_def: Optional[str],
        gcp_meas: Optional[str],
        zoomF: int,
        nbvi: int,
        cleanup: bool,
        dense_method: str,
        c3dc_mode: str,
        c3dc_use_gpu: bool,
        defcor: Optional[float],
        zreg: Optional[int],
        malt_zpas: Optional[float],
        malt_sz_window: Optional[int],
        malt_resol_ortho: Optional[float],
        malt_maxflow: bool,
        radiom_egal: bool,
        tawny_preset: str,
        tawny_deq: Optional[int],
        tawny_degrap: Optional[int],
        tawny_szv: Optional[int],
        tawny_corthr: Optional[float],
        tawny_nb_per_image: Optional[float],
        tawny_sat_thresh: Optional[float],
        ortho_out: str,
        gcp_sigma_img: float,
        gcp_sigma_obj: float,
        gps_sigma: Optional[float],
        gpu_mode: str,
        gpu_env: Optional[Dict[str, str]],
    ) -> Generator[Dict, None, None]:
        # Georeferencing (optional)
        georef_ok = False
        if georef_mode and georef_mode != "none":
            self._set_status("Georeferencing", "georeference")
            # Georeferencing only adds map coordinates to an ALREADY valid
            # reconstruction. A failure here (e.g. the CenterBascule GPS bascule
            # not converging) must NOT discard the orientation: fall back to the
            # ungeoreferenced orientation and still render the orthomosaic.
            try:
                geo_gen = georeference_orientation(
                    georef_mode,
                    pattern_all,
                    run_dir.as_posix(),
                    ori_to_use,
                    self._log,
                    stop_event=self.stop_event,
                    gcp_def=gcp_def,
                    gcp_meas=gcp_meas,
                    gcp_sigma_img=gcp_sigma_img,
                    gcp_sigma_obj=gcp_sigma_obj,
                    gps_sigma=gps_sigma,
                )
                for update in geo_gen:
                    if isinstance(update, dict) and "log" in update:
                        self._log(update["log"])
                    yield self._state()
                if self._orientation_images(run_dir, "GeoFinal", list_images(run_dir.as_posix())):
                    ori_to_use = "GeoFinal"
                    georef_ok = True
                else:
                    self._log("Georeferencing produced no Ori-GeoFinal; continuing without map coordinates.")
            except StopRequested:
                raise
            except ProcessMemorySafetyStop as exc:
                self.failure = exc.failure_payload(engine="micmac")
                raise
            except Exception as exc:
                self._log(
                    f"Georeferencing failed ({exc}). Continuing with the ungeoreferenced orientation — "
                    "the orthomosaic will still be produced but will not carry map coordinates."
                )
                yield self._state()
            if not georef_ok:
                self.manifest.setdefault("warnings", []).append("georeferencing_failed_ortho_not_georeferenced")

        assessed = (run_dir / ".accuracy/binding.json").is_file()
        if assessed and georef_mode == "gcp":
            from dronestrata.delivery_accuracy import micmac_camera
            if not georef_ok:
                raise RuntimeError("The frozen control-only fit failed to establish a survey frame")
            micmac_camera(run_dir, ori_to_use, georef_ok, pattern_all, resolve_mm3d_path() or "mm3d", self.base_env)

        tawny_source = "Ortho-MEC-Malt"
        use_gpu = gpu_mode in ("on", "auto")
        allow_gpu_fallback = gpu_mode == "auto"
        if dense_method.lower().startswith("c3dc"):
            self._set_status(f"C3DC {c3dc_mode}", "build_surface")
            cmd = ["mm3d", "C3DC", c3dc_mode, pattern_all, ori_to_use, f"ZoomF={zoomF}"]
            if use_gpu and c3dc_use_gpu:
                cmd.append("UseGpu=1")
            if defcor is not None:
                cmd.append(f"DefCor={float(defcor):g}")
            if zreg is not None:
                cmd.append(f"ZReg={zreg}")
            yield from self._run_cmd(cmd, run_dir.as_posix(), env=gpu_env if use_gpu else None, allow_gpu_fallback=allow_gpu_fallback)
            tawny_source = f"PIMs-{c3dc_mode}"
        else:
            # Dense reconstruction + ortho via Malt
            self._set_status("Malt Ortho (dense)", "build_surface")
            # Guard against the terrain-box / DSM memory blow-up: drop outlier
            # camera centres and cap ResolTerrain so Malt cannot allocate a
            # multi-GB grid (see _bounded_dense_plan). The ortho pixel budget
            # scales with quality — the ortho-reprojection pass is single-threaded,
            # so a "fast" build must not render a 10k-px mosaic (observed: ~2 h).
            ortho_px_budget = {2: 14000, 4: 9000}.get(int(zoomF), 5000)
            dense_plan = self._bounded_dense_plan(run_dir, ori_to_use, list_images(run_dir.as_posix()), max_ortho_px=ortho_px_budget)
            dense_pattern = build_pattern(dense_plan["inliers"]) if dense_plan.get("inliers") else pattern_all
            if dense_plan.get("excluded"):
                self._log(
                    f"Excluding {len(dense_plan['excluded'])} outlier camera(s) from dense matching to keep the "
                    "terrain bounding box tight (they sit far outside the survey block)."
                )
            cmd = [
                "mm3d",
                "Malt",
                "Ortho",
                dense_pattern,
                ori_to_use,
                f"NbVI={nbvi}",
                f"ZoomF={zoomF}",
                "EZA=1",
                "DoOrtho=1",
            ]
            if malt_resol_ortho is None and dense_plan.get("resol_terrain"):
                cmd.append(f"ResolTerrain={float(dense_plan['resol_terrain']):g}")
                self._log(
                    f"Capping Malt ResolTerrain={float(dense_plan['resol_terrain']):.4g} (ground units) so the "
                    "orthomosaic grid stays bounded regardless of reconstruction scale."
                )
            if malt_sz_window is not None:
                cmd.append(f"SzW={int(malt_sz_window)}")
            if malt_zpas is not None:
                cmd.append(f"ZPas={float(malt_zpas):g}")
            if malt_resol_ortho is not None:
                cmd.append(f"ResolOrtho={float(malt_resol_ortho):g}")
            if malt_maxflow:
                cmd.append("MaxFlow=1")
            if defcor is not None:
                cmd.append(f"DefCor={float(defcor):g}")
            if zreg is not None:
                cmd.append(f"ZReg={zreg}")
            if use_gpu:
                cmd.append("UseGpu=1")
            yield from self._run_cmd(cmd, run_dir.as_posix(), env=gpu_env if use_gpu else None, allow_gpu_fallback=allow_gpu_fallback)

        self._set_status("Tawny (mosaic)", "build_orthomosaic")
        tawny_cmd = ["mm3d", "Tawny", tawny_source, f"Out={ortho_out}", f"RadiomEgal={1 if radiom_egal else 0}"]
        preset = (tawny_preset or "balanced").lower()
        if preset == "seamless":
            tawny_deq = 2 if tawny_deq is None else tawny_deq
            tawny_degrap = 1 if tawny_degrap is None else tawny_degrap
            tawny_szv = 3 if tawny_szv is None else tawny_szv
            tawny_corthr = 0.6 if tawny_corthr is None else tawny_corthr
            tawny_nb_per_image = 60000.0 if tawny_nb_per_image is None else tawny_nb_per_image
        elif preset == "faithful":
            tawny_deq = 1 if tawny_deq is None else tawny_deq
            tawny_degrap = 0 if tawny_degrap is None else tawny_degrap
        if tawny_deq is not None:
            tawny_cmd.append(f"DEq={int(tawny_deq)}")
        if tawny_degrap is not None:
            tawny_cmd.append(f"DegRap={int(tawny_degrap)}")
        if tawny_szv is not None:
            tawny_cmd.append(f"SzV={int(tawny_szv)}")
        if tawny_corthr is not None:
            tawny_cmd.append(f"CorThr={float(tawny_corthr):g}")
        if tawny_nb_per_image is not None:
            tawny_cmd.append(f"NbPerIm={float(tawny_nb_per_image):g}")
        if tawny_sat_thresh is not None:
            tawny_cmd.append(f"SatThresh={float(tawny_sat_thresh):g}")
        yield from self._run_cmd(
            tawny_cmd,
            run_dir.as_posix(),
        )
        yield from self._assemble_tawny_tiles(run_dir, tawny_source, ortho_out)

        # Common product boundary: normalize into a private staging area, validate
        # the exact same schema as COLMAP/ODM, then atomically publish or quarantine.
        ortho_path, dsm_path = discover_outputs(run_dir.as_posix(), validate=True)
        if not ortho_path or not dsm_path:
            raise RuntimeError("MicMac finished dense processing without a readable orthomosaic + DSM pair.")

        # Tawny commonly emits RGB; its separate terrain-support mask is the only
        # authoritative alpha source (black pixels can be legitimate imagery).
        coverage_evidence = yield from self._normalise_tawny_rgba(
            run_dir,
            tawny_source,
            Path(ortho_path),
        )
        self.manifest["coverage_mask"] = coverage_evidence
        if assessed:
            from dronestrata.delivery_accuracy import remember_tawny_grid
            remember_tawny_grid(run_dir, tawny_source, Path(ortho_path), coverage_evidence)
        gdalwarp = self._gdal_tool("gdalwarp")
        if gdalwarp:
            normalized_dsm = Path(dsm_path).with_name(f".{Path(dsm_path).stem}.nodata-{uuid.uuid4().hex}.tif")
            try:
                yield from self._run_cmd(
                    [gdalwarp, "-overwrite", "-dstnodata", "-9999", "-co", "BIGTIFF=IF_SAFER", "-co", "COMPRESS=LZW", "-co", "TILED=YES", dsm_path, normalized_dsm.as_posix()],
                    run_dir.as_posix(),
                )
                os.replace(normalized_dsm, dsm_path)
            except RuntimeError as exc:
                normalized_dsm.unlink(missing_ok=True)
                self._log(f"DSM nodata normalization unavailable: {exc}")

        qa_python = self._qa_python()
        if assessed and georef_mode == "gcp":
            from dronestrata.delivery_accuracy import stamp_micmac
            stamp_micmac(run_dir, Path(ortho_path), Path(dsm_path))
        qa_output = run_dir / "QA" / "ortho_stats.json"
        if qa_python:
            from dronestrata import raster_qa

            contributing = int(((self.manifest.get("qa") or {}).get("orientation") or {}).get("oriented") or 0)
            if contributing <= 0:
                contributing = len(self._orientation_images(run_dir, ori_to_use, list_images(run_dir.as_posix())))
            self._set_status("Shared raster and overlap QA", "inspect_outputs")
            try:
                yield from self._run_cmd(
                    [
                        qa_python,
                        Path(raster_qa.__file__).resolve().as_posix(),
                        "--ortho", ortho_path,
                        "--images-contributing", str(contributing),
                        "--overlap-root", run_dir.as_posix(),
                        "--out", qa_output.as_posix(),
                    ],
                    run_dir.as_posix(),
                )
            except RuntimeError as exc:
                self._log(f"Shared raster QA could not complete ({exc}); required metrics remain absent and fail closed.")
        else:
            self._log("No managed GDAL/NumPy Python is available for shared raster QA; required metrics remain absent and fail closed.")

        # GeoFinal is a local metric frame. Fit its reconstructed camera centres
        # to every EXIF GPS control; assuming RAWGNSS_N's origin can produce a
        # formally UTM raster with a silent horizontal translation.
        if georef_ok and georef_mode in {"exif", "gps"}:
            fitted_centers = self._camera_centers(run_dir, ori_to_use)
            controls = []
            for name, center in fitted_centers.items():
                gps = read_exif_gps((run_dir / name).as_posix())
                if gps is not None:
                    controls.append((float(center[0]), float(center[1]), float(gps[0]), float(gps[1])))
            try:
                from dronestrata.colmap_engine import assign_utm_from_controls

                gdaltransform = self._gdal_tool("gdaltransform")
                if not gdaltransform:
                    raise RuntimeError("GDAL transform tools are unavailable")
                gdal_bin = Path(gdaltransform).parent.as_posix()
                gdal_env = (self.base_env or os.environ.copy()).copy()
                env_root = Path(gdal_bin).parent
                gdal_env["LD_LIBRARY_PATH"] = str(env_root / "lib") + os.pathsep + gdal_env.get("LD_LIBRARY_PATH", "")
                evidence = assign_utm_from_controls(
                    [Path(ortho_path), Path(dsm_path)],
                    controls,
                    gdal_bin=gdal_bin,
                    env=gdal_env,
                )
                if not evidence.get("ok"):
                    raise RuntimeError(str(evidence.get("reason") or evidence.get("status")))
                self.manifest["output_georeference"] = evidence
                self._log(
                    f"Assigned EPSG:{evidence['epsg']} from {evidence['inlier_count']}/{evidence['control_count']} "
                    f"GPS controls (RMSE {evidence['rmse_m']:.2f} m)."
                )
            except Exception as exc:
                self.manifest["output_georeference"] = {"status": "unreferenced", "reason": str(exc)}
                self._log(f"UTM output assignment failed: {exc}; the product contract will keep this candidate unreferenced.")

        if assessed and georef_mode != "gcp":
            from dronestrata.delivery_accuracy import micmac_camera
            micmac_camera(run_dir, ori_to_use, georef_ok, pattern_all, resolve_mm3d_path() or "mm3d", self.base_env,
                          gps_fit=self.manifest.get("output_georeference"))

        from dronestrata.product_contract import (
            build_product_contract,
            commit_product_directory,
            create_staging_area,
            fingerprint_dataset,
            gate_against_baseline,
            override_qa_failures,
            ProductValidationCancelled,
            quarantine_artifacts,
            stage_artifacts,
            write_product_contract,
        )

        dataset = self.manifest.get("dataset")
        if not isinstance(dataset, dict):
            source_paths = [run_dir / name for name in list_images(run_dir.as_posix())]
            dataset = fingerprint_dataset(source_paths, root=run_dir)
        else:
            source_paths = [run_dir / str(item["path"]) for item in dataset.get("files") or []]
            final_dataset = fingerprint_dataset(source_paths, root=run_dir)
            if final_dataset.get("digest") != dataset.get("digest"):
                quarantine = run_dir / "quarantine" / f"dataset-changed-{uuid.uuid4().hex[:8]}"
                quarantine.mkdir(parents=True, exist_ok=False)
                shutil.move(ortho_path, quarantine / "Orthomosaic.tif")
                shutil.move(dsm_path, quarantine / "DSM.tif")
                raise RuntimeError(
                    "Source photos changed while MicMac was running; the candidate cannot be bound to its input manifest."
                )
        staging = create_staging_area(run_dir, f"product-{uuid.uuid4().hex}")
        staged = stage_artifacts(
            {"Orthomosaic": ortho_path, "DSM": dsm_path},
            staging,
            move=True,
        )
        qa_metrics: Dict[str, object] = {}
        orientation_qa = (self.manifest.get("qa") or {}).get("orientation") or {}
        if orientation_qa.get("oriented") is not None:
            qa_metrics["images_contributing"] = orientation_qa["oriented"]
        shared_stats = run_dir / "QA" / "ortho_stats.json"
        if shared_stats.is_file():
            try:
                qa_metrics.update(json.loads(shared_stats.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
        metric_evidence = dict(qa_metrics.get("metric_evidence") or {})
        metric_evidence["coverage_within_footprint_union"] = coverage_evidence
        metric_evidence["coverage_of_canvas"] = coverage_evidence
        qa_metrics["metric_evidence"] = metric_evidence
        qa_failures = []
        for failure in qa_metrics.get("validation_failures") or []:
            if isinstance(failure, dict):
                qa_failures.append(dict(failure))
        if coverage_evidence.get("status") != "measured":
            qa_failures.append({
                "code": "coverage_mask_missing",
                "message": "MicMac's authoritative terrain-support mask was unavailable; canvas coverage is only an estimate",
                "overrideable": True,
                "context": coverage_evidence,
            })
        for gate in self.manifest.get("qa_gates") or []:
            if gate.get("value", 1) < gate.get("threshold", 0):
                qa_failures.append({
                    "code": gate.get("code", "qa_gate"),
                    "message": f"{gate.get('code', 'QA gate')} was below the suggested threshold",
                    "overrideable": bool(gate.get("overrideable", True)),
                })
        georef_evidence = self.manifest.get("output_georeference") or {}
        georef_rmse = georef_evidence.get("rmse_m") if isinstance(georef_evidence, dict) else None
        if georef_mode in {"exif", "gps"} and isinstance(georef_evidence, dict) and georef_evidence.get("status") != "utm":
            qa_failures.append({
                "code": "georeference_control_fit",
                "message": "The UTM grid could not be verified against camera/GPS controls",
                "overrideable": False,
                "context": georef_evidence,
            })
        if isinstance(georef_rmse, (int, float)) and georef_rmse > 8.0:
            qa_failures.append({
                "code": "georeference_residual",
                "message": f"Camera/GPS control fit RMSE is {georef_rmse:.2f} m",
                "overrideable": True,
                "context": georef_evidence,
            })
        georef_scale = georef_evidence.get("scale") if isinstance(georef_evidence, dict) else None
        if isinstance(georef_scale, (int, float)) and not 0.8 <= georef_scale <= 1.2:
            qa_failures.append({
                "code": "georeference_scale",
                "message": f"Camera/GPS control fit changed reconstruction scale to {georef_scale:.3f}",
                "overrideable": True,
                "context": georef_evidence,
            })
        raw_overrides = dict((self.manifest.get("parameters") or {}).get("qa_overrides") or {})
        overrides = {
            str(code): ({"reason": "Explicit operator override", "actor": "user"} if value is True else value)
            for code, value in raw_overrides.items() if value
        }
        self._set_status("Validating product integrity", "inspect_outputs")
        self._log("Decoding and hashing every orthomosaic and DSM block before atomic publication.")
        yield self._state()
        try:
            contract = build_product_contract(
                engine="micmac",
                dataset=dataset,
                ortho=staged["Orthomosaic"],
                dsm=staged["DSM"],
                qa_metrics=qa_metrics,
                qa_failures=qa_failures,
                overrides=overrides,
                run_id=run_dir.name,
                require_utm=bool((self.manifest.get("parameters") or {}).get("require_utm", True)),
                require_dsm_nodata=True,
                stop_event=self.stop_event,
            )
        except ProductValidationCancelled as exc:
            raise StopRequested() from exc
        if assessed:
            from dronestrata.delivery_accuracy import attach
            attach(run_dir, contract, staged["Orthomosaic"], staged["DSM"])
        if contract["state"] == "accepted":
            from dronestrata.colmap_engine import resolve_baseline

            baseline = resolve_baseline(run_dir, dataset_digest=str(dataset.get("digest") or ""))
            contract = gate_against_baseline(contract, baseline, overrides=overrides)
        if self._override_enabled(raw_overrides, "*"):
            contract = override_qa_failures(
                contract,
                "*",
                reason="Explicit operator override of all MicMac QA suggestions",
            )

        product_contract_path = run_dir / "QA" / "product_contract.json"
        published_ortho: Optional[Path] = None
        published_dsm: Optional[Path] = None
        quarantine_path: Optional[Path] = None
        if contract["state"] == "accepted":
            products = run_dir / "products"
            if products.exists():
                raise FileExistsError(f"Refusing to replace existing published products: {products}")
            publish_tmp = run_dir / f".products-{uuid.uuid4().hex}"
            publish_tmp.mkdir()
            os.replace(staged["Orthomosaic"], publish_tmp / "Orthomosaic.tif")
            os.replace(staged["DSM"], publish_tmp / "DSM.tif")
            published_ortho = products / "Orthomosaic.tif"
            published_dsm = products / "DSM.tif"
            contract["artifacts"]["ortho"]["path"] = published_ortho.as_posix()
            contract["artifacts"]["dsm"]["path"] = published_dsm.as_posix()
            try:
                commit_product_directory(
                    publish_tmp,
                    products,
                    contract,
                    product_contract_path,
                    stop_event=self.stop_event,
                )
            except ProductValidationCancelled as exc:
                raise StopRequested() from exc
            shutil.rmtree(staging, ignore_errors=True)
            self._set_status("Complete", "inspect_outputs")
            self._log("Validated map product published.")
        else:
            write_product_contract(contract, product_contract_path)
            quarantine_path = quarantine_artifacts(
                staging,
                run_dir / "quarantine",
                reason=f"product-{contract['state']}",
                contract=contract,
            )
            contract["artifacts"]["ortho"]["path"] = (quarantine_path / Path(staged["Orthomosaic"]).name).as_posix()
            contract["artifacts"]["dsm"]["path"] = (quarantine_path / Path(staged["DSM"]).name).as_posix()
            self._set_status(contract["state"].capitalize(), "inspect_outputs")
            self._log(f"Map candidate quarantined: product state is {contract['state']}.")
        if contract["state"] != "accepted":
            write_product_contract(contract, product_contract_path)

        ortho_thumb = make_preview(published_ortho.as_posix()) if published_ortho else None
        dsm_thumb = make_preview(published_dsm.as_posix()) if published_dsm else None
        self.manifest["finished_at"] = timestamp()
        self.manifest["product"] = contract
        self.manifest["outputs"] = {
            "ortho": published_ortho.as_posix() if published_ortho else None,
            "dsm": published_dsm.as_posix() if published_dsm else None,
            "run_dir": run_dir.as_posix(),
            "product_contract": product_contract_path.as_posix(),
            "quarantine": quarantine_path.as_posix() if quarantine_path else None,
        }
        write_json(run_dir / "manifest.json", self.manifest)
        write_json(run_dir / "run.json", self.manifest)

        if cleanup and contract["state"] == "accepted":
            cleanup_intermediates(run_dir.as_posix(), self._log)

        yield self._state(
            ortho_preview=ortho_thumb,
            dsm_preview=dsm_thumb,
            ortho_path=published_ortho.as_posix() if published_ortho else None,
            dsm_path=published_dsm.as_posix() if published_dsm else None,
            product=contract,
        )

    # --- main orchestrators ---------------------------------------------
    def run_chunked(
        self,
        images_dir: str,
        output_root: str,
        chunk_size: int,
        overlap_k: int,
        tapioca_scale: int,
        neighbor_strategy: str,
        neighbor_params: Dict,
        cleanup: bool,
        pilot_count: Optional[int],
        make_sparse_cloud: bool,
        georef_mode: str,
        gcp_def: Optional[str],
        gcp_meas: Optional[str],
        zoomF: int,
        nbvi: int,
        generate_3d_surface: bool = True,
        user_neighbor_file: Optional[str] = None,
        tiepoint_mode: str = "file",
        tiepoint_profile: str = "standard",
        tapioca_ratio: Optional[float] = None,
        mul_lowres: Optional[int] = None,
        mul_highres: Optional[int] = None,
        nb_min_pt: Optional[int] = None,
        line_neighbors: int = 12,
        line_jumps: Optional[str] = "1,2,4,8",
        byp: bool = False,
        detect_preset: Optional[str] = None,
        match_preset: Optional[str] = None,
        run_schnaps: bool = False,
        schnaps_min_coverage: float = 20.0,
        homol_filter_masq: Optional[str] = None,
        tapas_model: str = "RadialBasic",
        tapas_lib_foc: bool = True,
        incal_seed: Optional[str] = None,
        reuse_orientation: Optional[str] = None,
        gps_sigma: Optional[float] = None,
        gcp_sigma_img: float = 0.01,
        gcp_sigma_obj: float = 0.5,
        dense_method: str = "malt",
        c3dc_mode: str = "QuickMac",
        c3dc_use_gpu: bool = False,
        defcor: Optional[float] = None,
        zreg: Optional[int] = None,
        malt_zpas: Optional[float] = None,
        malt_sz_window: Optional[int] = None,
        malt_resol_ortho: Optional[float] = None,
        malt_maxflow: bool = False,
        radiom_egal: bool = False,
        tawny_preset: str = "balanced",
        tawny_deq: Optional[int] = None,
        tawny_degrap: Optional[int] = None,
        tawny_szv: Optional[int] = None,
        tawny_corthr: Optional[float] = None,
        tawny_nb_per_image: Optional[float] = None,
        tawny_sat_thresh: Optional[float] = None,
        ortho_out: str = "Orthomosaic.tif",
        pilot_qa_only: bool = False,
        profile: str = "default",
        gpu_mode: str = "off",
        gpu_ids: Optional[List[str]] = None,
        gpu_workers: int = 1,
        max_threads: Optional[int] = None,
        recovery_matching: str = "boosted",
        min_orientation_ratio: float = 0.8,
        qa_overrides: Optional[Dict[str, object]] = None,
        require_utm: bool = True,
        resume_run_dir: Optional[str] = None,
        accuracy_plan_id: Optional[str] = None,
    ) -> Generator[Dict, None, None]:
        self.stop_event.clear()
        self.logs = []
        self.failure = None
        self._set_status("", "prepare_dataset")
        # Set to "_mini" once Schnaps writes a reduced Homol; downstream orientation
        # commands then read it via SH=_mini.
        self._homol_suffix = ""
        self.current_run_dir = None
        self.status_banner = (
            None
            if generate_3d_surface
            else "Processing: Tapioca → Tapas (3D surface generation skipped)"
        )
        self.manifest = {
            "started_at": timestamp(),
            "mode": "chunked",
            "mm3d_version": detect_mm3d_version(self._log),
            "parameters": {
                "chunk_size": chunk_size,
                "overlap_k": overlap_k,
                "tapioca_scale": tapioca_scale,
                "tapioca_mode": tiepoint_mode,
                "tiepoint_profile": tiepoint_profile,
                "tapioca_ratio": tapioca_ratio,
                "mul_lowres": mul_lowres,
                "mul_highres": mul_highres,
                "nb_min_pt": nb_min_pt,
                "line_neighbors": line_neighbors,
                "line_jumps": line_jumps,
                "byp": byp,
                "detect_preset": detect_preset,
                "match_preset": match_preset,
                "run_schnaps": run_schnaps,
                "schnaps_min_coverage": schnaps_min_coverage,
                "neighbor_strategy": neighbor_strategy,
                "neighbor_params": neighbor_params,
                "pilot_count": pilot_count,
                "pilot_qa_only": pilot_qa_only,
                "profile": profile,
                "georef_mode": georef_mode,
                "gcp_sigma_img": gcp_sigma_img,
                "gcp_sigma_obj": gcp_sigma_obj,
                "gps_sigma": gps_sigma,
                "zoomF": zoomF,
                "nbvi": nbvi,
                "generate_3d_surface": generate_3d_surface,
                "tapas_model": tapas_model,
                "tapas_lib_foc": tapas_lib_foc,
                "incal_seed": incal_seed,
                "reuse_orientation": reuse_orientation,
                "dense_method": dense_method,
                "c3dc_mode": c3dc_mode,
                "c3dc_use_gpu": c3dc_use_gpu,
                "defcor": defcor,
                "zreg": zreg,
                "malt_zpas": malt_zpas,
                "malt_sz_window": malt_sz_window,
                "malt_resol_ortho": malt_resol_ortho,
                "malt_maxflow": malt_maxflow,
                "radiom_egal": radiom_egal,
                "tawny_preset": tawny_preset,
                "tawny_deq": tawny_deq,
                "tawny_degrap": tawny_degrap,
                "tawny_szv": tawny_szv,
                "tawny_corthr": tawny_corthr,
                "tawny_nb_per_image": tawny_nb_per_image,
                "tawny_sat_thresh": tawny_sat_thresh,
                "ortho_out": ortho_out,
                "gpu_mode": gpu_mode,
                "gpu_ids": gpu_ids or [],
                "gpu_workers": gpu_workers,
                "max_threads": max_threads,
                "recovery_matching": recovery_matching,
                "min_orientation_ratio": min_orientation_ratio,
                "qa_overrides": dict(qa_overrides or {}),
                "require_utm": require_utm,
            },
        }
        if resume_run_dir is not None:
            self._set_status("Failed", "prepare_dataset")
            self._log(
                "This MicMac build cannot safely resume an unverified partial run. "
                "Retry creates a new run and preserves the prior evidence."
            )
            yield self._state()
            return

        images_dir = normalize_path(images_dir) or images_dir
        output_root = normalize_path(output_root) or output_root
        user_neighbor_file = normalize_path(user_neighbor_file) if user_neighbor_file else None
        gcp_def = normalize_path(gcp_def) if gcp_def else None
        gcp_meas = normalize_path(gcp_meas) if gcp_meas else None
        incal_seed = normalize_path(incal_seed) if incal_seed else None
        reuse_orientation = normalize_path(reuse_orientation) if reuse_orientation else None
        homol_filter_masq = normalize_path(homol_filter_masq) if homol_filter_masq else None
        gpu_ids = gpu_ids or []
        gpu_ids = [str(g) for g in gpu_ids]
        recovery_matching = (recovery_matching or "boosted").lower()
        tiepoint_profile = (tiepoint_profile or profile or "standard").lower()

        mm3d_path = resolve_mm3d_path()
        if mm3d_path:
            mm3d_dir = Path(mm3d_path).parent.as_posix()
            if mm3d_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{mm3d_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

        dense_method = (dense_method or "malt").lower()
        if tiepoint_profile in {"forest_low_texture", "low_texture", "canopy"}:
            tapioca_ratio = tapioca_ratio or 0.72
            mul_lowres = mul_lowres or 700
            mul_highres = mul_highres or max(1800, tapioca_scale)
            nb_min_pt = nb_min_pt or 4
            line_neighbors = max(int(line_neighbors or 12), 14)
            # Respect the caller's camera model. Vegetation defaults to Fraser via
            # suggest_map_build; silently forcing an explicit RadialBasic to Fraser
            # here discarded a deliberate operator choice (and Fraser is a poor seed
            # model on weak tie-point graphs).
            defcor = 0.25 if defcor is None else defcor
            malt_zpas = malt_zpas or 0.35
            malt_sz_window = malt_sz_window or 2
            radiom_egal = True if not radiom_egal else radiom_egal
            tawny_preset = tawny_preset if tawny_preset != "balanced" else "seamless"
            # Reduce/redistribute tie points with Schnaps before orientation: dense
            # repetitive-canopy matching yields huge, redundant, poorly-distributed
            # tie-point sets that make the bundle adjustment ill-conditioned.
            run_schnaps = True
            if recovery_matching == "boosted":
                recovery_matching = "flightline_multiscale"
            self._log(
                "Using forest/low-texture tie-point profile: relaxed SIFT ratio, flight-line recovery, "
                f"multiscale retry, and the {tapas_model} camera model."
            )
        elif tiepoint_profile in {"high_accuracy", "metric_accuracy"}:
            tapioca_ratio = tapioca_ratio or 0.65
            mul_lowres = mul_lowres or 600
            mul_highres = mul_highres or max(1800, tapioca_scale)
            nb_min_pt = nb_min_pt or 6
            tapas_model = "Fraser"
        self.manifest["parameters"].update(
            {
                "tiepoint_profile": tiepoint_profile,
                "tapioca_ratio": tapioca_ratio,
                "mul_lowres": mul_lowres,
                "mul_highres": mul_highres,
                "nb_min_pt": nb_min_pt,
                "line_neighbors": line_neighbors,
                "line_jumps": line_jumps,
                "run_schnaps": run_schnaps,
                "schnaps_min_coverage": schnaps_min_coverage,
                "tapas_model": tapas_model,
                "recovery_matching": recovery_matching,
                "defcor": defcor,
                "malt_zpas": malt_zpas,
                "malt_sz_window": malt_sz_window,
                "tawny_preset": tawny_preset,
                "radiom_egal": radiom_egal,
            }
        )
        # Profile presets (light-touch overrides)
        if profile == "metric_accuracy":
            tapas_model = "Fraser"
            tiepoint_mode = tiepoint_mode or "mulscale"
            mul_lowres = mul_lowres or 600
            mul_highres = mul_highres or 1200
            nb_min_pt = nb_min_pt or 8
            dense_method = dense_method or "c3dc"
            c3dc_mode = c3dc_mode or "MicMac"
            radiom_egal = False
        elif profile == "visual_quality":
            radiom_egal = True
            dense_method = dense_method or "malt"
            nbvi = max(nbvi, 4)
            zoomF = max(zoomF, 4)

        run_dir: Optional[Path] = None
        try:
            if not mm3d_ready(self._log):
                self._log("mm3d not ready. Ensure it is accessible (PATH or micmac/bin) and dependencies are installed.")
                yield self._state()
                return
            cores = os.cpu_count() or 4
            # mm3d parallelizes matching/dense via a generated Makefile run with
            # `make -j`. On very high core counts (and under WSL2) that orchestration
            # intermittently deadlocks with the CPU idle. Cap the default fan-out to
            # a moderate value to keep it reliable; an explicit max_threads still wins.
            max_threads_resolved = max(1, max_threads or min(cores, 16))
            base_env = os.environ.copy()
            # MicMac uses NbProcSys() for parallelism; this build reads MICMAC_MAX_THREADS
            # (see micmac/src/photogram/ChantierNameAssoc.cpp).
            base_env["MICMAC_MAX_THREADS"] = str(max_threads_resolved)
            base_env["OMP_NUM_THREADS"] = str(max_threads_resolved)
            base_env.setdefault("QT_QPA_PLATFORM", "offscreen")
            base_env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            self.base_env = base_env
            gpu_supported, gpu_support_msg = detect_use_gpu_support()
            self.manifest["gpu_support"] = gpu_support_msg
            if gpu_mode != "off" and not gpu_supported:
                self._log("This mm3d build has no UseGpu support; disabling GPU.")
                gpu_mode = "off"

            def gpu_env_for(idx: int) -> Optional[Dict[str, str]]:
                if gpu_mode == "off":
                    return None
                env = (self.base_env or os.environ.copy()).copy()
                env.setdefault("QT_QPA_PLATFORM", "offscreen")
                if gpu_ids:
                    env["CUDA_VISIBLE_DEVICES"] = gpu_ids[idx % len(gpu_ids)]
                return env

            use_gpu_mode = gpu_mode in ("on", "auto")
            gpu_env_global = gpu_env_for(0) if use_gpu_mode else None

            images_dir_path = Path(images_dir)
            if not images_dir_path.is_dir():
                self._log(f"Images directory not found: {images_dir_path}")
                yield self._state()
                return
            if user_neighbor_file and not Path(user_neighbor_file).is_file():
                self._log(f"Neighbor XML not found: {user_neighbor_file}")
                yield self._state()
                return

            run_dir = Path(ensure_dir(Path(output_root).as_posix())) / f"run_{timestamp()}_{uuid.uuid4().hex[:8]}"
            ensure_dir(run_dir.as_posix())
            self.current_run_dir = run_dir.as_posix()
            if accuracy_plan_id:
                from dronestrata.delivery_accuracy import prepare_run
                prepare_run(run_dir, accuracy_plan_id, images_dir_path, "micmac", georef_mode,
                            legacy_gcp=bool(gcp_def or gcp_meas))
                if georef_mode == "gcp":
                    gcp_def = ".accuracy/controls.xml"
                    gcp_meas = ".accuracy/control_marks.xml"
                    gcp_sigma_img = 1.0  # MicMac multiplies the individual ground sigmas by this argument.
            images_workdir = run_dir  # mm3d expects images in the working directory

            def tapioca_optional_args() -> List[str]:
                args: List[str] = []
                if tapioca_ratio is not None and tapioca_ratio > 0:
                    args.append(f"Ratio={tapioca_ratio:g}")
                if byp:
                    args.append("ByP=1")
                if detect_preset:
                    args.append(f"Detect={detect_preset}")
                if match_preset:
                    args.append(f"Match={match_preset}")
                return args

            def line_jump_arg() -> Optional[str]:
                if line_jumps is None:
                    return None
                if isinstance(line_jumps, str):
                    cleaned = line_jumps.strip()
                    if not cleaned:
                        return None
                    if cleaned.startswith("[") and cleaned.endswith("]"):
                        return f"Jump={cleaned}"
                    return f"Jump=[{cleaned}]"
                try:
                    values = ",".join(str(int(v)) for v in line_jumps)
                except TypeError:
                    return None
                return f"Jump=[{values}]" if values else None

            def tapioca_file_command(neighbor_name: str) -> List[str]:
                return ["mm3d", "Tapioca", "File", neighbor_name, str(tapioca_scale), *tapioca_optional_args()]

            def tapioca_all_command(pattern: str) -> List[str]:
                return ["mm3d", "Tapioca", "All", pattern, str(tapioca_scale), *tapioca_optional_args()]

            def tapioca_line_command(pattern: str) -> List[str]:
                cmd = ["mm3d", "Tapioca", "Line", pattern, str(tapioca_scale), str(int(line_neighbors or 12))]
                jump = line_jump_arg()
                if jump:
                    cmd.append(jump)
                cmd.extend(tapioca_optional_args())
                return cmd

            def tapioca_mulscale_command(pattern: str) -> List[str]:
                cmd = [
                    "mm3d",
                    "Tapioca",
                    "MulScale",
                    pattern,
                    str(mul_lowres or 600),
                    str(mul_highres or tapioca_scale),
                ]
                if nb_min_pt:
                    cmd.append(f"NbMinPt={int(nb_min_pt)}")
                cmd.extend(tapioca_optional_args())
                return cmd

            def bounded_recovery_enabled() -> bool:
                return recovery_matching in {"flightline_multiscale", "line_multiscale", "bounded", "professional", "canopy"}

            def tapioca_command(pattern: str, neighbor_file: Optional[Path]) -> List[str]:
                if tiepoint_mode == "mulscale":
                    return tapioca_mulscale_command(pattern)
                if tiepoint_mode == "line":
                    return tapioca_line_command(pattern)
                if tiepoint_mode == "all":
                    return tapioca_all_command(pattern)
                if neighbor_file is None:
                    raise RuntimeError("Neighbor file required for Tapioca File mode.")
                return tapioca_file_command(neighbor_file.name)

            def post_tapioca_filters(pattern: str) -> Generator[Dict, None, None]:
                if run_schnaps:
                    self._set_status("Schnaps tie-point reduction", "match_photos")
                    try:
                        # ExeWrite defaults to true, writing the reduced, homogeneously
                        # distributed Homol_mini; MoveBadImgs drops under-tied images.
                        yield from self._run_cmd(
                            [
                                "mm3d",
                                "Schnaps",
                                pattern,
                                "ShowStats=true",
                                "MoveBadImgs=1",
                                f"minPercentCoverage={float(schnaps_min_coverage):g}",
                            ],
                            run_dir.as_posix(),
                        )
                        if (run_dir / "Homol_mini").is_dir():
                            self._homol_suffix = "_mini"
                            self._log("Schnaps wrote reduced tie-points (Homol_mini); using SH=_mini for orientation.")
                    except RuntimeError as exc:
                        # Non-fatal: fall back to the full tie-point set.
                        self._log(f"Schnaps reduction failed ({exc}); continuing with the full tie-point set.")
                        self._homol_suffix = ""
                if homol_filter_masq:
                    self._set_status("HomolFilterMasq", "match_photos")
                    yield from self._run_cmd(
                        ["mm3d", "HomolFilterMasq", pattern, f"Masq3D={homol_filter_masq}"],
                        run_dir.as_posix(),
                    )

            incal_name = None
            if incal_seed:
                incal_path = Path(incal_seed)
                incal_name = incal_path.name
                dest = run_dir / incal_name
                if incal_path.exists() and not dest.exists():
                    try:
                        dest.symlink_to(incal_path)
                    except OSError:
                        shutil.copytree(incal_path, dest, dirs_exist_ok=True)

            reuse_inori_name = None
            if reuse_orientation:
                inori_path = Path(reuse_orientation)
                reuse_inori_name = inori_path.name
                dest = run_dir / reuse_inori_name
                if inori_path.exists() and not dest.exists():
                    try:
                        dest.symlink_to(inori_path)
                    except OSError:
                        shutil.copytree(inori_path, dest, dirs_exist_ok=True)

            self._set_status("Preparing dataset", "prepare_dataset")
            self._log(f"Run directory: {run_dir}")
            self._log(f"Copying / linking images from {images_dir}")
            copy_or_symlink_images(images_dir, images_workdir.as_posix())
            all_images = list_images(images_workdir.as_posix())
            if pilot_count and pilot_count < len(all_images):
                self._log(f"Pilot mode enabled: restricting to first {pilot_count} images.")
                all_images = all_images[:pilot_count]
            try:
                from dronestrata.product_contract import fingerprint_dataset

                self.manifest["dataset"] = fingerprint_dataset(
                    [images_workdir / name for name in all_images],
                    root=images_workdir,
                )
            except Exception as exc:
                raise RuntimeError(f"Could not fingerprint the source photo set: {exc}") from exc
            self._log(f"Found {len(all_images)} image(s) in working directory.")
            if len(all_images) < 2:
                self._log(f"Need at least 2 images to run SfM; found {len(all_images)}.")
                yield self._state()
                return
            yield self._state()

            # Special handling for tiny datasets (<=2 images) to avoid heavy chunk/global steps.
            if len(all_images) <= 2:
                self._set_status("Building neighbor graph (small set)", "prepare_dataset")
                images, neighbor_graph = build_neighbor_graph(
                    images_workdir.as_posix(),
                    neighbor_strategy,
                    neighbor_params,
                    chunk_size,
                    overlap_k,
                    user_neighbor_file=user_neighbor_file,
                )
                if pilot_count:
                    keep = set(all_images)
                    images = [im for im in images if im in keep]
                    neighbor_graph = {k: {n for n in v if n in keep} for k, v in neighbor_graph.items() if k in keep}
                global_neighbor_file = run_dir / "FileImagesNeighbour_GLOBAL.xml"
                write_mm3d_rel(neighbor_graph, global_neighbor_file.as_posix())
                self._log(f"Wrote neighbor file (small set): {global_neighbor_file.name}")
                yield self._state()

                pattern_all = build_pattern(images)
                env_small = gpu_env_for(0) if use_gpu_mode else None
                self._set_status("Tapioca (small set)", "match_photos")
                try:
                    yield from self._run_cmd(
                        tapioca_command(pattern_all, global_neighbor_file if tiepoint_mode == "file" else None),
                        run_dir.as_posix(),
                        env=env_small,
                    )
                    yield from post_tapioca_filters(pattern_all)
                except RuntimeError:
                    self._log("Tapioca failed on small set.")
                    yield self._state()
                    return

                self._set_status("Tapas (small set)", "solve_cameras")
                try:
                    yield from self._run_cmd(
                        ["mm3d", "Tapas", tapas_model, pattern_all, "Out=OriSmall"],
                        run_dir.as_posix(),
                        env=env_small,
                    )
                except RuntimeError:
                    self._log("Tapas failed on small set; retrying with Fraser model.")
                    yield from self._run_cmd(
                        ["mm3d", "Tapas", "Fraser", pattern_all, "Out=OriSmall"],
                        run_dir.as_posix(),
                        env=env_small,
                    )

                ori_to_use = "OriSmall"
                if make_sparse_cloud:
                    self._set_status("AperiCloud (small set)", "solve_cameras")
                    yield from self._run_cmd(
                        ["mm3d", "AperiCloud", pattern_all, ori_to_use, "Out=Sparse_Small.ply"],
                        run_dir.as_posix(),
                        env=env_small,
                    )

                tie_stats = self._tiepoint_stats(run_dir / "Homol", images)
                qa_data = {
                    "tie_points": tie_stats,
                    "orientation": {"oriented": len(images), "total": len(images)},
                    "reprojection": self._reproj_stats(),
                    "gcp": self._gcp_stats(),
                }
                self.manifest["qa"] = qa_data
                self._write_qa_report(run_dir, qa_data)
                self._gate_orientation_ratio(len(images), len(images), min_orientation_ratio, qa_overrides)
                if pilot_qa_only:
                    self._set_status("Pilot QA ready (no map product)", "inspect_outputs")
                    self.manifest["finished_at"] = timestamp()
                    self.manifest["outputs"] = {"run_dir": run_dir.as_posix()}
                    write_json(run_dir / "manifest.json", self.manifest)
                    write_json(run_dir / "run.json", self.manifest)
                    yield self._state()
                    return

                if not generate_3d_surface:
                    self._log("Dense matching disabled; skipping Malt/C3DC and mosaic.")
                    self.status_banner = None
                    self._set_status("Orientation ready (no map product)", "inspect_outputs")
                    self.manifest["product"] = {"status": "not_built", "reason": "dense_surface_disabled"}
                    self.manifest["finished_at"] = timestamp()
                    self.manifest["outputs"] = {
                        "run_dir": run_dir.as_posix(),
                        "orientation": f"Ori-{ori_to_use}",
                    }
                    write_json(run_dir / "manifest.json", self.manifest)
                    write_json(run_dir / "run.json", self.manifest)
                    yield self._state()
                    return

                yield from self._finish_with_dense(
                    pattern_all,
                    run_dir,
                    ori_to_use,
                    georef_mode,
                    gcp_def,
                    gcp_meas,
                    zoomF,
                    nbvi,
                    cleanup,
                    dense_method,
                    c3dc_mode,
                    c3dc_use_gpu,
                    defcor,
                    zreg,
                    malt_zpas,
                    malt_sz_window,
                    malt_resol_ortho,
                    malt_maxflow,
                    radiom_egal,
                    tawny_preset,
                    tawny_deq,
                    tawny_degrap,
                    tawny_szv,
                    tawny_corthr,
                    tawny_nb_per_image,
                    tawny_sat_thresh,
                    ortho_out,
                    gcp_sigma_img,
                    gcp_sigma_obj,
                    gps_sigma,
                    gpu_mode,
                    gpu_env_for(0) if gpu_mode != "off" else None,
                )
                return

            # Neighbor graph (global, ensures chunk boundaries are connected)
            self._set_status("Building neighbor graph", "prepare_dataset")
            t0 = time.time()
            images, neighbor_graph = build_neighbor_graph(
                images_workdir.as_posix(),
                neighbor_strategy,
                neighbor_params,
                chunk_size,
                overlap_k,
                user_neighbor_file=user_neighbor_file,
            )
            if pilot_count:
                keep = set(all_images)
                images = [im for im in images if im in keep]
                neighbor_graph = {k: {n for n in v if n in keep} for k, v in neighbor_graph.items() if k in keep}
            global_neighbor_file = run_dir / "FileImagesNeighbour_GLOBAL.xml"
            write_mm3d_rel(neighbor_graph, global_neighbor_file.as_posix())
            pair_count = sum(len(v) for v in neighbor_graph.values()) // 2
            elapsed = round(time.time() - t0, 2)
            self._log(
                f"Wrote global neighbor file (SauvegardeNamedRel): {global_neighbor_file.name} | "
                f"{len(images)} images, {pair_count} pairs, strategy={neighbor_strategy}, {elapsed}s"
            )
            yield self._state()

            # Chunk processing
            chunks = chunk_images(images, chunk_size, overlap_k)
            standard_single_chunk = len(chunks) == 1 and overlap_k == 0 and chunk_size >= len(images)
            if standard_single_chunk:
                self.manifest["mode"] = "standard"
                pattern_all = build_pattern(images)
                env_standard = gpu_env_for(0) if use_gpu_mode else None

                self._set_status("Tapioca (standard)", "match_photos")
                yield from self._run_cmd(
                    tapioca_command(pattern_all, global_neighbor_file if tiepoint_mode == "file" else None),
                    run_dir.as_posix(),
                    env=env_standard,
                )
                yield from post_tapioca_filters(pattern_all)

                active_images = self._largest_homol_component(run_dir / "Homol", images)
                minimum_coverage = 0.95
                if tiepoint_mode == "file" and len(active_images) / max(1, len(images)) < minimum_coverage:
                    try:
                        boost_m = max(int(neighbor_params.get("m", 8)) * 3, 24)
                    except Exception:
                        boost_m = 24
                    boosted = {im: set(neighbor_graph.get(im, set())) for im in images}
                    for idx, image in enumerate(images):
                        low = max(0, idx - boost_m)
                        high = min(len(images), idx + boost_m + 1)
                        for other in images[low:high]:
                            if other == image:
                                continue
                            boosted[image].add(other)
                            boosted[other].add(image)
                    boosted_file = run_dir / "FileImagesNeighbour_GLOBAL_retry.xml"
                    write_mm3d_rel(boosted, boosted_file.as_posix())
                    self._log(
                        f"Only {len(active_images)}/{len(images)} photos formed a connected tie-point component; "
                        f"retrying standard matching with boosted flight-order neighbors (m={boost_m})."
                    )
                    self._set_status("Tapioca retry (standard boosted)", "match_photos")
                    yield from self._run_cmd(
                        tapioca_file_command(boosted_file.name),
                        run_dir.as_posix(),
                        env=env_standard,
                    )
                    yield from post_tapioca_filters(pattern_all)
                    active_images = self._largest_homol_component(run_dir / "Homol", images)

                if tiepoint_mode != "all" and len(active_images) / max(1, len(images)) < minimum_coverage:
                    if bounded_recovery_enabled():
                        self._log(
                            f"Boosted matching connected {len(active_images)}/{len(images)} photos; "
                            "trying bounded flight-line and multiscale recovery before any all-pairs search."
                        )
                        self._set_status("Tapioca retry (flight-line recovery)", "match_photos")
                        yield from self._run_cmd(
                            tapioca_line_command(pattern_all),
                            run_dir.as_posix(),
                            env=env_standard,
                        )
                        yield from post_tapioca_filters(pattern_all)
                        active_images = self._largest_homol_component(run_dir / "Homol", images)
                        if len(active_images) / max(1, len(images)) < minimum_coverage:
                            self._set_status("Tapioca retry (multiscale recovery)", "match_photos")
                            yield from self._run_cmd(
                                tapioca_mulscale_command(pattern_all),
                                run_dir.as_posix(),
                                env=env_standard,
                            )
                            yield from post_tapioca_filters(pattern_all)
                            active_images = self._largest_homol_component(run_dir / "Homol", images)

                    if len(active_images) / max(1, len(images)) < minimum_coverage and recovery_matching in {"exhaustive", "thorough", "all"}:
                        self._log(
                            f"Boosted matching connected {len(active_images)}/{len(images)} photos; "
                            "retrying with exhaustive standard matching before solving cameras."
                        )
                        self._set_status("Tapioca retry (standard exhaustive)", "match_photos")
                        yield from self._run_cmd(
                            tapioca_all_command(pattern_all),
                            run_dir.as_posix(),
                            env=env_standard,
                        )
                        yield from post_tapioca_filters(pattern_all)
                        active_images = self._largest_homol_component(run_dir / "Homol", images)

                    if len(active_images) / max(1, len(images)) < 0.75:
                        tie_stats = self._tiepoint_stats(run_dir / "Homol", images)
                        qa_data = {
                            "tie_points": tie_stats,
                            "orientation": {
                                "oriented": 0,
                                "connected": len(active_images),
                                "total": len(images),
                                "excluded_without_tiepoints": [image for image in images if image not in set(active_images)],
                            },
                            "reprojection": self._reproj_stats(),
                            "gcp": self._gcp_stats(),
                        }
                        self.manifest["qa"] = qa_data
                        self._write_qa_report(run_dir, qa_data)
                        raise RuntimeError(
                            f"Only {len(active_images)}/{len(images)} photos formed a connected tie-point component after boosted matching. "
                            "A reliable orthomosaic is blocked. Try Forest / low texture with Flight-line + multiscale recovery, then Thorough recovery only if needed."
                        )

                if len(active_images) < 2:
                    raise RuntimeError(
                        "Tie-point matching did not connect enough photos to solve camera positions. "
                        "Use a more textured photo set or increase matching quality."
                    )
                if len(active_images) < len(images):
                    missing = [image for image in images if image not in set(active_images)]
                    self._log(
                        f"Using {len(active_images)}/{len(images)} connected photos for orientation. "
                        f"{len(missing)} photos had no usable tie-points after retries and cannot contribute to the mosaic."
                    )

                pattern_orientation = build_pattern(active_images)
                self._set_status("Tapas (standard)", "solve_cameras")
                ori_to_use = "OriRel"
                # Use the Schnaps-reduced tie-points (Homol_mini) for the primary
                # attempt; the Martini fallback below reverts to the full set so a
                # bad reduction can never block reconstruction.
                ori_sh = self._homol_suffix
                sh_args = [f"SH={ori_sh}"] if ori_sh else []
                try:
                    yield from self._run_cmd(
                        [
                            "mm3d",
                            "Tapas",
                            tapas_model,
                            pattern_orientation,
                            "Out=OriRel",
                            f"LibFoc={1 if tapas_lib_foc else 0}",
                            *sh_args,
                        ],
                        run_dir.as_posix(),
                        env=env_standard,
                    )
                except RuntimeError:
                    self._log("Tapas failed in standard mode; retrying with Fraser model.")
                    ori_to_use = "OriRel_Fraser"
                    try:
                        yield from self._run_cmd(
                            [
                                "mm3d",
                                "Tapas",
                                "Fraser",
                                pattern_orientation,
                                f"Out={ori_to_use}",
                                f"LibFoc={1 if tapas_lib_foc else 0}",
                                *sh_args,
                            ],
                            run_dir.as_posix(),
                            env=env_standard,
                        )
                    except RuntimeError:
                        # Fall back to the FULL tie-point set for the Martini path.
                        ori_sh = ""
                        # Apero could not self-initialize a relative orientation
                        # (the classic aBestCam==0 on repetitive/low-texture aerial
                        # networks, where no seed pair qualifies). Martini builds a
                        # global orientation from image triplets WITHOUT seed-pair
                        # selection; Tapas then refines from it. This is the standard
                        # MicMac remedy and the only path that reconstructs vegetation
                        # surveys like the DJI canopy sets.
                        self._log(
                            "Tapas could not initialize orientation (likely aBestCam==0). "
                            "Bootstrapping a global orientation with Martini, then refining with Tapas."
                        )
                        yield from self._run_cmd(
                            ["mm3d", "Martini", pattern_orientation, "OriOut=MartiniInit"],
                            run_dir.as_posix(),
                            env=env_standard,
                        )
                        ori_to_use = "OriRel_Martini"
                        yield from self._run_cmd(
                            [
                                "mm3d",
                                "Tapas",
                                tapas_model,
                                pattern_orientation,
                                "InOri=MartiniInit",
                                f"Out={ori_to_use}",
                                f"LibFoc={1 if tapas_lib_foc else 0}",
                            ],
                            run_dir.as_posix(),
                            env=env_standard,
                        )

                oriented_images = self._orientation_images(run_dir, ori_to_use, active_images)
                if len(oriented_images) < 2:
                    raise RuntimeError("Tapas did not write enough camera orientations for orthomosaic generation.")
                if len(oriented_images) < len(active_images):
                    self._log(
                        f"Tapas oriented {len(oriented_images)}/{len(active_images)} connected photos; "
                        "continuing with the oriented subset."
                    )
                pattern_oriented = build_pattern(oriented_images)

                # Downstream must read the SAME tie-point set the orientation used.
                ori_sh_args = [f"SH={ori_sh}"] if ori_sh else []
                if make_sparse_cloud:
                    self._set_status("AperiCloud (standard)", "solve_cameras")
                    yield from self._run_cmd(
                        ["mm3d", "AperiCloud", pattern_oriented, ori_to_use, "Out=Sparse_Standard.ply", *ori_sh_args],
                        run_dir.as_posix(),
                        env=env_standard,
                    )

                self._set_status("Campari refinement", "refine_alignment")
                # Campari keeps calibration FIXED by default (adjusts only orientation),
                # which is the numerically stable choice on weak vegetation networks.
                yield from self._run_cmd(
                    ["mm3d", "Campari", pattern_oriented, ori_to_use, "OriRefined", *ori_sh_args],
                    run_dir.as_posix(),
                    env=env_standard,
                )
                refined_images = self._orientation_images(run_dir, "OriRefined", oriented_images) or oriented_images
                pattern_refined = build_pattern(refined_images)
                ori_to_use = "OriRefined"

                tie_stats = self._tiepoint_stats(run_dir / "Homol", images)
                qa_data = {
                    "tie_points": tie_stats,
                    "orientation": {
                        "oriented": len(refined_images),
                        "connected": len(active_images),
                        "total": len(images),
                        "excluded_without_tiepoints": [image for image in images if image not in set(active_images)],
                    },
                    "reprojection": self._reproj_stats(),
                    "gcp": self._gcp_stats(),
                }
                self.manifest["qa"] = qa_data
                self._write_qa_report(run_dir, qa_data)
                self._gate_orientation_ratio(len(refined_images), len(images), min_orientation_ratio, qa_overrides)
                if pilot_qa_only:
                    self._set_status("Pilot QA ready (no map product)", "inspect_outputs")
                    self.manifest["finished_at"] = timestamp()
                    self.manifest["outputs"] = {"run_dir": run_dir.as_posix()}
                    write_json(run_dir / "manifest.json", self.manifest)
                    write_json(run_dir / "run.json", self.manifest)
                    yield self._state()
                    return

                if not generate_3d_surface:
                    self._log("Dense matching disabled; skipping Malt/C3DC and mosaic.")
                    self.status_banner = None
                    self._set_status("Orientation ready (no map product)", "inspect_outputs")
                    self.manifest["product"] = {"status": "not_built", "reason": "dense_surface_disabled"}
                    self.manifest["finished_at"] = timestamp()
                    self.manifest["outputs"] = {
                        "run_dir": run_dir.as_posix(),
                        "orientation": f"Ori-{ori_to_use}",
                    }
                    write_json(run_dir / "manifest.json", self.manifest)
                    write_json(run_dir / "run.json", self.manifest)
                    yield self._state()
                    return

                yield from self._finish_with_dense(
                    pattern_refined,
                    run_dir,
                    ori_to_use,
                    georef_mode,
                    gcp_def,
                    gcp_meas,
                    zoomF,
                    nbvi,
                    cleanup,
                    dense_method,
                    c3dc_mode,
                    c3dc_use_gpu,
                    defcor,
                    zreg,
                    malt_zpas,
                    malt_sz_window,
                    malt_resol_ortho,
                    malt_maxflow,
                    radiom_egal,
                    tawny_preset,
                    tawny_deq,
                    tawny_degrap,
                    tawny_szv,
                    tawny_corthr,
                    tawny_nb_per_image,
                    tawny_sat_thresh,
                    ortho_out,
                    gcp_sigma_img,
                    gcp_sigma_obj,
                    gps_sigma,
                    gpu_mode,
                    gpu_env_for(0) if gpu_mode != "off" else None,
                )
                return

            calib_seed = incal_name or "CalibInit"
            skip_calib = bool(incal_name)
            for idx, chunk in enumerate(chunks, start=1):
                chunk_label = f"chunk {idx}/{len(chunks)}"
                env_chunk = gpu_env_for(idx - 1) if use_gpu_mode else None
                chunk_neighbor = neighbors_for_chunk(chunk, neighbor_graph)
                chunk_neighbor_file = run_dir / f"FileImagesNeighbour_chunk_{idx}.xml"
                write_mm3d_rel(chunk_neighbor, chunk_neighbor_file.as_posix())

                pattern_chunk = build_pattern(chunk)

                self._set_status(f"Tapioca {chunk_label}", "match_photos")
                yield from self._run_cmd(
                    tapioca_command(pattern_chunk, chunk_neighbor_file if tiepoint_mode == "file" else None),
                    run_dir.as_posix(),
                    env=env_chunk,
                )
                yield from post_tapioca_filters(pattern_chunk)

                if idx == 1 and not skip_calib:
                    self._set_status(f"Tapas calibration ({chunk_label})", "calibrate_camera")
                    subset = chunk[: max(6, min(40, len(chunk) // 2 or len(chunk)))]
                    subset_pattern = build_pattern(subset)
                    self._log(f"Calibrating on subset ({len(subset)} images)")
                    try:
                        yield from self._run_cmd(
                            [
                                "mm3d",
                                "Tapas",
                                tapas_model,
                                subset_pattern,
                                f"Out={calib_seed}",
                                f"LibFoc={1 if tapas_lib_foc else 0}",
                            ],
                            run_dir.as_posix(),
                            env=env_chunk,
                        )
                    except RuntimeError:
                        self._log("Tapas calibration failed; retrying with Fraser model.")
                        yield from self._run_cmd(
                            ["mm3d", "Tapas", "Fraser", subset_pattern, f"Out={calib_seed}"],
                            run_dir.as_posix(),
                            env=env_chunk,
                        )

                self._set_status(f"Tapas {chunk_label}", "solve_cameras")
                try:
                    yield from self._run_cmd(
                        [
                            "mm3d",
                            "Tapas",
                            tapas_model,
                            pattern_chunk,
                            f"InCal={calib_seed}",
                            f"Out=OriChunk{idx}",
                            f"LibFoc={1 if tapas_lib_foc else 0}",
                        ],
                        run_dir.as_posix(),
                        env=env_chunk,
                    )
                except RuntimeError:
                    # Tapas can fail if the neighbor-limited homologies are too sparse; avoid
                    # immediately exploding to full "All" matching.
                    if tiepoint_mode == "file":
                        try:
                            boost_m = max(int(neighbor_params.get("m", 8)) * 2, 12)
                        except Exception:
                            boost_m = 12

                        self._log(
                            f"Tapas failed for {chunk_label}; retrying with boosted neighbors (m={boost_m}) before Tapioca All."
                        )
                        boosted = {im: set(chunk_neighbor.get(im, set())) for im in chunk}
                        for i, im in enumerate(chunk):
                            low = max(0, i - boost_m)
                            high = min(len(chunk), i + boost_m + 1)
                            for j in range(low, high):
                                if j == i:
                                    continue
                                nb = chunk[j]
                                boosted[im].add(nb)
                                boosted[nb].add(im)
                        boosted_file = run_dir / f"FileImagesNeighbour_chunk_{idx}_retry.xml"
                        write_mm3d_rel(boosted, boosted_file.as_posix())

                        self._set_status(f"Tapioca retry {chunk_label} (boosted)", "match_photos")
                        yield from self._run_cmd(
                            tapioca_file_command(boosted_file.name),
                            run_dir.as_posix(),
                            env=env_chunk,
                        )
                        yield from post_tapioca_filters(pattern_chunk)

                        self._set_status(f"Tapas {chunk_label} (boosted retry)", "solve_cameras")
                        try:
                            yield from self._run_cmd(
                                [
                                    "mm3d",
                                    "Tapas",
                                    tapas_model,
                                    pattern_chunk,
                                    f"InCal={calib_seed}",
                                    f"Out=OriChunk{idx}",
                                    f"LibFoc={1 if tapas_lib_foc else 0}",
                                ],
                                run_dir.as_posix(),
                                env=env_chunk,
                            )
                        except RuntimeError:
                            self._log(
                                f"Boosted neighbor retry failed for {chunk_label}; falling back to Tapioca All + Tapas Fraser."
                            )
                            if bounded_recovery_enabled():
                                self._set_status(f"Tapioca retry {chunk_label} (flight-line)", "match_photos")
                                yield from self._run_cmd(
                                    tapioca_line_command(pattern_chunk),
                                    run_dir.as_posix(),
                                    env=env_chunk,
                                )
                                yield from post_tapioca_filters(pattern_chunk)
                            self._set_status(f"Tapioca retry {chunk_label} (All)", "match_photos")
                            yield from self._run_cmd(
                                tapioca_all_command(pattern_chunk),
                                run_dir.as_posix(),
                                env=env_chunk,
                            )
                            self._set_status(f"Tapas {chunk_label} (Fraser retry)", "solve_cameras")
                            yield from self._run_cmd(
                                ["mm3d", "Tapas", "Fraser", pattern_chunk, f"InCal={calib_seed}", f"Out=OriChunk{idx}"],
                                run_dir.as_posix(),
                                env=env_chunk,
                            )
                    else:
                        self._log(f"Tapas failed for {chunk_label}; retrying with Tapioca All + Tapas Fraser.")
                        self._set_status(f"Tapioca retry {chunk_label}", "match_photos")
                        yield from self._run_cmd(
                            tapioca_all_command(pattern_chunk),
                            run_dir.as_posix(),
                            env=env_chunk,
                        )
                        self._set_status(f"Tapas {chunk_label} (Fraser retry)", "solve_cameras")
                        yield from self._run_cmd(
                            ["mm3d", "Tapas", "Fraser", pattern_chunk, f"InCal={calib_seed}", f"Out=OriChunk{idx}"],
                            run_dir.as_posix(),
                            env=env_chunk,
                        )

                if make_sparse_cloud:
                    self._set_status(f"AperiCloud {chunk_label}", "solve_cameras")
                    yield from self._run_cmd(
                        ["mm3d", "AperiCloud", pattern_chunk, f"OriChunk{idx}", f"Out=Sparse_Chunki_{idx}.ply"],
                        run_dir.as_posix(),
                        env=env_chunk,
                    )

                ori_dir = run_dir / f"Ori-OriChunk{idx}"
                ori_count = len(list(ori_dir.glob("Orientation-*.xml")))
                self._log(f"{chunk_label}: oriented {ori_count}/{len(chunk)} images.")
                yield self._state()

            # Global stitching
            self._set_status("Global Tapioca for stitching", "merge_alignment")
            yield from self._run_cmd(
                tapioca_file_command(global_neighbor_file.name),
                run_dir.as_posix(),
            )

            pattern_all = build_pattern(images)
            # Chunk orientations live in independent similarity frames and cannot
            # be copied together as a global seed. Bootstrap one coherent frame
            # from the global tie-point graph instead; chunk results remain useful
            # diagnostics and helped populate cross-boundary homologies above.
            global_seed = reuse_inori_name
            if global_seed is None:
                self._set_status("Coherent global orientation bootstrap", "merge_alignment")
                try:
                    yield from self._run_cmd(
                        ["mm3d", "Martini", pattern_all, "OriOut=GlobalSeed"],
                        run_dir.as_posix(),
                    )
                    global_seed = "GlobalSeed"
                except RuntimeError:
                    self._log("Global Martini bootstrap failed; allowing Tapas to initialize directly from global homologies.")
            self._set_status("Global Tapas refinement", "merge_alignment")
            yield from self._run_cmd(
                [
                    "mm3d",
                    "Tapas",
                    tapas_model,
                    pattern_all,
                    f"InCal={calib_seed}",
                    *([f"InOri={global_seed}"] if global_seed else []),
                    "Out=GlobalRel",
                    f"LibFoc={1 if tapas_lib_foc else 0}",
                ],
                run_dir.as_posix(),
            )

            global_ori_name = "GlobalRel"
            ori_global_dir = run_dir / "Ori-GlobalRel"
            oriented = len(list(ori_global_dir.glob("Orientation-*.xml")))
            if oriented < len(images):
                self._log(
                    f"Global Tapas left {len(images) - oriented} images unoriented; retrying with boosted neighbors."
                )
                boosted_params = dict(neighbor_params)
                boosted_params["m"] = max(int(neighbor_params.get("m", 8)) * 2, 12)
                _, boosted_graph = build_neighbor_graph(
                    images_workdir.as_posix(), "sequential", boosted_params, chunk_size, overlap_k
                )
                boosted_file = run_dir / "FileImagesNeighbour_GLOBAL_retry.xml"
                write_mm3d_rel(boosted_graph, boosted_file.as_posix())
                yield from self._run_cmd(
                    tapioca_file_command(boosted_file.name),
                    run_dir.as_posix(),
                )
                yield from self._run_cmd(
                    [
                        "mm3d",
                        "Tapas",
                        tapas_model,
                        pattern_all,
                        f"InCal={calib_seed}",
                        "InOri=GlobalRel",
                        "Out=GlobalRelRetry",
                        f"LibFoc={1 if tapas_lib_foc else 0}",
                    ],
                    run_dir.as_posix(),
                )
                retry_dir = run_dir / "Ori-GlobalRelRetry"
                retry_oriented = len(list(retry_dir.glob("Orientation-*.xml")))
                if retry_oriented >= oriented:
                    global_ori_name = "GlobalRelRetry"
                    oriented = retry_oriented

            self._set_status("Campari refinement", "refine_alignment")
            yield from self._run_cmd(
                ["mm3d", "Campari", pattern_all, global_ori_name, "GlobalRel_Refined"],
                run_dir.as_posix(),
            )
            ori_to_use = "GlobalRel_Refined"
            refined_count = len(list((run_dir / "Ori-GlobalRel_Refined").glob("Orientation-*.xml")))
            if refined_count:
                oriented = refined_count

            tie_stats = self._tiepoint_stats(run_dir / "Homol", images)
            qa_data = {
                "tie_points": tie_stats,
                "orientation": {"oriented": oriented, "total": len(images)},
                "reprojection": self._reproj_stats(),
                "gcp": self._gcp_stats(),
            }
            self.manifest["qa"] = qa_data
            self._write_qa_report(run_dir, qa_data)
            self._gate_orientation_ratio(oriented, len(images), min_orientation_ratio, qa_overrides)
            if pilot_qa_only:
                self._set_status("Pilot QA ready (no map product)", "inspect_outputs")
                self.manifest["finished_at"] = timestamp()
                self.manifest["outputs"] = {"run_dir": run_dir.as_posix()}
                write_json(run_dir / "manifest.json", self.manifest)
                write_json(run_dir / "run.json", self.manifest)
                yield self._state()
                return

            if not generate_3d_surface:
                self._log("Dense matching disabled; skipping Malt/C3DC and mosaic.")
                self.status_banner = None
                self._set_status("Orientation ready (no map product)", "inspect_outputs")
                self.manifest["product"] = {"status": "not_built", "reason": "dense_surface_disabled"}
                self.manifest["finished_at"] = timestamp()
                self.manifest["outputs"] = {
                    "run_dir": run_dir.as_posix(),
                    "orientation": f"Ori-{ori_to_use}",
                }
                write_json(run_dir / "manifest.json", self.manifest)
                write_json(run_dir / "run.json", self.manifest)
                yield self._state()
                return

            yield from self._finish_with_dense(
                pattern_all,
                run_dir,
                ori_to_use,
                georef_mode,
                gcp_def,
                gcp_meas,
                zoomF,
                nbvi,
                cleanup,
                dense_method,
                c3dc_mode,
                c3dc_use_gpu,
                defcor,
                zreg,
                malt_zpas,
                malt_sz_window,
                malt_resol_ortho,
                malt_maxflow,
                radiom_egal,
                tawny_preset,
                tawny_deq,
                tawny_degrap,
                tawny_szv,
                tawny_corthr,
                tawny_nb_per_image,
                tawny_sat_thresh,
                ortho_out,
                gcp_sigma_img,
                gcp_sigma_obj,
                gps_sigma,
                gpu_mode,
                gpu_env_for(0) if gpu_mode != "off" else None,
            )
        except StopRequested:
            if run_dir:
                self._quarantine_private_stages(run_dir, "cancelled")
            self._set_status("Stopped", self.current_stage)
            yield self._state()
            return
        except Exception as exc:
            self._log(f"Pipeline failed: {exc}")
            if run_dir:
                self._log_mm_error(run_dir.as_posix())
                self._quarantine_private_stages(run_dir, "pipeline-failed")
            self._set_status("Failed", self.current_stage)
            yield self._state()
