# SPDX-License-Identifier: AGPL-3.0-or-later
import re
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Tuple


_DSM_LEVEL = re.compile(r"Z_Num(?P<num>\d+)_DeZoom(?P<dezoom>\d+)", re.IGNORECASE)
_REJECTED_PARTS = {
    ".staging", "staging", ".dronestrata-staging", "quarantine", "rejected", "_rejected",
}
_PIL_LOCK = threading.Lock()


def _is_publishable(path: Path) -> bool:
    return not any(
        part.lower() in _REJECTED_PARTS or part.lower().startswith(".orthorectify-stage-")
        for part in path.parts
    )


def _raster_readable(path: Path) -> bool:
    """Open enough of a raster to reject truncated/name-only artifacts.

    MicMac runs in environments where GDAL's Python bindings are not always on
    ``sys.path``.  Prefer GDAL when present and use Pillow as the lightweight
    structural check otherwise.  Full CRS/geotransform validation belongs to
    ``dronestrata.product_contract`` at the engine publication boundary.
    """
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        from osgeo import gdal

        ds = gdal.Open(path.as_posix(), gdal.GA_ReadOnly)
        if ds is None or ds.RasterXSize <= 0 or ds.RasterYSize <= 0 or ds.RasterCount <= 0:
            return False
        band = ds.GetRasterBand(1)
        if band is None:
            return False
        band.ReadRaster(0, 0, 1, 1, 1, 1)
        ds = None
        return True
    except ImportError:
        pass
    except Exception:
        return False
    try:
        from PIL import Image

        with _PIL_LOCK:
            previous_limit = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = None
            try:
                with Image.open(path) as image:
                    image.verify()
                    return image.width > 0 and image.height > 0
            finally:
                Image.MAX_IMAGE_PIXELS = previous_limit
    except Exception:
        return False


def _matches(run_dir: Path, patterns: Iterable[str], *, validate: bool) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in run_dir.glob(pattern):
            if path in seen or not _is_publishable(path):
                continue
            seen.add(path)
            if not validate or _raster_readable(path):
                found.append(path)
    return found


def _first_matching(run_dir: Path, patterns: Iterable[str], *, validate: bool = True) -> Optional[str]:
    for pat in patterns:
        matches = sorted(_matches(run_dir, [pat], validate=validate))
        if matches:
            return matches[0].as_posix()
    return None


def _best_dsm(run_dir: Path, patterns: Iterable[str], *, validate: bool) -> Optional[str]:
    candidates = _matches(run_dir, patterns, validate=validate)
    if not candidates:
        return None

    def rank(path: Path) -> tuple[int, int, int, str]:
        match = _DSM_LEVEL.search(path.name)
        if match:
            # Terminal MicMac level first, then the finest available pyramid.
            return (2, int(match.group("num")), -int(match.group("dezoom")), path.as_posix())
        return (1, 0, 0, path.as_posix())

    return max(candidates, key=rank).as_posix()


def discover_outputs(
    run_dir: str,
    *,
    validate: bool = True,
    require_utm: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Discover the best readable ortho/DSM candidates in a MicMac run.

    This is intentionally discovery rather than product acceptance.  Setting
    ``require_utm`` runs the shared product contract and returns no public paths
    when the pair is corrupt, incomplete, or not UTM-referenced.
    """
    root = Path(run_dir)
    ortho = _first_matching(
        root,
        [
            "products/Orthomosaic.tif",
            "Orthomosaic.tif",
            "Ortho-MEC-Malt/Orthomosaic.tif",
            "PIMs-*/Orthomosaic.tif",
            "PIMs-*/Orthophotomosaic.tif",
        ],
        validate=validate,
    )
    dsm = _best_dsm(
        root,
        [
            "products/DSM.tif",
            "dsm.tif",
            "Ortho-MEC-Malt/Z_Num*_DeZoom*.tif",
            "MEC-Malt/Z_Num*_DeZoom*.tif",
            "MEC-Malt/Z_*.tif",
            "PIMs-*/Z_Num*_DeZoom*.tif",
        ],
        validate=validate,
    )
    if require_utm and ortho and dsm:
        try:
            from dronestrata.product_contract import validate_raster

            ortho_report = validate_raster(ortho, kind="ortho", require_utm=True)
            dsm_report = validate_raster(dsm, kind="dsm", require_utm=True)
            if not (ortho_report.get("meets_product_contract") and dsm_report.get("meets_product_contract")):
                return None, None
        except (ImportError, AttributeError, OSError, ValueError):
            return None, None
    return ortho, dsm


def zip_artifacts(run_dir: str, ortho: Optional[str], dsm: Optional[str], dest_zip: str) -> str:
    destination = Path(dest_zip).expanduser().resolve()
    if destination.suffix.lower() != ".zip":
        destination = destination.with_suffix(".zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for path_value, canonical_name in ((ortho, "Orthomosaic.tif"), (dsm, "DSM.tif")):
                if path_value:
                    path = Path(path_value).expanduser().resolve()
                    if path.is_file():
                        archive.write(path, canonical_name)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination.as_posix()
