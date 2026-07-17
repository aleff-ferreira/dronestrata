# SPDX-License-Identifier: AGPL-3.0-or-later
import tempfile
from pathlib import Path
from typing import Optional

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
_RESAMPLING = getattr(Image, "Resampling", Image)
_LANCZOS = getattr(_RESAMPLING, "LANCZOS", Image.LANCZOS)


def make_preview(raster_path: Optional[str], max_size: int = 1024) -> Optional[str]:
    if not raster_path or not Path(raster_path).exists():
        return None
    try:
        with Image.open(raster_path) as img:
            # Avoid loading multi-gigapixel rasters into memory by aggressively downscaling first.
            width, height = img.size
            reduce_factor = max(1, int(max(width, height) / (max_size * 2)))
            if reduce_factor > 1:
                try:
                    img = img.reduce(reduce_factor)
                except Exception:
                    pass
            try:
                img.thumbnail((max_size, max_size), resample=_LANCZOS, reducing_gap=3.0)
            except TypeError:
                img.thumbnail((max_size, max_size), resample=_LANCZOS)
            preview_dir = Path(tempfile.mkdtemp(prefix="preview_", dir=Path(raster_path).parent))
            preview_path = preview_dir / f"{Path(raster_path).stem}_preview.jpg"
            img.convert("RGB").save(preview_path, format="JPEG", quality=85, optimize=True)
            return preview_path.as_posix()
    except Exception:
        return None
