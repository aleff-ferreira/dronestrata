# orthoGEN Headless Map Engine

`orthoGEN` is retained as the legacy MicMac/mm3d processing source for dronestrata. The old Gradio application has been removed from the supported runtime path; run the native dronestrata application instead:

```bash
python -m dronestrata serve --host 127.0.0.1 --port 8877
```

## Prerequisites

- MicMac must be installed and `mm3d` must be available in `PATH`.
- Python dependencies are limited to EXIF/image helpers listed in `requirements.txt`.

## Engine Flow

The headless pipeline still supports standard and large-dataset processing:

1. Build neighbor files for sequential, EXIF GPS, or hybrid overlap control.
2. Run `mm3d Tapioca`, `Tapas`, and `Campari` for tie points, camera orientation, and bundle adjustment.
3. Optionally georeference with EXIF GPS/trajectory data or GCP files.
4. Build dense outputs with `Malt` or `C3DC`, then render the orthomosaic with `Tawny`.
5. Discover previews, DSM/orthomosaic outputs, logs, manifests, and reports for dronestrata QC cards.

## Files

- `pipeline.py` - `MicMacPipeline` subprocess orchestration, logs, stop control, manifest writing.
- `neighbors.py` - neighbor graph builders and MicMac XML writers.
- `georef.py` - EXIF/GCP georeferencing helpers.
- `previews.py` - lightweight raster previews.
- `outputs.py` - artifact discovery and packaging helpers.
- `utils.py` - path, subprocess, GPU, and mm3d helpers.

The archived Gradio file is in `.dronestrata_ops/rollback/orthoGEN_app_gradio_legacy.py.txt` for rollback reference only; it is not imported by dronestrata.
