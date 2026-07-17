# SPDX-License-Identifier: AGPL-3.0-or-later
"""Slim launcher that runs dronesuit with a user-writable runtime directory.

Historical note: this wrapper used to monkey-patch segmented mission exports,
device capability probes, the Windows MTP waypoint bridge, and a newer web UI
into the package because the workspace files were owned by root at the time.
All of those features now live in the dronesuit package itself
(dronesuit/flight_package.py, dronesuit/app_server.py, dronesuit/web/), so the
only remaining job here is relocating writable state (logs, uploads, photo
subsets) into .dronesuit_runtime for setups where .dronesuit_ops is not
writable. If .dronesuit_ops is writable, `python3 -m dronesuit serve` is
equivalent.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


RUNTIME_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = RUNTIME_DIR.parent

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


def _use_runtime_writable_dirs() -> None:
    import dronesuit.file_access as file_access
    import dronesuit.photo_map_engine as photo_map_engine
    import dronesuit.safe_ops as safe_ops
    from dronesuit.paths import OP_LOG_DIR

    if os.access(OP_LOG_DIR if OP_LOG_DIR.exists() else WORKSPACE_ROOT, os.W_OK):
        return

    original_log_init = safe_ops.OperationLog.__init__

    def runtime_log_init(self, log_dir=None):
        original_log_init(self, RUNTIME_DIR if log_dir is None else log_dir)

    safe_ops.OperationLog.__init__ = runtime_log_init

    original_file_init = file_access.FileAccessService.__init__

    def runtime_file_init(self, upload_root=None, log=None):
        original_file_init(self, RUNTIME_DIR / "uploads" if upload_root is None else upload_root, log)

    file_access.FileAccessService.__init__ = runtime_file_init

    original_subset = photo_map_engine.create_photo_subset

    def runtime_subset(source_dir, first_image, last_image, *, output_root=None, log=None):
        return original_subset(
            source_dir,
            first_image,
            last_image,
            output_root=RUNTIME_DIR / "photo_sets" if output_root is None else output_root,
            log=log,
        )

    photo_map_engine.create_photo_subset = runtime_subset
    safe_ops.OperationLog(RUNTIME_DIR).record(
        "runtime-log-relocation",
        "Started dronesuit with a user-writable runtime directory because the default .dronesuit_ops directory is not writable.",
        default_log_dir=str(OP_LOG_DIR),
        runtime_log_dir=str(RUNTIME_DIR),
        rollback="Run the server through python3 -m dronesuit after restoring write access to .dronesuit_ops.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Start dronesuit with a writable local runtime directory.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8877)
    args = parser.parse_args()

    _use_runtime_writable_dirs()

    from dronesuit.app_server import serve

    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
