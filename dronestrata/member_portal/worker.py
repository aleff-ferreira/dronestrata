# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-consumer execution of the normal DroneStrata inspection and COLMAP product contract."""
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .store import ARTIFACTS, Store


def update(store, job, state, stage, summary=None):
    with store.db(True) as db:
        if summary is None:
            db.execute("UPDATE jobs SET state=?,stage=?,updated=? WHERE id=?",
                       (state, stage, int(time.time()), job))
        else:
            db.execute("UPDATE jobs SET state=?,stage=?,summary=?,updated=? WHERE id=?",
                       (state, stage, json.dumps(summary), int(time.time()), job))


def execute(store, job):
    from PIL import Image
    from dronestrata.photo_map_engine import MapBuildConfig, inspect_photo_set, resolve_colmap_ortho_resolution_m

    with store.db() as db:
        record = db.execute("SELECT * FROM jobs WHERE id=? AND state='running'", (job,)).fetchone()
    if not record:
        return
    root = store.jobs / job
    photos = root / "photos"
    summary = {"files": []}
    report = None
    state, stage = "failed", "processing_failed"
    try:
        with store.db() as db:
            manifest = db.execute("SELECT name,sha256 FROM photos WHERE job=?", (job,)).fetchall()
        for item in manifest:
            photo = photos / item["name"]
            with photo.open("rb") as source:
                if item["sha256"] and hashlib.file_digest(source, "sha256").hexdigest() != item["sha256"]:
                    stage = "upload_changed"
                    return
            try:
                with Image.open(photo) as im:
                    if im.format != "JPEG" or im.width * im.height > 60_000_000:
                        raise ValueError("JPEG size")
                    im.load()
            except (OSError, ValueError, Image.DecompressionBombError):
                stage = "invalid_jpeg"
                return
        inspection = inspect_photo_set(photos)
        blockers = [i["code"] for i in inspection.preflight_blockers]
        report = {"schema": "dronestrata.member-inspection/v1", "photos": inspection.image_count,
                  "readable": inspection.readable_image_count, "geotagged": inspection.gps_count,
                  "megapixels": inspection.mean_megapixels, "bytes": inspection.total_size_bytes,
                  "map_blockers": blockers, "warnings": inspection.warnings}
        summary = {"files": ["report"], "geotagged": inspection.gps_count,
                   "readable": inspection.readable_image_count, "blockers": blockers}
        if record["mode"] == "inspect":
            state, stage = "done", "inspected"
            return
        if blockers or inspection.gps_count < 3:
            state, stage = "review", "input_review"
            return

        from dronestrata.colmap_engine import run_colmap

        run = root / "run"
        resolution = resolve_colmap_ortho_resolution_m(MapBuildConfig(engine="colmap"), inspection)
        last = {}
        previous = None
        for event in run_colmap(photos, run, ortho_resolution_m=resolution, require_utm=True):
            last = event
            current = event.get("stage") or "processing"
            if current != previous and re.fullmatch(r"[a-z_]{1,48}", current):
                update(store, job, "running", current)
                previous = current
        if last.get("ok") and (last.get("product") or {}).get("state") == "accepted":
            for kind, field in (("ortho", "ortho_path"), ("dsm", "dsm_path")):
                src = Path(last[field]).resolve()
                if not src.is_relative_to((run / "products").resolve()) or not src.is_file():
                    raise ValueError("Missing validated product")
                os.link(src, root / ARTIFACTS[kind][0])
            summary["files"] += ["ortho", "dsm"]
            state, stage = "done", "map_ready"
        else:
            fail = last.get("failure") or {}
            codes = [f.get("code") for f in last.get("qa_failures", []) if isinstance(f, dict)]
            codes += [fail.get("code"), last.get("product_status"), last.get("stage")]
            summary["checks"] = list(dict.fromkeys(x for x in codes if isinstance(x, str) and
                                                   re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", x)))
            # The engine keeps the details in the local log. Only codes reach members.
            logging.info("Map outcome %s, %s", last.get("status"), last.get("log"))
            if (fail.get("category") in ("dependency", "resource", "runtime") or
                    last.get("status") in ("dependency_repair_required", "memory_safety_stopped", "stopped")):
                state, stage = "failed", "processing_failed"
            else:
                state, stage = "review", "map_review"
    except Exception:
        logging.exception("Job %s stopped", job)
    finally:
        if report is not None:
            report["processing"] = {"mode": record["mode"], "state": state, "stage": stage,
                                    "checks": summary.get("checks", [])}
            (root / ARTIFACTS["report"][0]).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        update(store, job, state, stage, summary)


def clean_work(root):
    for name in ("run", "runtime", "photos"):
        shutil.rmtree(root / name, ignore_errors=True)


def serve(store):
    lock = (store.root / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='failed',stage='interrupted',updated=? WHERE state='running'",
                   (int(time.time()),))
        finished = db.execute("SELECT id FROM jobs WHERE state IN ('done','review','failed')").fetchall()
    for row in finished:
        clean_work(store.jobs / row["id"])
    next_expiry = 0
    while True:
        if time.monotonic() >= next_expiry:
            store.expire()
            next_expiry = time.monotonic() + 300
        with store.db(True) as db:
            row = db.execute("SELECT id FROM jobs WHERE state='queued' ORDER BY updated,created,id LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE jobs SET state='running',stage='inspecting',updated=? WHERE id=?",
                           (int(time.time()), row["id"]))
        if not row:
            time.sleep(1)
            continue
        job = row["id"]
        root = store.jobs / job
        try:
            runtime = root / "runtime"
            runtime.mkdir(mode=0o700)
            from dronestrata.paths import MANAGED_TOOLS_ROOT
            (runtime / ".dronestrata_tools").symlink_to(MANAGED_TOOLS_ROOT, target_is_directory=True)
            env = dict(os.environ, DRONESTRATA_HOME=str(runtime), DRONESTRATA_WORKSPACE=str(root),
                       PYTHONPATH=str(Path(__file__).resolve().parents[2]))
            # Engine children have no connector credentials. Systemd also separates the two processes.
            env.pop("DRONESTRATA_BRIDGE_KEY", None)
            process = subprocess.Popen([sys.executable, "-m", "dronestrata.member_portal.worker", "execute", job],
                                       env=env, cwd=root, start_new_session=True)
            deadline = time.monotonic() + 8*3600
            while process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if now >= deadline or shutil.disk_usage(root).free < 8*1024**3:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        update(store, job, "failed", "time_limit" if now >= deadline else "disk_limit")
                        break
                    if now >= next_expiry:
                        store.expire()
                        next_expiry = now + 300
            else:
                if process.returncode:
                    update(store, job, "failed", "processing_failed")
        except Exception:
            logging.exception("Job %s failed to start", job)
            update(store, job, "failed", "processing_failed")
        finally:
            clean_work(root)


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO)
    store = Store(os.environ["DRONESTRATA_PORTAL_ROOT"])
    if sys.argv[1:] and sys.argv[1] == "execute":
        execute(store, sys.argv[2])
    else:
        serve(store)
