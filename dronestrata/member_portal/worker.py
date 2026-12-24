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

from .store import ARTIFACTS, Store, save_report


def update(store, job, state, stage, summary=None):
    with store.db(True) as db:
        if summary is None:
            db.execute("UPDATE jobs SET state=?,stage=?,updated=? WHERE id=?",
                       (state, stage, int(time.time()), job))
        else:
            db.execute("UPDATE jobs SET state=?,stage=?,summary=?,updated=? WHERE id=?",
                       (state, stage, json.dumps(summary), int(time.time()), job))


def show(store, job, root, kind, build):
    """Publish one member view. A picture that cannot be made never changes the job's outcome."""
    target = root / f".view-{kind}"
    try:
        record = build(target)
        if record is not None:
            store.publish(job, kind, target)
        return record
    except Exception:
        logging.exception("View %s of job %s was not made", kind, job)
        return None
    finally:
        target.unlink(missing_ok=True)


def execute(store, job):
    from PIL import Image
    from dronestrata.photo_map_engine import MapBuildConfig, inspect_photo_set, resolve_colmap_ortho_resolution_m

    from .map_views import (Emerging, Ground, cover_picture, coverage_picture, detail_pack, flight_preview, ground_record,
                            matched_points, ortho_picture, photo_wall, relief_record, support_picture, surface_gaps,
                            write_points)

    with store.db() as db:
        record = db.execute("SELECT * FROM jobs WHERE id=? AND state='running'", (job,)).fetchone()
    if not record:
        return
    if record["mode"] == "scene":
        from .scene_job import execute_scene
        return execute_scene(store, job)
    root = store.jobs / job
    photos = root / "photos"
    summary = {"files": []}
    report = None
    state, stage = "failed", "processing_failed"
    try:
        with store.db() as db:
            manifest = db.execute("SELECT name,sha256 FROM photos WHERE job=? ORDER BY slot", (job,)).fetchall()
        for item in manifest:
            photo = photos / item["name"]
            with photo.open("rb") as source:
                if item["sha256"] and hashlib.file_digest(source, "sha256").hexdigest() != item["sha256"]:
                    stage = "upload_changed"
                    return
            try:
                with Image.open(photo) as im:
                    # DJI and many phones write JPEGs that carry a second, smaller picture. Pillow names
                    # that container MPO; its first picture is the photograph and is an ordinary JPEG.
                    if im.format not in ("JPEG", "MPO") or im.width * im.height > 60_000_000:
                        raise ValueError("JPEG size")
                    im.load()
            except (OSError, ValueError, Image.DecompressionBombError):
                stage = "invalid_jpeg"
                return
        # The member sees their own photos on the project from here on, also after the originals are deleted.
        show(store, job, root, "thumbs", lambda target: photo_wall(photos, [item["name"] for item in manifest], target))
        # The project's card shows one of them until a result has a picture of its own.
        show(store, job, root, "cover", lambda target: cover_picture(photos, [item["name"] for item in manifest], target))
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
        names = [item["name"] for item in manifest]
        resolution = resolve_colmap_ortho_resolution_m(MapBuildConfig(engine="colmap"), inspection)
        last = {}
        previous = None
        beat = time.monotonic()
        live = {"tries": 0, "flight": None, "depth": None, "seen": None, "sent": 0, "phase": None}

        def emerge():
            """Show the place taking shape: the photo positions once known, then the depth measured so far.

            Every picture here is read from the engine's own files. None of it changes the outcome.
            """
            try:
                if live["flight"] is None and live["tries"] < 6 and (run / "geo" / "points3D.bin").is_file():
                    live["tries"] += 1
                    flight = show(store, job, root, "cameras", lambda target: flight_preview(run, names, target))
                    if flight:
                        # The matched points are a bonus. Without them the depth still shows as it is measured.
                        try:
                            matched = matched_points(run, flight["middle"])
                        except Exception:
                            logging.exception("The matched points of job %s could not be read", job)
                            matched = None
                        if matched:
                            show(store, job, root, "points", lambda target: write_points(target, *matched))
                        live["depth"] = Emerging(run, flight["middle"], flight["placed"], matched)
                        live["flight"] = flight
                depth = live["depth"]
                if depth is None or previous != "build_surface":
                    return
                first, checked, total = depth.progress()
                if (first, checked) == live["seen"] and len(depth.seen) >= checked:
                    return
                live["seen"] = (first, checked)
                # Depth is measured from every photo, then each measurement is checked against the
                # others, then the checked measurements are joined into one surface.
                phase = "surface_join" if checked >= total else "surface_check" if checked else "build_surface"
                if phase != live["phase"]:
                    live["phase"] = phase
                    update(store, job, "running", phase)
                if phase == "surface_join":
                    store.note(job, phase)
                else:
                    store.note(job, phase, min(checked or first, total), total)
                if depth.gather() and (len(depth.seen) - live["sent"] >= max(4, total // 12) or len(depth.seen) >= total):
                    live["sent"] = len(depth.seen)
                    show(store, job, root, "points", depth.write)
            except Exception:
                logging.exception("The live view of job %s was not updated", job)

        for event in run_colmap(photos, run, ortho_resolution_m=resolution, require_utm=True):
            last = event
            current = event.get("stage") or "processing"
            if current != previous and re.fullmatch(r"[a-z_]{1,48}", current):
                update(store, job, "running", current)
                store.note(job, current)
                previous, beat = current, time.monotonic()
                live["phase"] = None
                emerge()
            elif time.monotonic() - beat >= 5:
                # A heartbeat lets the member's page tell a long stage from a stalled one.
                store.note(job)
                beat = time.monotonic()
                emerge()
        # Accepted or not, the member can see where the surface was measured, estimated, filled or missing.
        support = show(store, job, root, "support", lambda target: support_picture(run / "ortho_debug", target))
        show(store, job, root, "ortho", lambda target: ortho_picture(run / "ortho_debug", target))
        if support:
            summary["map"] = {"support": support.get("area_m2") or support["cells"], "share": support["share"],
                              "unit": "m2" if "area_m2" in support else "cells"}
            gaps = surface_gaps(run / "ortho_debug")
            if gaps:
                summary["map"]["gaps"] = gaps
            # Which photos had each place in frame, and why each place without a surface has none.
            ground = {}

            def survey(target, make):
                if "it" not in ground:
                    ground["it"] = Ground(run, names)
                return make(ground["it"], target)

            show(store, job, root, "coverage", lambda target: survey(target, coverage_picture))
            covered = show(store, job, root, "ground", lambda target: survey(target, ground_record))
            if covered:
                summary["map"]["reasons"] = covered["reasons"]
                summary["map"]["photos"] = {"registered": covered["registered"], "total": len(names),
                                            "counted": covered["counted"]}
        if last.get("ok") and (last.get("product") or {}).get("state") == "accepted":
            for kind, field in (("ortho", "ortho_path"), ("dsm", "dsm_path")):
                src = Path(last[field]).resolve()
                if not src.is_relative_to((run / "products").resolve()) or not src.is_file():
                    raise ValueError("Missing validated product")
                os.link(src, root / ARTIFACTS[kind][0])
            summary["files"] += ["ortho", "dsm"]
            # The map is accepted and delivered. What follows only adds ways to look at it, and never takes it away.
            state, stage = "done", "map_ready"
            save_report(root, report, record["mode"], state, stage, summary)
            store.keep(job, summary, stage)
            # The page's own way to look closely, and to see the land in relief. Neither changes the products.
            show(store, job, root, "detail", lambda target: detail_pack(root / ARTIFACTS["ortho"][0], target))
            relief = show(store, job, root, "relief",
                          lambda target: relief_record(root / ARTIFACTS["ortho"][0], root / ARTIFACTS["dsm"][0], target))
            if relief:
                summary.setdefault("map", {})["relief"] = {key: relief[key] for key in ("span", "cell", "known")}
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
            save_report(root, report, record["mode"], state, stage, summary)
        update(store, job, state, stage, summary)


def clean_work(root):
    for name in ("run", "runtime", "photos", "scene-work"):
        shutil.rmtree(root / name, ignore_errors=True)


def serve(store):
    lock = (store.root / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with store.db() as db:
        interrupted = db.execute("SELECT id FROM jobs WHERE state='running'").fetchall()
    for row in interrupted:
        store.cut_short(row["id"], "interrupted")
    with store.db() as db:
        finished = db.execute("SELECT id FROM jobs WHERE state IN ('done','review','failed')").fetchall()
    for row in finished:
        clean_work(store.jobs / row["id"])
        if store.stop_requested(row["id"]):         # its owner asked to stop it before this restart
            store.discard(row["id"])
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
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    if store.stop_requested(job):
                        # The owner asked to stop: end the engine's whole process group at once.
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        break
                    if now >= deadline or shutil.disk_usage(root).free < 8*1024**3:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        store.cut_short(job, "time_limit" if now >= deadline else "disk_limit")
                        break
                    if now >= next_expiry:
                        store.expire()
                        next_expiry = now + 300
            else:
                if process.returncode:
                    store.cut_short(job, "processing_failed")
        except Exception:
            logging.exception("Job %s failed to start", job)
            store.cut_short(job, "processing_failed")
        finally:
            clean_work(root)
            # Stopped, or finished in the same moment: either way the owner asked for the project to go.
            if store.stop_requested(job):
                store.discard(job)


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO)
    store = Store(os.environ["DRONESTRATA_PORTAL_ROOT"])
    if sys.argv[1:] and sys.argv[1] == "execute":
        execute(store, sys.argv[2])
    else:
        serve(store)
