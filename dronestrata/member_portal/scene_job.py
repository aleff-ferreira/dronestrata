# SPDX-License-Identifier: AGPL-3.0-or-later
"""One member scene job: where the cameras were, what connected, then a walkable scene.

The job never needs GPS and never claims a survey. It publishes private views
as soon as each exists, so the owner watches the reconstruction form, and it
ends in one of four honest places:

* ``done / scene_ready``: a fitted scene, with its comparison against withheld photos.
* ``done / scene_preview``: cameras and points only, because fitting is not enabled here.
* ``review / scene_review``: the photos did not connect into a walkable space, or the
  fitted scene fell below the fidelity floor. Everything measured is still shown.
* ``failed / <code>``: the upload or the workstation failed. Nothing is published as a scene.
"""
import json
import logging
import os
import time

from .store import ARTIFACTS, save_report

FIDELITY_FLOOR_DB = 20.0      # mean colour-matched PSNR on withheld photos
AGREEMENT_FLOOR_DB = 30.0     # browser pack against the fitted scene
FLAGS = ("soft", "dark", "bright", "repeat", "other_lens")
GEOMETRY_GROUPS = ("held", "train", "delivered")   # withheld photos, fitted photos, the packaged scene
GEOMETRY_KEYS = ("observations", "median_error", "within_5pct", "nearer_10pct")
PARTS = 4                     # spaces one capture may become when its photos came apart, the main one included


def _update(store, job, state, stage, summary=None):
    now = int(time.time())
    with store.db(True) as db:
        if summary is None:
            db.execute("UPDATE jobs SET state=?,stage=?,updated=? WHERE id=?", (state, stage, now, job))
        else:
            db.execute("UPDATE jobs SET state=?,stage=?,summary=?,updated=? WHERE id=?",
                       (state, stage, json.dumps(summary), now, job))


def geometry_summary(record):
    """The depth comparison with withheld solver points, cut down to what a project card can show."""
    if not record:
        return None
    return {group: {key: record[group].get(key) for key in GEOMETRY_KEYS}
            for group in GEOMETRY_GROUPS if record.get(group)} or None


def _show(store, job, root, manifest, kind, path):
    """Publish a view of the solve. With the photo wall goes the card's cover, as for a map."""
    store.publish(job, kind, path)
    if kind != "thumbs":
        return
    # The project's card shows one of the member's photos until a result has a picture of its own.
    # A picture that cannot be made never changes the job's outcome.
    target = root / ".view-cover"
    try:
        from .map_views import cover_picture
        if cover_picture(root / "photos", [row["name"] for row in manifest], target) is not None:
            store.publish(job, "cover", target)
    except Exception:
        logging.exception("View cover of job %s was not made", job)
    finally:
        target.unlink(missing_ok=True)


def _statistics(result):
    return {key: result.statistics.get(key) for key in ("points", "reprojection_px", "track_length", "weak_photos", "parallax")}


def _fitted(built):
    """What the page says about a fitted space."""
    record = {"count": built["count"], "held": built["photos"]["held"], "training": built["photos"]["training"],
              "quality": built["quality"].get("held"), "completion": bool(built["quality"].get("completion")),
              "agreement": built["web_pack_agreement_db"], "tour_seconds": built["tour"]["seconds"],
              "radius": built["tour"]["radius"], "fit_seconds": built["quality"].get("fit_seconds"),
              "shading_degree": built["shading_degree"]}
    geometry = geometry_summary(built["quality"].get("geometry"))
    return {**record, "geometry": geometry} if geometry else record


def _weakness(built):
    """The check a fitted space fails, or None. A space below these floors is not offered as finished."""
    held = built["quality"].get("held")
    if held is not None and held["psnr_matched"] < FIDELITY_FLOOR_DB:
        return "low_fidelity"
    return "pack_mismatch" if built["web_pack_agreement_db"]["mean"] < AGREEMENT_FLOOR_DB else None


def _publish(store, job, root, out, built, number=1):
    """Publish a fitted space with its evidence and files. Returns the kinds of its files.

    ``number`` tells the spaces of one capture apart: the views of the second one are ``p2pack`` and so on.
    The page opens a space once its ``scene`` exists, so that one goes last.
    """
    mark, tail = ("", "") if number == 1 else (f"p{number}", str(number))
    evidence, files = [], []
    for index, name in enumerate(built["evidence"][:6]):
        store.publish(job, f"{mark}held{index}", out / "evidence" / name)
        row = next((r for r in built["held_photos"] if r.get("evidence") == name), {})
        evidence.append({"view": f"{mark}held{index}", **{k: row.get(k) for k in ("slot", "psnr", "psnr_matched", "ssim")}})
    store.publish(job, mark + "evidence", json.dumps({"held": evidence, "summary": built["quality"].get("held")}).encode())
    for kind, name in (("poster", "poster.jpg"), ("movie", "tour.mp4"), ("shading1", "shading1.bin"), ("shading2", "shading2.bin"),
                       ("pack", "splats.bin")):
        if (out / name).is_file():
            store.publish(job, mark + kind, out / name)
    public = {key: built[key] for key in ("schema", "frame", "up", "count", "shading_degree", "shading_range",
                                          "scale_range", "colour_range", "tour", "quality_level")}
    public["files"] = {name: entry for name, entry in built["files"].items() if name in ("splats.bin", "shading1.bin", "shading2.bin")}
    store.publish(job, mark + "scene", json.dumps(public, separators=(",", ":")).encode())
    for kind, name in (("ply", "scene.ply"), ("tour", "tour.mp4")):
        if (out / name).is_file():
            os.link(out / name, root / ARTIFACTS[kind + tail][0])
            files.append(kind + tail)
    return files


def execute_scene(store, job):
    from dronestrata.scene.capture import CaptureError
    from dronestrata.scene.pipeline import QUALITY, build_scene, preview, solve_capture, steps_for, trainer_command
    from dronestrata.scene.posegraph import SceneError, describe, further_parts

    root = store.jobs / job
    work = root / "scene-work"
    summary = {"files": [], "scene": {}}
    report = None
    state, stage = "failed", "processing_failed"
    last = {"stage": None, "at": 0.0}

    def progress(name, done, total):
        now = time.monotonic()
        changed = name != last["stage"]
        if not changed and now - last["at"] < 1.0 and done != total:
            return
        last.update(stage=name, at=now)
        if changed:
            _update(store, job, "running", name)
        store.note(job, name, done, total)

    try:
        with store.db() as db:
            manifest = [dict(r) for r in db.execute("SELECT slot,name,sha256 FROM photos WHERE job=? ORDER BY slot", (job,))]
        work.mkdir(mode=0o700)
        try:
            # The operator can keep photo matching off the graphics card when something else needs it.
            result, record = solve_capture(root / "photos", manifest, work, progress,
                                           on_view=lambda kind, path: _show(store, job, root, manifest, kind, path),
                                           gpu=os.environ.get("DRONESTRATA_SCENE_SOLVE") != "cpu")
        except CaptureError as exc:
            stage = exc.code
            return
        except SceneError as exc:
            logging.warning("Scene solve stopped: %s", exc)
            stage = exc.code
            return
        capture = result.capture
        description = describe(result)
        scene = {"verdict": result.verdict,
                 "statistics": _statistics(result),
                 "bridges": result.bridges[:8], "order": capture.order_source, "lenses": len(capture.groups),
                 "flags": {flag: sum(1 for p in capture.photos if flag in p.flags) for flag in FLAGS},
                 "located": sum(1 for p in capture.photos if p.located), "seconds": dict(result.seconds)}
        summary = {"files": ["report"], "scene": scene}
        report = {"schema": "dronestrata.member-scene/v1", "frame": description["frame"],
                  "note": "Local frame without scale. Not a survey and not georeferenced.",
                  "verdict": result.verdict, "statistics": result.statistics, "bridges": result.bridges,
                  "photos": [{key: p.get(key) for key in ("slot", "name", "order", "state", "group", "flags", "lens")}
                             for p in description["photos"]]}
        if not result.verdict["walkable"]:
            state, stage = "review", "scene_review"
            return
        if os.environ.get("DRONESTRATA_SCENE_TRAIN") != "1" or trainer_command() is None:
            state, stage = "done", "scene_preview"
            return

        level = os.environ.get("DRONESTRATA_SCENE_QUALITY", "standard")
        level = level if level in QUALITY else "standard"
        generations = {"frame": None}

        def on_event(event, live=work / "scene" / "live", growing=True):
            if event.get("event") != "step":
                return
            frame, own = live / "frame.jpg", (live, event.get("generation", 0))
            if own[1] and own != generations["frame"] and frame.is_file():
                generations["frame"] = own
                store.publish(job, "frame", frame.read_bytes())
            # Only the main space grows in the page's own view: by the time the others are built it is finished.
            if growing and event.get("live_pack") and (live / "splats.bin").is_file():
                store.publish(job, "splats", (live / "splats.bin").read_bytes())

        try:
            built = build_scene(result, work, quality=level, progress=progress, on_event=on_event)
        except SceneError as exc:
            logging.warning("Scene fit stopped: %s", exc)
            summary["checks"] = [exc.code]
            state, stage = "review", "scene_preview"
            return
        scene.update({"level": level, **_fitted(built)})
        report["quality"] = built["quality"]
        report["held_photos"] = built["held_photos"]
        summary["files"] += _publish(store, job, root, work / "scene", built)
        weakness = _weakness(built)
        if weakness:
            summary["checks"] = [weakness]
            state, stage = "review", "scene_review"
            return
        # The main space is finished and saved. Nothing that happens to the job from here on takes it away.
        state, stage = "done", "scene_ready"

        def keep():
            save_report(root, report, "scene", state, stage, summary)
            store.keep(job, summary, stage)

        keep()
        # Groups that did not connect to the main one are never joined to it. Each that is large enough
        # becomes a space of its own, saved as soon as it is built.
        others = further_parts(result, PARTS)
        for turn, part in enumerate(others):
            def share(name, done, total, base=turn):
                if name == "scene_fit" and total:
                    progress("scene_parts", round(1000 * (base + done / total)), 1000 * len(others))

            try:
                progress("scene_parts", 1000 * turn, 1000 * len(others))
                number = int(part.work_dir.name)
                extra = build_scene(part, part.work_dir, quality=level, progress=share,
                                    on_event=lambda event, live=part.work_dir / "scene" / "live": on_event(event, live, False),
                                    overrides={"steps": steps_for(level, len(part.groups[0]))})
                found = _weakness(extra)
                record = {"number": number, "verdict": part.verdict, "statistics": _statistics(part), **_fitted(extra)}
                report.setdefault("parts", []).append({**record, "quality": extra["quality"], "held_photos": extra["held_photos"],
                                                       "slots": part.groups[0], "check": found})
                if found:
                    logging.warning("Part %d of job %s is not offered: %s", number, job, found)
                    continue
                for kind, path in preview(part).items():
                    store.publish(job, f"p{number}{kind}", path)
                summary["files"] += _publish(store, job, root, part.work_dir / "scene", extra, number)
                scene.setdefault("parts", []).append(record)
                keep()
            except Exception:
                logging.exception("Part %s of job %s was not built", part.work_dir.name, job)
    except Exception:
        logging.exception("Scene job %s stopped", job)
    finally:
        if report is not None:
            save_report(root, report, "scene", state, stage, summary)
        _update(store, job, state, stage, summary)
