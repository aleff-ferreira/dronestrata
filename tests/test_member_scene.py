# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scene jobs in the member service: flag, private views, progress and honest outcomes. No solver, no GPU."""
import hashlib
import io
import json
import os
import signal
import sys

import pytest
from PIL import Image

from dronestrata.member_portal import scene_job, worker
from dronestrata.member_portal.bridge import dispatch
from dronestrata.member_portal.store import PART, Problem, Store
from dronestrata.member_portal.worker import clean_work, execute
from dronestrata.scene import pipeline, posegraph
from dronestrata.scene.capture import Capture, CaptureError, Photo
from dronestrata.scene.posegraph import Solve, judge

JPEG = b"\xff\xd8\xff" + bytes(64)


def member(store, name):
    return store.account({"name": name, "password": "a long enough password"}, name, True)[1]


def call(store, token, method, path, body=b"", **extra):
    return dispatch(store, {"method": method, "path": path, "token": token, **extra}, body)


def upload(store, token, mode="scene", count=4):
    files = [{"name": f"room_{i}.jpg", "size": len(JPEG), "sha256": hashlib.sha256(JPEG).hexdigest()}
             for i in range(count)]
    job = call(store, token, "POST", "jobs", json.dumps({"mode": mode, "files": files}).encode())[1]["id"]
    for slot in range(count):
        call(store, token, "PUT", f"jobs/{job}/photos/{slot}/0", JPEG)
    call(store, token, "POST", f"jobs/{job}/submit")
    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='running',stage='inspecting' WHERE id=?", (job,))
    return job


def test_scene_mode_is_off_until_enabled(tmp_path, monkeypatch):
    store = Store(tmp_path)
    token = member(store, "ana")
    files = [{"name": f"{i}.jpg", "size": 10, "sha256": "0" * 64} for i in range(3)]
    monkeypatch.delenv("DRONESTRATA_SCENE", raising=False)
    with pytest.raises(Problem) as caught:
        call(store, token, "POST", "jobs", json.dumps({"mode": "scene", "files": files}).encode())
    assert (caught.value.status, caught.value.code) == (400, "mode")
    monkeypatch.setenv("DRONESTRATA_SCENE", "1")
    with pytest.raises(Problem, match="count"):
        call(store, token, "POST", "jobs", json.dumps({"mode": "scene", "files": files[:2]}).encode())
    assert len(call(store, token, "POST", "jobs", json.dumps({"mode": "scene", "files": files}).encode())[1]["id"]) == 32


def test_views_belong_to_their_owner_and_never_change_under_a_reader(tmp_path, monkeypatch):
    monkeypatch.setenv("DRONESTRATA_SCENE", "1")
    store = Store(tmp_path)
    ana, bruno = member(store, "ana"), member(store, "bruno")
    job = upload(store, ana)
    assert store.publish(job, "frame", b"first") == 1
    big = bytes(range(256)) * (PART // 256) + b"tail"
    source = tmp_path / "pack.bin"
    source.write_bytes(big)
    assert store.publish(job, "pack", source) == 1
    store.note(job, "scene_solve", 3, 4)
    record = call(store, ana, "GET", "jobs")[1]["jobs"][0]
    assert record["progress"]["views"] == {"frame": 1, "pack": 1}
    assert (record["progress"]["stage"], record["progress"]["done"], record["progress"]["total"]) == ("scene_solve", 3, 4)
    assert record["progress"]["seq"] == 3 and record["progress"]["beat"] > 0

    meta, body = call(store, ana, "GET", f"jobs/{job}/views/frame/1")
    assert meta == {"size": 5, "filename": "frame", "mime": "image/jpeg", "inline": True} and body == b""
    assert call(store, ana, "GET", f"jobs/{job}/views/frame/1", start=0)[1] == b"first"
    meta, first = call(store, ana, "GET", f"jobs/{job}/views/pack/1", start=0)
    rest = call(store, ana, "GET", f"jobs/{job}/views/pack/1", start=PART)[1]
    assert meta["size"] == len(big) and first + rest == big

    # A second generation keeps the first readable. A third removes it.
    assert store.publish(job, "frame", b"second") == 2
    assert call(store, ana, "GET", f"jobs/{job}/views/frame/1", start=0)[1] == b"first"
    assert store.publish(job, "frame", b"third") == 3
    for path in (f"jobs/{job}/views/frame/1", f"jobs/{job}/views/frame/4", f"jobs/{job}/views/frame/0",
                 f"jobs/{job}/views/points/1", f"jobs/{job}/views/secrets/1", f"jobs/{job}/views/frame/..%2f1",
                 f"jobs/{job}/views/frame"):
        with pytest.raises(Problem) as caught:
            call(store, ana, "GET", path, start=0)
        assert caught.value.status == 404
    with pytest.raises(Problem) as caught:
        store.publish(job, "../escape", b"x")
    assert caught.value.status == 500
    assert sorted(p.name for p in (store.jobs / job / "views").iterdir()) == ["frame.2", "frame.3", "pack.1"]

    for path in (f"jobs/{job}/views/frame/3", f"jobs/{job}/views/pack/1", f"jobs/{job}/files/ply"):
        with pytest.raises(Problem) as caught:
            call(store, bruno, "GET", path, start=0)
        assert caught.value.status == 404
    with pytest.raises(Problem) as caught:
        call(store, "x" * 43, "GET", f"jobs/{job}/views/frame/3")
    assert caught.value.status == 401

    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='done',stage='scene_ready' WHERE id=?", (job,))
    clean_work(store.jobs / job)
    assert call(store, ana, "GET", f"jobs/{job}/views/frame/3", start=0)[1] == b"third"
    call(store, ana, "DELETE", f"jobs/{job}")
    assert not (store.jobs / job).exists()


def fake_solve(total, sizes, parallax=1.0, located=0):
    photos = [Photo(slot=i, name=f"room_{i}.jpg", sha256="", bytes=1, width=4, height=3, order=i,
                    located=i < located, flags=["soft"] if i == 0 else []) for i in range(total)]
    slots, groups = iter(range(total)), []
    for size in sizes:
        groups.append([next(slots) for _ in range(size)])
    unplaced = list(slots)
    verdict = judge(total, groups, unplaced, parallax)
    statistics = {"points": 900, "reprojection_px": 0.5, "track_length": 4.0, "weak_photos": 0, "parallax": parallax,
                  "cameras": [{"id": 1, "model": "OPENCV", "width": 4, "height": 3, "focal_px": 3.0}]}
    return Solve(Capture(photos, [{"id": 0}], "file_name", 3200), None, None, groups, unplaced,
                 [{"kind": "photo", "group": None, "photos": [s], "from": 0, "to": s, "matches": 0} for s in unplaced],
                 None, statistics, verdict, {"scene_solve": 1.0})


def run_scene(tmp_path, monkeypatch, solved, **env):
    monkeypatch.setenv("DRONESTRATA_SCENE", "1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    store = Store(tmp_path)
    token = member(store, "ana")
    job = upload(store, token, count=solved.verdict["photos"] if isinstance(solved, Solve) else 4)
    seen = {}

    def solve_capture(photos_dir, manifest, work, progress, on_view=None, **_):
        seen["manifest"] = manifest
        assert (photos_dir / manifest[0]["name"]).read_bytes() == JPEG
        if not isinstance(solved, Solve):
            raise solved
        progress("scene_solve", 1, 2)
        preview = work / "thumbs.bin"
        preview.write_bytes(b"thumbs")
        on_view("thumbs", preview)
        return solved, {}

    monkeypatch.setattr(pipeline, "solve_capture", solve_capture)
    execute(store, job)
    return store, token, job, call(store, token, "GET", "jobs")[1]["jobs"][0], seen


def test_unconnected_photos_end_in_review_with_what_was_measured(tmp_path, monkeypatch):
    store, token, job, record, seen = run_scene(tmp_path, monkeypatch, fake_solve(12, [5], located=2))
    assert [row["slot"] for row in seen["manifest"]] == list(range(12))
    assert (record["state"], record["stage"]) == ("review", "scene_review")
    scene = record["summary"]["scene"]
    assert scene["verdict"]["code"] == "fragment" and not scene["verdict"]["walkable"]
    assert scene["flags"]["soft"] == 1 and scene["located"] == 2 and len(scene["bridges"]) == 7
    assert record["summary"]["files"] == ["report"] and record["progress"]["views"] == {"thumbs": 1}
    meta, _ = call(store, token, "GET", f"jobs/{job}/files/report")
    report = json.loads(call(store, token, "GET", f"jobs/{job}/files/report", start=0)[1])
    assert meta["filename"] == "inspection.json" and report["schema"] == "dronestrata.member-scene/v1"
    assert report["processing"] == {"mode": "scene", "state": "review", "stage": "scene_review", "checks": []}
    assert str(tmp_path) not in json.dumps(report) and str(tmp_path) not in json.dumps(record)
    for kind in ("ply", "tour", "ortho", "dsm"):
        with pytest.raises(Problem) as caught:
            call(store, token, "GET", f"jobs/{job}/files/{kind}")
        assert caught.value.status == 404


def photograph():
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), (40, 160, 90)).save(buffer, "JPEG")
    return buffer.getvalue()


def test_a_scene_project_gets_its_card_cover_with_the_photo_wall(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "JPEG", photograph())
    store, token, job, record, _ = run_scene(tmp_path, monkeypatch, fake_solve(12, [5]))
    # This project ends in review and will never have a picture of its own: the cover is all its card has.
    assert (record["state"], record["stage"]) == ("review", "scene_review")
    assert record["progress"]["views"] == {"thumbs": 1, "cover": 1}
    meta, _ = call(store, token, "GET", f"jobs/{job}/views/cover/1")
    assert meta["mime"] == "image/jpeg" and meta["inline"] is True
    blob = call(store, token, "GET", f"jobs/{job}/views/cover/1", start=0)[1]
    with Image.open(io.BytesIO(blob)) as cover:
        assert cover.format == "JPEG" and cover.size == (640, 360) and not cover.getexif()
    assert not (store.jobs / job / ".view-cover").exists()
    with pytest.raises(Problem) as caught:
        call(store, member(store, "bruno"), "GET", f"jobs/{job}/views/cover/1")
    assert caught.value.status == 404


def test_a_cover_that_cannot_be_made_leaves_the_scene_job_as_it_was(tmp_path, monkeypatch):
    from dronestrata.member_portal import map_views

    def broken(*args, **kwargs):
        raise OSError("no room for a picture")
    monkeypatch.setattr(sys.modules[__name__], "JPEG", photograph())
    monkeypatch.setattr(map_views, "cover_picture", broken)
    store, token, job, record, _ = run_scene(tmp_path, monkeypatch, fake_solve(12, [5]))
    assert (record["state"], record["stage"]) == ("review", "scene_review")
    assert record["progress"]["views"] == {"thumbs": 1}
    assert not (store.jobs / job / ".view-cover").exists()


def test_a_connected_space_without_fitting_is_a_preview_not_a_scene(tmp_path, monkeypatch):
    monkeypatch.delenv("DRONESTRATA_SCENE_TRAIN", raising=False)
    _, _, _, record, _ = run_scene(tmp_path, monkeypatch, fake_solve(30, [30]))
    assert (record["state"], record["stage"]) == ("done", "scene_preview")
    assert record["summary"]["scene"]["verdict"]["walkable"] and "quality" not in record["summary"]["scene"]


def test_a_fit_that_cannot_run_keeps_the_preview_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "trainer_command", lambda: None)
    _, _, _, record, _ = run_scene(tmp_path, monkeypatch, fake_solve(30, [30]), DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"]) == ("done", "scene_preview")

    def broken(*args, **kwargs):
        raise pipeline.SceneError("trainer_failed", "exit 1")
    monkeypatch.setattr(pipeline, "trainer_command", lambda: (["python"], {}))
    monkeypatch.setattr(pipeline, "build_scene", broken)
    _, _, _, record, _ = run_scene(tmp_path / "second", monkeypatch, fake_solve(30, [30]), DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"]) == ("review", "scene_preview")
    assert record["summary"]["checks"] == ["trainer_failed"]


def test_damaged_uploads_fail_with_the_same_codes_as_maps(tmp_path, monkeypatch):
    for index, code in enumerate(("upload_changed", "invalid_jpeg")):
        _, _, _, record, _ = run_scene(tmp_path / str(index), monkeypatch, CaptureError(code, "room_1.jpg"))
        assert (record["state"], record["stage"]) == ("failed", code)
        assert record["summary"] == {"files": [], "scene": {}}


def test_fidelity_floor_and_publication(tmp_path, monkeypatch):
    def built(psnr, agreement=45.0):
        def build_scene(result, work, quality, progress, on_event):
            out = work / "scene"
            (out / "evidence").mkdir(parents=True)
            (out / "live").mkdir()
            for name in ("splats.bin", "shading1.bin", "scene.ply", "tour.mp4", "poster.jpg"):
                (out / name).write_bytes(name.encode())
            (out / "evidence" / "held-0004.jpg").write_bytes(b"pair")
            (out / "live" / "frame.jpg").write_bytes(b"frame")
            (out / "live" / "splats.bin").write_bytes(b"live")
            progress("scene_fit", 10, 100)
            on_event({"event": "step", "generation": 1, "live_pack": True})
            on_event({"event": "step", "generation": 1, "live_pack": False})
            held = {"psnr": psnr - 2, "psnr_matched": psnr, "ssim": 0.8, "photos": 3}
            depth = {"observations": 40, "points": 30, "covered": 1.0, "median_error": 0.012, "within_5pct": 0.9,
                     "nearer_10pct": 0.05, "farther_10pct": 0.0}
            geometry = {"protocol": "note", "points": {"withheld": 60, "solver": 600}, "held": depth,
                        "train": {**depth, "observations": 300}, "delivered": {**depth, "observations": 340}}
            return {"schema": "dronestrata.scene/v1", "frame": "local_unscaled", "up": [0, 1, 0], "count": 1000,
                    "shading_degree": 1, "shading_range": [0.4], "scale_range": [-8, 0], "colour_range": [-1, 2],
                    "quality_level": quality, "web_pack_agreement_db": {"mean": agreement, "worst": agreement},
                    "files": {"splats.bin": {"bytes": 10, "sha256": "a"}, "scene.ply": {"bytes": 9, "sha256": "b"}},
                    "photos": {"joined": 30, "total": 30, "training": 27, "held": 3},
                    "quality": {"held": held, "completion": {"steps": 5}, "fit_seconds": 9.0, "geometry": geometry},
                    "held_photos": [{"slot": 4, "psnr": 20.0, "psnr_matched": 22.0, "ssim": 0.8,
                                     "evidence": "held-0004.jpg"}],
                    "evidence": ["held-0004.jpg"], "tour": {"seconds": 12.0, "radius": 0.1, "movie": None}}
        return build_scene

    monkeypatch.setattr(pipeline, "trainer_command", lambda: (["python"], {}))
    monkeypatch.setattr(pipeline, "build_scene", built(27.5))
    store, token, job, record, _ = run_scene(tmp_path / "good", monkeypatch, fake_solve(30, [30]),
                                             DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"]) == ("done", "scene_ready")
    assert record["summary"]["files"] == ["report", "ply", "tour"]
    assert record["summary"]["scene"]["quality"]["psnr_matched"] == 27.5 and record["summary"]["scene"]["completion"]
    # The depth comparison reaches the project card as three small groups, and the report in full.
    compact = {"observations": 40, "median_error": 0.012, "within_5pct": 0.9, "nearer_10pct": 0.05}
    assert record["summary"]["scene"]["geometry"] == {"held": compact, "train": {**compact, "observations": 300},
                                                      "delivered": {**compact, "observations": 340}}
    report = json.loads(call(store, token, "GET", f"jobs/{job}/files/report", start=0)[1])
    assert report["quality"]["geometry"]["protocol"] == "note" and report["quality"]["geometry"]["points"]["withheld"] == 60
    views = record["progress"]["views"]
    assert views == {"thumbs": 1, "frame": 1, "splats": 1, "held0": 1, "evidence": 1, "scene": 1, "pack": 1,
                     "shading1": 1, "poster": 1, "movie": 1}
    public = json.loads(call(store, token, "GET", f"jobs/{job}/views/scene/1", start=0)[1])
    assert set(public["files"]) == {"splats.bin"} and "quality" not in public
    assert call(store, token, "GET", f"jobs/{job}/files/ply", start=0)[1] == b"scene.ply"
    assert call(store, token, "GET", f"jobs/{job}/views/pack/1", start=0)[1] == b"splats.bin"
    evidence = json.loads(call(store, token, "GET", f"jobs/{job}/views/evidence/1", start=0)[1])
    assert evidence["held"] == [{"view": "held0", "slot": 4, "psnr": 20.0, "psnr_matched": 22.0, "ssim": 0.8}]
    clean_work(store.jobs / job)
    assert not (store.jobs / job / "scene-work").exists() and not (store.jobs / job / "photos").exists()
    assert call(store, token, "GET", f"jobs/{job}/files/tour", start=0)[1] == b"tour.mp4"

    monkeypatch.setattr(pipeline, "build_scene", built(17.0))
    _, _, _, record, _ = run_scene(tmp_path / "weak", monkeypatch, fake_solve(30, [30]), DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"], record["summary"]["checks"]) == ("review", "scene_review", ["low_fidelity"])
    monkeypatch.setattr(pipeline, "build_scene", built(27.5, agreement=12.0))
    _, _, _, record, _ = run_scene(tmp_path / "pack", monkeypatch, fake_solve(30, [30]), DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"], record["summary"]["checks"]) == ("review", "scene_review", ["pack_mismatch"])


def test_photos_that_share_nothing_end_in_review_not_in_failure(tmp_path, monkeypatch):
    """No solve means no points to show: the job says so instead of failing on a file that was never written."""
    monkeypatch.setenv("DRONESTRATA_SCENE", "1")
    monkeypatch.setattr(sys.modules[__name__], "JPEG", photograph())
    alone = fake_solve(4, [])

    def solve(capture, work, report, gpu=True, **_):
        return Solve(capture, work, None, [], [0, 1, 2, 3], [], None, {}, alone.verdict, {})
    monkeypatch.setattr(pipeline, "solve", solve)
    store = Store(tmp_path)
    token = member(store, "ana")
    job = upload(store, token)
    execute(store, job)
    record = call(store, token, "GET", "jobs")[1]["jobs"][0]
    assert (record["state"], record["stage"]) == ("review", "scene_review")
    assert record["summary"]["scene"]["verdict"]["code"] == "unconnected"
    assert "cameras" in record["progress"]["views"] and "points" not in record["progress"]["views"]


def fitted_space(psnr):
    held = {"psnr": psnr - 1, "psnr_matched": psnr, "ssim": 0.9, "photos": 1}
    return {"schema": "dronestrata.scene/v1", "frame": "local_unscaled", "up": [0, 1, 0], "count": 1000, "shading_degree": 0,
            "shading_range": [], "scale_range": [-8, 0], "colour_range": [-1, 2], "quality_level": "standard",
            "web_pack_agreement_db": {"mean": 45.0, "worst": 45.0}, "files": {"splats.bin": {"bytes": 10, "sha256": "a"}},
            "photos": {"joined": 60, "total": 160, "training": 52, "held": 8},
            "quality": {"held": held, "completion": {"steps": 5}, "fit_seconds": 9.0},
            "held_photos": [{"slot": 4, "psnr": psnr - 1, "psnr_matched": psnr, "ssim": 0.9, "evidence": "held-0004.jpg"}],
            "evidence": ["held-0004.jpg"], "tour": {"seconds": 12.0, "radius": 0.1, "movie": None}}


def test_groups_that_did_not_connect_become_spaces_of_their_own(tmp_path, monkeypatch):
    whole = fake_solve(160, [60, 50, 45])
    built, stages = [], []

    def further_parts(result, most):
        assert result is whole and most == scene_job.PARTS
        parts = []
        for number in (2, 3, 4):
            folder = tmp_path / "parts" / str(number)
            folder.mkdir(parents=True)
            chosen = whole.groups[1] if number < 4 else whole.groups[2]
            parts.append(Solve(whole.capture, folder, None, [chosen, whole.groups[0]], whole.unplaced, [], None, whole.statistics,
                               judge(160, [chosen, whole.groups[0]], whole.unplaced, 1.0), {}))
        return parts

    def build_scene(result, work, quality, progress, on_event, overrides=None):
        number = int(work.name) if work.name.isdigit() else 1
        built.append((number, (overrides or {}).get("steps")))
        if number == 3:
            raise pipeline.SceneError("trainer_failed", "exit 1")          # one that fails leaves the others as they are
        out = work / "scene"
        for folder in ("evidence", "live"):
            (out / folder).mkdir(parents=True)
        for name in ("splats.bin", "scene.ply", "tour.mp4", "poster.jpg"):
            (out / name).write_bytes(f"{name} of {number}".encode())
        (out / "evidence" / "held-0004.jpg").write_bytes(b"pair")
        (out / "live" / "frame.jpg").write_bytes(f"frame of {number}".encode())
        (out / "live" / "splats.bin").write_bytes(b"live")
        progress("scene_fit", 10, 100)
        on_event({"event": "step", "generation": 1, "live_pack": True})
        return fitted_space(27.5 if number < 4 else 12.0)                  # the last one falls below the floor

    note = Store.note
    monkeypatch.setattr(Store, "note", lambda self, job, stage=None, done=None, total=None, views=None:
                        (stages.append((stage, done, total)), note(self, job, stage, done, total, views))[1])
    monkeypatch.setattr(pipeline, "trainer_command", lambda: (["python"], {}))
    monkeypatch.setattr(pipeline, "build_scene", build_scene)
    monkeypatch.setattr(posegraph, "further_parts", further_parts)
    store, token, job, record, _ = run_scene(tmp_path / "store", monkeypatch, whole, DRONESTRATA_SCENE_TRAIN="1")
    assert (record["state"], record["stage"]) == ("done", "scene_ready") and "checks" not in record["summary"]
    # The main space as ever; the second beside it; the third failed and the fourth was too weak to offer.
    assert [number for number, _ in built] == [1, 2, 3, 4] and built[0][1] is None
    assert built[1][1] == pipeline.steps_for("standard", 50) == 12500
    scene = record["summary"]["scene"]
    assert scene["verdict"]["joined"] == 60 and [part["number"] for part in scene["parts"]] == [2]
    assert scene["parts"][0]["verdict"]["joined"] == 50 and scene["parts"][0]["quality"]["psnr_matched"] == 27.5
    assert record["summary"]["files"] == ["report", "ply", "tour", "ply2", "tour2"]
    views = record["progress"]["views"]
    assert views["frame"] == 3 and views["splats"] == 1                    # the small picture follows every part, the view only the first
    assert {kind for kind in views if kind.startswith("p2")} == {"p2held0", "p2evidence", "p2poster", "p2movie", "p2pack", "p2scene", "p2cameras"}
    assert not any(kind.startswith(("p3", "p4")) for kind in views)
    assert call(store, token, "GET", f"jobs/{job}/views/p2pack/1", start=0)[1] == b"splats.bin of 2"
    assert call(store, token, "GET", f"jobs/{job}/files/ply2", start=0)[1] == b"scene.ply of 2"
    assert call(store, token, "GET", f"jobs/{job}/files/ply", start=0)[1] == b"scene.ply of 1"
    evidence = json.loads(call(store, token, "GET", f"jobs/{job}/views/p2evidence/1", start=0)[1])
    assert evidence["held"][0]["view"] == "p2held0"
    report = json.loads(call(store, token, "GET", f"jobs/{job}/files/report", start=0)[1])
    assert [(part["number"], part["check"]) for part in report["parts"]] == [(2, None), (4, "low_fidelity")]
    assert str(tmp_path) not in json.dumps(report)
    assert ("scene_parts", 0, 3000) in stages                              # later notes of the same second are left out
    bruno = member(store, "bruno")
    for path in ("views/p2pack/1", "views/p2scene/1", "files/ply2", "files/tour2"):
        with pytest.raises(Problem) as caught:
            call(store, bruno, "GET", f"jobs/{job}/{path}", start=0)
        assert caught.value.status == 404
    for path in ("files/ply3", "files/ply5", "views/p5pack/1", "views/p3pack/1"):
        with pytest.raises(Problem) as caught:
            call(store, token, "GET", f"jobs/{job}/{path}", start=0)
        assert caught.value.status == 404


class Stopped(Exception):
    pass


def restart(store, monkeypatch):
    """What the worker does when it starts, up to the moment it would wait for work."""
    def idle(_):
        raise Stopped

    monkeypatch.setattr(worker.time, "sleep", idle)
    with pytest.raises(Stopped):
        worker.serve(store)


def two_spaces(tmp_path, monkeypatch, during=lambda number: None, groups=None):
    """A capture that came apart in two. ``during(number)`` is called while that space is fitted."""
    whole = fake_solve(160, [60, 50, 45])

    def further_parts(result, most):
        folder = tmp_path / "parts" / "2"
        folder.mkdir(parents=True)
        return [Solve(whole.capture, folder, None, [whole.groups[1], whole.groups[0]], whole.unplaced, [], None, whole.statistics,
                      judge(160, [whole.groups[1], whole.groups[0]], whole.unplaced, 1.0), {})]

    def build_scene(result, work, quality, progress, on_event, overrides=None):
        number = int(work.name) if work.name.isdigit() else 1
        during(number)
        out = work / "scene"
        for folder in ("evidence", "live"):
            (out / folder).mkdir(parents=True)
        for name in ("splats.bin", "scene.ply", "tour.mp4", "poster.jpg"):
            (out / name).write_bytes(f"{name} of {number}".encode())
        (out / "evidence" / "held-0004.jpg").write_bytes(b"pair")
        return fitted_space(27.5)

    monkeypatch.setattr(pipeline, "trainer_command", lambda: (["python"], {}))
    monkeypatch.setattr(pipeline, "build_scene", build_scene)
    monkeypatch.setattr(posegraph, "further_parts", groups or further_parts)
    return whole


def finished_main_space(store, token, job):
    record = call(store, token, "GET", "jobs")[1]["jobs"][0]
    assert (record["state"], record["stage"]) == ("done", "scene_ready")
    assert record["summary"]["files"] == ["report", "ply", "tour"] and "ready" not in record["summary"]
    assert record["summary"]["scene"]["quality"]["psnr_matched"] == 27.5 and "parts" not in record["summary"]["scene"]
    assert call(store, token, "GET", f"jobs/{job}/files/ply", start=0)[1] == b"scene.ply of 1"
    report = json.loads(call(store, token, "GET", f"jobs/{job}/files/report", start=0)[1])
    assert report["processing"] == {"mode": "scene", "state": "done", "stage": "scene_ready", "checks": []}
    assert not {"p2scene", "p2pack"} & set(record["progress"]["views"])
    return record


@pytest.mark.parametrize("killed_during, owner_stopped", [(1, False), (2, False), (2, True)])
def test_a_finished_space_outlives_a_job_that_is_killed(tmp_path, monkeypatch, killed_during, owner_stopped):
    child = os.fork()
    if not child:                                                          # the job's own process, ended from outside
        try:
            whole = two_spaces(tmp_path, monkeypatch, lambda number: number == killed_during and os.kill(os.getpid(), signal.SIGKILL))
            run_scene(tmp_path / "store", monkeypatch, whole, DRONESTRATA_SCENE_TRAIN="1")
        finally:
            os._exit(3)
    assert os.waitpid(child, 0)[1] == signal.SIGKILL
    monkeypatch.setenv("DRONESTRATA_SCENE", "1")
    store = Store(tmp_path / "store")
    token = store.account({"name": "ana", "password": "a long enough password"}, "ana", False)[1]
    record = call(store, token, "GET", "jobs")[1]["jobs"][0]
    job = record["id"]
    assert record["state"] == "running"
    with pytest.raises(Problem):
        call(store, token, "GET", f"jobs/{job}/files/ply", start=0)        # nothing is handed out while the job runs
    if owner_stopped:
        call(store, token, "DELETE", f"jobs/{job}")
        restart(store, monkeypatch)
        assert call(store, token, "GET", "jobs")[1]["jobs"] == [] and not (store.jobs / job).exists()
        return
    restart(store, monkeypatch)
    if killed_during == 2:
        finished_main_space(store, token, job)
        assert not (store.jobs / job / "photos").exists()
    else:                                                                  # nothing was finished yet: said as before
        record = call(store, token, "GET", "jobs")[1]["jobs"][0]
        assert (record["state"], record["stage"], record["summary"]) == ("failed", "interrupted", {})


def test_a_finished_space_outlives_a_further_one_that_cannot_be_prepared(tmp_path, monkeypatch):
    def full(result, most):
        raise OSError(28, "No space left on device")

    whole = two_spaces(tmp_path, monkeypatch, groups=full)
    store, token, job, _, _ = run_scene(tmp_path / "store", monkeypatch, whole, DRONESTRATA_SCENE_TRAIN="1")
    finished_main_space(store, token, job)


def test_scene_job_module_reads_no_environment_at_import():
    assert scene_job.FIDELITY_FLOOR_DB == 20.0 and scene_job.AGREEMENT_FLOOR_DB == 30.0
