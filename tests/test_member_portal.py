# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import json

import pytest

from dronestrata.member_portal.bridge import dispatch, pack, unpack
from dronestrata.member_portal.store import PART, Problem, Store


def test_private_upload_replay_and_restart(tmp_path):
    store = Store(tmp_path)
    _, alice = store.account({"name": "alice", "password": "correct horse portrait"}, "first", True)
    _, bob = store.account({"name": "bruno", "password": "another long password"}, "second", True)
    data = b"\xff\xd8\xff" + bytes(PART)
    def request(token, method, path, body=b""):
        return dispatch(store, {"method": method, "path": path, "token": token}, body)[1]
    files = [{"name": "Flight_01.JPG", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]
    job = request(alice, "POST", "jobs", json.dumps({"mode":"inspect", "files":files}).encode())["id"]
    slot = f"jobs/{job}/photos/0/"
    request(alice, "PUT", slot+"0", data[:PART])
    store = Store(tmp_path)
    assert request(alice, "GET", f"jobs/{job}/photos")["files"][0]["received"] == PART
    assert request(bob, "GET", "jobs") == {"jobs": []}
    for method, path in (("GET", f"jobs/{job}/photos"), ("DELETE", f"jobs/{job}"), ("GET", f"jobs/{job}/files/report")):
        with pytest.raises(Problem) as caught:
            request(bob, method, path)
        assert caught.value.status == 404
    with pytest.raises(Problem, match="incomplete"):
        request(alice, "POST", f"jobs/{job}/submit")
    request(alice, "PUT", slot+"0", data[:PART])
    with pytest.raises(Problem, match="different_chunk"):
        request(alice, "PUT", slot+"0", data[:PART-1]+b"x")
    request(alice, "PUT", slot+str(PART), data[PART:])
    assert request(alice, "POST", f"jobs/{job}/submit") == {"state": "queued"}
    assert request(alice, "POST", f"jobs/{job}/submit") == {"state": "queued"}
    with pytest.raises(Problem, match="active_job"):
        request(alice, "POST", "jobs", json.dumps({"mode":"inspect", "files":files}).encode())
    with pytest.raises(Problem, match="missing"):
        request(alice, "GET", f"jobs/{job}/files/ortho")
    request(alice, "POST", "logout")
    with pytest.raises(Problem, match="sign_in"):
        request(alice, "GET", "jobs")
    _, new_token = store.account({"name":"alice", "password":"correct horse portrait"}, "first")
    request(new_token, "DELETE", f"jobs/{job}")
    assert not (store.jobs/job).exists()


def test_invalid_names_and_registration(tmp_path):
    s = Store(tmp_path)
    _, token = s.account({"name":"owner", "password":"twelve letters here"}, "local", True)
    with pytest.raises(Problem, match="name_taken"):
        s.account({"name":"OWNER", "password":"different secret"}, "local", True)
    with pytest.raises(Problem, match="bad_login"):
        s.account({"name":"owner", "password":"incorrect"}, "local")
    owner = s.member(token)["id"]
    f = {"name":"a.jpg","size":25,"sha256":"1"*64}
    for files in ([{**f,"name":"../file.jpg"}], [f,{**f,"name":"A.JPG"}]):
        with pytest.raises(Problem, match="filename"):
            s.create(owner,{"mode":"inspect","files":files})
    job = s.create(owner,{"mode":"inspect","files":[f]})["id"]
    with pytest.raises(Problem, match="jpeg"):
        s.chunk(owner,job,0,0,b"p"*25)
    with s.db(True) as db:
        db.execute("UPDATE jobs SET updated=0 WHERE id=?", (job,))
    s.expire()
    assert not (s.jobs/job).exists()
    assert s.listing(owner) == {"jobs":[]}
    assert unpack(pack({"id":"example"},b"abc")) == ({"id":"example"},b"abc")


def test_job_checks_uploaded_bytes_before_decoding(tmp_path):
    from dronestrata.member_portal.worker import execute

    store = Store(tmp_path)
    _, token = store.account({"name":"pilot", "password":"another long password"}, "local", True)
    owner = store.member(token)["id"]
    data = b"\xff\xd8\xffinvalid"
    for checksum, expected in (("0"*64, "upload_changed"), (hashlib.sha256(data).hexdigest(), "invalid_jpeg")):
        job = store.create(owner,{"mode":"inspect","files":[{"name":"test.jpg","size":len(data),"sha256":checksum}]})["id"]
        store.chunk(owner,job,0,0,data)
        store.submit(owner,job)
        with store.db(True) as db:
            db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))
        execute(store,job)
        result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
        assert (result["state"], result["stage"], result["summary"]["files"]) == ("failed", expected, [])


def test_camera_jpeg_with_embedded_preview_is_admitted(tmp_path):
    """DJI and phone JPEGs carry a second picture (Pillow calls the container MPO). They are photos, not errors."""
    import io

    from PIL import Image

    from dronestrata.member_portal.worker import execute

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (90, 120, 60)).save(buffer, "MPO", save_all=True,
                                                    append_images=[Image.new("RGB", (16, 12), (90, 120, 60))])
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as probe:
        assert probe.format == "MPO" and data[:2] == b"\xff\xd8"
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    job = store.create(owner, {"mode": "inspect", "files": [
        {"name": "DJI_0001.JPG", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]})["id"]
    store.chunk(owner, job, 0, 0, data)
    store.submit(owner, job)
    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))
    execute(store, job)
    result = next(j for j in store.listing(owner)["jobs"] if j["id"] == job)
    assert result["stage"] != "invalid_jpeg"
    assert result["state"] in ("done", "review") and result["summary"]["readable"] == 1



@pytest.mark.parametrize("ending, kept, outcome", [
    ("crash", True, ("done", "scene_ready")), ("crash", False, ("failed", "processing_failed")),
    ("full disk", True, ("done", "scene_ready")), ("full disk", False, ("failed", "disk_limit"))])
def test_a_result_that_was_kept_is_what_a_job_ends_with(tmp_path, monkeypatch, ending, kept, outcome):
    """The worker's own side of a job that ends early: what the job had finished goes to its owner."""
    from types import SimpleNamespace

    from dronestrata.member_portal import worker

    class Idle(Exception):
        pass

    def idle(_):
        raise Idle

    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    data = b"\xff\xd8\xff photo"
    job = store.create(owner, {"mode": "inspect", "files": [{"name": "a.jpg", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]})["id"]
    store.chunk(owner, job, 0, 0, data)
    store.submit(owner, job)

    class Process:
        pid, returncode = 0, None

        def __init__(self, *arguments, **options):
            if kept:
                store.keep(job, {"files": ["report"]}, "scene_ready")
            if ending == "crash":
                self.returncode = -9

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if timeout:
                raise worker.subprocess.TimeoutExpired("job", timeout)

    monkeypatch.setattr(worker.subprocess, "Popen", Process)
    monkeypatch.setattr(worker.os, "killpg", lambda pid, sign: None)
    if ending == "full disk":
        monkeypatch.setattr(worker.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024**3))
    monkeypatch.setattr(worker.time, "sleep", idle)
    with pytest.raises(Idle):
        worker.serve(store)
    record = store.listing(owner)["jobs"][0]
    assert (record["state"], record["stage"]) == outcome
    assert record["summary"] == ({"files": ["report"]} if kept else {})


def test_owner_can_stop_and_delete_a_running_project(tmp_path):
    """Deleting a running project asks the worker to stop it; nobody else can, and nothing is removed behind the worker's back."""
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    _, other_token = store.account({"name": "visitor", "password": "a different long password"}, "local", True)
    other = store.member(other_token)["id"]
    data = b"\xff\xd8\xff photo"
    job = store.create(owner, {"mode": "inspect", "files": [{"name": "a.jpg", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]})["id"]
    store.chunk(owner, job, 0, 0, data)
    store.submit(owner, job)
    with store.db(True) as db:
        db.execute("UPDATE jobs SET state='running' WHERE id=?", (job,))

    with pytest.raises(Problem):
        store.remove(other, job)
    assert not store.stop_requested(job)

    assert store.remove(owner, job) == {"stopping": True}
    assert store.stop_requested(job)
    assert [j["id"] for j in store.listing(owner)["jobs"]] == [job]        # still the worker's until it has stopped
    assert (store.jobs / job / "photos").exists()

    store.discard(job)                                                     # what the worker does once the work has ended
    assert store.listing(owner)["jobs"] == [] and not (store.jobs / job).exists()


def test_deleting_a_finished_project_is_immediate(tmp_path):
    store = Store(tmp_path)
    _, token = store.account({"name": "pilot", "password": "another long password"}, "local", True)
    owner = store.member(token)["id"]
    data = b"\xff\xd8\xff photo"
    job = store.create(owner, {"mode": "inspect", "files": [{"name": "a.jpg", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]})["id"]
    assert store.remove(owner, job) == {}
    assert store.listing(owner)["jobs"] == [] and not (store.jobs / job).exists()
