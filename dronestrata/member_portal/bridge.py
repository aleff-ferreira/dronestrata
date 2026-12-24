# SPDX-License-Identifier: AGPL-3.0-or-later
"""Outbound, authenticated connection. The command list is the full remote API."""
import json
import logging
import os
import re
import struct
import time
from urllib.parse import urlsplit

from .store import ARTIFACTS, PART, VIEWS, Problem, Store, digest, require, scene_enabled


def pack(meta, body=b""):
    header = json.dumps(meta, separators=(",", ":")).encode()
    return struct.pack(">I", len(header)) + header + body


def unpack(frame):
    require(isinstance(frame, bytes) and 4 < len(frame) <= PART + 16388, 400, "frame")
    size, = struct.unpack(">I", frame[:4])
    require(0 < size <= 16384 and size <= len(frame)-4, 400, "frame")
    return json.loads(frame[4:4+size]), frame[4+size:]


def modes():
    """The kinds of project this workstation accepts, so the page offers only what will be honoured."""
    return ["map", "inspect"] + (["scene"] if scene_enabled() else [])


def dispatch(store, req, body):
    method, path = req["method"], req["path"]
    token = req.get("token", "")
    if path in ("register", "login") and method == "POST":
        data = payload(body)
        name, new_token = store.account(data, req["peer"], register=path == "register")
        return {"session": new_token}, {"name": name, "modes": modes()}
    owner = store.member(token)
    if path == "session" and method == "GET":
        return {}, {"name": owner["name"], "modes": modes()}
    if path == "logout" and method == "POST":
        with store.db(True) as db:
            db.execute("DELETE FROM sessions WHERE token=?", (digest(token),))
        return {"logout": True}, {}
    if path == "jobs":
        if method == "POST":
            return {}, store.create(owner["id"], payload(body))
        if method == "GET":
            return {}, store.listing(owner["id"])
    match = re.fullmatch(r"jobs/([a-f0-9]{32})(?:/(submit|photos|photos/(\d{1,3})/(\d{1,9})|"
                         r"files/(report|ortho|dsm|(?:ply|tour)[2-4]?|receipt)|views/([a-z0-9]{1,12})/(\d{1,6})))?", path)
    require(match, 404, "missing")
    job, op, slot, offset, kind, view, generation = match.groups()
    if not op and method == "DELETE":
        return {}, store.remove(owner["id"], job)
    if op == "submit" and method == "POST":
        return {}, store.submit(owner["id"], job)
    if op == "photos" and method == "GET":
        with store.db() as db:
            row = store.owned(db, job, owner["id"])
            require(row["state"] == "uploading", 409, "job_state")
            files = []
            for photo in db.execute("SELECT slot,name,size,sha256 FROM photos WHERE job=? ORDER BY slot", (job,)):
                p = store.jobs / job / "photos" / photo["name"]
                size = p.stat().st_size if p.exists() else 0
                # A killed write can end partway through a chunk. Replaying that chunk verifies its prefix.
                received = size if size == photo["size"] else size - size % PART
                files.append({**dict(photo), "received": received})
        return {}, {"files": files}
    if slot is not None and method == "PUT":
        return {}, store.chunk(owner["id"], job, int(slot), int(offset), body)
    if (kind or view) and method == "GET":
        if view:
            require(view in VIEWS, 404, "missing")
            path = store.view(owner["id"], job, view, int(generation))
            meta = {"size": path.stat().st_size, "filename": view, "mime": VIEWS[view], "inline": True}
        else:
            path = store.artifact(owner["id"], job, kind)
            meta = {"size": path.stat().st_size, "filename": ARTIFACTS[kind][0], "mime": ARTIFACTS[kind][1]}
        total = meta["size"]
        start = req.get("start")
        if start is None:
            return meta, b""
        require(type(start) is int and 0 <= start < total, 416, "range")
        with path.open("rb") as f:
            f.seek(start)
            return meta, f.read(min(PART, total-start))
    raise Problem(405, "method")


def payload(body):
    require(len(body) <= 65536, 413, "body")
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise Problem(400, "body") from None
    require(isinstance(data, dict), 400, "body")
    return data


def connect(store, url, key):
    from websockets.sync.client import connect as websocket
    target = urlsplit(url)
    if not (target.scheme == "wss" or (target.scheme == "ws" and target.hostname in ("localhost", "127.0.0.1"))):
        raise ValueError("The connector requires TLS outside localhost")
    while True:
        try:
            with websocket(url, additional_headers={"Authorization": "Bearer " + key},
                           max_size=PART+16388, compression=None, proxy=None,
                           ping_interval=25, ping_timeout=25, open_timeout=15) as ws:
                logging.info("Connected to the DroneStrata relay")
                for frame in ws:
                    request, body = unpack(frame)
                    try:
                        headers, result = dispatch(store, request, body)
                        result = result if isinstance(result, bytes) else json.dumps(result).encode()
                        reply = {"status": 200, **headers}
                    except Problem as exc:
                        reply, result = {"status": exc.status}, json.dumps({"error": exc.code}).encode()
                    except Exception:
                        logging.exception("Unable to finish product request")
                        reply, result = {"status": 500}, b'{"error":"internal"}'
                    ws.send(pack({**reply, "id": request["id"]}, result))
        except Exception as exc:
            logging.warning("Connection closed (%s), reconnecting", type(exc).__name__)
        time.sleep(3)


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO)
    connect(Store(os.environ["DRONESTRATA_PORTAL_ROOT"]), os.environ["DRONESTRATA_BRIDGE_URL"],
            os.environ["DRONESTRATA_BRIDGE_KEY"])
