# SPDX-License-Identifier: AGPL-3.0-or-later
"""Private accounts, ordered uploads and the workstation's durable photo queue."""
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import time
import unicodedata
import uuid
from contextlib import contextmanager
from pathlib import Path

PART = 2 * 1024**2
MAX_FILE = 32 * 1024**2
MAX_BYTES = 4 * 1024**3
MAX_FILES = 256
DAY = 86400
RETENTION = 7 * DAY
ACTIVE = "('uploading','queued','running')"
ARTIFACTS = {"report": ("inspection.json", "application/json"),
             "ortho": ("Orthomosaic.tif", "image/tiff"), "dsm": ("DSM.tif", "image/tiff"),
             "ply": ("scene.ply", "application/octet-stream"), "tour": ("tour.mp4", "video/mp4"),
             # A capture that came apart gives up to three more spaces, each with its own two files.
             **{f"ply{n}": (f"scene-{n}.ply", "application/octet-stream") for n in (2, 3, 4)},
             **{f"tour{n}": (f"tour-{n}.mp4", "video/mp4") for n in (2, 3, 4)},
             "receipt": ("receipt.json", "application/json")}
TERMINAL = ("done", "review", "failed")
STOP = ".stop"       # marker in a job's folder: its owner asked to stop and delete it
# What a member's own page may display while a job runs and afterwards. Each kind is one
# fixed file name under the job's private views folder; nothing else is ever served from it.
VIEWS = {"thumbs": "application/octet-stream", "links": "application/json", "cameras": "application/json", "points": "application/octet-stream",
         "frame": "image/jpeg", "splats": "application/octet-stream", "scene": "application/json",
         "pack": "application/octet-stream", "shading1": "application/octet-stream",
         "shading2": "application/octet-stream", "poster": "image/jpeg", "movie": "video/mp4",
         "ortho": "image/jpeg", "support": "image/png", "evidence": "application/json",
         "coverage": "image/png", "ground": "application/json", "cover": "image/jpeg", "relief": "application/octet-stream", "detail": "application/octet-stream",
         **{f"held{i}": "image/jpeg" for i in range(6)}}
# The further spaces of a capture that came apart: the same views again, as p2pack, p3pack and so on.
VIEWS.update({f"p{n}{kind}": VIEWS[kind] for n in (2, 3, 4)
              for kind in ("cameras", "points", "scene", "pack", "shading1", "shading2", "poster", "movie", "evidence",
                           *(f"held{i}" for i in range(6)))})


def save_report(root, report, mode, state, stage, summary):
    """Write a job's report into its folder, whole or not at all: its owner may be reading the one before."""
    report["processing"] = {"mode": mode, "state": state, "stage": stage, "checks": summary.get("checks", [])}
    target = root / ARTIFACTS["report"][0]
    part = target.with_name(f".{target.name}.part")
    part.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    part.replace(target)


def scene_enabled():
    """Scene jobs stay off until the workstation operator turns them on."""
    return os.environ.get("DRONESTRATA_SCENE") == "1"


class Problem(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def require(condition, status, code):
    if not condition:
        raise Problem(status, code)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def derive(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64*1024**2)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.jobs = self.root / "jobs"
        self.jobs.mkdir(parents=True, mode=0o700, exist_ok=True)
        with self.db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS members(
                  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, verifier BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, member INTEGER NOT NULL, expires INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS attempts(bucket TEXT PRIMARY KEY, count INTEGER, since INTEGER);
                CREATE TABLE IF NOT EXISTS jobs(
                  id TEXT PRIMARY KEY, member INTEGER NOT NULL, mode TEXT NOT NULL, state TEXT NOT NULL,
                  stage TEXT NOT NULL, created INTEGER NOT NULL, updated INTEGER NOT NULL, bytes INTEGER NOT NULL,
                  count INTEGER NOT NULL, name TEXT NOT NULL, summary TEXT NOT NULL DEFAULT '{}');
                CREATE INDEX IF NOT EXISTS owner_jobs ON jobs(member, created);
                CREATE TABLE IF NOT EXISTS photos(job TEXT, slot INTEGER, name TEXT, size INTEGER,
                  PRIMARY KEY(job, slot), FOREIGN KEY(job) REFERENCES jobs(id) ON DELETE CASCADE);
            """)
            db.execute("BEGIN IMMEDIATE")
            if "sha256" not in {r["name"] for r in db.execute("PRAGMA table_info(photos)")}:
                db.execute("ALTER TABLE photos ADD COLUMN sha256 TEXT")
            if "progress" not in {r["name"] for r in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN progress TEXT NOT NULL DEFAULT '{}'")

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.root / "portal.sqlite3", timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def account(self, data, origin_key, register=False):
        name, password = data.get("name"), data.get("password")
        require(isinstance(name, str) and isinstance(password, str), 400, "credentials")
        name = name.strip().lower()
        require(re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,47}", name), 400, "username")
        require(1 <= len(password) <= 128, 400, "password")
        if register:
            require(len(password) >= 12, 400, "password")
        now = int(time.time())
        with self.db(True) as db:
            # Commit each attempt before verifying a password, including failed logins.
            bucket = ("join-" if register else "login-") + origin_key
            row = db.execute("SELECT * FROM attempts WHERE bucket=?", (bucket,)).fetchone()
            count = row["count"] if row and row["since"] > now - 900 else 0
            require(count < (8 if register else 30), 429, "rate")
            db.execute("INSERT OR REPLACE INTO attempts VALUES(?,?,?)",
                       (bucket, count+1, row["since"] if count else now))
        with self.db() as db:
            if register:
                salt = secrets.token_bytes(16)
                try:
                    member = db.execute("INSERT INTO members(name,salt,verifier) VALUES(?,?,?)",
                                        (name, salt, derive(password, salt))).lastrowid
                except sqlite3.IntegrityError:
                    raise Problem(409, "name_taken") from None
            else:
                row = db.execute("SELECT * FROM members WHERE name=?", (name,)).fetchone()
                candidate = derive(password, row["salt"] if row else bytes(16))
                require(row is not None and hmac.compare_digest(candidate, row["verifier"]), 401, "bad_login")
                member = row["id"]
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), member, now + 7*DAY))
        return name, token

    def member(self, token):
        require(isinstance(token, str) and 30 <= len(token) <= 80, 401, "sign_in")
        with self.db() as db:
            row = db.execute("SELECT m.id,m.name FROM members m JOIN sessions s ON s.member=m.id "
                             "WHERE s.token=? AND s.expires>?", (digest(token), int(time.time()))).fetchone()
        require(row, 401, "sign_in")
        return row

    @staticmethod
    def owned(db, job, owner):
        row = db.execute("SELECT * FROM jobs WHERE id=? AND member=?", (job, owner)).fetchone()
        require(row, 404, "missing")
        age = time.time() - row["updated"]
        require(not (row["state"] in TERMINAL and age >= RETENTION or
                     row["state"] == "uploading" and age >= DAY), 404, "missing")
        return row

    def create(self, owner, data):
        mode, files = data.get("mode"), data.get("files")
        require(mode in ("inspect", "map") or (mode == "scene" and scene_enabled()), 400, "mode")
        require(isinstance(files, list) and (1 if mode == "inspect" else 3) <= len(files) <= MAX_FILES, 400, "count")
        title = data.get("name", "")
        require(isinstance(title, str) and len(title) <= 80, 400, "title")
        names, manifest, total = set(), [], 0
        job, now = uuid.uuid4().hex, int(time.time())
        for idx, item in enumerate(files):
            require(isinstance(item, dict) and isinstance(item.get("name"), str), 400, "filename")
            name = unicodedata.normalize("NFC", item["name"])
            require(re.fullmatch(r"[\w -][\w .-]{0,110}\.jpe?g", name, re.I) and
                    name.casefold() not in names, 400, "filename")
            size = item.get("size")
            require(type(size) is int and 0 < size <= MAX_FILE, 413, "file_size")
            checksum = item.get("sha256")
            require(isinstance(checksum, str) and re.fullmatch(r"[a-f0-9]{64}", checksum), 400, "checksum")
            names.add(name.casefold())
            total += size
            manifest.append((job, idx, name, size, checksum))
        require(total <= MAX_BYTES, 413, "job_size")
        with self.db(True) as db:
            active = db.execute(f"SELECT member FROM jobs WHERE state IN {ACTIVE}").fetchall()
            require(all(r["member"] != owner for r in active), 409, "active_job")
            require(len(active) < 8, 429, "queue_full")
            retained = db.execute("SELECT count(*) FROM jobs WHERE member=?", (owner,)).fetchone()[0]
            require(retained < 12, 429, "history_full")
            require(shutil.disk_usage(self.root).free >= 12*1024**3 + total * 10, 507, "disk")
            db.execute("INSERT INTO jobs(id,member,mode,state,stage,created,updated,bytes,count,name) "
                       "VALUES(?,?,?,'uploading','uploading',?,?,?,?,?)",
                       (job, owner, mode, now, now, total, len(files), title.strip() or manifest[0][2]))
            db.executemany("INSERT INTO photos(job,slot,name,size,sha256) VALUES(?,?,?,?,?)", manifest)
            (self.jobs / job / "photos").mkdir(parents=True, mode=0o700)
        return {"id": job}

    def chunk(self, owner, job, slot, offset, body):
        require(0 < len(body) <= PART, 413, "chunk")
        with self.db(True) as db:
            row = self.owned(db, job, owner)
            require(row["state"] == "uploading", 409, "job_state")
            photo = db.execute("SELECT name,size FROM photos WHERE job=? AND slot=?", (job, slot)).fetchone()
            require(photo, 404, "missing")
            require(0 <= offset < photo["size"] and len(body) == min(PART, photo["size"] - offset)
                    and offset % PART == 0, 409, "offset")
            if offset == 0:
                require(body.startswith(b"\xff\xd8\xff"), 415, "jpeg")
            path = self.jobs / job / "photos" / photo["name"]
            current = path.stat().st_size if path.exists() else 0
            require(offset <= current, 409, "offset")
            with path.open("r+b" if path.exists() else "w+b") as f:
                f.seek(offset)
                previous = f.read(len(body))
                require(body.startswith(previous), 409, "different_chunk")
                if len(previous) < len(body):
                    f.write(body[len(previous):])
            db.execute("UPDATE jobs SET updated=? WHERE id=?", (int(time.time()), job))
        return {"received": offset + len(body)}

    def submit(self, owner, job):
        with self.db(True) as db:
            row = self.owned(db, job, owner)
            if row["state"] != "uploading":
                return {"state": row["state"]}
            photos = self.jobs / job / "photos"
            for f in db.execute("SELECT name,size FROM photos WHERE job=?", (job,)):
                p = photos / f["name"]
                require(p.is_file() and p.stat().st_size == f["size"], 409, "incomplete")
            db.execute("UPDATE jobs SET state='queued',stage='queued',updated=? WHERE id=?", (int(time.time()), job))
        return {"state": "queued"}

    def listing(self, owner):
        now = int(time.time())
        with self.db() as db:
            rows = db.execute("SELECT id,name,mode,state,stage,created,updated,count,bytes,summary,progress "
                              "FROM jobs WHERE member=? AND (state IN ('queued','running') OR "
                              "(state='uploading' AND updated>?) OR (state IN ('done','failed','review') AND updated>?)) "
                              "ORDER BY created DESC,id DESC", (owner,now-DAY,now-RETENTION)).fetchall()
        return {"jobs": [{**dict(row), "summary": json.loads(row["summary"]),
                          "progress": json.loads(row["progress"])} for row in rows]}

    def remove(self, owner, job):
        """Delete a member's project. A running one is stopped first, by the worker that owns its files."""
        with self.db(True) as db:
            row = self.owned(db, job, owner)
            if row["state"] == "running":
                (self.jobs / job / STOP).touch(mode=0o600)
                return {"stopping": True}
            db.execute("DELETE FROM jobs WHERE id=?", (job,))
        shutil.rmtree(self.jobs / job, ignore_errors=True)
        return {}

    def stop_requested(self, job):
        return (self.jobs / job / STOP).exists()

    def discard(self, job):
        """Worker side: remove a project whose owner asked to stop it."""
        with self.db(True) as db:
            db.execute("DELETE FROM jobs WHERE id=?", (job,))
        shutil.rmtree(self.jobs / job, ignore_errors=True)

    def expire(self):
        now = int(time.time())
        with self.db(True) as db:
            db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            db.execute("DELETE FROM attempts WHERE since<?", (now - DAY,))
            rows = db.execute("SELECT id FROM jobs WHERE (state='uploading' AND updated<?) OR "
                              "(state IN ('done','failed','review') AND updated<?)", (now-DAY, now-RETENTION)).fetchall()
            db.executemany("DELETE FROM jobs WHERE id=?", [(r["id"],) for r in rows])
            # Remove any orphan from a process interruption between mkdir/unlink and a DB commit.
            keep = {r[0] for r in db.execute("SELECT id FROM jobs")}
            for p in self.jobs.iterdir():
                if re.fullmatch(r"[0-9a-f]{32}", p.name) and p.name not in keep:
                    shutil.rmtree(p, ignore_errors=True)

    def artifact(self, owner, job, kind):
        with self.db() as db:
            row = self.owned(db, job, owner)
        require(row["state"] in TERMINAL and kind in ARTIFACTS, 404, "missing")
        require(kind in json.loads(row["summary"]).get("files", []), 404, "missing")
        path = self.jobs / job / ARTIFACTS[kind][0]
        require(path.is_file(), 404, "missing")
        return path

    def keep(self, job, summary, stage):
        """Save a result that is complete while its job still works on something more.

        However the job ends from here on, ``cut_short`` finds the result and gives it to its owner.
        """
        with self.db(True) as db:
            db.execute("UPDATE jobs SET summary=?,updated=? WHERE id=?",
                       (json.dumps({**summary, "ready": stage}), int(time.time()), job))

    def cut_short(self, job, stage):
        """End a job that stopped without saying how it ended: finished if a result was kept, failed otherwise."""
        with self.db(True) as db:
            row = db.execute("SELECT summary FROM jobs WHERE id=? AND state='running'", (job,)).fetchone()
            if row:
                summary = json.loads(row["summary"])
                ready = summary.pop("ready", None)
                db.execute("UPDATE jobs SET state=?,stage=?,summary=?,updated=? WHERE id=?",
                           ("done" if ready else "failed", ready or stage, json.dumps(summary), int(time.time()), job))

    def note(self, job, stage=None, done=None, total=None, views=None):
        """Record how far a running job is. ``seq`` rises on every note and ``beat`` is its time."""
        now = int(time.time())
        with self.db(True) as db:
            row = db.execute("SELECT progress FROM jobs WHERE id=? AND state='running'", (job,)).fetchone()
            if not row:
                return
            progress = json.loads(row["progress"])
            progress["seq"] = progress.get("seq", 0) + 1
            progress["beat"] = now
            if stage is not None:
                progress.update(stage=stage, done=done, total=total)
            if views:
                progress["views"] = {**progress.get("views", {}), **views}
            db.execute("UPDATE jobs SET progress=?,updated=? WHERE id=?", (json.dumps(progress), now, job))

    def publish(self, job, kind, source):
        """Make one private view of a job available: ``source`` is bytes or a finished file.

        Each call writes a new numbered generation and keeps the previous one, so a
        reader that is halfway through a file never sees it change.
        """
        require(kind in VIEWS, 500, "view")
        folder = self.jobs / job / "views"
        folder.mkdir(mode=0o700, exist_ok=True)
        with self.db() as db:
            row = db.execute("SELECT progress FROM jobs WHERE id=?", (job,)).fetchone()
        generation = json.loads(row["progress"]).get("views", {}).get(kind, 0) + 1 if row else 1
        temporary = folder / f".{kind}.{generation}.part"
        if isinstance(source, bytes):
            temporary.write_bytes(source)
        else:
            temporary.unlink(missing_ok=True)
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
        temporary.replace(folder / f"{kind}.{generation}")
        (folder / f"{kind}.{generation - 2}").unlink(missing_ok=True)
        with self.db(True) as db:
            row = db.execute("SELECT progress FROM jobs WHERE id=?", (job,)).fetchone()
            if row:
                progress = json.loads(row["progress"])
                progress["views"] = {**progress.get("views", {}), kind: generation}
                progress["seq"] = progress.get("seq", 0) + 1
                db.execute("UPDATE jobs SET progress=? WHERE id=?", (json.dumps(progress), job))
        return generation

    def view(self, owner, job, kind, generation):
        """The file behind one view generation, for its owner only."""
        with self.db() as db:
            row = self.owned(db, job, owner)
        require(kind in VIEWS and type(generation) is int and generation > 0, 404, "missing")
        require(json.loads(row["progress"]).get("views", {}).get(kind, 0) >= generation, 404, "missing")
        path = self.jobs / job / "views" / f"{kind}.{generation}"
        require(path.is_file(), 404, "missing")
        return path
