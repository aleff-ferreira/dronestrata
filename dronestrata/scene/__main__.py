# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run scene stages by hand: ``python -m dronestrata.scene solve PHOTOS WORK``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _manifest(folder: Path) -> list[dict]:
    names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    return [{"slot": i, "name": n, "sha256": None} for i, n in enumerate(names)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dronestrata.scene", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="normalize photos and solve cameras in a local frame")
    solve.add_argument("photos", type=Path)
    solve.add_argument("work", type=Path)
    solve.add_argument("--cpu", action="store_true", help="extract and match on the CPU")
    solve.add_argument("--long-edge", type=int, default=3200)
    fit = commands.add_parser("fit", help="train and package a walkable scene from a solved work folder")
    fit.add_argument("work", type=Path)
    fit.add_argument("--quality", choices=("draft", "standard", "fine"), default="standard")
    fit.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="override one trainer setting")
    args = parser.parse_args(argv)

    from .pipeline import build_scene, solve_capture
    from .posegraph import load_solve

    started = time.monotonic()
    last = {"stage": None, "at": 0.0}

    def progress(stage, done, total):
        now = time.monotonic()
        if stage == last["stage"] and now - last["at"] < 2.0 and done != total:
            return
        last.update(stage=stage, at=now)
        print(json.dumps({"stage": stage, "done": done, "total": total, "t": round(now - started, 1)}), flush=True)

    if args.command == "solve":
        args.work.mkdir(parents=True, exist_ok=False)
        _, record = solve_capture(args.photos, _manifest(args.photos), args.work, progress,
                                  long_edge=args.long_edge, gpu=not args.cpu)
        print(json.dumps(record, indent=1))
        return 0
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value)
    manifest = build_scene(load_solve(args.work), args.work, quality=args.quality, progress=progress,
                           overrides=overrides)
    print(json.dumps({k: manifest[k] for k in ("count", "photos", "quality", "web_pack_agreement_db", "tour",
                                               "seconds")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
