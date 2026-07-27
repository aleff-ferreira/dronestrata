# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import write_inspection_report
from .kmz import export_mission_bundle, install_over_placeholder
from .mission_io import load_mission
from .profile import derive_candidate_profile, load_profile
from .validation import split_by_waypoint_limit, validate_mission


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def cmd_analyze(args: argparse.Namespace) -> int:
    report = write_inspection_report(args.samples, args.out)
    _print_json({"report": args.out, "sample_count": len(report["inspections"])})
    return 0


def cmd_derive_profile(args: argparse.Namespace) -> int:
    profile = derive_candidate_profile(args.samples, args.out)
    _print_json({"profile": args.out, "verified": profile.verified, "sample_hashes": profile.verified_sample_hashes})
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    profile = load_profile(args.profile)
    mission = load_mission(args.mission, args.profile)
    report = validate_mission(mission, profile, require_exportable_profile=not args.simulation)
    _print_json(report.to_json())
    return 0 if report.ok or args.simulation else 2


def cmd_export(args: argparse.Namespace) -> int:
    profile = load_profile(args.profile)
    mission = load_mission(args.mission, args.profile)
    missions = split_by_waypoint_limit(mission, profile) if args.split else [mission]
    outputs = []
    for item in missions:
        outputs.append(export_mission_bundle(item, profile, args.out, simulation_only=False))
    _print_json({"outputs": outputs})
    has_errors = any(output.get("errors") for output in outputs)
    return 2 if has_errors else 0


def cmd_simulate(args: argparse.Namespace) -> int:
    profile = load_profile(args.profile)
    mission = load_mission(args.mission, args.profile)
    outputs = [export_mission_bundle(mission, profile, args.out, simulation_only=True)]
    _print_json({"outputs": outputs})
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    result = install_over_placeholder(args.generated, args.placeholder, confirm=args.confirm)
    _print_json(result)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import serve

    serve(profile_path=args.profile, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drone-plan",
        description="Clean-room local DJI Fly KMZ waypoint mission planner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Inspect user-supplied DJI Fly-created KMZ samples.")
    analyze.add_argument("samples", nargs="+")
    analyze.add_argument("--out", required=True)
    analyze.set_defaults(func=cmd_analyze)

    derive = sub.add_parser("derive-profile", help="Create an unverified candidate profile from DJI Fly samples.")
    derive.add_argument("samples", nargs="+")
    derive.add_argument("--out", required=True)
    derive.set_defaults(func=cmd_derive_profile)

    validate = sub.add_parser("validate", help="Validate a mission JSON against a profile.")
    validate.add_argument("--mission", required=True)
    validate.add_argument("--profile", required=True)
    validate.add_argument("--simulation", action="store_true", help="Do not require verified flyable profile.")
    validate.set_defaults(func=cmd_validate)

    export = sub.add_parser("export", help="Export flyable KMZ bundle after blocking validation.")
    export.add_argument("--mission", required=True)
    export.add_argument("--profile", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--split", action="store_true", help="Split over-limit missions into numbered sub-missions.")
    export.set_defaults(func=cmd_export)

    simulate = sub.add_parser("simulate", help="Export audit summaries without producing flyable files.")
    simulate.add_argument("--mission", required=True)
    simulate.add_argument("--profile", required=True)
    simulate.add_argument("--out", required=True)
    simulate.set_defaults(func=cmd_simulate)

    install = sub.add_parser("install", help="Installer mode: replace a DJI Fly placeholder only after confirmation.")
    install.add_argument("--generated", required=True)
    install.add_argument("--placeholder", required=True)
    install.add_argument("--confirm", action="store_true", help="Required after reviewing hashes/backups and matching filename.")
    install.set_defaults(func=cmd_install)

    serve = sub.add_parser("serve", help="Show the migration path to the paired dronestrata UI.")
    serve.add_argument("--profile", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
