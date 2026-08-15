# Drone Mission Gen

Clean-room, map-first DJI Fly KMZ mission planner for DJI Mini 5 Pro workflows:
mapping, photogrammetry, POI/orbit scans, corridor mapping, oblique scans, and
repeatable site monitoring.

This project does not scrape, deobfuscate, copy, clone, or depend on WaypointMap
proprietary code, private APIs, branding, UI assets, or paid features. It uses
independently written code, public DJI WPML/KMZ documentation, and operator-owned
DJI Fly placeholder KMZ samples.

Official DJI WPML references:

- DJI WPML overview: https://developer.dji.com/doc/cloud-api-tutorial/en/api-reference/dji-wpml/overview.html
- `template.kml`: https://developer.dji.com/doc/cloud-api-tutorial/en/api-reference/dji-wpml/template-kml.html
- `waylines.wpml`: https://developer.dji.com/doc/cloud-api-tutorial/en/api-reference/dji-wpml/waylines-wpml.html
- common elements: https://developer.dji.com/doc/cloud-api-tutorial/en/api-reference/dji-wpml/common-element.html
- DJI source mirror used for field-list review: https://github.com/dji-sdk/Cloud-API-Doc/tree/master/docs/en/60.api-reference/00.dji-wpml

## Safety Statement

This tool assists mission planning only. The pilot remains responsible for legal
compliance, airspace authorization, visual line of sight, obstacle avoidance,
weather, battery margin, aircraft condition, and final go/no-go decisions.

The software never commands the drone directly, never bypasses DJI Fly, and never
performs automatic controller file replacement unless installer mode is explicitly
selected with `--confirm`.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[test]"
```

The core library uses only the Python standard library at runtime.

Frontend:

```bash
cd frontend
npm install
npm run build
```

## Clean-Room Profile Workflow

The included Mini 5 Pro candidate records anonymized observations from
operator-owned DJI Fly files, but it carries no private sample fingerprints and
is not pre-verified for export. To verify it for a specific
aircraft/controller combination, create DJI Fly placeholder missions, copy the
`.kmz` files into `samples/`, then run:

```bash
drone-plan analyze samples/*.kmz --out samples/mini5_field_report.json
drone-plan derive-profile samples/*.kmz --out profiles/mini5_candidate.json
```

Review the profile, add camera parameters and controller limits with provenance,
and set `verified=true` only after the sample report supports it. Keep waypoint
camera actions disabled until validated on the Mini 5 Pro.

The built-in Mini 5 Pro total-route ceiling is 18 km: a 10% planning margin from
DJI's 20 km FCC maximum transmission specification. This manufacturer maximum
assumes unobstructed, interference-free conditions and is not a link guarantee.
Operators may configure a lower limit; battery/RTH, VLOS, terrain, interference,
airspace, and regulatory constraints remain independent and authoritative. See
the [safety model](docs/safety_model.md) for the recorded policy semantics.

## Commands

```bash
drone-plan validate --mission mission.json --profile profiles/mini5_candidate.json
drone-plan simulate --mission mission.json --profile profiles/mini5_candidate.json --out out
drone-plan export --mission mission.json --profile profiles/mini5_candidate.json --out out --split
cd .. && ./start.sh
```

Simulation writes mission and validation summaries without a flyable KMZ. Export
writes a deterministic KMZ, mission JSON, validation JSON, dangerous-assumptions
report, manifest, checksum, and backup instructions only after blocking
validation passes.

## Local UI

```bash
cd .. && ./start.sh
```

Open `http://127.0.0.1:8877`. The planner is embedded in the paired dronestrata operator workflow:
top mission actions, left drawing palette, full-screen map, right guided wizard,
bottom mission summary/table/validation/profile drawer, and a persistent
validation badge.

It supports pan/zoom, geolocation, coordinate search, optional online geocoding,
basemap switching, offline tile URL support, polygon/line/POI/orbit drawing,
draggable vertices, undo/redo, mission fit, mapping-grid preview, waypoint
numbering, segment visualization, POI markers, altitude/speed/gimbal labels,
battery segments, map-visible validation colors, autosave, local project JSON,
GeoJSON/KML import, simulation export, placeholder KMZ inspection, and flyable
export only after critical gates pass.

Online basemap and optional geocoder requests go to their tile/search providers.
Mission files are not uploaded by default; the browser talks only to the local
backend for validation/export/profile/placeholder inspection.

## Mission Types

- manual waypoint path
- polygon grid mapping
- crosshatch grid mapping
- POI orbit
- corridor/linear mapping
- oblique scan
- repeatable monitoring route

Photogrammetry outputs include GSD, image footprint, line spacing, trigger or
waypoint spacing, estimated image count, estimated flight time, and battery
segmentation. DJI Fly may ignore some waypoint camera actions; use manual
interval shooting unless validated.

## Documentation

- [Architecture](docs/architecture.md)
- [Safety model](docs/safety_model.md)
- [Supported and unsupported features](docs/supported_features.md)
- [Sample workflow](docs/sample_workflow.md)
- [Validation checklist](docs/validation_checklist.md)
- [Field-test protocol](docs/field_test_protocol.md)
- [WPML field status](docs/format_field_report.md)
- [Acceptance criteria](docs/acceptance_criteria.md)
- [Privacy](docs/privacy.md)
- [UI screenshot](docs/ui_screenshots.md)
