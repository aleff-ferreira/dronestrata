# Profiles

This directory contains an evidence-derived Mini 5 Pro candidate profile with
anonymized provenance and no private sample fingerprints. It is not field-tested
or pre-verified for export and must be verified against the operator's aircraft,
controller, firmware, and DJI Fly version.

Flyable export requires a JSON profile derived from user-supplied DJI Fly-created
placeholder KMZ files from the same aircraft/controller combination:

```bash
drone-plan analyze samples/mini5_placeholder_*.kmz --out samples/mini5_field_report.json
drone-plan derive-profile samples/mini5_placeholder_*.kmz --out profiles/mini5_candidate.json
```

Then review `profiles/mini5_candidate.json`, add camera parameters with provenance,
confirm speed/waypoint/action limits, and only set `verified=true` after the field
report matches the controller/drone. Keep operator notes current when firmware,
DJI Fly, or controller storage changes.
