# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

WPML_NS = "http://www.dji.com/wpmz/1.0.2"
OBSERVED_WPML_NS = "http://www.uav.com/wpmz/1.0.2"
KML_NS = "http://www.opengis.net/kml/2.2"
NS = {"wpml": WPML_NS, "kml": KML_NS}
WPML_NAMESPACES = {WPML_NS, OBSERVED_WPML_NS}

# DJI-published WPML fields from public Cloud API documentation. These are not
# proof of DJI Fly consumer-drone support; sample profiles must confirm support.
OFFICIAL_WPML_FIELDS = {
    "author",
    "createTime",
    "updateTime",
    "missionConfig",
    "flyToWaylineMode",
    "finishAction",
    "exitOnRCLost",
    "executeRCLostAction",
    "takeOffSecurityHeight",
    "takeOffRefPoint",
    "takeOffRefPointAGLHeight",
    "globalTransitionalSpeed",
    "globalRTHHeight",
    "droneInfo",
    "droneEnumValue",
    "droneSubEnumValue",
    "payloadInfo",
    "payloadEnumValue",
    "payloadPositionIndex",
    "templateType",
    "templateId",
    "waylineId",
    "waylineCoordinateSysParam",
    "coordinateMode",
    "heightMode",
    "executeHeightMode",
    "globalShootHeight",
    "positioningType",
    "surfaceFollowModeEnable",
    "surfaceRelativeHeight",
    "autoFlightSpeed",
    "gimbalPitchMode",
    "gimbalPitchAngle",
    "globalWaypointHeadingParam",
    "waypointHeadingParam",
    "waypointHeadingMode",
    "waypointHeadingAngle",
    "waypointPoiPoint",
    "waypointHeadingPathMode",
    "globalWaypointTurnMode",
    "globalUseStraightLine",
    "waypointTurnParam",
    "waypointTurnMode",
    "waypointTurnDampingDist",
    "useStraightLine",
    "index",
    "ellipsoidHeight",
    "height",
    "executeHeight",
    "useGlobalHeight",
    "useGlobalSpeed",
    "waypointSpeed",
    "useGlobalHeadingParam",
    "useGlobalTurnParam",
    "isRisky",
    "actionGroup",
    "startActionGroup",
    "actionGroupId",
    "actionGroupStartIndex",
    "actionGroupEndIndex",
    "actionGroupMode",
    "actionTrigger",
    "actionTriggerType",
    "actionTriggerParam",
    "action",
    "actionId",
    "actionActuatorFunc",
    "actionActuatorFuncParam",
    "fileSuffix",
    "payloadLensIndex",
    "useGlobalPayloadLensIndex",
    "gimbalRotateMode",
    "gimbalPitchRotateEnable",
    "gimbalPitchRotateAngle",
    "gimbalRollRotateEnable",
    "gimbalRollRotateAngle",
    "gimbalYawRotateEnable",
    "gimbalYawRotateAngle",
    "gimbalRotateTimeEnable",
    "gimbalRotateTime",
    "rotateYawAircraftHeading",
    "aircraftHeading",
    "hoverTime",
    "shootType",
    "direction",
    "margin",
    "overlap",
    "singleLineEnable",
    "cuttingDistance",
    "boundaryOptimEnable",
    "leftExtend",
    "rightExtend",
    "includeCenterEnable",
    "stripUseTemplateAltitude",
    "imageFormat",
}

UNSAFE_WITHOUT_SAMPLE = {
    "droneEnumValue",
    "droneSubEnumValue",
    "payloadEnumValue",
    "payloadLensIndex",
    "actionActuatorFunc",
    "executeHeightMode",
    "heightMode",
    "surfaceFollowModeEnable",
}


@dataclass
class KmzInspection:
    path: str
    sha256: str
    entries: list[str]
    has_template: bool
    has_waylines: bool
    wpml_fields: dict[str, int]
    kml_fields: dict[str, int]
    values: dict[str, list[str]]
    classification: dict[str, str]

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "entries": self.entries,
            "has_template": self.has_template,
            "has_waylines": self.has_waylines,
            "wpml_fields": self.wpml_fields,
            "kml_fields": self.kml_fields,
            "values": self.values,
            "classification": self.classification,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _local_name(tag: str) -> str:
    if tag.startswith("{"):
        return tag.rsplit("}", 1)[1]
    return tag


def _namespace(tag: str) -> str | None:
    if tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return None


def _collect(root: ET.Element) -> tuple[Counter[str], Counter[str], dict[str, set[str]]]:
    wpml_fields: Counter[str] = Counter()
    kml_fields: Counter[str] = Counter()
    values: dict[str, set[str]] = {}
    for element in root.iter():
        name = _local_name(element.tag)
        ns = _namespace(element.tag)
        if ns in WPML_NAMESPACES:
            wpml_fields[name] += 1
            text = (element.text or "").strip()
            if text and len(text) <= 120:
                values.setdefault(name, set()).add(text)
        elif ns == KML_NS:
            kml_fields[name] += 1
    return wpml_fields, kml_fields, values


def _inspect_zip(label: str, digest: str, zf: zipfile.ZipFile) -> KmzInspection:
    wpml_counter: Counter[str] = Counter()
    kml_counter: Counter[str] = Counter()
    values: dict[str, set[str]] = {}
    entries = sorted(zf.namelist())
    has_template = "wpmz/template.kml" in entries
    has_waylines = "wpmz/waylines.wpml" in entries
    for entry in ("wpmz/template.kml", "wpmz/waylines.wpml"):
        if entry not in entries:
            continue
        root = ET.fromstring(zf.read(entry))
        wpml, kml, vals = _collect(root)
        wpml_counter.update(wpml)
        kml_counter.update(kml)
        for key, seen in vals.items():
            values.setdefault(key, set()).update(seen)
    classification: dict[str, str] = {}
    for field_name in wpml_counter:
        if field_name not in OFFICIAL_WPML_FIELDS:
            classification[field_name] = "unknown"
        elif field_name in UNSAFE_WITHOUT_SAMPLE:
            classification[field_name] = "confirmed-unsafe-to-change"
        else:
            classification[field_name] = "confirmed"
    for required in ("droneEnumValue", "payloadEnumValue", "executeHeightMode"):
        if required not in classification:
            classification[required] = "unconfirmed-required"
    return KmzInspection(
        path=label,
        sha256=digest,
        entries=entries,
        has_template=has_template,
        has_waylines=has_waylines,
        wpml_fields=dict(sorted(wpml_counter.items())),
        kml_fields=dict(sorted(kml_counter.items())),
        values={k: sorted(v) for k, v in sorted(values.items())},
        classification=dict(sorted(classification.items())),
    )


def inspect_kmz(path: str | Path) -> KmzInspection:
    p = Path(path)
    with zipfile.ZipFile(p, "r") as zf:
        return _inspect_zip(str(p), sha256_file(p), zf)


def inspect_kmz_bytes(data: bytes, label: str = "uploaded.kmz") -> KmzInspection:
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        return _inspect_zip(label, sha256_bytes(data), zf)


def write_inspection_report(kmz_paths: list[str | Path], output_path: str | Path) -> dict[str, Any]:
    inspections = [inspect_kmz(path).to_json() for path in kmz_paths]
    report = {
        "clean_room_notice": (
            "This report was produced by inspecting user-supplied DJI Fly-created KMZ files. "
            "It does not contain proprietary WaypointMap code, private APIs, branding, or assets."
        ),
        "field_status_legend": {
            "confirmed": "Field is in DJI public WPML docs and present in a user sample.",
            "confirmed-unsafe-to-change": "Field is documented and observed, but changing it may break controller compatibility.",
            "unconfirmed-required": "Field is documented but not observed in the inspected samples.",
            "unknown": "Field is present in the sample but not in the local public-doc field list.",
        },
        "inspections": inspections,
    }
    Path(output_path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
