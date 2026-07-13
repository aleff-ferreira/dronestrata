import type { MissionPlan, MissionState, Point, ValidationReport } from "./core/models";
import { haversineM, orbitPath } from "./core/geo";
import { capturePointsForMission, imageFootprint } from "./core/capture";

function pointCoordinates(point: Point): [number, number] {
  return [point.lon, point.lat];
}

function ring(points: Point[]): [number, number][] {
  if (!points.length) return [];
  const coords = points.map(pointCoordinates);
  const first = coords[0];
  const last = coords[coords.length - 1];
  if (first[0] !== last[0] || first[1] !== last[1]) coords.push(first);
  return coords;
}

export function draftPolygonGeojson(state: MissionState): GeoJSON.FeatureCollection {
  if (state.polygon.length < 3) {
    return { type: "FeatureCollection", features: [] };
  }
  return {
    type: "FeatureCollection",
    features: [{
      type: "Feature",
      properties: {},
      geometry: { type: "Polygon", coordinates: [ring(state.polygon)] }
    }]
  };
}

export function draftLinesGeojson(state: MissionState): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  if (state.polygon.length > 1) {
    features.push({
      type: "Feature",
      properties: { kind: "polygon-edge" },
      geometry: { type: "LineString", coordinates: ring(state.polygon) }
    });
  }
  if (state.centerline.length > 1) {
    features.push({
      type: "Feature",
      properties: { kind: "centerline" },
      geometry: { type: "LineString", coordinates: state.centerline.map(pointCoordinates) }
    });
  }
  if (state.manualPoints.length > 1) {
    features.push({
      type: "Feature",
      properties: { kind: "manual" },
      geometry: { type: "LineString", coordinates: state.manualPoints.map(pointCoordinates) }
    });
  }
  return { type: "FeatureCollection", features };
}

export function missionRouteGeojson(mission: MissionPlan): GeoJSON.FeatureCollection {
  if (mission.waypoints.length < 2) return { type: "FeatureCollection", features: [] };
  const features: GeoJSON.Feature[] = [];
  const segmentCount = Math.max(1, mission.stats?.battery_segments ?? 1);
  const perSegment = Math.ceil(mission.waypoints.length / segmentCount);
  for (let segment = 0; segment < segmentCount; segment += 1) {
    const slice = mission.waypoints.slice(segment * perSegment, (segment + 1) * perSegment + 1);
    if (slice.length < 2) continue;
    features.push({
      type: "Feature",
      properties: {
        segment: segment + 1,
        color: ["#18a058", "#d79b00", "#d1495b"][segment % 3]
      },
      geometry: { type: "LineString", coordinates: slice.map((wp) => pointCoordinates(wp.point)) }
    });
  }
  return { type: "FeatureCollection", features };
}

export function waypointGeojson(mission: MissionPlan, report: ValidationReport): GeoJSON.FeatureCollection {
  const byIndex = new Map<number, "error" | "warning">();
  report.issues.forEach((issue) => {
    if (issue.waypoint_index === null || issue.waypoint_index === undefined) return;
    if (issue.severity === "error") byIndex.set(issue.waypoint_index, "error");
    else if (!byIndex.has(issue.waypoint_index)) byIndex.set(issue.waypoint_index, "warning");
  });
  return {
    type: "FeatureCollection",
    features: mission.waypoints.map((wp, index) => ({
      type: "Feature",
      properties: {
        index: index + 1,
        label: `${index + 1}  ${wp.altitude_m.toFixed(0)}m ${wp.speed_mps.toFixed(1)}m/s  G${wp.gimbal_pitch_deg.toFixed(0)}°`,
        status: byIndex.get(index) ?? "ok"
      },
      geometry: { type: "Point", coordinates: pointCoordinates(wp.point) }
    }))
  };
}

export function poiGeojson(state: MissionState): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  if (state.poi) {
    features.push({
      type: "Feature",
      properties: { label: "POI" },
      geometry: { type: "Point", coordinates: pointCoordinates(state.poi) }
    });
    const orbit = orbitPath(state.poi, state.settings.orbit_radius_m, 96, state.settings.altitude_m);
    features.push({
      type: "Feature",
      properties: { label: "orbit-preview" },
      geometry: { type: "LineString", coordinates: orbit.map(pointCoordinates) }
    });
  }
  return { type: "FeatureCollection", features };
}

export function segmentLabelGeojson(mission: MissionPlan): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  for (let i = 1; i < mission.waypoints.length; i += 1) {
    const a = mission.waypoints[i - 1].point;
    const b = mission.waypoints[i].point;
    const midpoint = { lat: (a.lat + b.lat) / 2, lon: (a.lon + b.lon) / 2 };
    features.push({
      type: "Feature",
      properties: { label: `${haversineM(a, b).toFixed(0)} m` },
      geometry: { type: "Point", coordinates: pointCoordinates(midpoint) }
    });
  }
  return { type: "FeatureCollection", features };
}

export function capturePointGeojson(state: MissionState, mission: MissionPlan): GeoJSON.FeatureCollection {
  const camera = state.profile?.camera ?? state.camera;
  const points = capturePointsForMission(mission, state, camera, 900);
  const quality = mission.stats?.overlap_quality ?? "warn";
  return {
    type: "FeatureCollection",
    features: points.map((capture) => ({
      type: "Feature",
      properties: {
        index: capture.index + 1,
        status: quality,
        label: `${capture.index + 1}`
      },
      geometry: { type: "Point", coordinates: pointCoordinates(capture.point) }
    }))
  };
}

export function coverageGeojson(state: MissionState, mission: MissionPlan): GeoJSON.FeatureCollection {
  const camera = state.profile?.camera ?? state.camera;
  const fp = imageFootprint(camera, state.settings.altitude_m);
  const captures = capturePointsForMission(mission, state, camera, 120);
  const stride = Math.max(1, Math.ceil(captures.length / 120));
  const features: GeoJSON.Feature[] = [];
  captures.forEach((capture, index) => {
    if (index % stride !== 0) return;
    features.push({
      type: "Feature",
      properties: { status: mission.stats?.overlap_quality ?? "warn" },
      geometry: {
        type: "Polygon",
        coordinates: [footprintRing(capture.point, capture.bearing_deg, fp.width, fp.height)]
      }
    });
  });
  return { type: "FeatureCollection", features };
}

function footprintRing(center: Point, bearing: number, widthM: number, heightM: number): [number, number][] {
  const front = destinationPoint(center, bearing, heightM / 2);
  const back = destinationPoint(center, bearing + 180, heightM / 2);
  const corners = [
    destinationPoint(front, bearing - 90, widthM / 2),
    destinationPoint(front, bearing + 90, widthM / 2),
    destinationPoint(back, bearing + 90, widthM / 2),
    destinationPoint(back, bearing - 90, widthM / 2)
  ].map(pointCoordinates);
  corners.push(corners[0]);
  return corners;
}

function destinationPoint(start: Point, bearing: number, distanceM: number): Point {
  const radius = 6371008.8;
  const brng = bearing * Math.PI / 180;
  const lat1 = start.lat * Math.PI / 180;
  const lon1 = start.lon * Math.PI / 180;
  const angular = distanceM / radius;
  const lat2 = Math.asin(Math.sin(lat1) * Math.cos(angular) + Math.cos(lat1) * Math.sin(angular) * Math.cos(brng));
  const lon2 = lon1 + Math.atan2(Math.sin(brng) * Math.sin(angular) * Math.cos(lat1), Math.cos(angular) - Math.sin(lat1) * Math.sin(lat2));
  return { lat: lat2 * 180 / Math.PI, lon: lon2 * 180 / Math.PI };
}

export function safetyGeojson(state: MissionState, mission: MissionPlan): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  const home = mission.waypoints[0]?.point ?? state.polygon[0] ?? state.centerline[0] ?? state.manualPoints[0];
  if (!home) return { type: "FeatureCollection", features };
  const ringPoints = orbitPath(home, Math.max(50, state.settings.min_safe_altitude_m * 3), 96, state.settings.min_safe_altitude_m);
  features.push({
    type: "Feature",
    properties: { label: `Min safe ${state.settings.min_safe_altitude_m.toFixed(0)}m`, kind: "min-safe" },
    geometry: { type: "LineString", coordinates: ringPoints.map(pointCoordinates) }
  });
  features.push({
    type: "Feature",
    properties: { label: `RTH ${state.settings.rth_height_m.toFixed(0)}m`, kind: "rth" },
    geometry: { type: "Point", coordinates: pointCoordinates(home) }
  });
  return { type: "FeatureCollection", features };
}

export function missionGeojson(mission: MissionPlan): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: [
      ...missionRouteGeojson(mission).features,
      ...waypointGeojson(mission, { ok: true, issues: [], dangerous_assumptions: [], stats: mission.stats }).features
    ]
  };
}
