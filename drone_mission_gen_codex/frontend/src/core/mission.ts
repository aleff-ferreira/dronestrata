import { corridorPath, crosshatchPathForPolygon, gridPathForPolygon, orbitPath, pathDistanceM } from "./geo";
import { computeStats, footprintM } from "./photogrammetry";
import type { MissionPlan, MissionState, Point, Waypoint } from "./models";
import {
  automaticWpmlShutterAllowed,
  densifyMissionForWaypointPhotos,
  isMappingMission,
  photoActionStrategyForMission,
  safeWaypointPhotoSegmentLimit,
  SEGMENTED_CAPTURE_WAYPOINT_OVERLAP
} from "./capture";

// Mission source stamped by the backend acquisition optimizer. A mission with
// exactly this source carries an evidence-checked capture contract (one
// shutter action bound to each planned observation), so heuristics that
// re-derive capture geometry from overlap settings must not contradict it.
export const EVIDENCE_OPTIMIZED_MISSION_SOURCE = "dronestrata_evidence_optimized";

export function isEvidenceOptimizedMissionSource(source: string | null | undefined): boolean {
  return source === EVIDENCE_OPTIMIZED_MISSION_SOURCE;
}

function makeWaypoints(points: Point[], state: MissionState, photo: boolean): Waypoint[] {
  const waypointPhotoActions = photo
    && state.settings.trigger_mode === "waypoint"
    && state.settings.capture_method === "waypoint"
    && automaticWpmlShutterAllowed(state)
    && !isMappingMission(state.missionType);
  return points.map((point) => ({
    point,
    altitude_m: point.alt_m ?? state.settings.altitude_m,
    speed_mps: state.settings.speed_mps,
    gimbal_pitch_deg: state.settings.gimbal_pitch_deg,
    heading_mode: state.poi ? "towardPOI" : "followWayline",
    poi: state.poi ?? undefined,
    photo: waypointPhotoActions,
    risky: false
  }));
}

export function activeDraftPoints(state: MissionState): Point[] {
  if (state.missionType === "manual" || state.missionType === "repeatable_monitoring") return state.manualPoints;
  if (state.missionType === "corridor") return state.centerline;
  if (state.missionType === "poi_orbit") return state.poi ? [state.poi] : [];
  return state.polygon;
}

export function buildMission(state: MissionState, committedGrid = true): MissionPlan {
  const settings = { ...state.settings, mission_type: state.missionType };
  let path: Point[] = [];
  let source = state.missionType;
  const camera = state.profile?.camera ?? state.camera;
  const fp = footprintM(camera, settings.altitude_m);
  const spacing = fp.width * Math.max(0.01, 1 - settings.side_overlap);

  if (state.missionType === "polygon_grid") {
    path = committedGrid ? gridPathForPolygon(state.polygon, spacing, settings.altitude_m, settings.grid_angle_deg) : [];
  } else if (state.missionType === "crosshatch_grid" || state.missionType === "oblique_scan") {
    path = committedGrid ? crosshatchPathForPolygon(state.polygon, spacing, settings.altitude_m, settings.grid_angle_deg) : [];
    source = state.missionType === "oblique_scan" ? "oblique_scan" : "crosshatch_grid";
  } else if (state.missionType === "corridor") {
    path = corridorPath(state.centerline, settings.corridor_width_m, spacing, settings.altitude_m);
  } else if (state.missionType === "poi_orbit" && state.poi) {
    path = orbitPath(state.poi, settings.orbit_radius_m, 32, settings.altitude_m);
  } else {
    path = state.manualPoints.map((p) => ({ ...p, alt_m: settings.altitude_m }));
  }

  const distanceM = pathDistanceM(path);
  const stats = computeStats({
    camera,
    altitudeM: settings.altitude_m,
    speedMps: settings.speed_mps,
    frontalOverlap: settings.frontal_overlap,
    sideOverlap: settings.side_overlap,
    distanceM,
    waypointCount: path.length,
    batteryCapacityMin: settings.battery_capacity_min,
    reservePercent: state.profile?.min_battery_reserve_percent ?? 30,
    captureMethod: settings.capture_method,
    photoIntervalSec: settings.photo_interval_sec
  });

  const mission = {
    settings,
    waypoints: makeWaypoints(path, state, ["polygon_grid", "crosshatch_grid", "corridor", "poi_orbit", "oblique_scan"].includes(state.missionType)),
    polygon: state.polygon,
    centerline: state.centerline,
    poi: state.poi,
    stats,
    source
  };
  const strategy = photoActionStrategyForMission(mission, state, camera);
  mission.settings.photo_action_strategy = strategy.key;
  mission.settings.photo_spacing_m = mission.stats?.capture_spacing_m ?? null;
  return densifyMissionForWaypointPhotos(mission, state, camera);
}

export function missionToBackendSpec(state: MissionState, builtMission?: MissionPlan): object {
  const sourceSettings = builtMission?.settings ?? state.settings;
  const settings = {
    ...sourceSettings,
    mission_type: sourceSettings.mission_type ?? state.missionType,
    altitude_m: sourceSettings.altitude_m,
    speed_mps: sourceSettings.speed_mps
  };
  if (builtMission && builtMission.waypoints.length > 0) {
    return {
      settings,
      waypoints: builtMission.waypoints,
      polygon: builtMission.polygon,
      stats: builtMission.stats,
      poi: builtMission.poi,
      source: builtMission.source
    };
  }
  if (state.missionType === "polygon_grid" || state.missionType === "crosshatch_grid" || state.missionType === "oblique_scan") {
    return {
      generator: state.missionType,
      settings,
      polygon: state.polygon,
      angle_deg: state.settings.grid_angle_deg
    };
  }
  if (state.missionType === "corridor") {
    return {
      generator: "corridor",
      settings,
      centerline: state.centerline,
      width_m: state.settings.corridor_width_m
    };
  }
  if (state.missionType === "poi_orbit") {
    return {
      generator: "poi_orbit",
      settings,
      poi: state.poi,
      radius_m: state.settings.orbit_radius_m,
      count: 32
    };
  }
  return {
    generator: state.missionType === "repeatable_monitoring" ? "repeatable_monitoring" : "manual",
    settings,
    points: state.manualPoints,
    label: settings.name
  };
}

export interface SegmentedMissionSet {
  strategy: "segmented_wpml_stop_and_shoot";
  segmentCount: number;
  segmentWaypointLimit: number;
  segmentOverlap: number;
  totalCaptureWaypoints: number;
  totalExecutedPhotoActions: number;
  exactObservationContract: boolean;
  missions: MissionPlan[];
}

function cloneWaypoint(wp: Waypoint): Waypoint {
  return {
    ...wp,
    point: { ...wp.point },
    poi: wp.poi ? { ...wp.poi } : undefined
  };
}

function segmentName(base: string, index: number, total: number): string {
  const width = Math.max(2, String(total).length);
  return `${base}_part_${String(index).padStart(width, "0")}`;
}

export function buildSegmentedWaypointPhotoMissions(state: MissionState, builtMission: MissionPlan): SegmentedMissionSet | null {
  if (builtMission.settings.photo_action_strategy !== "segmented_wpml_stop_and_shoot") return null;
  const maxWaypoints = state.profile?.max_waypoints ?? 200;
  const segmentWaypointLimit = safeWaypointPhotoSegmentLimit(maxWaypoints);
  // An evidence-optimized route binds exactly one captured file to each
  // planned observation. Ordinary segment overlap intentionally repeats a
  // boundary shutter action; that would create an unbound extra observation.
  // Keep legacy segmentation unchanged, but make optimized segmentation an
  // exact, non-overlapping partition of the immutable capture sequence.
  const exactObservationContract = isEvidenceOptimizedMissionSource(builtMission.source);
  const segmentOverlap = exactObservationContract
    ? 0
    : Math.min(SEGMENTED_CAPTURE_WAYPOINT_OVERLAP, Math.max(0, segmentWaypointLimit - 1));
  const waypoints = builtMission.waypoints;
  if (!waypoints.length) return null;
  const missions: MissionPlan[] = [];
  let start = 0;
  const step = Math.max(1, segmentWaypointLimit - segmentOverlap);
  const estimatedSegments = waypoints.length <= segmentWaypointLimit
    ? 1
    : 1 + Math.ceil((waypoints.length - segmentWaypointLimit) / step);
  while (start < waypoints.length) {
    const end = Math.min(waypoints.length, start + segmentWaypointLimit);
    const index = missions.length + 1;
    const segmentWaypoints = waypoints.slice(start, end).map(cloneWaypoint);
    const settings = {
      ...builtMission.settings,
      name: segmentName(builtMission.settings.name, index, estimatedSegments),
      photo_action_strategy: "wpml_stop_and_shoot",
      capture_method: "waypoint",
      trigger_mode: "waypoint",
      manual_interval_required: false
    } as MissionPlan["settings"];
    const distanceM = pathDistanceM(segmentWaypoints.map((waypoint) => waypoint.point));
    const stats = computeStats({
      camera: state.profile?.camera ?? state.camera,
      altitudeM: settings.altitude_m,
      speedMps: settings.speed_mps,
      frontalOverlap: settings.frontal_overlap,
      sideOverlap: settings.side_overlap,
      distanceM,
      waypointCount: segmentWaypoints.length,
      batteryCapacityMin: settings.battery_capacity_min,
      reservePercent: state.profile?.min_battery_reserve_percent ?? 30,
      captureMethod: "waypoint",
      photoIntervalSec: settings.photo_interval_sec
    });
    missions.push({
      ...builtMission,
      settings,
      waypoints: segmentWaypoints,
      stats,
      polygon: builtMission.polygon.map((point) => ({ ...point })),
      centerline: builtMission.centerline.map((point) => ({ ...point })),
      poi: builtMission.poi ? { ...builtMission.poi } : null,
      source: `${builtMission.source}_segment_${index}_of_${estimatedSegments}`
    });
    if (end >= waypoints.length) break;
    start += step;
  }
  return {
    strategy: "segmented_wpml_stop_and_shoot",
    segmentCount: missions.length,
    segmentWaypointLimit,
    segmentOverlap,
    totalCaptureWaypoints: waypoints.length,
    totalExecutedPhotoActions: missions.reduce(
      (count, mission) => count + mission.waypoints.filter((waypoint) => waypoint.photo).length,
      0
    ),
    exactObservationContract,
    missions
  };
}

export function segmentedMissionSetToBackendSpec(state: MissionState, builtMission: MissionPlan): object | null {
  const set = buildSegmentedWaypointPhotoMissions(state, builtMission);
  if (!set) return null;
  return {
    mission_set: {
      type: set.strategy,
      original_mission_name: builtMission.settings.name,
      segment_count: set.segmentCount,
      segment_waypoint_limit: set.segmentWaypointLimit,
      segment_overlap: set.segmentOverlap,
      total_capture_waypoints: set.totalCaptureWaypoints,
      total_executed_photo_actions: set.totalExecutedPhotoActions,
      exact_observation_contract: set.exactObservationContract,
      operator_note: "Fly the generated DJI Fly missions in order. All photos belong to one orthomosaic dataset; battery swaps between segments are expected."
    },
    mission_segments: set.missions.map((segment) => missionToBackendSpec(state, segment))
  };
}
