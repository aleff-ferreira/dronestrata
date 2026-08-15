import { bearingDeg, destination, haversineM } from "./geo";
import { isEvidenceOptimizedMissionSource } from "./mission";
import { footprintM } from "./photogrammetry";
import type { CameraSpec, MissionPlan, MissionState, MissionType, Point } from "./models";

export interface CapturePoint {
  point: Point;
  bearing_deg: number;
  index: number;
}

export interface CaptureQuality {
  status: "good" | "warn" | "bad";
  label: string;
  reasons: string[];
}

export interface PhotoActionStrategy {
  key: "manual_interval" | "wpml_stop_and_shoot" | "segmented_wpml_stop_and_shoot" | "blocked_too_many" | "simulation_only";
  label: string;
  automatic: boolean;
  canEncode: boolean;
  capturePointCount: number;
  maxWaypoints: number;
  reason: string;
  segmentCount?: number;
  segmentWaypointLimit?: number;
  segmentOverlap?: number;
}

export interface CapturePreset {
  key: string;
  label: string;
  rationale: string;
  missionType?: MissionType;
  altitude_m: number;
  speed_mps: number;
  frontal_overlap: number;
  side_overlap: number;
  gimbal_pitch_deg: number;
  capture_mode: "orthomosaic" | "expert";
}

export const CAPTURE_PRESETS: CapturePreset[] = [
  {
    key: "standard-orthomosaic",
    label: "Standard orthomosaic",
    rationale: "Balanced overlap and speed for normal mapping when terrain and wind are manageable.",
    altitude_m: 70,
    speed_mps: 4.5,
    frontal_overlap: 0.80,
    side_overlap: 0.75,
    gimbal_pitch_deg: -90,
    capture_mode: "orthomosaic"
  },
  {
    key: "forest",
    label: "Forest/dense vegetation",
    rationale: "Higher overlap and slower flight help canopy images stitch more reliably.",
    altitude_m: 75,
    speed_mps: 4,
    frontal_overlap: 0.86,
    side_overlap: 0.82,
    gimbal_pitch_deg: -90,
    capture_mode: "orthomosaic"
  },
  {
    key: "agroforestry",
    label: "Agroforestry field",
    rationale: "High side overlap keeps rows, mixed canopy, and field edges connected.",
    altitude_m: 65,
    speed_mps: 4.2,
    frontal_overlap: 0.83,
    side_overlap: 0.78,
    gimbal_pitch_deg: -90,
    capture_mode: "orthomosaic"
  },
  {
    key: "corridor",
    label: "Corridor mapping",
    rationale: "Designed for roads, trails, fences, streams, and other long narrow areas.",
    missionType: "corridor",
    altitude_m: 65,
    speed_mps: 4,
    frontal_overlap: 0.82,
    side_overlap: 0.75,
    gimbal_pitch_deg: -90,
    capture_mode: "orthomosaic"
  },
  {
    key: "oblique-3d",
    label: "Oblique 3D scan",
    rationale: "Angled imagery helps 3D reconstruction, but it is not a nadir orthomosaic preset.",
    missionType: "oblique_scan",
    altitude_m: 55,
    speed_mps: 3.5,
    frontal_overlap: 0.86,
    side_overlap: 0.82,
    gimbal_pitch_deg: -60,
    capture_mode: "expert"
  }
];

export function isMappingMission(type: MissionType): boolean {
  return ["polygon_grid", "crosshatch_grid", "corridor", "oblique_scan"].includes(type);
}

export function waypointPhotoActionsVerified(state: MissionState): boolean {
  return Boolean(state.profile?.action_support?.takePhoto);
}

export function automaticWpmlShutterAllowed(state: MissionState): boolean {
  return state.settings.capture_method === "waypoint";
}

export function recommendedCaptureMethod(state: MissionState): "interval" | "waypoint" {
  return waypointPhotoActionsVerified(state) ? "waypoint" : "interval";
}

export function imageFootprint(camera: CameraSpec, altitudeM: number): { width: number; height: number } {
  return footprintM(camera, altitudeM);
}

export function recommendedCaptureSpacingM(camera: CameraSpec, state: MissionState): number {
  const fp = imageFootprint(camera, state.settings.altitude_m);
  return fp.height * Math.max(0.01, 1 - state.settings.frontal_overlap);
}

export function activeCaptureSpacingM(camera: CameraSpec, state: MissionState): number {
  const recommended = recommendedCaptureSpacingM(camera, state);
  if (state.settings.capture_method === "interval") {
    return Math.max(1, state.settings.speed_mps * Math.max(0.5, state.settings.photo_interval_sec));
  }
  return recommended;
}

export function recommendedPhotoIntervalSec(camera: CameraSpec, state: MissionState): number {
  return recommendedCaptureSpacingM(camera, state) / Math.max(0.1, state.settings.speed_mps);
}

export const SEGMENTED_CAPTURE_WAYPOINT_OVERLAP = 2;

export function safeWaypointPhotoSegmentLimit(maxWaypoints: number): number {
  const limit = Math.max(2, Math.floor(Number.isFinite(maxWaypoints) ? maxWaypoints : 200));
  if (limit <= 50) return limit;
  const reservedForDjiFly = limit >= 200 ? 10 : Math.max(1, Math.ceil(limit * 0.05));
  return Math.max(2, Math.min(190, limit - reservedForDjiFly));
}

export function waypointPhotoSegmentCount(totalWaypoints: number, segmentLimit: number, overlap = SEGMENTED_CAPTURE_WAYPOINT_OVERLAP): number {
  const total = Math.max(0, Math.floor(totalWaypoints));
  const limit = Math.max(2, Math.floor(segmentLimit));
  const safeOverlap = Math.min(Math.max(0, Math.floor(overlap)), limit - 1);
  if (total === 0) return 0;
  if (total <= limit) return 1;
  return 1 + Math.ceil((total - limit) / Math.max(1, limit - safeOverlap));
}

export function captureQuality(state: MissionState, camera: CameraSpec, missionSource?: string): CaptureQuality {
  // The overlap/spacing heuristics below encode the fixed-grid capture model.
  // An evidence-optimized mission was verified against per-cell acquisition
  // constraints by the backend optimizer, so those heuristics must not argue
  // with it; report a neutral notice instead of "not orthomosaic-ready".
  if (isEvidenceOptimizedMissionSource(missionSource)) {
    return {
      status: "good",
      label: "Evidence-optimized capture plan",
      reasons: ["Reduced overlap is evidence-checked by the acquisition optimizer; reconstruction QA still decides the delivered tier."]
    };
  }
  const reasons: string[] = [];
  const fp = imageFootprint(camera, state.settings.altitude_m);
  const spacing = activeCaptureSpacingM(camera, state);
  if (state.settings.frontal_overlap < 0.75 || state.settings.side_overlap < 0.70) {
    reasons.push("Overlap is below the safe range for reliable orthomosaic stitching.");
  }
  if (state.settings.speed_mps > 6) reasons.push("Flight speed is high for sharp mapping photos.");
  if (state.settings.capture_mode === "orthomosaic" && state.settings.gimbal_pitch_deg > -80) {
    reasons.push("The camera is not pointing close to straight down.");
  }
  if (spacing > fp.height) reasons.push("Capture spacing is larger than the image footprint, so gaps may appear.");
  if (state.settings.capture_method === "waypoint" && !waypointPhotoActionsVerified(state)) {
    reasons.push("takePhoto was not observed in the imported DJI Fly files; this export will still encode official WPML Take Photo actions.");
  }
  if (!reasons.length) return { status: "good", label: "Orthomosaic capture looks good", reasons };
  if (
    state.settings.frontal_overlap < 0.75
    || state.settings.side_overlap < 0.70
    || (state.settings.capture_mode === "orthomosaic" && state.settings.gimbal_pitch_deg > -80)
    || spacing > fp.height
  ) {
    return { status: "bad", label: "Photo capture is not orthomosaic-ready", reasons };
  }
  if (reasons.length === 1 && state.settings.speed_mps <= 7) return { status: "warn", label: "Photo capture needs review", reasons };
  return { status: "bad", label: "Photo capture is not orthomosaic-ready", reasons };
}

export function photoActionStrategyForMission(mission: MissionPlan, state: MissionState, camera: CameraSpec): PhotoActionStrategy {
  const maxWaypoints = state.profile?.max_waypoints ?? 200;
  if (state.settings.capture_mode !== "orthomosaic" || state.settings.capture_method === "simulate") {
    return {
      key: "simulation_only",
      label: "No photo action",
      automatic: false,
      canEncode: false,
      capturePointCount: 0,
      maxWaypoints,
      reason: "This mission is not configured to capture orthomosaic photos."
    };
  }
  // An evidence-optimized mission already binds one stop-and-shoot waypoint to
  // each planned observation; re-deriving capture points from overlap spacing
  // would contradict the manifest photograph count.
  const capturePointCount = isEvidenceOptimizedMissionSource(mission.source)
    ? mission.waypoints.length
    : capturePointsForMission(mission, state, camera, Number.POSITIVE_INFINITY).length;
  if (state.settings.capture_method === "interval") {
    return {
      key: "manual_interval",
      label: "Manual DJI Fly interval shooting",
      automatic: false,
      canEncode: false,
      capturePointCount,
      maxWaypoints,
      reason: "Smoother flight path; the pilot must start timed/interval shooting in DJI Fly before starting the mission."
    };
  }
  if (capturePointCount > maxWaypoints) {
    const segmentWaypointLimit = safeWaypointPhotoSegmentLimit(maxWaypoints);
    const segmentOverlap = isEvidenceOptimizedMissionSource(mission.source)
      ? 0
      : SEGMENTED_CAPTURE_WAYPOINT_OVERLAP;
    const segmentCount = waypointPhotoSegmentCount(capturePointCount, segmentWaypointLimit, segmentOverlap);
    return {
      key: "segmented_wpml_stop_and_shoot",
      label: "Automatic segmented shutter package",
      automatic: true,
      canEncode: true,
      capturePointCount,
      maxWaypoints,
      segmentCount,
      segmentWaypointLimit,
      segmentOverlap,
      reason: `Stop-and-shoot capture needs ${capturePointCount} photo waypoints, so DroneStrata will export ${segmentCount} DJI Fly missions with overlap between segments. Fly them in order and process all photos together as one orthomosaic.`
    };
  }
  return {
    key: "wpml_stop_and_shoot",
    label: "Automatic WPML shutter actions",
    automatic: true,
    canEncode: true,
    capturePointCount,
    maxWaypoints,
    reason: waypointPhotoActionsVerified(state)
      ? "Adds deterministic Take Photo action groups at capture waypoints using the imported profile evidence."
      : "Adds deterministic Take Photo action groups at capture waypoints using official WPML structure even though takePhoto was not observed in the imported files."
  };
}

export function capturePointsForMission(mission: MissionPlan, state: MissionState, camera: CameraSpec, maxPoints = 800): CapturePoint[] {
  if (state.settings.capture_mode === "none" || state.settings.capture_mode === "video") return [];
  if (!mission.waypoints.length) return [];
  const route = mission.waypoints.map((wp) => wp.point);
  const spacing = Math.max(1, activeCaptureSpacingM(camera, state));
  const total = mission.stats?.estimated_distance_m ?? 0;
  if (!Number.isFinite(total) || total <= 0) return route.map((point, index) => ({ point, bearing_deg: 0, index }));
  const stride = Number.isFinite(maxPoints) && maxPoints > 0
    ? Math.max(1, Math.ceil(total / spacing / maxPoints))
    : 1;
  const points: CapturePoint[] = [];
  let traveled = 0;
  let next = 0;
  let captureIndex = 0;
  for (let i = 1; i < route.length; i += 1) {
    const a = route[i - 1];
    const b = route[i];
    const seg = haversineM(a, b);
    if (seg <= 0.01) continue;
    const bearing = bearingDeg(a, b);
    while (next <= traveled + seg + 1e-6) {
      if (captureIndex % stride === 0) {
        points.push({
          point: destination(a, bearing, Math.max(0, next - traveled), state.settings.altitude_m),
          bearing_deg: bearing,
          index: captureIndex
        });
      }
      captureIndex += 1;
      next += spacing;
    }
    traveled += seg;
  }
  const last = route[route.length - 1];
  if (last) {
    const previous = points.at(-1);
    if (!previous || haversineM(previous.point, last) >= 0.5) {
      points.push({ point: last, bearing_deg: previous?.bearing_deg ?? 0, index: captureIndex });
    } else {
      previous.point = last;
    }
  }
  return points;
}

export function densifyMissionForWaypointPhotos(mission: MissionPlan, state: MissionState, camera: CameraSpec): MissionPlan {
  if (state.settings.capture_method !== "waypoint" || !automaticWpmlShutterAllowed(state)) return mission;
  if (!isMappingMission(state.missionType) || state.settings.capture_mode === "none" || state.settings.capture_mode === "video") return mission;
  const capturePoints = capturePointsForMission(mission, state, camera, Number.POSITIVE_INFINITY);
  const maxWaypoints = state.profile?.max_waypoints ?? 200;
  if (capturePoints.length < 2) return mission;
  return {
    ...mission,
    waypoints: capturePoints.map((capture) => ({
      point: capture.point,
      altitude_m: capture.point.alt_m ?? state.settings.altitude_m,
      speed_mps: state.settings.speed_mps,
      gimbal_pitch_deg: state.settings.gimbal_pitch_deg,
      heading_mode: "followWayline",
      photo: true,
      risky: false
    })),
    source: capturePoints.length > maxWaypoints
      ? `${mission.source}_waypoint_photo_segmented`
      : `${mission.source}_waypoint_photo_capture`
  };
}
