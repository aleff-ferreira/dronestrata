import { effectiveMissionDistanceLimitM } from "./distancePolicy";
import { EVIDENCE_OPTIMIZED_MISSION_SOURCE, isEvidenceOptimizedMissionSource } from "./mission";
import type { MissionPlan, MissionSettings, MissionState, Point, Waypoint } from "./models";

/**
 * Pure logic behind the applied evidence-optimized acquisition plan: the input
 * signature that binds a plan to the exact mission inputs it was computed
 * from, normalization of the backend mission into the planner's MissionPlan
 * shape, and a fail-closed persistence codec. Keeping this out of main.ts
 * makes the plan restorable across reloads instead of living in module-level
 * variables.
 */

export interface PersistedAcquisitionPlan {
  optimizedMission: MissionPlan;
  acquisitionManifest: Record<string, any>;
  signature: string;
}

/**
 * Settings the pilot reviews, acknowledges, or tunes after a plan is applied.
 * None of them is an optimizer input or shapes the optimized geometry (the
 * server contract compares waypoint positions, altitudes, headings, and
 * gimbal pitch against the manifest, never these), so changing one must
 * neither invalidate the applied plan nor stay frozen in its snapshot.
 * Everything else in MissionSettings stays bound: altitude, overlap, spacing,
 * speed, dwell, heading, capture method, and the altitude limits all either
 * feed the optimizer request or are what the plan replaced.
 */
export const ACQUISITION_PILOT_REVIEW_SETTING_KEYS = [
  "name",
  "pilot_notes",
  "field_tested",
  "obstacle_avoidance_mode",
  "obstacle_avoidance_confirmed",
  "obstacle_avoidance_encoded",
  "obstacle_avoidance_source",
  "wind_risk",
  "rth_height_m",
  "takeoff_security_height_m",
  "finish_action",
  "rc_lost_action"
] as const satisfies readonly (keyof MissionSettings)[];

const PILOT_REVIEW_KEYS: ReadonlySet<string> = new Set<string>(ACQUISITION_PILOT_REVIEW_SETTING_KEYS);

/** The settings subset an applied plan is bound to, in a stable key order. */
export function acquisitionBoundSettings(settings: MissionSettings): Record<string, unknown> {
  const bound: Record<string, unknown> = {};
  const entries = settings as unknown as Record<string, unknown>;
  for (const key of Object.keys(entries).sort()) {
    if (!PILOT_REVIEW_KEYS.has(key)) bound[key] = entries[key];
  }
  return bound;
}

export function acquisitionInputSignature(state: MissionState): string {
  return JSON.stringify({
    polygon: state.polygon,
    camera: state.profile?.camera ?? state.camera,
    mission_type: state.missionType,
    settings: acquisitionBoundSettings(state.settings),
    profile_limits: state.profile ? {
      min_altitude_m: state.profile.min_altitude_m,
      max_regulatory_altitude_m: state.profile.max_regulatory_altitude_m,
      max_waypoints: state.profile.max_waypoints,
      nominal_flight_time_min: state.profile.nominal_flight_time_min,
      min_battery_reserve_percent: state.profile.min_battery_reserve_percent,
      max_mission_distance_m: effectiveMissionDistanceLimitM(state.profile)
    } : null
  });
}

/**
 * The applied plan with the pilot's current review settings on top of its
 * snapshot, so acknowledgements made after applying (obstacle avoidance
 * checked, RTH adjusted, wind risk) reach validation and export.
 */
export function withPilotReviewSettings(mission: MissionPlan, settings: MissionSettings): MissionPlan {
  const review: Record<string, unknown> = {};
  for (const key of ACQUISITION_PILOT_REVIEW_SETTING_KEYS) review[key] = settings[key];
  return { ...mission, settings: { ...mission.settings, ...review } as MissionSettings };
}

export function normalizeOptimizedMission(
  raw: any,
  state: MissionState,
  manifest: Record<string, any> | null
): MissionPlan {
  const rawStats = raw?.stats ?? {};
  const rawSettings = raw?.settings ?? {};
  const captureSpacing = Number(rawStats.trigger_spacing_m ?? rawSettings.photo_spacing_m ?? 0);
  const imageCount = Number(rawStats.estimated_image_count ?? raw?.waypoints?.length ?? 0);
  const estimatedStorageMb = Number(manifest?.estimate?.storage_mb ?? imageCount * 12);
  return {
    settings: {
      ...state.settings,
      ...rawSettings,
      mission_type: state.missionType,
      photo_spacing_m: Number.isFinite(captureSpacing) ? captureSpacing : null
    },
    waypoints: Array.isArray(raw?.waypoints) ? raw.waypoints : [],
    polygon: state.polygon.map((point) => ({ ...point })),
    centerline: [],
    poi: null,
    stats: {
      gsd_cm_px: Number(rawStats.gsd_cm_px),
      footprint_width_m: Number(rawStats.footprint_width_m),
      footprint_height_m: Number(rawStats.footprint_height_m),
      line_spacing_m: Number(rawStats.line_spacing_m),
      trigger_spacing_m: captureSpacing,
      capture_spacing_m: captureSpacing,
      capture_interval_sec: captureSpacing / Math.max(0.1, Number(rawSettings.speed_mps ?? state.settings.speed_mps)),
      memory_estimate_mb: estimatedStorageMb,
      overlap_quality: "good",
      estimated_image_count: imageCount,
      estimated_flight_time_min: Number(rawStats.estimated_flight_time_min),
      estimated_distance_m: Number(rawStats.estimated_distance_m),
      battery_segments: Number(rawStats.battery_segments ?? 1),
      battery_margin_percent: state.profile?.min_battery_reserve_percent ?? 30
    },
    source: String(raw?.source ?? EVIDENCE_OPTIMIZED_MISSION_SOURCE)
  };
}

export function encodeAcquisitionPlan(plan: PersistedAcquisitionPlan): string {
  return JSON.stringify({
    version: 1,
    optimizedMission: plan.optimizedMission,
    acquisitionManifest: plan.acquisitionManifest,
    signature: plan.signature
  });
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isPoint(value: unknown): value is Point {
  if (!isPlainObject(value)) return false;
  if (!isFiniteNumber(value.lat) || !isFiniteNumber(value.lon)) return false;
  if (value.lat < -90 || value.lat > 90 || value.lon < -180 || value.lon > 180) return false;
  return value.alt_m === undefined || isFiniteNumber(value.alt_m);
}

function isWaypoint(value: unknown): value is Waypoint {
  if (!isPlainObject(value)) return false;
  if (!isPoint(value.point)) return false;
  if (![value.altitude_m, value.speed_mps, value.gimbal_pitch_deg].every(isFiniteNumber)) return false;
  if (typeof value.heading_mode !== "string" || !value.heading_mode) return false;
  if (value.heading_deg !== undefined && !isFiniteNumber(value.heading_deg)) return false;
  if (value.poi !== undefined && !isPoint(value.poi)) return false;
  return typeof value.photo === "boolean" && typeof value.risky === "boolean";
}

function isPersistedMission(value: unknown): value is MissionPlan {
  if (!isPlainObject(value)) return false;
  const settings = value.settings;
  if (!isPlainObject(settings)) return false;
  // The plan replaced these; a snapshot without them cannot be validated or
  // exported. Evidence plans always bind one waypoint capture per observation.
  if (![settings.altitude_m, settings.speed_mps, settings.frontal_overlap, settings.side_overlap, settings.grid_angle_deg].every(isFiniteNumber)) return false;
  if (settings.capture_method !== "waypoint" || settings.trigger_mode !== "waypoint") return false;
  if (!Array.isArray(value.waypoints) || !value.waypoints.length || !value.waypoints.every(isWaypoint)) return false;
  if (!Array.isArray(value.polygon) || !value.polygon.every(isPoint)) return false;
  if (!Array.isArray(value.centerline) || !value.centerline.every(isPoint)) return false;
  if (value.poi !== null && !isPoint(value.poi)) return false;
  if (value.stats !== null && !isPlainObject(value.stats)) return false;
  return isEvidenceOptimizedMissionSource(typeof value.source === "string" ? value.source : null);
}

/** Fail closed: anything malformed decodes to null and is discarded, never repaired. */
export function decodeAcquisitionPlan(raw: string | null | undefined): PersistedAcquisitionPlan | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    if (!isPlainObject(parsed) || parsed.version !== 1) return null;
    const mission = parsed.optimizedMission;
    const manifest = parsed.acquisitionManifest;
    const signature = parsed.signature;
    if (typeof signature !== "string" || !signature) return null;
    if (!isPlainObject(manifest)) return null;
    if (!isPersistedMission(mission)) return null;
    return {
      optimizedMission: mission,
      acquisitionManifest: manifest as Record<string, any>,
      signature
    };
  } catch {
    return null;
  }
}

/** "boundary_ray_support" -> "boundary ray support" for optimizer check rows. */
export function humanizeCheckName(name: string): string {
  return String(name).replaceAll("_", " ").trim();
}

/** Boolean optimizer checks read as pass/fail, never as 1.000/0.000. */
export function formatCheckValue(value: unknown): string {
  if (typeof value === "boolean") return value ? "pass" : "fail";
  return Number(value).toFixed(3);
}
