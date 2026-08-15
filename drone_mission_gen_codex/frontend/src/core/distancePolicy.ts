import type { CompatibilityProfile } from "./models";

export const MINI5_PRO_MANUFACTURER_MAX_TRANSMISSION_DISTANCE_M = 20_000;
export const MINI5_PRO_MISSION_DISTANCE_MARGIN_PERCENT = 10;
export const MINI5_PRO_MISSION_DISTANCE_CEILING_M =
  MINI5_PRO_MANUFACTURER_MAX_TRANSMISSION_DISTANCE_M
  * (1 - MINI5_PRO_MISSION_DISTANCE_MARGIN_PERCENT / 100);

function normalizedAircraftName(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, "");
}

export function isMini5Pro(aircraftName: string): boolean {
  const normalized = normalizedAircraftName(aircraftName);
  return normalized === "djimini5pro" || normalized === "mini5pro";
}

export function effectiveMissionDistanceLimitM(profile: CompatibilityProfile | null): number {
  if (!profile) return MINI5_PRO_MISSION_DISTANCE_CEILING_M;
  const configured = profile.max_mission_distance_m;
  if (!Number.isFinite(configured) || configured <= 0) {
    return MINI5_PRO_MISSION_DISTANCE_CEILING_M;
  }
  if (!isMini5Pro(profile.aircraft_name)) return configured;
  return Math.min(configured, MINI5_PRO_MISSION_DISTANCE_CEILING_M);
}
