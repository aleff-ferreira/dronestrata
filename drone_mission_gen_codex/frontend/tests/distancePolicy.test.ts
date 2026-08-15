import { describe, expect, it } from "vitest";

import { createDefaultState } from "../src/core/defaults";
import {
  MINI5_PRO_MISSION_DISTANCE_CEILING_M,
  effectiveMissionDistanceLimitM
} from "../src/core/distancePolicy";
import type { CompatibilityProfile, MissionPlan } from "../src/core/models";
import { validateLocal } from "../src/core/validation";

function profile(aircraftName: string, configuredLimitM: number): CompatibilityProfile {
  return {
    profile_name: "distance-policy-test",
    aircraft_name: aircraftName,
    verified: true,
    field_tested: false,
    max_waypoints: 200,
    min_speed_mps: 1,
    max_speed_mps: 10,
    min_altitude_m: 20,
    max_regulatory_altitude_m: 120,
    max_mission_distance_m: configuredLimitM,
    nominal_flight_time_min: 24,
    min_battery_reserve_percent: 30,
    camera: null,
    action_support: {},
    observed_fields: {},
    verified_sample_hashes: ["test"],
    notes: []
  };
}

function twoPointMission(endLongitude: number): MissionPlan {
  const state = createDefaultState();
  return {
    settings: state.settings,
    waypoints: [0, endLongitude].map((lon) => ({
      point: { lat: 0, lon, alt_m: 70 },
      altitude_m: 70,
      speed_mps: 4,
      heading_mode: "followWayline",
      gimbal_pitch_deg: -90,
      photo: false,
      risky: false
    })),
    polygon: [],
    centerline: [],
    poi: null,
    stats: null,
    source: "distance_policy_test"
  };
}

describe("Mini 5 Pro mission distance policy", () => {
  it("uses 90% of the 20 km manufacturer FCC maximum", () => {
    expect(MINI5_PRO_MISSION_DISTANCE_CEILING_M).toBe(18_000);
    expect(effectiveMissionDistanceLimitM(null)).toBe(18_000);
    expect(effectiveMissionDistanceLimitM(profile("DJI Mini 5 Pro", 25_000))).toBe(18_000);
  });

  it("preserves lower operator limits and does not apply the Mini 5 ceiling to another aircraft", () => {
    expect(effectiveMissionDistanceLimitM(profile("DJI Mini 5 Pro", 9_000))).toBe(9_000);
    expect(effectiveMissionDistanceLimitM(profile("Test Aircraft", 25_000))).toBe(25_000);
  });

  it("allows a route longer than the former 5 km default and blocks one beyond 18 km", () => {
    const state = createDefaultState();
    const underCeiling = validateLocal(twoPointMission(0.055), state);
    const overCeiling = validateLocal(twoPointMission(0.17), state);

    expect(underCeiling.issues.some((issue) => issue.code === "mission-distance-limit")).toBe(false);
    expect(overCeiling.issues.some((issue) => issue.code === "mission-distance-limit")).toBe(true);
  });

  it("intentionally applies the equipment ceiling, not the old 5 km conservatism, with no profile", () => {
    // Deliberate policy: a null profile means the target platform is the
    // Mini 5 Pro class, so the limit is the equipment ceiling with provenance
    // rather than a generic pre-verification 5 km cap. The backend validator
    // remains authoritative at export time.
    const state = createDefaultState();
    expect(state.profile).toBeNull();
    expect(effectiveMissionDistanceLimitM(null)).toBe(MINI5_PRO_MISSION_DISTANCE_CEILING_M);

    const overLimit = validateLocal(twoPointMission(0.17), state);
    const blocker = overLimit.issues.find((issue) => issue.code === "mission-distance-limit");
    expect(blocker?.category).toBe("blocking");
    expect(blocker?.message).toContain(`${MINI5_PRO_MISSION_DISTANCE_CEILING_M} m`);
  });
});
