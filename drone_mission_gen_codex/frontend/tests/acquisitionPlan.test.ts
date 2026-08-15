import { describe, expect, it } from "vitest";
import {
  ACQUISITION_PILOT_REVIEW_SETTING_KEYS,
  acquisitionInputSignature,
  decodeAcquisitionPlan,
  encodeAcquisitionPlan,
  formatCheckValue,
  humanizeCheckName,
  normalizeOptimizedMission,
  withPilotReviewSettings,
  type PersistedAcquisitionPlan
} from "../src/core/acquisitionPlan";
import { EVIDENCE_OPTIMIZED_MISSION_SOURCE } from "../src/core/mission";
import { createDefaultState } from "../src/core/defaults";

const square = [
  { lat: 0, lon: 0 },
  { lat: 0, lon: 0.001 },
  { lat: 0.001, lon: 0.001 },
  { lat: 0.001, lon: 0 }
];

function backendOptimizedMission() {
  return {
    settings: {
      altitude_m: 48,
      speed_mps: 4,
      frontal_overlap: 0.6,
      side_overlap: 0.55,
      grid_angle_deg: 15,
      capture_mode: "orthomosaic",
      capture_method: "waypoint",
      trigger_mode: "waypoint",
      rth_height_m: 60,
      rc_lost_action: "goBack",
      photo_action_strategy: "wpml_stop_and_shoot"
    },
    waypoints: Array.from({ length: 21 }, (_, index) => ({
      point: { lat: 0, lon: index * 0.0001, alt_m: 48 },
      altitude_m: 48,
      speed_mps: 4,
      gimbal_pitch_deg: -90,
      heading_mode: "followWayline",
      heading_deg: 15,
      photo: true,
      risky: false
    })),
    stats: {
      gsd_cm_px: 1.6,
      footprint_width_m: 60,
      footprint_height_m: 45,
      line_spacing_m: 27,
      trigger_spacing_m: 18,
      estimated_image_count: 21,
      estimated_flight_time_min: 9.5,
      estimated_distance_m: 1234,
      battery_segments: 1
    },
    source: EVIDENCE_OPTIMIZED_MISSION_SOURCE
  };
}

function persistedPlan(): PersistedAcquisitionPlan {
  const state = createDefaultState();
  state.polygon = square;
  return {
    optimizedMission: normalizeOptimizedMission(backendOptimizedMission(), state, { estimate: { storage_mb: 300 } }),
    acquisitionManifest: { estimate: { photograph_count: 21, storage_mb: 300 }, levels: [] },
    signature: acquisitionInputSignature(state)
  };
}

describe("acquisition input signature", () => {
  it("is stable for identical inputs and changes when a bound input changes", () => {
    const state = createDefaultState();
    state.polygon = square;
    const signature = acquisitionInputSignature(state);
    expect(acquisitionInputSignature(state)).toBe(signature);

    const movedPolygon = createDefaultState();
    movedPolygon.polygon = [...square.slice(0, 3), { lat: 0.002, lon: 0 }];
    expect(acquisitionInputSignature(movedPolygon)).not.toBe(signature);

    const changedSettings = createDefaultState();
    changedSettings.polygon = square;
    changedSettings.settings.altitude_m += 5;
    expect(acquisitionInputSignature(changedSettings)).not.toBe(signature);
  });

  it("binds every optimizer input and geometry-shaping setting", () => {
    const base = createDefaultState();
    base.polygon = square;
    const signature = acquisitionInputSignature(base);
    const bound: Array<[keyof typeof base.settings, unknown]> = [
      ["speed_mps", 3.1],
      ["hover_before_photo_sec", 2],
      ["grid_angle_deg", 37],
      ["frontal_overlap", 0.5],
      ["side_overlap", 0.5],
      ["photo_spacing_m", 9],
      ["capture_method", "waypoint"],
      ["trigger_mode", "waypoint"],
      ["gimbal_pitch_deg", -60],
      ["max_regulatory_altitude_m", 90],
      ["min_safe_altitude_m", 40],
      ["mission_type", "corridor"]
    ];
    for (const [key, value] of bound) {
      const changed = createDefaultState();
      changed.polygon = square;
      (changed.settings as unknown as Record<string, unknown>)[key] = value;
      expect(acquisitionInputSignature(changed), key).not.toBe(signature);
    }
  });

  it("ignores pilot-review and acknowledgement settings so review actions keep the applied plan", () => {
    const base = createDefaultState();
    base.polygon = square;
    const signature = acquisitionInputSignature(base);
    const review: Array<[keyof typeof base.settings, unknown]> = [
      ["obstacle_avoidance_confirmed", true],
      ["obstacle_avoidance_mode", "off"],
      ["obstacle_avoidance_encoded", true],
      ["obstacle_avoidance_source", "verified"],
      ["wind_risk", "high"],
      ["rth_height_m", 100],
      ["takeoff_security_height_m", 30],
      ["finish_action", "noAction"],
      ["rc_lost_action", "hover"],
      ["name", "renamed_mission"],
      ["pilot_notes", "checked the field"],
      ["field_tested", true]
    ];
    expect(new Set(review.map(([key]) => key))).toEqual(new Set(ACQUISITION_PILOT_REVIEW_SETTING_KEYS));
    for (const [key, value] of review) {
      const changed = createDefaultState();
      changed.polygon = square;
      (changed.settings as unknown as Record<string, unknown>)[key] = value;
      expect(acquisitionInputSignature(changed), key).toBe(signature);
    }
  });

  it("does not depend on settings key insertion order", () => {
    const base = createDefaultState();
    base.polygon = square;
    const reordered = createDefaultState();
    reordered.polygon = square;
    const entries = Object.entries(reordered.settings).reverse();
    reordered.settings = Object.fromEntries(entries) as typeof reordered.settings;
    expect(acquisitionInputSignature(reordered)).toBe(acquisitionInputSignature(base));
  });
});

describe("pilot review overlay", () => {
  it("reads review settings live and leaves the bound plan settings untouched", () => {
    const state = createDefaultState();
    state.polygon = square;
    const plan = normalizeOptimizedMission(backendOptimizedMission(), state, null);
    expect(plan.settings.obstacle_avoidance_confirmed).toBe(false);
    expect(plan.settings.rth_height_m).toBe(60);

    state.settings.obstacle_avoidance_confirmed = true;
    state.settings.rth_height_m = 95;
    state.settings.wind_risk = "high";
    state.settings.altitude_m = 999;
    const live = withPilotReviewSettings(plan, state.settings);
    expect(live.settings.obstacle_avoidance_confirmed).toBe(true);
    expect(live.settings.rth_height_m).toBe(95);
    expect(live.settings.wind_risk).toBe("high");
    expect(live.settings.altitude_m).toBe(48);
    expect(live.waypoints).toBe(plan.waypoints);
    // The snapshot itself is not mutated.
    expect(plan.settings.obstacle_avoidance_confirmed).toBe(false);
    expect(plan.settings.rth_height_m).toBe(60);
  });
});

describe("optimized mission normalization", () => {
  it("maps the backend mission into the planner plan shape with the manifest storage estimate", () => {
    const state = createDefaultState();
    state.polygon = square;
    const plan = normalizeOptimizedMission(backendOptimizedMission(), state, { estimate: { storage_mb: 300 } });

    expect(plan.source).toBe(EVIDENCE_OPTIMIZED_MISSION_SOURCE);
    expect(plan.waypoints).toHaveLength(21);
    expect(plan.settings.mission_type).toBe(state.missionType);
    expect(plan.settings.photo_spacing_m).toBe(18);
    expect(plan.stats?.estimated_image_count).toBe(21);
    expect(plan.stats?.capture_spacing_m).toBe(18);
    expect(plan.stats?.memory_estimate_mb).toBe(300);
    expect(plan.stats?.overlap_quality).toBe("good");
    expect(plan.polygon).toEqual(square.map((point) => ({ ...point })));
  });

  it("falls back to a per-image storage estimate when the manifest omits one", () => {
    const state = createDefaultState();
    state.polygon = square;
    const plan = normalizeOptimizedMission(backendOptimizedMission(), state, null);
    expect(plan.stats?.memory_estimate_mb).toBe(21 * 12);
  });
});

describe("acquisition plan persistence codec", () => {
  it("round-trips an applied plan byte-for-byte", () => {
    const plan = persistedPlan();
    const decoded = decodeAcquisitionPlan(encodeAcquisitionPlan(plan));
    expect(decoded).toEqual(plan);
  });

  it("fails closed on anything malformed instead of repairing it", () => {
    const plan = persistedPlan();
    const record = JSON.parse(encodeAcquisitionPlan(plan));

    expect(decodeAcquisitionPlan(null)).toBeNull();
    expect(decodeAcquisitionPlan("")).toBeNull();
    expect(decodeAcquisitionPlan("not json")).toBeNull();
    expect(decodeAcquisitionPlan(JSON.stringify({ ...record, version: 2 }))).toBeNull();
    expect(decodeAcquisitionPlan(JSON.stringify({ ...record, signature: "" }))).toBeNull();
    expect(decodeAcquisitionPlan(JSON.stringify({ ...record, acquisitionManifest: [] }))).toBeNull();
    expect(decodeAcquisitionPlan(JSON.stringify({
      ...record,
      optimizedMission: { ...record.optimizedMission, source: "polygon_grid" }
    }))).toBeNull();
    expect(decodeAcquisitionPlan(JSON.stringify({
      ...record,
      optimizedMission: { ...record.optimizedMission, waypoints: [] }
    }))).toBeNull();
  });

  it("rejects structurally broken missions that would crash validation or export at boot", () => {
    const plan = persistedPlan();
    const record = JSON.parse(encodeAcquisitionPlan(plan));
    const mission = record.optimizedMission;
    const withMission = (patch: Record<string, unknown>) =>
      decodeAcquisitionPlan(JSON.stringify({ ...record, optimizedMission: { ...mission, ...patch } }));
    const waypoint = mission.waypoints[0];

    expect(withMission({ waypoints: [{}] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, point: undefined }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, point: { lat: "0", lon: 0 } }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, point: { lat: 91, lon: 0 } }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, altitude_m: null }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, speed_mps: "4" }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, gimbal_pitch_deg: undefined }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, heading_mode: "" }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, heading_deg: "15" }] })).toBeNull();
    expect(withMission({ waypoints: [{ ...waypoint, photo: "yes" }] })).toBeNull();
    expect(withMission({ waypoints: [...mission.waypoints, 7] })).toBeNull();
    expect(withMission({ polygon: undefined })).toBeNull();
    expect(withMission({ polygon: [{ lat: 0 }] })).toBeNull();
    expect(withMission({ centerline: undefined })).toBeNull();
    expect(withMission({ centerline: [null] })).toBeNull();
    expect(withMission({ poi: 3 })).toBeNull();
    expect(withMission({ stats: [] })).toBeNull();
    expect(withMission({ stats: undefined })).toBeNull();
    expect(withMission({ settings: { ...mission.settings, altitude_m: "48" } })).toBeNull();
    expect(withMission({ settings: { ...mission.settings, capture_method: "interval" } })).toBeNull();
    expect(withMission({ settings: { ...mission.settings, trigger_mode: "interval" } })).toBeNull();
    // Optional fields absent, stats null, and an explicit poi point still decode.
    const { heading_deg: _heading, ...bareWaypoint } = waypoint;
    expect(withMission({ waypoints: [bareWaypoint], stats: null, poi: { lat: 0, lon: 0 } })).not.toBeNull();
  });
});

describe("optimizer check rendering helpers", () => {
  it("humanizes snake_case check names", () => {
    expect(humanizeCheckName("boundary_ray_support")).toBe("boundary ray support");
    expect(humanizeCheckName("connected_global_view_graph")).toBe("connected global view graph");
  });

  it("renders boolean checks as pass/fail and numeric checks with three decimals", () => {
    expect(formatCheckValue(true)).toBe("pass");
    expect(formatCheckValue(false)).toBe("fail");
    expect(formatCheckValue(0.7561)).toBe("0.756");
  });
});
