import { describe, expect, it } from "vitest";
import { createDefaultState, DEFAULT_CAMERA } from "../src/core/defaults";
import {
  buildMission,
  buildSegmentedWaypointPhotoMissions,
  EVIDENCE_OPTIMIZED_MISSION_SOURCE,
  missionToBackendSpec,
  segmentedMissionSetToBackendSpec
} from "../src/core/mission";
import {
  capturePointsForMission,
  captureQuality,
  photoActionStrategyForMission,
  waypointPhotoActionsVerified
} from "../src/core/capture";
import type { CompatibilityProfile, MissionPlan } from "../src/core/models";
import { validateLocal } from "../src/core/validation";

const square = [
  { lat: 0, lon: 0 },
  { lat: 0, lon: 0.001 },
  { lat: 0.001, lon: 0.001 },
  { lat: 0.001, lon: 0 }
];

function verifiedTakePhotoProfile(maxWaypoints = 200): CompatibilityProfile {
  return {
    profile_name: "test",
    aircraft_name: "Mini 5 Pro",
    verified: true,
    field_tested: false,
    max_waypoints: maxWaypoints,
    min_speed_mps: 1,
    max_speed_mps: 10,
    min_altitude_m: 20,
    max_regulatory_altitude_m: 120,
    max_mission_distance_m: 20000,
    nominal_flight_time_min: 24,
    min_battery_reserve_percent: 30,
    camera: null,
    action_support: { takePhoto: true },
    action_support_status: { takePhoto: "verified_from_user_files" },
    observed_fields: {},
    verified_sample_hashes: ["abc"],
    notes: []
  };
}

function longPhotoMission(count: number): MissionPlan {
  const state = createDefaultState();
  const settings = {
    ...state.settings,
    capture_method: "waypoint",
    trigger_mode: "waypoint",
    manual_interval_required: false,
    photo_action_strategy: "segmented_wpml_stop_and_shoot"
  } as MissionPlan["settings"];
  return {
    settings,
    waypoints: Array.from({ length: count }, (_, index) => ({
      point: { lat: 0, lon: index * 0.0001, alt_m: settings.altitude_m },
      altitude_m: settings.altitude_m,
      speed_mps: settings.speed_mps,
      gimbal_pitch_deg: settings.gimbal_pitch_deg,
      heading_mode: "followWayline",
      photo: true,
      risky: false
    })),
    polygon: [],
    centerline: [],
    poi: null,
    stats: null,
    source: "test_waypoint_photo_segmented"
  };
}

describe("photo capture planning", () => {
  it("defaults to manual interval capture before takePhoto is verified from imported files", () => {
    const state = createDefaultState();
    expect(state.settings.capture_mode).toBe("orthomosaic");
    expect(state.settings.capture_method).toBe("interval");
    expect(state.settings.trigger_mode).toBe("interval");
  });

  it("generates capture points along a grid route", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.settings.capture_method = "interval";
    state.settings.trigger_mode = "interval";
    const mission = buildMission(state);
    const points = capturePointsForMission(mission, state, DEFAULT_CAMERA);
    expect(points.length).toBeGreaterThan(2);
    expect(points.length).toBeGreaterThanOrEqual(mission.waypoints.length);
  });

  it("generates automatic photo capture waypoints when takePhoto is verified from imported DJI files", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.profile = verifiedTakePhotoProfile(200);
    expect(waypointPhotoActionsVerified(state)).toBe(true);
    const mission = buildMission(state);
    expect(mission.waypoints.some((wp) => wp.photo)).toBe(true);
    expect(mission.source).toContain("waypoint_photo_capture");
    const report = validateLocal(mission, state);
    expect(report.issues.some((issue) => issue.code === "takephoto-unverified-automatic")).toBe(false);
  });

  it("turns over-limit automatic photo capture into a segmented mission set instead of a blocker", () => {
    const state = createDefaultState();
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.profile = verifiedTakePhotoProfile(200);
    const mission = longPhotoMission(405);

    const strategy = photoActionStrategyForMission(mission, state, DEFAULT_CAMERA);
    expect(strategy.key).toBe("segmented_wpml_stop_and_shoot");
    expect(strategy.segmentCount).toBe(3);
    expect(strategy.segmentWaypointLimit).toBe(190);

    const report = validateLocal(mission, state);
    expect(report.issues.some((issue) => issue.code === "too-many-waypoints" && issue.category === "blocking")).toBe(false);
    expect(report.issues.some((issue) => issue.code === "automatic-capture-segmented-mission-set" && issue.category === "ready")).toBe(true);
  });

  it("keeps 200 photos in one DJI mission and segments the 201st", () => {
    const state = createDefaultState();
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.profile = verifiedTakePhotoProfile(200);

    expect(photoActionStrategyForMission(longPhotoMission(200), state, DEFAULT_CAMERA).key).toBe("wpml_stop_and_shoot");
    const overLimit = longPhotoMission(201);
    expect(photoActionStrategyForMission(overLimit, state, DEFAULT_CAMERA).key).toBe("segmented_wpml_stop_and_shoot");
    const set = buildSegmentedWaypointPhotoMissions(state, overLimit);
    expect(set?.missions).toHaveLength(2);
    expect(set?.missions.map((segment) => segment.waypoints.length)).toEqual([190, 13]);
    expect(set?.totalCaptureWaypoints).toBe(201);
    expect(set?.totalExecutedPhotoActions).toBe(203);
  });

  it("builds numbered automatic photo segments under the DJI Fly waypoint limit with overlap", () => {
    const state = createDefaultState();
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.profile = verifiedTakePhotoProfile(200);
    const mission = longPhotoMission(405);

    const set = buildSegmentedWaypointPhotoMissions(state, mission);
    expect(set?.missions).toHaveLength(3);
    expect(set?.missions.every((segment) => segment.waypoints.length <= 190)).toBe(true);
    expect(set?.missions[0].waypoints.at(-2)?.point.lon).toBe(set?.missions[1].waypoints[0].point.lon);
    expect(set?.missions[1].settings.name).toMatch(/_part_02$/);
    expect(set?.missions.every((segment) => segment.settings.photo_action_strategy === "wpml_stop_and_shoot")).toBe(true);

    const payload = segmentedMissionSetToBackendSpec(state, mission) as any;
    expect(payload.mission_set.segment_count).toBe(3);
    expect(payload.mission_set.total_capture_waypoints).toBe(405);
    expect(payload.mission_set.total_executed_photo_actions).toBe(409);
    expect(payload.mission_segments).toHaveLength(3);
    expect(payload.mission_segments[0].waypoints).toHaveLength(190);
    expect(payload.mission_segments[0].stats.estimated_image_count).toBe(190);
    expect(payload.mission_segments[2].stats.estimated_image_count).toBe(29);
  });

  it("partitions evidence-optimized capture sequences without duplicate shutter actions", () => {
    const state = createDefaultState();
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.profile = verifiedTakePhotoProfile(200);
    const mission = longPhotoMission(201);
    mission.source = EVIDENCE_OPTIMIZED_MISSION_SOURCE;

    const set = buildSegmentedWaypointPhotoMissions(state, mission);

    expect(set?.segmentOverlap).toBe(0);
    expect(set?.exactObservationContract).toBe(true);
    expect(set?.missions.map((segment) => segment.waypoints.length)).toEqual([190, 11]);
    expect(set?.totalCaptureWaypoints).toBe(201);
    expect(set?.totalExecutedPhotoActions).toBe(201);
    const payload = segmentedMissionSetToBackendSpec(state, mission) as any;
    expect(payload.mission_set.exact_observation_contract).toBe(true);
  });

  it("allows automatic shutter export with a non-blocking warning when takePhoto was not observed", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    const mission = buildMission(state);
    expect(mission.waypoints.some((wp) => wp.photo)).toBe(true);
    const strategy = photoActionStrategyForMission(mission, state, DEFAULT_CAMERA);
    expect(strategy.key).toBe("wpml_stop_and_shoot");
    expect(strategy.canEncode).toBe(true);
    const report = validateLocal(mission, state);
    expect(report.issues.some((issue) => issue.code === "takephoto-unverified-automatic" && issue.category === "ready")).toBe(true);
    expect(report.issues.some((issue) => issue.code === "takephoto-unverified-automatic" && issue.category === "blocking")).toBe(false);
  });

  it("allows Expert mode to encode official takePhoto actions without local takePhoto evidence", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.uiMode = "expert";
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    const mission = buildMission(state);
    expect(mission.waypoints.some((wp) => wp.photo)).toBe(true);
    const strategy = photoActionStrategyForMission(mission, state, DEFAULT_CAMERA);
    expect(strategy.key).toBe("wpml_stop_and_shoot");
    const report = validateLocal(mission, state);
    expect(report.issues.some((issue) => issue.code === "takephoto-unverified-automatic" && issue.category === "ready")).toBe(true);
  });

  it("marks low-overlap orthomosaic plans as bad quality", () => {
    const state = createDefaultState();
    state.settings.frontal_overlap = 0.55;
    state.settings.side_overlap = 0.50;
    const quality = captureQuality(state, DEFAULT_CAMERA);
    expect(quality.status).toBe("bad");
    expect(quality.reasons.join(" ")).toMatch(/Overlap/i);
  });

  it("does not block export validity for pilot-review cautions once structure is valid", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.placeholder = { filename: "placeholder.kmz", sha256: "a", has_template: true, has_waylines: true, entries: [], values: {}, classification: {} };
    state.waypointReport = {
      compatibility: { profile_verified: true, score: 90 },
      derived_limits: {},
      states: {
        folder_analyzed: { complete: true, missing: [], next_action: "" },
        profile_verified: { complete: true, missing: [], next_action: "" },
        export_ready: { complete: false, missing: [], next_action: "" }
      }
    } as any;
    state.profile = {
      profile_name: "test",
      aircraft_name: "Mini 5 Pro",
      verified: true,
      field_tested: false,
      max_waypoints: 300,
      min_speed_mps: 1,
      max_speed_mps: 15,
      min_altitude_m: 20,
      max_regulatory_altitude_m: 120,
      max_mission_distance_m: 10000,
      nominal_flight_time_min: 30,
      min_battery_reserve_percent: 25,
      camera: DEFAULT_CAMERA,
      action_support: { takePhoto: false },
      action_support_status: { takePhoto: "unsupported_or_absent_in_user_files" },
      observed_fields: { droneEnumValue: "confirmed", payloadPositionIndex: "confirmed" },
      verified_sample_hashes: ["hash"],
      notes: []
    };
    const report = validateLocal(buildMission(state), state);
    expect(report.ok).toBe(true);
    expect(report.issues.some((issue) => issue.category === "blocking")).toBe(false);
    expect(report.issues.some((issue) => issue.category === "pilot_review")).toBe(true);
  });

  it("exports the already-built mapping route instead of requiring backend profile camera regeneration", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.gridGenerated = true;
    state.settings.capture_method = "interval";
    state.settings.trigger_mode = "interval";
    const mission = buildMission(state);
    const spec = missionToBackendSpec(state, mission) as any;
    expect(spec.generator).toBeUndefined();
    expect(spec.waypoints.length).toBe(mission.waypoints.length);
    expect(spec.stats.estimated_image_count).toBeGreaterThan(0);
  });
});

describe("evidence-optimized missions and the legacy capture heuristics", () => {
  function evidenceOptimizedState() {
    const state = createDefaultState();
    state.settings.capture_method = "waypoint";
    state.settings.trigger_mode = "waypoint";
    state.settings.frontal_overlap = 0.6;
    state.settings.side_overlap = 0.55;
    state.profile = verifiedTakePhotoProfile(200);
    return state;
  }

  it("does not flag the applied optimizer plan as not orthomosaic-ready", () => {
    const state = evidenceOptimizedState();
    const flagged = captureQuality(state, DEFAULT_CAMERA);
    expect(flagged.status).toBe("bad");

    const quality = captureQuality(state, DEFAULT_CAMERA, EVIDENCE_OPTIMIZED_MISSION_SOURCE);
    expect(quality.status).toBe("good");
    expect(quality.label).not.toMatch(/not orthomosaic-ready/);
    expect(quality.reasons).toEqual([
      "Reduced overlap is evidence-checked by the acquisition optimizer; reconstruction QA still decides the delivered tier."
    ]);
  });

  it("replaces the overlap-preset warnings with a neutral notice for the optimized mission", () => {
    const state = evidenceOptimizedState();
    const mission = longPhotoMission(50);
    mission.settings.frontal_overlap = 0.6;
    mission.settings.side_overlap = 0.55;
    mission.source = EVIDENCE_OPTIMIZED_MISSION_SOURCE;

    const report = validateLocal(mission, state);
    expect(report.issues.some((issue) => issue.code === "orthomosaic-overlap-too-low")).toBe(false);
    expect(report.issues.some((issue) => issue.code === "low-overlap")).toBe(false);
    const notice = report.issues.find((issue) => issue.code === "evidence-optimized-overlap");
    expect(notice?.severity).toBe("info");
    expect(notice?.category).toBe("ready");

    mission.source = "test_waypoint_photo_segmented";
    const legacyReport = validateLocal(mission, state);
    expect(legacyReport.issues.some((issue) => issue.code === "orthomosaic-overlap-too-low")).toBe(true);
    expect(legacyReport.issues.some((issue) => issue.code === "low-overlap")).toBe(true);
    expect(legacyReport.issues.some((issue) => issue.code === "evidence-optimized-overlap")).toBe(false);
  });

  it("counts optimized capture points from the bound waypoints, not from overlap spacing", () => {
    const state = evidenceOptimizedState();
    const mission = longPhotoMission(150);
    mission.source = EVIDENCE_OPTIMIZED_MISSION_SOURCE;
    mission.stats = {
      gsd_cm_px: 1.6,
      footprint_width_m: 60,
      footprint_height_m: 45,
      line_spacing_m: 27,
      trigger_spacing_m: 18,
      capture_spacing_m: 18,
      capture_interval_sec: 4.5,
      memory_estimate_mb: 1800,
      overlap_quality: "good",
      estimated_image_count: 150,
      estimated_flight_time_min: 20,
      estimated_distance_m: 9000,
      battery_segments: 1,
      battery_margin_percent: 30
    };

    const strategy = photoActionStrategyForMission(mission, state, DEFAULT_CAMERA);
    expect(strategy.capturePointCount).toBe(150);
    expect(strategy.key).toBe("wpml_stop_and_shoot");
  });
});
