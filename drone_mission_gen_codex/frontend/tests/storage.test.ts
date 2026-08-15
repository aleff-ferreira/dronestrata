// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import { acquisitionInputSignature, normalizeOptimizedMission } from "../src/core/acquisitionPlan";
import { createDefaultState } from "../src/core/defaults";
import { EVIDENCE_OPTIMIZED_MISSION_SOURCE } from "../src/core/mission";
import type { MissionState } from "../src/core/models";
import {
  clearAcquisitionPlan,
  loadSavedAcquisitionPlan,
  loadSavedState,
  saveAcquisitionPlan,
  saveState
} from "../src/storage";


describe("saved mission state", () => {
  beforeEach(() => localStorage.clear());

  it("never restores a one-use DJI install plan", () => {
    const state = createDefaultState();
    state.installTool.dryRunReport = {
      ok: true,
      plan_id: "dji-plan-stale",
      expires_at: "2099-01-01T00:00:00Z"
    };
    saveState(state);

    const restored = loadSavedState();

    expect(restored.installTool.dryRunReport).toBeNull();
  });

  it("uses satellite imagery for a new online design", () => {
    const restored = loadSavedState();

    expect(restored.basemap).toBe("satellite");
    expect(restored.preferredBasemap).toBe("satellite");
  });

  it("migrates the legacy blank offline default to satellite imagery", () => {
    const legacy = createDefaultState() as Partial<MissionState>;
    legacy.basemap = "offline";
    delete legacy.preferredBasemap;
    localStorage.setItem("drone-mission-planner.project.v1", JSON.stringify(legacy));

    const restored = loadSavedState();

    expect(restored.basemap).toBe("satellite");
    expect(restored.preferredBasemap).toBe("satellite");
  });

  it("preserves an explicit offline basemap choice", () => {
    const state = createDefaultState();
    state.basemap = "offline";
    state.preferredBasemap = "offline";
    saveState(state);

    const restored = loadSavedState();

    expect(restored.basemap).toBe("offline");
    expect(restored.preferredBasemap).toBe("offline");
  });
});

describe("saved acquisition plan", () => {
  beforeEach(() => localStorage.clear());

  function appliedPlan() {
    const state = createDefaultState();
    state.polygon = [
      { lat: 0, lon: 0 },
      { lat: 0, lon: 0.001 },
      { lat: 0.001, lon: 0.001 }
    ];
    const optimizedMission = normalizeOptimizedMission({
      // The server always plans explicit waypoint capture (one bound
      // observation per capture waypoint); the decoder refuses anything else.
      settings: { altitude_m: 48, speed_mps: 4, capture_method: "waypoint", trigger_mode: "waypoint" },
      waypoints: [{
        point: { lat: 0, lon: 0, alt_m: 48 },
        altitude_m: 48,
        speed_mps: 4,
        gimbal_pitch_deg: -90,
        heading_mode: "followWayline",
        photo: true,
        risky: false
      }],
      stats: {
        gsd_cm_px: 1.6,
        footprint_width_m: 60,
        footprint_height_m: 45,
        line_spacing_m: 27,
        trigger_spacing_m: 18,
        estimated_image_count: 1,
        estimated_flight_time_min: 1.5,
        estimated_distance_m: 120,
        battery_segments: 1
      },
      source: EVIDENCE_OPTIMIZED_MISSION_SOURCE
    }, state, null);
    return {
      optimizedMission,
      acquisitionManifest: { estimate: { photograph_count: 1 } },
      signature: acquisitionInputSignature(state)
    };
  }

  it("reports none when nothing was ever applied", () => {
    expect(loadSavedAcquisitionPlan()).toEqual({ status: "none" });
  });

  it("round-trips an applied plan under its own storage key", () => {
    const plan = appliedPlan();
    saveAcquisitionPlan(plan);

    expect(loadSavedAcquisitionPlan()).toEqual({ status: "plan", plan });

    clearAcquisitionPlan();
    expect(loadSavedAcquisitionPlan()).toEqual({ status: "none" });
  });

  it("reports a corrupted record as invalid so the app can discard it with an explanation", () => {
    localStorage.setItem("drone-mission-planner.acquisition-plan.v1", "{corrupt");
    expect(loadSavedAcquisitionPlan()).toEqual({ status: "invalid" });
  });
});
