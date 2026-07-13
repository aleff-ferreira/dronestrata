import { describe, expect, it } from "vitest";
import { crosshatchPathForPolygon, gridPathForPolygon, pathDistanceM, polygonSelfIntersects } from "../src/core/geo";
import { DEFAULT_CAMERA, DEFAULT_SETTINGS, createDefaultState } from "../src/core/defaults";
import { buildMission } from "../src/core/mission";
import { computeStats } from "../src/core/photogrammetry";

const square = [
  { lat: 0, lon: 0 },
  { lat: 0, lon: 0.001 },
  { lat: 0.001, lon: 0.001 },
  { lat: 0.001, lon: 0 }
];

describe("grid generation", () => {
  it("clips grid lines inside a polygon", () => {
    const path = gridPathForPolygon(square, 25, 60, 0);
    expect(path.length).toBeGreaterThan(4);
    expect(path.every((p) => p.alt_m === 60)).toBe(true);
  });

  it("creates a longer crosshatch route", () => {
    const grid = gridPathForPolygon(square, 25, 60, 0);
    const crosshatch = crosshatchPathForPolygon(square, 25, 60, 0);
    expect(crosshatch.length).toBeGreaterThan(grid.length);
  });

  it("detects self-intersecting polygons", () => {
    expect(polygonSelfIntersects([
      { lat: 0, lon: 0 },
      { lat: 1, lon: 1 },
      { lat: 0, lon: 1 },
      { lat: 1, lon: 0 }
    ])).toBe(true);
  });
});

describe("photogrammetry", () => {
  it("computes GSD, footprint, spacing, image count, and battery margin", () => {
    const stats = computeStats({
      camera: DEFAULT_CAMERA,
      altitudeM: 70,
      speedMps: 4,
      frontalOverlap: 0.85,
      sideOverlap: 0.82,
      distanceM: 1200,
      waypointCount: 40,
      batteryCapacityMin: 24,
      reservePercent: 30
    });
    expect(stats.gsd_cm_px).toBeGreaterThan(0);
    expect(stats.line_spacing_m).toBeGreaterThan(0);
    expect(stats.estimated_image_count).toBeGreaterThan(40);
    expect(stats.battery_margin_percent).toBeGreaterThan(0);
  });
});

describe("mission assembly", () => {
  it("builds a polygon grid mission from app state", () => {
    const state = createDefaultState();
    state.polygon = square;
    state.settings = { ...DEFAULT_SETTINGS, altitude_m: 70, side_overlap: 0.75 };
    const mission = buildMission(state);
    expect(mission.waypoints.length).toBeGreaterThan(2);
    expect(pathDistanceM(mission.waypoints.map((wp) => wp.point))).toBeGreaterThan(0);
  });
});
